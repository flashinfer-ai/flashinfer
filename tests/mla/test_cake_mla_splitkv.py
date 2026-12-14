"""Cake's stateless split-KV decode of Blackwell MLA (domain ``mla_bf16_splitkv``).

The split-KV program serves aligned BF16 decode with long KV and few query rows on
the devices ``_SPLITKV_RANGE`` lists. Its mainloop derives each query row's request,
causal KV length and pages from the caller's ``seq_lens`` and ``block_tables`` on
the device and cuts the row's KV tiles into ``plan_kv_split`` equal ranges; its
reducer merges the BF16 partials in a fixed order and applies the sink and
``bmm2_scale``. The binding launches one of two reducer builds that write the same
bits: the prefetch_all build up to ``CAKE_SPLITKV_PREFETCH_ALL_MAX_ROWS`` query rows
split at least ``CAKE_SPLITKV_PREFETCH_ALL_MIN_SPLITS`` ways, the prefetch_any build
otherwise; the row counts and lengths below lie on both sides of that bound. These tests check, on every Blackwell device (the fixture lists the
current device from max_seq_len 1025, so the split-KV program is also checked below
the max_seq_len 2049 where the listed ranges of B200 and GB300 start):

- accuracy against an FP64 reference at the level of TRTLLM-GEN (its maximum
  absolute error plus one BF16 rounding of the partials), with sinks,
  ``bmm2_scale != 1``, ``q_len == 2``, page 64, padded and short rows;
- padded rows (no causal KV token) output exact zeros;
- run-to-run bitwise determinism, eager and under CUDA-graph replay, and equal
  bits in the default and the stateless mode;
- CUDA-graph replay after in-place updates of ``seq_lens``, ``block_tables`` and
  the query;
- empty splits (rows much shorter than ``max_seq_len``) ignore stale shared memory;
- the split-KV scratch is keyed by the split count and never cached under stream
  capture or in the stateless mode;
- the ``max_seq_len`` field of the ``backend="auto"`` decision memo keeps the side
  of the split-KV range start, also a start inside a bucket (no GPU needed);
- the split-count rule: up to 32 splits, more (up to 64, one wave of clusters)
  for the query-row counts a device lists whose max_seq_len KV tiles hold at
  least the listed start (one row from 65536 tokens on B200 and 131072 on GB300,
  two rows from 131072 on B200 and 262144 on GB300; an unlisted device or row
  count keeps 32), every other launch unchanged, and the binding's caps equal
  the host's (no GPU needed);
- more than 32 splits (the wide reducer build), forced at 33, 37, 38, 48 and 64
  splits and at the counts the rule picks: on live rows accuracy against FP64 at
  the level of TRTLLM-GEN (as above, three draws), padded rows hold +0,
  and the bits are run-to-run identical, eager and under CUDA-graph replay; 65
  splits have no dispatch route;
- the wide reducer also reads ``seq_lens`` after its dependency wait and merges
  only a row's splits that hold KV tiles: rows with fewer KV tiles than splits
  and rows without KV token, with and without a sink, at forced 33, 37 and 64
  splits, against FP64 at the level of TRTLLM-GEN; and a graph captured at one
  row of KV 131072 and 64 splits follows in-place ``seq_lens`` updates (full, no
  KV token and back, short).

The one-split direct program (domain ``mla_bf16_splitkv_direct``) is a build of
the split-KV mainloop that serves BF16 requests with sinks of many query rows on
the devices ``_SPLITKV_DIRECT_FROM`` lists: one split per query row, the sink and
``bmm2_scale`` applied in its epilogue, the output written directly (no reducer,
no scratch). The fixture lists the current device from max_seq_len 512 and 38
query rows. Its sinks are drawn around the log of the rows' KV length, so the
sink takes a share far from 0 and 1 of most rows. These tests check:

- accuracy against FP64 at the level of TRTLLM-GEN (as above) at 38 to 128 query
  rows and at 1023 and 2046, page 32 and 64, ``q_len`` 1 and 2, ``bmm2_scale``
  1 and 0.75, varied, padded, short, tiny (1 to 64 tokens) and all-padded rows;
- the sink factor: per (row, head) the output is the output with sinks -inf
  times the FP64 factor ``1 / (1 + exp(sink - LSE))``, within two BF16 units;
- the programs it replaces: with sinks -inf and ``bmm2_scale`` 1 it has the bits
  of the split-KV program forced to one split; with sinks and ``bmm2_scale``
  0.75 it is within two BF16 units of that program and within one unit of the
  largest output of each (row, head) of the value-split program the request
  takes without it;
- padded rows hold +0; empty rows ignore stale shared memory;
- run-to-run bitwise determinism, eager and under CUDA-graph replay, equal bits
  in the default and the stateless mode, CUDA-graph replay after in-place
  updates of ``seq_lens``, ``block_tables``, the query and the sinks, and no
  scratch in either mode;
- the range on the device: 38 rows at max_seq_len 512 take it, 37 rows or
  max_seq_len 511 do not;
- the binding: its row cap equals the host's and its kernel declaration equals
  the rendered program's (no GPU needed), it rejects one row more and an output
  that is not 32-byte aligned, which the host sends to the program the request
  takes without the one-split direct one.

Bit comparisons between two outputs view them as int16, so -0 and +0 differ
(``torch.equal`` treats them as equal). Padded rows of the wide reducer must hold
the bits of +0; those of the narrow reducers are compared as values (exact zeros).
"""

import math
from collections import OrderedDict

import pytest
import torch

import flashinfer
from flashinfer.mla import _core as core
from flashinfer.mla import cake_trtllm_mla_blackwell as cake_module
from flashinfer.utils import get_compute_capability

NUM_HEADS, QK_DIM, LATENT = 128, 576, 512
BMM1 = 1.0 / (192**0.5)
TOLERANCE = 1e-2
SEEDS = range(5)

_workspace_buffer = None


def _workspace() -> torch.Tensor:
    global _workspace_buffer
    if _workspace_buffer is None:
        _workspace_buffer = torch.zeros(
            128 * 1024 * 1024, dtype=torch.uint8, device="cuda"
        )
    return _workspace_buffer


def _require_blackwell() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)):
        pytest.skip("Cake Blackwell MLA decode requires SM100a or SM103a")


@pytest.fixture
def splitkv_device(monkeypatch):
    """List the current device in ``_SPLITKV_RANGE`` from max_seq_len 1025, up
    to the device's 2-split cap (37 on 148 SMs, 38 on 152), so these tests
    reach the split-KV program from max_seq_len 1025 across all supported row
    counts."""
    _require_blackwell()
    arch, num_sms = cake_module._device_facts(torch.cuda.current_device())
    cap = max(1, (num_sms // 2) // 2)
    monkeypatch.setattr(cake_module, "_SPLITKV_RANGE", {(arch, num_sms): (1025, cap)})
    return arch, num_sms


@pytest.fixture
def splitkv_domains(monkeypatch):
    """The domains ``trtllm_mla_blackwell_decode`` selects, in call order."""
    seen: list = []
    select = cake_module.select_domain

    def spy(**kwargs):
        domain = select(**kwargs)
        seen.append(domain)
        return domain

    monkeypatch.setattr(cake_module, "select_domain", spy)
    return seen


def _inputs(batch, q_len, page_size, max_seq_len, pattern, seed):
    """Query, KV cache, page table and KV lengths of a paged decode request.

    ``pattern``: ``uniform`` (every request ``max_seq_len``), ``varied`` (half
    to all of ``max_seq_len``, the last request at ``max_seq_len``), ``padded``
    (``varied`` with every third request but the last at 0 and, with
    ``q_len > 1``, the next one but the last at 1: its first query row has no
    causal KV token; a single request stays live), ``all_padded``, ``short``
    (every request at most a quarter of ``max_seq_len``: most splits of a row are
    empty) and ``tiny`` (every request 1 to 64 tokens: a sink takes a large share
    of each row).
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    width = -(-max_seq_len // page_size)
    pages = batch * width
    query = torch.randn(
        batch, q_len, NUM_HEADS, QK_DIM, device="cuda", generator=generator
    )
    kv_cache = torch.randn(pages, page_size, QK_DIM, device="cuda", generator=generator)
    block_tables = torch.randperm(pages, device="cuda", generator=generator)
    if pattern == "uniform":
        seq_lens = torch.full((batch,), max_seq_len, device="cuda")
    elif pattern == "short":
        seq_lens = torch.randint(
            1,
            max(2, max_seq_len // 4 + 1),
            (batch,),
            device="cuda",
            generator=generator,
        )
    elif pattern == "tiny":
        seq_lens = torch.randint(
            1, min(64, max_seq_len) + 1, (batch,), device="cuda", generator=generator
        )
    else:
        seq_lens = torch.randint(
            max(q_len, max_seq_len // 2),
            max_seq_len + 1,
            (batch,),
            device="cuda",
            generator=generator,
        )
        seq_lens[-1] = max_seq_len
        if pattern == "padded":
            # The last request keeps max_seq_len: a padded call still has a row
            # with every split busy.
            seq_lens[:-1][::3] = 0
            if q_len > 1:
                seq_lens[1:-1:3] = 1
        elif pattern == "all_padded":
            seq_lens.zero_()
    return (
        (query * 0.5).to(torch.bfloat16),
        (kv_cache * 0.5).to(torch.bfloat16),
        block_tables.to(torch.int32).view(batch, width),
        seq_lens.to(torch.int32),
    )


def _cake(query, kv_cache, block_tables, seq_lens, max_seq_len, *, sink=None, **kwargs):
    """Explicit ``backend="cake"``: the Blackwell module's decode entry."""
    arguments = {
        "qk_nope_head_dim": 128,
        "kv_lora_rank": LATENT,
        "qk_rope_head_dim": QK_DIM - LATENT,
        "sparse_mla_top_k": 0,
        "out": None,
        "bmm1_scale": BMM1,
        "bmm2_scale": 1.0,
        "sinks": None if sink is None else [sink],
        "skip_softmax_threshold_scale_factor": None,
        "enable_pdl": None,
        "uses_shared_paged_kv_idx": True,
        "lse": None,
        "return_lse": False,
        "cum_seq_lens_q": None,
        "max_q_len": None,
        "multi_ctas_kv_counter_buffer": None,
        "sparse_mla_top_k_lens": None,
        "enable_dcp": False,
        "backend": "cake",
    }
    arguments.update(kwargs)
    return cake_module.trtllm_mla_blackwell_decode(
        query, kv_cache, block_tables, seq_lens, max_seq_len, **arguments
    )


def _trtllm_gen(
    query, kv_cache, block_tables, seq_lens, max_seq_len, *, sink, bmm2_scale, out
):
    return flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(
        query=query,
        kv_cache=kv_cache,
        workspace_buffer=_workspace(),
        qk_nope_head_dim=128,
        kv_lora_rank=LATENT,
        qk_rope_head_dim=QK_DIM - LATENT,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
        out=out,
        bmm1_scale=BMM1,
        bmm2_scale=bmm2_scale,
        # The explicit TRTLLM-GEN entry takes the sink as one tensor.
        sinks=sink,
        backend="trtllm-gen",
    )


def _row_lengths(seq_lens, q_len):
    """[batch, q_len] causal KV length of every query row."""
    offsets = torch.arange(1 - q_len, 1, dtype=torch.int32, device=seq_lens.device)
    return seq_lens[:, None] + offsets[None, :]


def _reference_fp64(query, kv_cache, block_tables, seq_lens, sink, bmm2_scale):
    """FP64 attention of every query row; a row without causal KV token is zero."""
    batch, q_len = query.shape[:2]
    page_size = kv_cache.shape[-2]
    kv_flat = kv_cache.reshape(-1, QK_DIM).double()
    out = torch.zeros(
        batch, q_len, NUM_HEADS, LATENT, dtype=torch.float64, device="cuda"
    )
    tokens = torch.arange(page_size, device="cuda")
    lengths = _row_lengths(seq_lens, q_len).tolist()
    for b in range(batch):
        longest = max(lengths[b])
        if longest <= 0:
            continue
        pages = block_tables[b, : -(-longest // page_size)].long()
        keys = kv_flat[(pages[:, None] * page_size + tokens[None, :]).reshape(-1)]
        keys = keys[:longest]
        for i in range(q_len):
            length = lengths[b][i]
            if length <= 0:
                continue
            logits = query[b, i].double() @ keys[:length].T * BMM1
            if sink is not None:
                logits = torch.cat([logits, sink.double()[:, None]], dim=-1)
            probabilities = torch.softmax(logits, dim=-1)[:, :length]
            out[b, i] = probabilities @ keys[:length, :LATENT] * bmm2_scale
    return out


def _nan_out(query):
    return torch.full(
        (*query.shape[:-1], LATENT), float("nan"), dtype=torch.bfloat16, device="cuda"
    )


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """The two BF16 tensors hold the same bits (-0 and +0 differ)."""
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _bf16_ulp(value: float) -> float:
    """One BF16 unit in the last place at ``value`` (8 significand bits)."""
    if value <= 0:
        return 0.0
    return 2.0 ** (math.floor(math.log2(value)) - 7)


# name: (q_len, page_size, sink, bmm2_scale, seq_lens pattern)
_VARIANTS = {
    "plain": (1, 32, False, 1.0, "varied"),
    "sinks": (1, 32, True, 1.0, "varied"),
    "bmm2_scale": (1, 32, False, 0.5, "varied"),
    "q_len2": (2, 32, False, 1.0, "varied"),
    "padded": (1, 32, False, 1.0, "padded"),
    "padded_q_len2": (2, 32, False, 1.0, "padded"),
    "page64": (1, 64, False, 1.0, "varied"),
    "page64_sinks_bmm2_q_len2_padded": (2, 64, True, 0.5, "padded"),
    "short": (1, 32, False, 1.0, "short"),
    "all_padded": (1, 32, False, 1.0, "all_padded"),
}


@pytest.mark.parametrize("rows", [1, 4, 9, 18, 24, 30, 37])
@pytest.mark.parametrize("max_seq_len", [2048, 4096, 16384])
@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_splitkv_matches_trtllm_gen_and_fp64(
    splitkv_device, splitkv_domains, variant, max_seq_len, rows
):
    """On live rows the split-KV output is within TRTLLM-GEN's maximum absolute
    error against FP64 plus one BF16 unit of the largest reference value (the BF16
    partials round once more), and within the suite's tolerance; padded rows are
    exact zeros (the output is NaN-filled first). Five draws per cell; the default
    and the stateless mode give the same bits."""
    q_len, page_size, has_sink, bmm2_scale, pattern = _VARIANTS[variant]
    if rows % q_len:
        pytest.skip("the row count is not a multiple of q_len")
    batch = rows // q_len
    for seed in SEEDS:
        query, kv_cache, block_tables, seq_lens = _inputs(
            batch, q_len, page_size, max_seq_len, pattern, seed
        )
        sink = None
        if has_sink:
            generator = torch.Generator(device="cuda").manual_seed(100 + seed)
            sink = torch.randn(NUM_HEADS, device="cuda", generator=generator) * 2.0
        cake = _cake(
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink=sink,
            bmm2_scale=bmm2_scale,
            out=_nan_out(query),
        )
        stateless = _cake(
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink=sink,
            bmm2_scale=bmm2_scale,
            out=_nan_out(query),
            stateless=True,
        )
        torch.cuda.synchronize()
        label = f"{variant} kv{max_seq_len} rows{rows} seed{seed}"
        assert _same_bits(cake, stateless), label
        live = _row_lengths(seq_lens, q_len) > 0
        padded = cake[~live]
        assert torch.equal(padded, torch.zeros_like(padded)), label
        if not bool(live.any()):
            continue
        reference = _reference_fp64(
            query, kv_cache, block_tables, seq_lens, sink, bmm2_scale
        )[live]
        trtllm_gen = _trtllm_gen(
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink=sink,
            bmm2_scale=bmm2_scale,
            out=_nan_out(query),
        )
        torch.cuda.synchronize()
        cake_live = cake[live].double()
        cake_error = float((cake_live - reference).abs().max())
        trtllm_gen_error = float((trtllm_gen[live].double() - reference).abs().max())
        ulp = _bf16_ulp(float(reference.abs().max()))
        rel_l2 = float(
            (cake_live - reference).norm() / reference.norm().clamp_min(1e-30)
        )
        print(
            f"{label}: max_abs cake {cake_error:.3e} trtllm-gen "
            f"{trtllm_gen_error:.3e} ulp {ulp:.3e} rel_l2 {rel_l2:.3e}"
        )
        assert cake_error <= trtllm_gen_error + ulp, label
        torch.testing.assert_close(
            cake_live.float(),
            reference.float(),
            rtol=TOLERANCE,
            atol=TOLERANCE,
            msg=lambda message: f"{label} vs FP64: {message}",
        )
    assert splitkv_domains and set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV}


# name: (batch, q_len, page_size, max_seq_len, sink)
_DETERMINISM_CASES = {
    "rows1_kv16384": (1, 1, 32, 16384, False),
    "rows8_q_len2_page64_sink_kv4096": (4, 2, 64, 4096, True),
    "rows18_kv2048": (18, 1, 32, 2048, False),
    "rows24_q_len2_sink_kv8192": (12, 2, 32, 8192, True),
    "rows37_page64_sink_kv16384": (37, 1, 64, 16384, True),
}


@pytest.mark.parametrize("case", sorted(_DETERMINISM_CASES))
def test_splitkv_is_deterministic(splitkv_device, splitkv_domains, case):
    """200 eager calls and 1000 replays of a captured graph give identical bits;
    the default and the stateless mode launch the same kernels and agree."""
    batch, q_len, page_size, max_seq_len, has_sink = _DETERMINISM_CASES[case]
    query, kv_cache, block_tables, seq_lens = _inputs(
        batch, q_len, page_size, max_seq_len, "padded", 0
    )
    # The request at max_seq_len is live: the bits compared cover every split.
    assert int(seq_lens[-1]) == max_seq_len
    assert bool((_row_lengths(seq_lens, q_len) > 0).any())
    sink = None
    if has_sink:
        generator = torch.Generator(device="cuda").manual_seed(7)
        sink = torch.randn(NUM_HEADS, device="cuda", generator=generator) * 2.0

    def decode(output, **kwargs):
        return _cake(
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink=sink,
            out=output,
            **kwargs,
        )

    first = decode(_nan_out(query)).clone()
    torch.cuda.synchronize()
    assert bool(first.isfinite().all())
    for call in range(200):
        assert _same_bits(decode(_nan_out(query)), first), call
    assert _same_bits(decode(_nan_out(query), stateless=True), first)

    out = _nan_out(query)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        decode(out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode(out)
    mismatches = torch.zeros((), dtype=torch.int64, device="cuda")
    for _ in range(1000):
        out.fill_(float("nan"))
        graph.replay()
        mismatches += (out.view(torch.int16) != first.view(torch.int16)).any()
    torch.cuda.synchronize()
    assert int(mismatches) == 0
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV}


@pytest.mark.parametrize("stateless", [False, True])
@pytest.mark.parametrize(
    "batch,q_len,page_size,max_seq_len",
    [
        (2, 2, 32, 16384),
        (3, 1, 64, 4096),
        (9, 2, 32, 2048),
        (12, 2, 32, 8192),
        (37, 1, 64, 16384),
    ],
    ids=[
        "rows4_kv16384",
        "rows3_page64_kv4096",
        "rows18_q_len2_kv2048",
        "rows24_q_len2_kv8192",
        "rows37_page64_kv16384",
    ],
)
def test_splitkv_graph_replay_with_updated_inputs(
    splitkv_device, splitkv_domains, batch, q_len, page_size, max_seq_len, stateless
):
    """A graph captured once follows later in-place changes of ``seq_lens``,
    ``block_tables`` and the query: every replay has the bits of an eager call on
    fresh tensors holding the same values, matches the FP64 reference on live rows
    and outputs zeros on padded rows (empty, short and full rows included)."""
    query, kv_cache, block_tables, seq_lens = _inputs(
        batch, q_len, page_size, max_seq_len, "varied", 0
    )
    out = _nan_out(query)

    def decode(lens, table, output):
        return _cake(
            query, kv_cache, table, lens, max_seq_len, out=output, stateless=stateless
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        decode(seq_lens, block_tables, out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode(seq_lens, block_tables, out)

    generator = torch.Generator(device="cuda").manual_seed(1)
    width = block_tables.shape[1]
    updates = [
        ("captured", seq_lens.clone()),
        ("all_zero", torch.zeros_like(seq_lens)),
        ("all_max", torch.full_like(seq_lens, max_seq_len)),
        ("padded", _inputs(batch, q_len, page_size, max_seq_len, "padded", 2)[3]),
        ("short", _inputs(batch, q_len, page_size, max_seq_len, "short", 3)[3]),
    ]
    for label, values in updates:
        seq_lens.copy_(values)
        permutation = torch.randperm(batch * width, device="cuda", generator=generator)
        block_tables.copy_(block_tables.reshape(-1)[permutation].reshape(batch, width))
        out.fill_(float("nan"))
        graph.replay()
        eager = decode(seq_lens.clone(), block_tables.clone(), None)
        torch.cuda.synchronize()
        assert _same_bits(out, eager), label
        _check_rows(out, query, kv_cache, block_tables, seq_lens, label)

    query.copy_(_inputs(batch, q_len, page_size, max_seq_len, "varied", 4)[0])
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _check_rows(out, query, kv_cache, block_tables, seq_lens, "query update")
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV}


def _check_rows(out, query, kv_cache, block_tables, seq_lens, label):
    live = _row_lengths(seq_lens, query.shape[1]) > 0
    padded = out[~live]
    assert torch.equal(padded, torch.zeros_like(padded)), label
    if bool(live.any()):
        reference = _reference_fp64(query, kv_cache, block_tables, seq_lens, None, 1.0)
        torch.testing.assert_close(
            out[live].float(),
            reference[live].float(),
            rtol=TOLERANCE,
            atol=TOLERANCE,
            msg=lambda message: f"{label}: {message}",
        )


_SMEM_FILL_SOURCE = r"""
#include <torch/extension.h>

__global__ void fill_shared_memory(int bytes) {
  extern __shared__ unsigned char smem[];
  for (int i = threadIdx.x; i < bytes; i += blockDim.x) smem[i] = 0xFF;
  __syncthreads();
}

void fill_shared_memory_of_every_sm() {
  int device = 0, sms = 0, bytes = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  cudaFuncSetAttribute(fill_shared_memory, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  fill_shared_memory<<<4 * sms, 1024, bytes>>>(bytes);
}
"""


def test_splitkv_empty_splits_ignore_stale_shared_memory(
    splitkv_device, splitkv_domains
):
    """Rows much shorter than ``max_seq_len`` leave most of their splits empty.

    Every SM's shared memory is filled with 0xFF bytes (a BF16 and an FP32 NaN)
    right before each of eight calls, so an empty split that reads stale shared
    memory instead of writing its LSE -inf and zero partial turns its row
    non-finite. Every call gives the same bits and matches the FP64 reference.
    These rows take at most 32 splits, whose reducers read every split; the wide
    reducer (more than 32 splits) reads only a row's splits that hold KV tiles, so
    on it this check would not cover the mainloop's stores of the empty splits.
    """
    from torch.utils.cpp_extension import load_inline

    smem_fill = load_inline(
        name="test_cake_mla_splitkv_smem_fill",
        cpp_sources=["void fill_shared_memory_of_every_sm();"],
        cuda_sources=[_SMEM_FILL_SOURCE],
        functions=["fill_shared_memory_of_every_sm"],
        verbose=False,
    )
    max_seq_len, page_size, q_len = 16384, 32, 1
    query, kv_cache, block_tables, _ = _inputs(
        4, q_len, page_size, max_seq_len, "varied", 0
    )
    seq_lens = torch.tensor([1, 129, 0, 300], dtype=torch.int32, device="cuda")
    assert cake_module.plan_kv_split(4, max_seq_len, splitkv_device[1]) >= 8
    first = None
    for call in range(8):
        smem_fill.fill_shared_memory_of_every_sm()
        out = _cake(
            query, kv_cache, block_tables, seq_lens, max_seq_len, out=_nan_out(query)
        )
        torch.cuda.synchronize()
        if first is None:
            first = out.clone()
            _check_rows(out, query, kv_cache, block_tables, seq_lens, "empty splits")
        assert _same_bits(out, first), call
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV}


def test_splitkv_scratch_keyed_by_split_count_and_never_cached_in_capture(
    splitkv_device, monkeypatch
):
    """The default mode caches the scratch per (rows, split count); a stream
    capture and the stateless mode allocate theirs per call and cache nothing."""
    arch, num_sms = splitkv_device
    # An empty workspace cache: entries of earlier tests do not count.
    monkeypatch.setattr(cake_module, "_WORKSPACE_CACHE", OrderedDict())

    def keys():
        return {
            key
            for key in cake_module._WORKSPACE_CACHE
            if isinstance(key, tuple) and key and key[0] == "splitkv"
        }

    query, kv_cache, block_tables, seq_lens = _inputs(2, 1, 32, 4096, "varied", 0)
    before = keys()
    _cake(query, kv_cache, block_tables, seq_lens, 4096)
    split = cake_module.plan_kv_split(2, 4096, num_sms)
    assert ("splitkv", query.device, 2, split) in keys() - before

    # Same rows, other max_seq_len and split count: its own entry.
    query, kv_cache, block_tables, seq_lens = _inputs(2, 1, 32, 2048, "varied", 0)
    _cake(query, kv_cache, block_tables, seq_lens, 2048)
    other = cake_module.plan_kv_split(2, 2048, num_sms)
    assert other != split
    assert ("splitkv", query.device, 2, other) in keys()

    query, kv_cache, block_tables, seq_lens = _inputs(3, 1, 32, 8192, "varied", 1)
    before = keys()
    _cake(query, kv_cache, block_tables, seq_lens, 8192, stateless=True)
    assert keys() == before
    out = _nan_out(query)
    torch.cuda.synchronize()
    # The stateless call above loaded the family and created the FP8 decode table
    # (the placeholder sink pointer), so the capture builds nothing.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _cake(query, kv_cache, block_tables, seq_lens, 8192, out=out)
    assert keys() == before
    graph.replay()
    eager = _cake(query, kv_cache, block_tables, seq_lens, 8192, stateless=True)
    torch.cuda.synchronize()
    assert _same_bits(out, eager)


@pytest.mark.parametrize("start", [2049, 3000, 4097])
def test_auto_memo_seq_len_follows_the_splitkv_range(monkeypatch, start):
    """The field that stands for max_seq_len in the ``backend="auto"`` decision
    memo key (``_mla_auto_memo_seq_len``) keeps the side of the device's
    split-KV range start a max_seq_len is on, also for a start inside a bucket
    and a KV tile (3000), so all values of one field select one domain: split-KV
    for 4 query rows from the start on, VQUARTER below it. A device without a
    range has no side (``None``). No GPU needed."""
    facts = ("sm_100a", 148)
    monkeypatch.setattr(cake_module, "_device_facts", lambda index: facts)
    monkeypatch.setattr(cake_module, "_SPLITKV_RANGE", {facts: (start, 18)})
    domains = {}
    for max_seq_len in range(1, 8193):
        field = core._mla_auto_memo_seq_len(max_seq_len, 0)
        assert field[2] == (18 if max_seq_len >= start else 0), max_seq_len
        domain = cake_module.select_domain(
            dtype=torch.bfloat16,
            num_heads=NUM_HEADS,
            qk_dim=QK_DIM,
            value_dim=LATENT,
            qk_nope_head_dim=128,
            page_size=32,
            topk=0,
            uses_shared_paged_kv_idx=True,
            ragged_query=False,
            enable_sink=False,
            skip_softmax=False,
            wants_lse=False,
            bmm2_scale=1.0,
            total_q=4,
            max_seq_len=max_seq_len,
            batch_size=4,
            q_len=1,
            table_width=256,
            kv_lens=None,
            num_sms=facts[1],
            arch=facts[0],
        )
        assert domains.setdefault(field, domain) == domain, max_seq_len
    assert set(domains.values()) == {
        cake_module.DOMAIN_BF16_SPLITKV,
        cake_module.DOMAIN_BF16_VQUARTER,
    }
    below, at = (core._mla_auto_memo_seq_len(value, 0) for value in (start - 1, start))
    assert below != at
    if start == 3000:
        # Same bucket and KV tile count: only the side tells them apart.
        assert below[:2] == at[:2]
    monkeypatch.setattr(cake_module, "_SPLITKV_RANGE", {})
    assert core._mla_auto_memo_seq_len(4096, 0)[2] is None


# --- More than 32 splits: the wide reducer build -----------------------------------


def _narrow_plan(total_q, max_seq_len, num_sms):
    """The split count of every launch outside the wide rule: at most 32 splits."""
    resident = max(1, num_sms // 2)
    tiles = max(1, -(-max_seq_len // 128))
    split = min(32, max(1, resident // max(1, total_q)), tiles)
    return -(-tiles // -(-tiles // split))


def _wide_plan(total_q, max_seq_len, num_sms):
    """The split count of a launch the wide rule covers: at most 64 splits."""
    resident = max(1, num_sms // 2)
    tiles = max(1, -(-max_seq_len // 128))
    split = min(64, max(1, resident // max(1, total_q)), tiles)
    return -(-tiles // -(-tiles // split))


def test_splitkv_plan_wide_rule():
    """``plan_kv_split`` allows more than 32 splits (up to 64) only for the
    query-row counts a device lists, at a max_seq_len whose KV tiles hold at
    least the listed start: one row from 65536 tokens on B200 and 131072 on
    GB300, two rows from 131072 on B200 and 262144 on GB300. Three or more
    rows, every other launch, an unlisted device and a call without ``arch``
    keep the 32-split count they had. One wave of clusters at most, and the
    count depends on max_seq_len only through its KV tile count. No GPU
    needed."""
    assert cake_module._SPLITKV_MAX_SPLIT == 64
    assert cake_module._SPLITKV_NARROW_MAX_SPLIT == 32
    starts = {
        ("sm_100a", 148): {1: 65536, 2: 131072},
        ("sm_103a", 152): {1: 131072, 2: 262144},
    }
    assert starts == cake_module._SPLITKV_WIDE_MIN_SEQ_LEN
    for device_starts in starts.values():
        for start in device_starts.values():
            assert start % cake_module._KV_TILE == 0
    plan = cake_module.plan_kv_split
    devices = (("sm_100a", 148), ("sm_103a", 152))
    # (rows, max_seq_len) -> splits on B200 (sm_100a, 148 SMs) and GB300
    # (sm_103a, 152 SMs).
    expected = {
        (1, 32768): (32, 32),
        (1, 33280): (29, 29),
        (1, 65408): (32, 32),
        (1, 65409): (64, 32),
        (1, 65536): (64, 32),
        (1, 65568): (57, 31),
        (1, 130944): (64, 32),
        (1, 130945): (64, 64),
        (1, 131072): (64, 64),
        (1, 131200): (61, 61),
        (1, 262144): (64, 64),
        (2, 32768): (32, 32),
        (2, 65536): (32, 32),
        (2, 130944): (32, 32),
        (2, 130945): (37, 32),
        (2, 131072): (37, 32),
        (2, 262016): (37, 32),
        (2, 262017): (37, 38),
        (2, 262144): (37, 38),
        (2, 524288): (37, 38),
        (3, 65536): (24, 25),
        (3, 131072): (24, 25),
        (3, 262144): (24, 25),
    }
    for (rows, max_seq_len), splits in expected.items():
        for (arch, num_sms), split in zip(devices, splits, strict=True):
            assert plan(rows, max_seq_len, num_sms, arch) == split, (
                arch,
                num_sms,
                rows,
                max_seq_len,
            )
    lengths = (
        1025,
        2048,
        4096,
        8192,
        16384,
        16385,
        24576,
        32640,
        32641,
        32767,
        32768,
        33280,
        49152,
        65408,
        65409,
        65536,
        65568,
        130944,
        130945,
        131072,
        131200,
        262016,
        262017,
        262144,
        524288,
    )
    # The listed devices, the other arch at the same SM count, and no arch.
    for arch, num_sms in devices + (("sm_103a", 148), ("sm_100a", 152), (None, 148)):
        device_starts = starts.get((arch, num_sms), {})
        for rows in range(1, 39):
            start = device_starts.get(rows)
            for max_seq_len in lengths:
                split = plan(rows, max_seq_len, num_sms, arch)
                case = (arch, num_sms, rows, max_seq_len)
                tiles = -(-max_seq_len // 128)
                if start is None or tiles * 128 < start:
                    assert split == _narrow_plan(rows, max_seq_len, num_sms), case
                else:
                    assert split == _wide_plan(rows, max_seq_len, num_sms), case
                if arch is None:
                    assert split == plan(rows, max_seq_len, num_sms), case
                assert 1 <= split <= 64, case
                assert rows * split <= num_sms // 2, case
                # Every max_seq_len of one KV tile count plans one count.
                assert split == plan(rows, tiles * 128, num_sms, arch), case


def test_splitkv_binding_caps_match_the_host():
    """The binding accepts at most ``_SPLITKV_MAX_SPLIT`` splits and launches
    the wide reducer build above ``_SPLITKV_NARROW_MAX_SPLIT``; no module
    overrides either. The wide build's opt-in and launch use one dynamic
    shared-memory size above 48 KiB and its own kernel. No GPU needed."""
    import re

    text = cake_module._source_path(cake_module._SPLITKV_BINDING).read_text()
    assert f"#define CAKE_SPLITKV_MAX_SPLIT {cake_module._SPLITKV_MAX_SPLIT}\n" in text
    assert (
        f"#define CAKE_SPLITKV_NARROW_MAX_SPLIT "
        f"{cake_module._SPLITKV_NARROW_MAX_SPLIT}\n"
    ) in text
    assert "(num_split <= CAKE_SPLITKV_MAX_SPLIT)" in text
    assert "if (num_split > CAKE_SPLITKV_NARROW_MAX_SPLIT) {" in text
    start = text.index("namespace CAKE_VARIANT_NS_3 {")
    block = text[start : text.index("}  // namespace CAKE_VARIANT_NS_3", start)]
    opt_in = re.findall(
        r"CakeSetMaxDynamicSmem\(\s*reinterpret_cast<const void\*>\((kernel_\w+)\),"
        r"\s*(\d+)\)",
        block,
    )
    launch = re.findall(r"config\.dynamicSmemBytes = (\d+)u;", block)
    kernels = set(re.findall(r"reinterpret_cast<const void\*>\((kernel_\w+)\)", block))
    assert len(opt_in) == 1 and len(launch) == 1, (opt_in, launch)
    assert int(opt_in[0][1]) == int(launch[0]) > 48 * 1024
    for name, family in cake_module.FAMILIES.items():
        if family["binding"] != cake_module._SPLITKV_BINDING:
            continue
        assert kernels == {f"kernel_{family['dependencies'][3]}"}, name
        for flag in family.get("binding_flags", []):
            assert not flag.startswith("-DCAKE_SPLITKV_MAX_SPLIT"), name
            assert not flag.startswith("-DCAKE_SPLITKV_NARROW_MAX_SPLIT"), name


@pytest.fixture
def forced_split(monkeypatch):
    """Force the split count ``plan_kv_split`` returns to the launch (``None``:
    the rule's own count); records every count the launch used."""
    used: list = []
    plan = cake_module.plan_kv_split

    def force(value):
        def spy(total_q, max_seq_len, num_sms, arch=None):
            split = (
                plan(total_q, max_seq_len, num_sms, arch) if value is None else value
            )
            used.append(split)
            return split

        monkeypatch.setattr(cake_module, "plan_kv_split", spy)
        return used

    return force


# name: (batch, q_len, page_size, sink, bmm2_scale, seq_lens pattern, max_seq_len)
_WIDE_CASES = {
    "rows1_page32_varied": (1, 1, 32, False, 1.0, "varied", 32768),
    "rows2_q_len2_page64_sink_bmm2": (1, 2, 64, True, 0.5, "varied", 32768),
    "rows2_page32_padded": (2, 1, 32, False, 1.0, "padded", 32768),
}
_WIDE_SPLITS = (33, 37, 38, 48, 64)
_WIDE_DRAWS = range(3)


def _wide_accuracy(case, label):
    """Run the cells of ``case`` (``_WIDE_CASES`` layout) and check every draw as
    ``test_splitkv_matches_trtllm_gen_and_fp64`` does: on live rows the maximum
    absolute error against FP64 is within TRTLLM-GEN's plus one BF16 unit of the
    largest reference value, and within the suite's tolerance; padded rows hold
    +0 and the default and the stateless mode give the same bits."""
    batch, q_len, page_size, has_sink, bmm2_scale, pattern, max_seq_len = case
    for seed in _WIDE_DRAWS:
        query, kv_cache, block_tables, seq_lens = _inputs(
            batch, q_len, page_size, max_seq_len, pattern, seed
        )
        sink = None
        if has_sink:
            generator = torch.Generator(device="cuda").manual_seed(100 + seed)
            sink = torch.randn(NUM_HEADS, device="cuda", generator=generator) * 2.0
        outputs = [
            _cake(
                query,
                kv_cache,
                block_tables,
                seq_lens,
                max_seq_len,
                sink=sink,
                bmm2_scale=bmm2_scale,
                out=_nan_out(query),
                **mode,
            )
            for mode in ({}, {"stateless": True})
        ]
        torch.cuda.synchronize()
        cell = f"{label} seed{seed}"
        assert _same_bits(outputs[0], outputs[1]), cell
        assert bool((_row_lengths(seq_lens, q_len) > 0).any()), cell
        _check_wide_rows(
            outputs[0],
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink,
            bmm2_scale,
            cell,
        )


def _check_wide_rows(
    out, query, kv_cache, block_tables, seq_lens, max_seq_len, sink, bmm2_scale, cell
):
    """Padded rows of ``out`` hold the bits of +0; on live rows the maximum
    absolute error against FP64 is within TRTLLM-GEN's plus one BF16 unit of the
    largest reference value, and within the suite's tolerance."""
    live = _row_lengths(seq_lens, query.shape[1]) > 0
    padded = out[~live]
    assert _same_bits(padded, torch.zeros_like(padded)), cell
    if not bool(live.any()):
        return
    reference = _reference_fp64(
        query, kv_cache, block_tables, seq_lens, sink, bmm2_scale
    )[live]
    trtllm_gen = _trtllm_gen(
        query,
        kv_cache,
        block_tables,
        seq_lens,
        max_seq_len,
        sink=sink,
        bmm2_scale=bmm2_scale,
        out=_nan_out(query),
    )
    torch.cuda.synchronize()
    cake_live = out[live].double()
    assert bool(cake_live.isfinite().all()), cell
    cake_error = float((cake_live - reference).abs().max())
    trtllm_gen_error = float((trtllm_gen[live].double() - reference).abs().max())
    ulp = _bf16_ulp(float(reference.abs().max()))
    rel_l2 = float((cake_live - reference).norm() / reference.norm().clamp_min(1e-30))
    print(
        f"{cell}: max_abs cake {cake_error:.3e} trtllm-gen "
        f"{trtllm_gen_error:.3e} ulp {ulp:.3e} rel_l2 {rel_l2:.3e}"
    )
    assert cake_error <= trtllm_gen_error + ulp, cell
    torch.testing.assert_close(
        cake_live.float(),
        reference.float(),
        rtol=TOLERANCE,
        atol=TOLERANCE,
        msg=lambda message: f"{cell}: {message}",
    )


@pytest.mark.parametrize("num_split", _WIDE_SPLITS)
@pytest.mark.parametrize("case", sorted(_WIDE_CASES))
def test_splitkv_wide_split_counts_match_trtllm_gen_and_fp64(
    splitkv_device, splitkv_domains, forced_split, case, num_split
):
    """33 to 64 splits (the wide reducer build), forced: accuracy against FP64 at
    the level of TRTLLM-GEN, padded rows +0."""
    used = forced_split(num_split)
    _wide_accuracy(_WIDE_CASES[case], f"{case} split{num_split}")
    assert used and set(used) == {num_split}
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV}


# name: (batch, q_len, page_size, sink, bmm2_scale, seq_lens pattern, max_seq_len)
_WIDE_PLAN_CASES = {
    "rows1_kv131072": (1, 1, 32, False, 1.0, "varied", 131072),
    "rows1_kv131200": (1, 1, 32, False, 1.0, "varied", 131200),
    "rows1_q_len1_page64_sink_bmm2_kv196736": (1, 1, 64, True, 0.5, "varied", 196736),
    "rows2_page32_padded_kv131072": (2, 1, 32, False, 1.0, "padded", 131072),
    "rows2_page32_padded_kv262144": (2, 1, 32, False, 1.0, "padded", 262144),
    "rows2_q_len2_page64_sink_bmm2_kv262144": (1, 2, 64, True, 0.5, "varied", 262144),
}


@pytest.mark.parametrize("case", sorted(_WIDE_PLAN_CASES))
def test_splitkv_wide_plan_cases_match_trtllm_gen_and_fp64(
    splitkv_device, splitkv_domains, forced_split, case
):
    """The split counts the rule picks above 32 on B200 and GB300 (64 at one row
    of KV 131072, 61 at KV 131200, 62 at KV 196736; 37 on B200 at two rows of KV
    131072, 37 on B200 and 38 on GB300 at two rows of KV 262144): accuracy
    against FP64 at the level of TRTLLM-GEN."""
    batch, q_len, max_seq_len = (
        _WIDE_PLAN_CASES[case][0],
        _WIDE_PLAN_CASES[case][1],
        _WIDE_PLAN_CASES[case][6],
    )
    arch, num_sms = splitkv_device
    expected = cake_module.plan_kv_split(batch * q_len, max_seq_len, num_sms, arch)
    if expected <= cake_module._SPLITKV_NARROW_MAX_SPLIT:
        pytest.skip(f"this device plans {expected} splits for {case}")
    used = forced_split(None)
    _wide_accuracy(_WIDE_PLAN_CASES[case], f"{case} split{expected}")
    assert used and set(used) == {expected}
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV}


def _check_deterministic(decode, query):
    """200 eager calls and 1000 replays of a captured graph give the first
    call's bits; the stateless mode gives them too."""
    first = decode(_nan_out(query)).clone()
    torch.cuda.synchronize()
    assert bool(first.isfinite().all())
    for call in range(200):
        assert _same_bits(decode(_nan_out(query)), first), call
    assert _same_bits(decode(_nan_out(query), stateless=True), first)
    out = _nan_out(query)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        decode(out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode(out)
    mismatches = torch.zeros((), dtype=torch.int64, device="cuda")
    for _ in range(1000):
        out.fill_(float("nan"))
        graph.replay()
        mismatches += (out.view(torch.int16) != first.view(torch.int16)).any()
    torch.cuda.synchronize()
    assert int(mismatches) == 0


@pytest.mark.parametrize(
    "case,num_split",
    [("rows2_q_len2_page64_sink_kv32768", split) for split in _WIDE_SPLITS]
    + [("rows1_kv131072", None), ("rows2_q_len2_page64_sink_kv262144", None)],
)
def test_splitkv_wide_split_counts_are_deterministic(
    splitkv_device, splitkv_domains, forced_split, case, num_split
):
    """More than 32 splits (forced, or the rule's 64 at one row of KV 131072 and
    37 or 38 at two rows of KV 262144): 200 eager calls and 1000 graph replays
    give identical bits, and the stateless mode agrees."""
    batch, q_len, page_size, max_seq_len, has_sink = {
        "rows2_q_len2_page64_sink_kv32768": (1, 2, 64, 32768, True),
        "rows1_kv131072": (1, 1, 32, 131072, False),
        "rows2_q_len2_page64_sink_kv262144": (1, 2, 64, 262144, True),
    }[case]
    if num_split is None:
        arch, num_sms = splitkv_device
        expected = cake_module.plan_kv_split(batch * q_len, max_seq_len, num_sms, arch)
        if expected <= cake_module._SPLITKV_NARROW_MAX_SPLIT:
            pytest.skip(f"this device plans {expected} splits for {case}")
    used = forced_split(num_split)
    query, kv_cache, block_tables, seq_lens = _inputs(
        batch, q_len, page_size, max_seq_len, "padded", 0
    )
    assert int(seq_lens[-1]) == max_seq_len
    sink = None
    if has_sink:
        generator = torch.Generator(device="cuda").manual_seed(7)
        sink = torch.randn(NUM_HEADS, device="cuda", generator=generator) * 2.0

    def decode(output, **kwargs):
        return _cake(
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink=sink,
            bmm2_scale=0.5 if has_sink else 1.0,
            out=output,
            **kwargs,
        )

    _check_deterministic(decode, query)
    assert used and min(used) > cake_module._SPLITKV_NARROW_MAX_SPLIT
    if num_split is not None:
        assert set(used) == {num_split}
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV}


def _capture(decode, out):
    """A CUDA graph of ``decode(out)``, captured after one warm-up call on a side
    stream."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        decode(out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode(out)
    return graph


# name: (batch, q_len, page_size, sink, bmm2_scale, seq_lens)
_WIDE_SHORT_CASES = {
    "rows2_zero_and_short": (2, 1, 32, False, 1.0, (0, 1000)),
    "rows2_short_and_one_page64_sink_bmm2": (2, 1, 64, True, 0.5, (20000, 1)),
    "rows2_q_len2_zero_and_one_page64_sink_bmm2": (1, 2, 64, True, 0.5, (1,)),
    "rows2_all_zero_sink": (2, 1, 32, True, 1.0, (0, 0)),
}
_WIDE_SHORT_SPLITS = (33, 37, 64)
_WIDE_SHORT_MAX_SEQ_LEN = 32768


@pytest.mark.parametrize("num_split", _WIDE_SHORT_SPLITS)
@pytest.mark.parametrize("case", sorted(_WIDE_SHORT_CASES))
def test_splitkv_wide_short_rows_match_trtllm_gen_and_fp64(
    splitkv_device, splitkv_domains, forced_split, case, num_split
):
    """Rows with fewer KV tiles than splits (1000, 20000 and 1 tokens: the wide
    reducer skips their empty splits) and rows without KV token (it skips every
    split), with and without a sink, at forced 33, 37 and 64 splits and
    max_seq_len 32768: on live rows accuracy against FP64 at the level of
    TRTLLM-GEN, padded rows +0, and the default mode, the stateless mode
    and a CUDA-graph replay give the same bits. Three draws per cell."""
    batch, q_len, page_size, has_sink, bmm2_scale, lengths = _WIDE_SHORT_CASES[case]
    max_seq_len = _WIDE_SHORT_MAX_SEQ_LEN
    used = forced_split(num_split)
    for seed in _WIDE_DRAWS:
        query, kv_cache, block_tables, _ = _inputs(
            batch, q_len, page_size, max_seq_len, "uniform", seed
        )
        seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
        sink = None
        if has_sink:
            generator = torch.Generator(device="cuda").manual_seed(100 + seed)
            sink = torch.randn(NUM_HEADS, device="cuda", generator=generator) * 2.0

        def decode(output, **kwargs):
            return _cake(
                query,
                kv_cache,
                block_tables,
                seq_lens,
                max_seq_len,
                sink=sink,
                bmm2_scale=bmm2_scale,
                out=output,
                **kwargs,
            )

        eager = decode(_nan_out(query))
        stateless = decode(_nan_out(query), stateless=True)
        out = _nan_out(query)
        graph = _capture(decode, out)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        cell = f"{case} split{num_split} seed{seed}"
        assert _same_bits(stateless, eager), cell
        assert _same_bits(out, eager), cell
        _check_wide_rows(
            eager,
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink,
            bmm2_scale,
            cell,
        )
    assert used and set(used) == {num_split}
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV}


@pytest.mark.parametrize("stateless", [False, True])
def test_splitkv_wide_graph_replay_follows_seq_lens_updates(
    splitkv_device, splitkv_domains, forced_split, stateless
):
    """The wide reducer reads ``seq_lens`` after its dependency wait. A graph
    captured once at one row of KV 131072 and 64 splits follows in-place updates
    of ``seq_lens``: full, no KV token (every split empty) and full again, then
    63 of 64 splits holding KV tiles, a short row, one token and no KV token
    again. Every replay has the bits of an eager call on a fresh tensor holding
    the same length, matches the FP64 reference on a live row and outputs +0 on
    a padded one."""
    used = forced_split(64)
    max_seq_len = 131072
    query, kv_cache, block_tables, seq_lens = _inputs(
        1, 1, 32, max_seq_len, "uniform", 0
    )
    out = _nan_out(query)

    def decode(lens, output):
        return _cake(
            query,
            kv_cache,
            block_tables,
            lens,
            max_seq_len,
            out=output,
            stateless=stateless,
        )

    graph = _capture(lambda output: decode(seq_lens, output), out)
    # 1008 KV tiles in runs of 16: 63 of the 64 splits hold tiles; 5000 tokens
    # (40 tiles, runs of 1): 40 do.
    updates = [
        ("full", max_seq_len),
        ("all_zero", 0),
        ("full_again", max_seq_len),
        ("live63", 129024),
        ("short", 5000),
        ("one_token", 1),
        ("all_zero_again", 0),
    ]
    for label, length in updates:
        seq_lens.fill_(length)
        out.fill_(float("nan"))
        graph.replay()
        eager = decode(seq_lens.clone(), None)
        torch.cuda.synchronize()
        assert _same_bits(out, eager), label
        _check_rows(out, query, kv_cache, block_tables, seq_lens, label)
        padded = out[~(_row_lengths(seq_lens, 1) > 0)]
        assert _same_bits(padded, torch.zeros_like(padded)), label
    assert used and set(used) == {64}
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV}


def test_splitkv_binding_rejects_more_splits_than_it_merges(
    splitkv_device, forced_split
):
    """65 splits, one more than the reducers merge: the binding raises before
    any launch."""
    forced_split(cake_module._SPLITKV_MAX_SPLIT + 1)
    query, kv_cache, block_tables, seq_lens = _inputs(1, 1, 32, 32768, "varied", 0)
    with pytest.raises(ValueError, match="no dispatch route"):
        _cake(query, kv_cache, block_tables, seq_lens, 32768, stateless=True)
        torch.cuda.synchronize()


# --- One split per query row with sinks: the one-split direct program -------------

# The range these tests list for the current device (``direct_device``): from
# max_seq_len 512 and 38 query rows, whatever starts the listed devices have.
_DIRECT_FROM = cake_module._SplitKvDirectFrom(max_seq_len=512, rows=38)


@pytest.fixture
def direct_device(monkeypatch):
    """List the current device in ``_SPLITKV_DIRECT_FROM`` from ``_DIRECT_FROM``,
    so these tests reach the one-split direct program on every Blackwell device
    at the same row counts and lengths."""
    _require_blackwell()
    facts = cake_module._device_facts(torch.cuda.current_device())
    monkeypatch.setattr(cake_module, "_SPLITKV_DIRECT_FROM", {facts: _DIRECT_FROM})
    return facts


def _direct_sinks(seq_lens, q_len, seed):
    """Sink logits that take a share far from 0 and 1 of most rows: the log of the
    median causal KV length of the live rows plus a standard normal draw per head.
    The logits of ``_inputs`` have a standard deviation of about 0.43, so a row's
    LSE is close to the log of its KV length."""
    lengths = _row_lengths(seq_lens, q_len)
    live = lengths[lengths > 0]
    median = float(live.float().median()) if live.numel() else 1.0
    generator = torch.Generator(device="cuda").manual_seed(100 + seed)
    noise = torch.randn(NUM_HEADS, device="cuda", generator=generator)
    return noise + math.log(max(1.0, median))


def _lse_fp64(query, kv_cache, block_tables, seq_lens):
    """[batch, q_len, heads] FP64 natural-log LSE of every query row's logits,
    without the sink; -inf for a row without causal KV token."""
    batch, q_len = query.shape[:2]
    page_size = kv_cache.shape[-2]
    kv_flat = kv_cache.reshape(-1, QK_DIM).double()
    lse = torch.full(
        (batch, q_len, NUM_HEADS), float("-inf"), dtype=torch.float64, device="cuda"
    )
    tokens = torch.arange(page_size, device="cuda")
    lengths = _row_lengths(seq_lens, q_len).tolist()
    for b in range(batch):
        longest = max(lengths[b])
        if longest <= 0:
            continue
        pages = block_tables[b, : -(-longest // page_size)].long()
        keys = kv_flat[(pages[:, None] * page_size + tokens[None, :]).reshape(-1)]
        for i in range(q_len):
            length = lengths[b][i]
            if length <= 0:
                continue
            logits = query[b, i].double() @ keys[:length].T * BMM1
            lse[b, i] = torch.logsumexp(logits, dim=-1)
    return lse


def _bf16_units(
    a: torch.Tensor, b: torch.Tensor, *, per_head: bool = False
) -> torch.Tensor:
    """Elementwise ``|a - b|`` in BF16 units of the larger magnitude (FP64), or with
    ``per_head`` of the largest magnitude of the (row, head) (the last dimension)."""
    a, b = a.double(), b.double()
    magnitude = torch.maximum(a.abs(), b.abs())
    if per_head:
        magnitude = magnitude.amax(dim=-1, keepdim=True)
    ulp = torch.exp2(torch.floor(torch.log2(magnitude.clamp_min(2.0**-126))) - 7)
    return (a - b).abs() / ulp


# name: (q_len, page_size, bmm2_scale, seq_lens pattern); every variant has sinks.
_DIRECT_VARIANTS = {
    "sinks": (1, 32, 1.0, "varied"),
    "bmm2_scale": (1, 32, 0.75, "varied"),
    "q_len2": (2, 32, 1.0, "varied"),
    "padded": (1, 32, 1.0, "padded"),
    "page64_bmm2_q_len2_padded": (2, 64, 0.75, "padded"),
    "short_bmm2": (1, 32, 0.75, "short"),
    "tiny_page64": (1, 64, 1.0, "tiny"),
    "all_padded": (1, 32, 1.0, "all_padded"),
}
_DIRECT_DRAWS = range(3)


def _direct_accuracy(
    batch, q_len, page_size, bmm2_scale, pattern, max_seq_len, seeds, label
):
    """Every draw: the default and the stateless mode give the same bits, padded
    rows hold +0 and live rows are within TRTLLM-GEN's maximum absolute error
    against FP64 plus one BF16 unit, and within the suite's tolerance."""
    for seed in seeds:
        query, kv_cache, block_tables, seq_lens = _inputs(
            batch, q_len, page_size, max_seq_len, pattern, seed
        )
        sink = _direct_sinks(seq_lens, q_len, seed)
        outputs = [
            _cake(
                query,
                kv_cache,
                block_tables,
                seq_lens,
                max_seq_len,
                sink=sink,
                bmm2_scale=bmm2_scale,
                out=_nan_out(query),
                **mode,
            )
            for mode in ({}, {"stateless": True})
        ]
        torch.cuda.synchronize()
        cell = f"{label} seed{seed}"
        assert _same_bits(outputs[0], outputs[1]), cell
        _check_wide_rows(
            outputs[0],
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink,
            bmm2_scale,
            cell,
        )


@pytest.mark.parametrize("rows", [38, 47, 64, 128])
@pytest.mark.parametrize("max_seq_len", [512, 2048])
@pytest.mark.parametrize("variant", sorted(_DIRECT_VARIANTS))
def test_splitkv_direct_matches_trtllm_gen_and_fp64(
    direct_device, splitkv_domains, variant, max_seq_len, rows
):
    """38 to 128 query rows with sinks, three draws per cell: accuracy against
    FP64 at the level of TRTLLM-GEN, padded rows +0, default and stateless bits
    equal."""
    q_len, page_size, bmm2_scale, pattern = _DIRECT_VARIANTS[variant]
    if rows % q_len:
        pytest.skip("the row count is not a multiple of q_len")
    _direct_accuracy(
        rows // q_len,
        q_len,
        page_size,
        bmm2_scale,
        pattern,
        max_seq_len,
        _DIRECT_DRAWS,
        f"{variant} kv{max_seq_len} rows{rows}",
    )
    assert splitkv_domains
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV_DIRECT}


@pytest.mark.parametrize(
    "batch,q_len,page_size,bmm2_scale,pattern",
    [(1023, 1, 32, 0.75, "varied"), (1023, 2, 64, 0.75, "padded")],
    ids=["rows1023", "rows2046_q_len2_page64_padded"],
)
def test_splitkv_direct_many_rows_match_trtllm_gen_and_fp64(
    direct_device, splitkv_domains, batch, q_len, page_size, bmm2_scale, pattern
):
    """1023 and 2046 query rows (many work items per cluster) at max_seq_len
    1024: accuracy against FP64 at the level of TRTLLM-GEN, padded rows +0."""
    _direct_accuracy(
        batch,
        q_len,
        page_size,
        bmm2_scale,
        pattern,
        1024,
        range(1),
        f"rows{batch * q_len}",
    )
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV_DIRECT}


# name: (batch, q_len, page_size, bmm2_scale, seq_lens pattern, max_seq_len)
_DIRECT_FACTOR_CASES = {
    "rows64_tiny_bmm2": (64, 1, 32, 0.75, "tiny", 1024),
    "rows48_q_len2_page64_varied": (24, 2, 64, 1.0, "varied", 2048),
    "rows40_padded_bmm2": (40, 1, 32, 0.75, "padded", 512),
}


@pytest.mark.parametrize("case", sorted(_DIRECT_FACTOR_CASES))
def test_splitkv_direct_applies_the_sink_factor(direct_device, splitkv_domains, case):
    """Per (row, head) the output with sinks is the output with sinks -inf (the
    same program with no sink mass) times the FP64 sink factor
    ``1 / (1 + exp(sink - LSE))``, within two BF16 units; padded rows hold +0 in
    both.  The sinks take a share between 0.1 and 0.9 of at least a quarter of the
    live (row, head) pairs, so a missing or misplaced sink cannot hide in the
    rounding."""
    batch, q_len, page_size, bmm2_scale, pattern, max_seq_len = _DIRECT_FACTOR_CASES[
        case
    ]
    query, kv_cache, block_tables, seq_lens = _inputs(
        batch, q_len, page_size, max_seq_len, pattern, 0
    )
    sink = _direct_sinks(seq_lens, q_len, 0)

    def decode(sink_values):
        return _cake(
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink=sink_values,
            bmm2_scale=bmm2_scale,
            out=_nan_out(query),
        )

    with_sink = decode(sink)
    no_mass = decode(torch.full_like(sink, float("-inf")))
    torch.cuda.synchronize()
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV_DIRECT}
    live = _row_lengths(seq_lens, q_len) > 0
    for output in (with_sink, no_mass):
        padded = output[~live]
        assert _same_bits(padded, torch.zeros_like(padded)), case
    lse = _lse_fp64(query, kv_cache, block_tables, seq_lens)[live]
    share = torch.sigmoid(sink.double()[None, :] - lse)
    assert float(((share > 0.1) & (share < 0.9)).double().mean()) >= 0.25, case
    expected = (1.0 - share)[..., None] * no_mass[live].double()
    units = _bf16_units(with_sink[live], expected)
    print(f"{case}: max BF16 units {float(units.max()):.3f}")
    assert float(units.max()) <= 2.0, case


# name: (batch, q_len, page_size, max_seq_len, seq_lens pattern)
_DIRECT_PARITY_CASES = {
    "rows40_varied_kv1024": (40, 1, 32, 1024, "varied"),
    "rows48_q_len2_page64_padded_kv2048": (24, 2, 64, 2048, "padded"),
    "rows80_short_kv512": (80, 1, 32, 512, "short"),
}


@pytest.mark.parametrize("case", sorted(_DIRECT_PARITY_CASES))
def test_splitkv_direct_matches_the_programs_it_replaces(
    direct_device, splitkv_domains, forced_split, monkeypatch, case
):
    """Against the shipped programs on the same inputs: with sinks -inf and
    ``bmm2_scale`` 1 the output has the bits of the split-KV program forced to one
    split (its reducer then scales each partial by exactly 1); with sinks and
    ``bmm2_scale`` 0.75 it is within two BF16 units of that program (which rounds
    twice) and, in BF16 units of the largest output of each (row, head), within
    one unit of the value-split program the request takes without the one-split
    direct range (the share of equal bits is printed)."""
    batch, q_len, page_size, max_seq_len, pattern = _DIRECT_PARITY_CASES[case]
    query, kv_cache, block_tables, seq_lens = _inputs(
        batch, q_len, page_size, max_seq_len, pattern, 0
    )
    sink = _direct_sinks(seq_lens, q_len, 0)
    no_mass = torch.full_like(sink, float("-inf"))

    def decode(sink_values, bmm2_scale):
        return _cake(
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink=sink_values,
            bmm2_scale=bmm2_scale,
            out=_nan_out(query),
        )

    direct_plain = decode(no_mass, 1.0)
    direct = decode(sink, 0.75)
    torch.cuda.synchronize()
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV_DIRECT}
    splitkv_domains.clear()

    used = forced_split(1)
    with monkeypatch.context() as patch:
        patch.setattr(
            cake_module,
            "_SPLITKV_RANGE",
            {direct_device: (1, cake_module._SPLITKV_DIRECT_MAX_ROWS)},
        )
        # Pass sink=None here: on padded rows (LSE -inf), the split-KV reducer
        # forms (-inf) - (-inf) = NaN when sink is -inf, whereas sink=None
        # scales every partial by 1 and leaves padded rows at +0.
        split_plain = decode(None, 1.0)
        split = decode(sink, 0.75)
        torch.cuda.synchronize()
    assert used and set(used) == {1}
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV}
    splitkv_domains.clear()

    with monkeypatch.context() as patch:
        patch.setattr(cake_module, "_SPLITKV_DIRECT_FROM", {})
        value_split = decode(sink, 0.75)
        torch.cuda.synchronize()
    assert splitkv_domains
    assert set(splitkv_domains) <= {
        cake_module.DOMAIN_BF16_VQUARTER,
        cake_module.DOMAIN_BF16_VHALF,
    }

    assert _same_bits(direct_plain, split_plain), case
    split_units = float(_bf16_units(direct, split).max())
    # The value-split program accumulates in another order: one BF16 unit of the
    # largest output of each (row, head).
    units = float(_bf16_units(direct, value_split, per_head=True).max())
    equal = direct.view(torch.int16) == value_split.view(torch.int16)
    print(
        f"{case}: vs split-KV max units {split_units:.3f}; vs value split max "
        f"units {units:.3f}, equal bits {float(equal.double().mean()):.4f}"
    )
    assert split_units <= 2.0, case
    assert units <= 1.0, case


# name: (batch, q_len, page_size, max_seq_len)
_DIRECT_DETERMINISM_CASES = {
    "rows40_kv2048": (40, 1, 32, 2048),
    "rows128_q_len2_page64_kv1024": (64, 2, 64, 1024),
}


@pytest.mark.parametrize("case", sorted(_DIRECT_DETERMINISM_CASES))
def test_splitkv_direct_is_deterministic(direct_device, splitkv_domains, case):
    """With sinks and ``bmm2_scale`` 0.75: 200 eager calls and 1000 replays of a
    captured graph give identical bits; the stateless mode agrees."""
    batch, q_len, page_size, max_seq_len = _DIRECT_DETERMINISM_CASES[case]
    query, kv_cache, block_tables, seq_lens = _inputs(
        batch, q_len, page_size, max_seq_len, "padded", 0
    )
    sink = _direct_sinks(seq_lens, q_len, 0)

    def decode(output, **kwargs):
        return _cake(
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink=sink,
            bmm2_scale=0.75,
            out=output,
            **kwargs,
        )

    _check_deterministic(decode, query)
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV_DIRECT}


@pytest.mark.parametrize("stateless", [False, True])
@pytest.mark.parametrize(
    "batch,q_len,page_size,max_seq_len",
    [(40, 1, 32, 2048), (24, 2, 64, 1024), (64, 1, 32, 512)],
    ids=["rows40_kv2048", "rows48_q_len2_page64_kv1024", "rows64_kv512"],
)
def test_splitkv_direct_graph_replay_with_updated_inputs(
    direct_device, splitkv_domains, batch, q_len, page_size, max_seq_len, stateless
):
    """A graph captured once follows later in-place changes of ``seq_lens``,
    ``block_tables``, the query and the sinks: every replay has the bits of an
    eager call on fresh tensors holding the same values, matches FP64 at the level
    of TRTLLM-GEN on live rows and holds +0 on padded rows (empty, tiny, short and
    full rows included)."""
    query, kv_cache, block_tables, seq_lens = _inputs(
        batch, q_len, page_size, max_seq_len, "varied", 0
    )
    sink = _direct_sinks(seq_lens, q_len, 0)
    out = _nan_out(query)

    def decode(lens, table, output):
        return _cake(
            query,
            kv_cache,
            table,
            lens,
            max_seq_len,
            sink=sink,
            bmm2_scale=0.75,
            out=output,
            stateless=stateless,
        )

    graph = _capture(lambda output: decode(seq_lens, block_tables, output), out)

    generator = torch.Generator(device="cuda").manual_seed(1)
    width = block_tables.shape[1]
    updates = [
        ("captured", seq_lens.clone()),
        ("all_zero", torch.zeros_like(seq_lens)),
        ("all_max", torch.full_like(seq_lens, max_seq_len)),
        ("padded", _inputs(batch, q_len, page_size, max_seq_len, "padded", 2)[3]),
        ("short", _inputs(batch, q_len, page_size, max_seq_len, "short", 3)[3]),
        ("tiny", _inputs(batch, q_len, page_size, max_seq_len, "tiny", 4)[3]),
    ]
    for label, values in updates:
        seq_lens.copy_(values)
        permutation = torch.randperm(batch * width, device="cuda", generator=generator)
        block_tables.copy_(block_tables.reshape(-1)[permutation].reshape(batch, width))
        out.fill_(float("nan"))
        graph.replay()
        eager = decode(seq_lens.clone(), block_tables.clone(), None)
        torch.cuda.synchronize()
        assert _same_bits(out, eager), label
        _check_wide_rows(
            out,
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink,
            0.75,
            label,
        )

    query.copy_(_inputs(batch, q_len, page_size, max_seq_len, "varied", 5)[0])
    sink.copy_(_direct_sinks(seq_lens, q_len, 5))
    out.fill_(float("nan"))
    graph.replay()
    eager = decode(seq_lens.clone(), block_tables.clone(), None)
    torch.cuda.synchronize()
    assert _same_bits(out, eager), "query and sink update"
    _check_wide_rows(
        out,
        query,
        kv_cache,
        block_tables,
        seq_lens,
        max_seq_len,
        sink,
        0.75,
        "query and sink update",
    )
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV_DIRECT}


def test_splitkv_direct_empty_rows_ignore_stale_shared_memory(
    direct_device, splitkv_domains
):
    """Every SM's shared memory is filled with 0xFF bytes (a BF16 and an FP32 NaN)
    right before each of eight calls of 40 query rows, a quarter of them without
    KV token and others of one token: a row that reads stale shared memory
    instead of writing its zeros turns non-finite. Every call gives the same bits
    and matches FP64 at the level of TRTLLM-GEN."""
    from torch.utils.cpp_extension import load_inline

    smem_fill = load_inline(
        name="test_cake_mla_splitkv_smem_fill",
        cpp_sources=["void fill_shared_memory_of_every_sm();"],
        cuda_sources=[_SMEM_FILL_SOURCE],
        functions=["fill_shared_memory_of_every_sm"],
        verbose=False,
    )
    max_seq_len, page_size, q_len = 1024, 32, 1
    query, kv_cache, block_tables, _ = _inputs(
        40, q_len, page_size, max_seq_len, "varied", 0
    )
    seq_lens = torch.tensor(
        [0, 1, 129, 300, 1024] * 8, dtype=torch.int32, device="cuda"
    )
    sink = _direct_sinks(seq_lens, q_len, 0)
    first = None
    for call in range(8):
        smem_fill.fill_shared_memory_of_every_sm()
        out = _cake(
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink=sink,
            out=_nan_out(query),
        )
        torch.cuda.synchronize()
        if first is None:
            first = out.clone()
            _check_wide_rows(
                out,
                query,
                kv_cache,
                block_tables,
                seq_lens,
                max_seq_len,
                sink,
                1.0,
                "empty rows",
            )
        assert _same_bits(out, first), call
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV_DIRECT}


def test_splitkv_direct_takes_no_scratch(direct_device, splitkv_domains, monkeypatch):
    """The default mode, the stateless mode and a stream capture of the one-split
    direct program add no entry to the workspace cache; the replay has the bits of
    a stateless call."""
    # An empty workspace cache: entries of earlier tests do not count.
    monkeypatch.setattr(cake_module, "_WORKSPACE_CACHE", OrderedDict())
    query, kv_cache, block_tables, seq_lens = _inputs(40, 1, 32, 1024, "varied", 0)
    sink = _direct_sinks(seq_lens, 1, 0)

    def decode(**kwargs):
        return _cake(query, kv_cache, block_tables, seq_lens, 1024, sink=sink, **kwargs)

    decode()
    decode(stateless=True)
    out = _nan_out(query)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode(out=out)
    graph.replay()
    eager = decode(stateless=True)
    torch.cuda.synchronize()
    assert len(cake_module._WORKSPACE_CACHE) == 0
    assert _same_bits(out, eager)
    assert set(splitkv_domains) == {cake_module.DOMAIN_BF16_SPLITKV_DIRECT}


def test_splitkv_direct_serves_its_range_on_the_device(direct_device, splitkv_domains):
    """On the device: 38 query rows (the listed rows) at max_seq_len 512 (the
    listed start) take the one-split direct program; 37 rows, or max_seq_len 511,
    take the program the request takes without it. Every call matches FP64 at
    the level of TRTLLM-GEN."""
    start, min_rows = _DIRECT_FROM.max_seq_len, _DIRECT_FROM.rows
    for rows, max_seq_len, direct in (
        (min_rows, start, True),
        (min_rows - 1, start, False),
        (min_rows, start - 1, False),
    ):
        splitkv_domains.clear()
        query, kv_cache, block_tables, seq_lens = _inputs(
            rows, 1, 32, max_seq_len, "varied", 0
        )
        sink = _direct_sinks(seq_lens, 1, 0)
        out = _cake(
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink=sink,
            bmm2_scale=0.75,
            out=_nan_out(query),
        )
        torch.cuda.synchronize()
        cell = f"rows{rows} kv{max_seq_len}"
        assert len(splitkv_domains) == 1, cell
        assert (
            splitkv_domains[0] == cake_module.DOMAIN_BF16_SPLITKV_DIRECT
        ) == direct, cell
        _check_wide_rows(
            out,
            query,
            kv_cache,
            block_tables,
            seq_lens,
            max_seq_len,
            sink,
            0.75,
            cell,
        )


def test_splitkv_direct_binding_caps_match_the_host():
    """The binding accepts at most ``_SPLITKV_DIRECT_MAX_ROWS`` query rows (the
    last 32-bit O element offset) and no module overrides the cap; each family of
    the binding links its one program. No GPU needed."""
    import re

    text = cake_module._source_path(cake_module._SPLITKV_DIRECT_BINDING).read_text()
    cap = cake_module._SPLITKV_DIRECT_MAX_ROWS
    assert f"#define CAKE_SPLITKV_DIRECT_MAX_ROWS {cap}\n" in text
    assert "(num_rows <= CAKE_SPLITKV_DIRECT_MAX_ROWS)" in text
    assert cap * NUM_HEADS * LATENT == 2**31
    kernels = set(re.findall(r"reinterpret_cast<const void\*>\((kernel_\w+)\)", text))
    families = [
        family
        for family in cake_module.FAMILIES.values()
        if family["binding"] == cake_module._SPLITKV_DIRECT_BINDING
    ]
    assert {family["arch"] for family in families} == {"sm_100a", "sm_103a"}
    for family in families:
        assert family["domain"] == cake_module.DOMAIN_BF16_SPLITKV_DIRECT
        assert kernels == {f"kernel_{family['dependencies'][0]}"}
        for flag in family.get("binding_flags", []):
            assert not flag.startswith("-DCAKE_SPLITKV_DIRECT_MAX_ROWS")


def test_splitkv_direct_binding_declares_the_rendered_kernel():
    """The binding's ``extern "C"`` declaration of each family's program lists the
    parameters of the rendered kernel, in order: the linker does not compare
    them, so a mismatch would pass the arguments in the wrong slots. No GPU
    needed."""
    import re

    binding = cake_module._source_path(cake_module._SPLITKV_DIRECT_BINDING).read_text()
    families = [
        family
        for family in cake_module.FAMILIES.values()
        if family["binding"] == cake_module._SPLITKV_DIRECT_BINDING
    ]
    assert families
    for family in families:
        (program,) = family["dependencies"]
        unit = cake_module._source_path(
            cake_module.MODULES[program]["device"]
        ).read_text()
        parameters = re.escape(f"kernel_{program}") + r"\(([^)]*)\)"
        declared = re.findall(
            r'extern "C" __global__ void ' + parameters + ";", binding
        )
        defined = re.findall(r"\bvoid\s+" + parameters + r"\s*\{", unit)
        assert len(declared) == 1 and len(defined) == 1, program
        assert declared[0].split() == defined[0].split(), program


def test_splitkv_direct_binding_rejects_more_rows_and_a_misaligned_output(
    direct_device, splitkv_domains, monkeypatch
):
    """The binding rejects one query row more than ``_SPLITKV_DIRECT_MAX_ROWS``
    (no dispatch route) and an output that is not 32-byte aligned (the program
    stores O in 32-byte accesses), both before any launch. The host sends a
    16-byte aligned output to the program the request selects without the
    one-split direct one, with that program's bits; a 32-byte aligned view of
    the same buffer gets the bits of a fresh output."""
    query, kv_cache, block_tables, seq_lens = _inputs(40, 1, 32, 1024, "varied", 0)
    sink = _direct_sinks(seq_lens, 1, 0)
    expected = _cake(query, kv_cache, block_tables, seq_lens, 1024, sink=sink)
    torch.cuda.synchronize()

    family = cake_module.family_for(
        cake_module.DOMAIN_BF16_SPLITKV_DIRECT, *direct_device
    )
    run = cake_module.get_cake_trtllm_mla_blackwell_family(family).run

    def launch(out, num_rows):
        run(
            query.reshape(-1, QK_DIM),
            kv_cache.reshape(-1, 32, QK_DIM),
            out.reshape(-1, LATENT),
            seq_lens,
            block_tables,
            sink,
            BMM1 * math.log2(math.e),
            1.0,
            num_rows,
            1,
            0,
            int(block_tables.shape[1]),
            1,
            2,
            torch.cuda.current_stream().cuda_stream,
        )
        torch.cuda.synchronize()

    with pytest.raises(ValueError, match="no dispatch route"):
        launch(_nan_out(query), cake_module._SPLITKV_DIRECT_MAX_ROWS + 1)

    numel = expected.numel()
    buffer = torch.full(
        (numel + 16,), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    shifted = buffer[8 : 8 + numel].view(expected.shape)
    assert shifted.data_ptr() % 32 == 16
    with pytest.raises(ValueError, match="32-byte aligned"):
        launch(shifted, query.shape[0])
    assert torch.isnan(shifted).all()
    _cake(query, kv_cache, block_tables, seq_lens, 1024, sink=sink, out=shifted)
    torch.cuda.synchronize()
    shifted_bits = shifted.clone()
    aligned = buffer[16 : 16 + numel].view(expected.shape)
    assert aligned.data_ptr() % 32 == 0
    _cake(query, kv_cache, block_tables, seq_lens, 1024, sink=sink, out=aligned)
    torch.cuda.synchronize()
    assert _same_bits(aligned, expected)

    monkeypatch.setattr(cake_module, "_SPLITKV_DIRECT_FROM", {})
    without = _cake(query, kv_cache, block_tables, seq_lens, 1024, sink=sink)
    torch.cuda.synchronize()
    assert _same_bits(shifted_bits, without)
    direct = cake_module.DOMAIN_BF16_SPLITKV_DIRECT
    fallback = splitkv_domains[-1]
    assert fallback != direct
    assert splitkv_domains == [direct, fallback, direct, fallback]
