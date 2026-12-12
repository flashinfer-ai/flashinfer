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

Tests of the experimental Cake DeepSeek-V3.2 static sparse MLA decode for
SM107: its host plan, workspace size, refusal reasons, the programs its routes
reach, and its output against a float32 reference.  The suite calls the host
module ``flashinfer.experimental.cake_rubin_dsv32_sparse_mla_decode`` and its
generated programs ``flashinfer.jit.cake_rubin_dsv32_sparse_mla_decode``;
``test_cake_rubin_dsv32_sparse_mla_decode_api.py`` tests the
``backend="cake"`` route of ``trtllm_batch_decode_with_kv_cache_mla``.  The
plan tests need no GPU.
"""

import math
import threading

import pytest
import torch

from flashinfer.experimental.cake_rubin_dsv32_sparse_mla_decode import cake_backend
from flashinfer.jit import cake_rubin_dsv32_sparse_mla_decode as programs

WORKSPACE_BYTES = 128 * 1024 * 1024


def _device_or_skip(index: int | None = None) -> torch.device:
    """The CUDA device ``index`` (default: the current one), or a skip where
    there is none or it is not SM107.  On SM107 every program's sources must
    be there: a missing one fails instead of skipping."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if index is None:
        index = torch.cuda.current_device()
    capability = tuple(torch.cuda.get_device_capability(index))
    if cake_backend.MERGE.target_for(capability) is None:
        pytest.skip("the Cake DSv3.2 sparse MLA decode runs on SM107 only")
    for program in programs.PROGRAMS:
        for path in program.source_paths():
            assert path.is_file(), f"SM107 device, but {path} is missing"
    return torch.device("cuda", index)


# --------------------------------------------------------------------- the plan (no GPU)


@pytest.mark.parametrize(
    "tokens, tiles, sm, expected",
    [
        (2, 16, 212, (0, 8)),  # 53 pairs per token, at most 9, evened to 8
        (16, 16, 212, (0, 6)),  # 6 pairs per token: 3 tiles each
        (32, 16, 212, (0, 3)),
        (64, 16, 212, (64, 1)),  # a pair each: whole
        (8, 1, 212, (8, 1)),  # one tile: nothing to split
        (128, 16, 212, (106, 4)),  # a wave whole, 22 tokens over the next
        (256, 16, 212, (256, 1)),  # 44 left over: 2 splits save 8 tiles < 9
    ],
)
def test_plan(tokens, tiles, sm, expected) -> None:
    saving = cake_backend.MIN_SPLIT_SAVING if tokens > sm // 2 else 0
    assert cake_backend.plan(tokens, tiles, sm, saving) == expected


def test_plan_fills_at_most_one_wave_when_every_token_splits() -> None:
    for sm in (148, 160, 212):
        for tokens in range(1, sm // 2 + 1):
            for tiles in (1, 2, 5, 16, 64):
                whole, splits = cake_backend.plan(tokens, tiles, sm)
                assert 1 <= splits <= cake_backend.MAX_SPLITS
                if splits > 1:
                    assert whole == 0 and tokens * splits <= sm // 2


def test_workspace_bytes() -> None:
    assert cake_backend.workspace_bytes(5, 1) == cake_backend.NO_SPLIT_BYTES
    # The partials start at the workspace's first 32-byte boundary: up to 16
    # bytes past a 16-byte aligned base.
    assert cake_backend.workspace_bytes(2, 8) == 16 + 2 * 8 * 128 * (1024 + 4)


def test_the_bf16_programs_need_cuda_13_4(monkeypatch) -> None:
    """The BF16 programs run in the oversized shared-memory mode, which CUDA
    13.4 introduced: an older toolkit gives the reason, E4M3 none."""
    monkeypatch.setattr(cake_backend, "is_cuda_version_at_least", lambda v: False)
    monkeypatch.setattr(cake_backend, "get_cuda_version", lambda: "13.3")
    cake_backend.toolkit_reason.cache_clear()
    try:
        reason = cake_backend.toolkit_reason("bf16")
        assert reason is not None and "CUDA 13.4" in reason and "13.3" in reason
        assert cake_backend.toolkit_reason("e4m3") is None
    finally:
        cake_backend.toolkit_reason.cache_clear()


def test_is_supported_names_cuda_devices_only() -> None:
    assert not cake_backend.is_supported("cpu")
    assert not cake_backend.is_supported(torch.device("cpu"))


def test_unsupported_reason() -> None:
    ok = dict(
        num_heads=128,
        dtype=torch.float8_e4m3fn,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        sparse_mla_top_k=2048,
    )
    assert cake_backend.unsupported_reason(**ok) is None
    assert cake_backend.unsupported_reason(**{**ok, "dtype": torch.bfloat16}) is None
    for change in (
        {"num_heads": 64},
        {"dtype": torch.float16},
        {"kv_lora_rank": 256},
        {"sparse_mla_top_k": 130},
        {"sparse_mla_top_k": 2**31 - 124},
    ):
        assert cake_backend.unsupported_reason(**{**ok, **change}) is not None
    assert (
        cake_backend.unsupported_reason(**{**ok, "sparse_mla_top_k": 2**31 - 128})
        is None
    )


# --------------------------------------------------------------------- SM107


# The FlashInfer sparse driver's tolerances.
TOLERANCE = {
    torch.float8_e4m3fn: dict(rtol=1e-1, atol=1e-1),
    torch.bfloat16: dict(rtol=2e-2, atol=8e-4),
}


def _reference(query, kv_cache, block_tables, scale, valid=None):
    """Float32 attention of each token over its ``top_k`` cache rows, or over
    the first ``valid[t]`` of them (zeros for none)."""
    rows = kv_cache.reshape(-1, 576).float()
    q = query.reshape(-1, 128, 576).float()
    idx = block_tables.reshape(q.shape[0], -1).long()
    out = torch.zeros(q.shape[0], 128, 512, device=q.device)
    for t in range(q.shape[0]):
        n = idx.shape[1] if valid is None else valid[t]
        if n == 0:
            continue
        k = rows[idx[t, :n]]
        p = torch.softmax(q[t] @ k.T * scale, dim=-1)
        out[t] = p @ k[:, :512]
    return out


# The (batch, q_len) cases checked against the reference: with 4096 rows a
# request and 2048 read per token, their routes launch every shipped program
# on a 212-SM device (test_every_program_is_reached).
NUMERICAL = [(1, 1), (2, 1), (4, 2), (8, 2), (16, 2), (64, 1), (128, 1), (128, 2)]


@pytest.mark.parametrize("batch, q_len", NUMERICAL)
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_decode_matches_the_reference(batch, q_len, dtype) -> None:
    """Every request holds 4096 rows and each token reads 2048 of them, so the
    token, split and merge forms of the route all run."""
    _check_against_the_reference(batch, q_len, dtype)


def _check_against_the_reference(batch, q_len, dtype):
    device = _device_or_skip()
    seq_len, top_k, page = 4096, 2048, 64
    g = torch.Generator(device="cpu").manual_seed(batch * 10 + q_len)
    query = torch.randn(batch, q_len, 128, 576, generator=g).clamp(-1, 1)
    kv = torch.randn(batch * seq_len // page, 1, page, 576, generator=g).clamp(-1, 1)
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
    query, kv, idx = query.to(dtype).to(device), kv.to(dtype).to(device), idx.to(device)
    seq_lens = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
    out = torch.full(
        (batch, q_len, 128, 512), float("nan"), dtype=torch.bfloat16, device=device
    )
    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    scale = 576**-0.5
    cake_backend.rubin_dsv32_sparse_mla_decode(
        query,
        kv,
        idx,
        seq_lens,
        out,
        workspace,
        max_seq_len=seq_len,
        sparse_mla_top_k=top_k,
        bmm1_scale=scale,
        enable_pdl=False,
    )
    expected = _reference(query, kv, idx, scale)
    torch.testing.assert_close(
        out.view(-1, 128, 512).float(), expected, **TOLERANCE[dtype]
    )


def test_every_program_is_reached() -> None:
    """The routes of the cases test_decode_matches_the_reference checks
    against the reference launch every shipped program."""
    device = _device_or_skip()
    index = device.index
    sm = cake_backend.sm_count(index)
    taken = set()
    for dtype in ("e4m3", "bf16"):
        for batch, q_len in NUMERICAL:
            r = cake_backend.route(dtype, batch * q_len, 16, index, WORKSPACE_BYTES)
            taken.add(r.decode)
            if r.merge:
                taken.add(cake_backend.MERGE)
    if sm // 2 < 64:
        pytest.skip(f"{sm} SMs: the shapes do not reach every program")
    assert taken == set(programs.PROGRAMS)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_the_nine_split_merge_matches_the_reference(dtype) -> None:
    """One token past a wave of CTA pairs splits nine ways over the merge (on
    a 212-SM device, 107 tokens: 106 whole and one of nine splits)."""
    device = _device_or_skip()
    index = device.index
    tokens = cake_backend.sm_count(index) // 2 + 1
    name = "e4m3" if dtype == torch.float8_e4m3fn else "bf16"
    r = cake_backend.route(name, tokens, 16, index, WORKSPACE_BYTES)
    assert (r.whole, r.splits, r.merge) == (tokens - 1, 9, True)
    _check_against_the_reference(1, tokens, dtype)


# --------------------------------------------------------------------- the call's contract (SM107)


def _problem(device, dtype, batch=16, seq_lens=None, top_k=2048, seq_len=4096):
    """A call's inputs: request ``b`` holds rows ``b * seq_len ..`` of the
    cache, page 64, and each token lists ``top_k`` of them in a random order.
    16 tokens of 16 tiles split over a merge on a 212-SM device."""
    page = 64
    g = torch.Generator(device="cpu").manual_seed(batch + top_k)
    query = torch.randn(batch, 1, 128, 576, generator=g).clamp(-1, 1)
    kv = torch.randn(batch * seq_len // page, 1, page, 576, generator=g).clamp(-1, 1)
    idx = torch.stack(
        [
            torch.randperm(seq_len, generator=g)[:top_k] + b * seq_len
            for b in range(batch)
        ]
    )
    lens = [seq_len] * batch if seq_lens is None else seq_lens
    return dict(
        query=query.to(dtype).to(device),
        kv_cache=kv.to(dtype).to(device),
        block_tables=idx.view(batch, 1, top_k).int().to(device),
        seq_lens=torch.tensor(lens, dtype=torch.int32, device=device),
        max_seq_len=seq_len,
        sparse_mla_top_k=top_k,
    )


def _run(p, out=None, workspace=None):
    """The decode of problem ``p`` into ``out`` (default: a new NaN-filled
    one) with ``workspace`` (default: a new aligned one)."""
    device = p["query"].device
    batch = p["query"].shape[0]
    if out is None:
        out = torch.full(
            (batch, 1, 128, 512), float("nan"), dtype=torch.bfloat16, device=device
        )
    if workspace is None:
        workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    return cake_backend.rubin_dsv32_sparse_mla_decode(
        p["query"],
        p["kv_cache"],
        p["block_tables"],
        p["seq_lens"],
        out,
        workspace,
        max_seq_len=p["max_seq_len"],
        sparse_mla_top_k=p["sparse_mla_top_k"],
        bmm1_scale=576**-0.5,
        enable_pdl=False,
    )


def _offset(t: torch.Tensor, nbytes: int) -> torch.Tensor:
    """A contiguous copy of ``t`` whose data starts ``nbytes`` past an
    allocation's start."""
    elems = nbytes // t.element_size()
    base = torch.empty(t.numel() + elems + 64, dtype=t.dtype, device=t.device)
    view = base[elems : elems + t.numel()].view(t.shape)
    view.copy_(t)
    return view


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_misaligned_out_and_indices_are_refused_before_any_launch(dtype) -> None:
    """The decodes store ``out`` 32 bytes at a time and copy the indices 16 at
    a time: an ``out`` 2 or 16 bytes past an alignment, or indices 4 bytes
    past one, is refused before anything runs."""
    device = _device_or_skip()
    p = _problem(device, dtype)
    for nbytes in (2, 16):
        out = _offset(
            torch.full(
                (16, 1, 128, 512), float("nan"), dtype=torch.bfloat16, device=device
            ),
            nbytes,
        )
        with pytest.raises(ValueError, match="out must be 32-byte aligned"):
            _run(p, out=out)
        torch.cuda.synchronize(device)
        assert out.isnan().all()
    bad = dict(p, block_tables=_offset(p["block_tables"], 4))
    out = torch.full(
        (16, 1, 128, 512), float("nan"), dtype=torch.bfloat16, device=device
    )
    with pytest.raises(ValueError, match="block_tables must be 16-byte aligned"):
        _run(bad, out=out)
    torch.cuda.synchronize(device)
    assert out.isnan().all()


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_a_misaligned_query_or_cache_is_refused_by_name(dtype) -> None:
    """The decode reads the query and the cache through tensor maps, whose
    base must be 16-byte aligned: a query or cache one element or 8 bytes past
    a boundary is refused by name before anything runs, one 16 bytes past it
    gives the aligned output."""
    device = _device_or_skip()
    p = _problem(device, dtype)
    expected = _run(p)
    step = p["query"].element_size()
    for name in ("query", "kv_cache"):
        for nbytes in (step, 8):
            out = torch.full(
                (16, 1, 128, 512), float("nan"), dtype=torch.bfloat16, device=device
            )
            bad = dict(p, **{name: _offset(p[name], nbytes)})
            assert bad[name].data_ptr() % 16 == nbytes
            with pytest.raises(ValueError, match=f"{name} must be 16-byte aligned"):
                _run(bad, out=out)
            torch.cuda.synchronize(device)
            assert out.isnan().all()
        shifted = dict(p, **{name: _offset(p[name], 16)})
        assert torch.equal(_run(shifted), expected)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_a_workspace_of_another_dtype_is_refused(dtype) -> None:
    """The workspace is int8 or uint8 bytes: an int8 one gives the uint8
    output, and a bool or float8 one, also one byte an element, is refused
    before anything runs."""
    device = _device_or_skip()
    p = _problem(device, dtype)
    expected = _run(p)
    signed = torch.zeros(WORKSPACE_BYTES, dtype=torch.int8, device=device)
    assert torch.equal(_run(p, workspace=signed), expected)
    for other in (torch.bool, torch.float8_e4m3fn):
        out = torch.full(
            (16, 1, 128, 512), float("nan"), dtype=torch.bfloat16, device=device
        )
        workspace = torch.zeros(WORKSPACE_BYTES, dtype=other, device=device)
        with pytest.raises(ValueError, match="workspace_buffer must be int8 or uint8"):
            _run(p, out=out, workspace=workspace)
        torch.cuda.synchronize(device)
        assert out.isnan().all()


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_a_zero_max_seq_len_gives_zeros(dtype) -> None:
    """``max_seq_len`` 0 bounds every ``seq_lens`` entry at 0, so no token
    attends an entry: zeros with or without cache rows, ``out`` untouched for
    no token.  A negative one is refused."""
    device = _device_or_skip()
    p = _problem(device, dtype, batch=2, top_k=128, seq_len=128)
    p = dict(
        p, seq_lens=torch.zeros(2, dtype=torch.int32, device=device), max_seq_len=0
    )
    empty = torch.empty(0, 64, 576, dtype=dtype, device=device)
    for kv_cache in (p["kv_cache"], empty):
        out = torch.full((2, 1, 128, 512), 7.0, dtype=torch.bfloat16, device=device)
        assert _run(dict(p, kv_cache=kv_cache), out=out) is out
        torch.cuda.synchronize(device)
        assert (out == 0).all()
    none = dict(
        p,
        query=p["query"][:0],
        block_tables=p["block_tables"][:0],
        seq_lens=p["seq_lens"][:0],
    )
    out = torch.empty(0, 1, 128, 512, dtype=torch.bfloat16, device=device)
    assert _run(none, out=out) is out
    out = torch.full((2, 1, 128, 512), 7.0, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="max_seq_len must be non-negative"):
        _run(dict(p, max_seq_len=-1), out=out)
    torch.cuda.synchronize(device)
    assert (out == 7.0).all()


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_split_partials_honor_a_16_byte_aligned_workspace(dtype) -> None:
    """A workspace 16 bytes past a 32-byte boundary, or of two dimensions,
    gives the output of an aligned flat one on a plan whose split partials
    live in the workspace."""
    device = _device_or_skip()
    index = device.index
    name = "e4m3" if dtype == torch.float8_e4m3fn else "bf16"
    r = cake_backend.route(name, 16, 16, index, WORKSPACE_BYTES)
    if not r.merge:
        pytest.skip(f"{cake_backend.sm_count(index)} SMs: 16 tokens run no split merge")
    p = _problem(device, dtype)
    expected = _run(p)
    shifted = _offset(
        torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device), 16
    )
    assert shifted.data_ptr() % 32 == 16
    assert torch.equal(_run(p, workspace=shifted), expected)
    two_d = torch.zeros(WORKSPACE_BYTES // 4, 4, dtype=torch.uint8, device=device)
    assert torch.equal(_run(p, workspace=two_d), expected)
    one_col = torch.zeros(16, 1, dtype=torch.uint8, device=device)
    small = dict(p, query=p["query"][:1], block_tables=p["block_tables"][:1].contiguous(),
                 seq_lens=p["seq_lens"][:1], sparse_mla_top_k=128)  # fmt: skip
    small["block_tables"] = small["block_tables"][..., :128].contiguous()
    _run(small, workspace=one_col)  # a plan without a split takes 16 bytes


def test_empty_batch_returns_out() -> None:
    device = _device_or_skip()
    p = _problem(device, torch.float8_e4m3fn, batch=1)
    p = dict(
        p,
        query=p["query"][:0],
        block_tables=p["block_tables"][:0],
        seq_lens=p["seq_lens"][:0],
    )
    out = torch.empty(0, 1, 128, 512, dtype=torch.bfloat16, device=device)
    assert _run(p, out=out) is out


def _masked(device, dtype, batch, valid, past):
    """Problem ``batch`` whose tokens attend the first ``valid`` of their 2048
    entries; every later entry is ``past``: a row of the cache's last page
    (all NaN or all Inf), -1 or a row index past the cache."""
    p = _problem(device, dtype, batch=batch, seq_lens=[valid] * batch)
    pages = p["kv_cache"].shape[0]
    poison = {"nan": float("nan"), "inf": float("inf")}.get(past)
    extra = torch.full((1, 1, 64, 576), 0.0 if poison is None else poison)
    p["kv_cache"] = torch.cat([p["kv_cache"], extra.to(dtype).to(device)])
    row = {
        "nan": pages * 64,
        "inf": pages * 64,
        "-1": -1,
        "far": (pages + 1) * 64 + 12345,
    }[past]
    p["block_tables"][..., valid:] = row
    return p


@pytest.mark.parametrize("past", ["nan", "inf", "-1", "far"])
@pytest.mark.parametrize("valid", [1, 1001, 1024])
@pytest.mark.parametrize("batch", [2, 16, 64, 128])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_entries_past_the_valid_prefix_may_name_any_row(
    dtype, batch, valid, past
) -> None:
    """An entry a token does not attend never reaches its output, whatever row
    it names: a row of NaN or Inf (E4M3 has no Inf), -1, or one past the
    cache.  The batches take the in-cluster merge, the split merge, whole
    tokens and a wave of whole tokens beside split ones; 1001 rows end inside
    a group of four of a tile, 1024 on a tile's end."""
    device = _device_or_skip()
    p = _masked(device, dtype, batch, valid, past)
    out = _run(p)
    torch.cuda.synchronize(device)
    expected = _reference(
        p["query"], p["kv_cache"], p["block_tables"], 576**-0.5, [valid] * batch
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(
        out.view(-1, 128, 512).float(), expected, **TOLERANCE[dtype]
    )


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_an_out_overlapping_the_workspace_is_refused(dtype) -> None:
    """The decode writes split partials into the workspace while it writes
    ``out``: an ``out`` sharing any byte with ``workspace_buffer`` is refused
    before anything runs."""
    device = _device_or_skip()
    p = _problem(device, dtype)
    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    out_bytes = 16 * 128 * 512 * 2
    inside = (
        workspace[4096 : 4096 + out_bytes].view(torch.bfloat16).view(16, 1, 128, 512)
    )
    backing = torch.zeros(out_bytes + 4096, dtype=torch.uint8, device=device)
    small = backing[4096 - 32 : 4096]  # a workspace over the last 32 bytes before out
    tail = backing[4096:].view(torch.bfloat16).view(16, 1, 128, 512)
    for out, ws in ((inside, workspace), (tail, backing[4064:4128])):
        with pytest.raises(ValueError, match="out overlaps workspace_buffer"):
            _run(p, out=out, workspace=ws)
    _run(p, out=tail, workspace=small)  # adjacent, not overlapping
    torch.cuda.synchronize(device)
    assert not workspace.any()


def test_bf16_on_an_older_toolkit_is_refused_before_any_build(monkeypatch) -> None:
    device = _device_or_skip()
    monkeypatch.setattr(cake_backend, "is_cuda_version_at_least", lambda v: False)
    monkeypatch.setattr(cake_backend, "get_cuda_version", lambda: "13.3")
    cake_backend.toolkit_reason.cache_clear()
    try:
        p = _problem(device, torch.bfloat16)
        out = torch.full(
            (16, 1, 128, 512), float("nan"), dtype=torch.bfloat16, device=device
        )
        with pytest.raises(ValueError, match="need CUDA 13.4 or newer"):
            _run(p, out=out)
        torch.cuda.synchronize(device)
        assert out.isnan().all()
        _run(_problem(device, torch.float8_e4m3fn))
    finally:
        cake_backend.toolkit_reason.cache_clear()


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_one_row_pages_take_any_stride_on_their_page_axis(dtype) -> None:
    """A cache of one-row pages is contiguous whatever stride its page axis
    of extent one has: each such view gives the output of the plain cache."""
    device = _device_or_skip()
    p = _problem(device, dtype)
    expected = _run(p)
    rows = p["kv_cache"].view(-1, 576)
    n = rows.shape[0]
    for view in (
        rows.view(n, 1, 576),
        rows.as_strided((n, 1, 576), (576, 32, 1)),
        rows.as_strided((n, 1, 1, 576), (576, 7, 3, 1)),
    ):
        assert view.is_contiguous()
        assert torch.equal(_run(dict(p, kv_cache=view)), expected), view.stride()


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_an_occupancy_query_keeps_the_launch_attributes(dtype) -> None:
    """A program's occupancy query at a smaller shared-memory size than its
    launch leaves the kernel's attributes as they were, so later launches on
    the thread still run."""
    device = _device_or_skip()
    index = device.index
    name = "e4m3" if dtype == torch.float8_e4m3fn else "bf16"
    for batch in (2, 64):
        p = _problem(device, dtype, batch=batch)
        expected = _run(p)
        r = cake_backend.route(name, batch, 16, index, WORKSPACE_BYTES)
        program = r.decode
        module = program.load(cake_backend.device_target(index))
        assert (
            module.max_active_clusters(
                index, *program.block, *program.cluster, 65536, False
            )
            >= 0
        )
        assert torch.equal(_run(p), expected)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_occupancy_queries_on_other_threads_keep_launches_running(dtype) -> None:
    """Threads that query a program's occupancy at a smaller shared-memory size
    than its launch, while this thread launches it, fail no launch: a query
    only raises the kernel's attributes, never lowers or puts them back.  The
    expected output lives apart from the output under test, which is reset to
    NaN before each decode and checked every 100 decodes, and the queries run
    while the decodes do."""
    device = _device_or_skip()
    index = device.index
    name = "e4m3" if dtype == torch.float8_e4m3fn else "bf16"
    p = _problem(device, dtype, batch=2)
    program = cake_backend.route(name, 2, 16, index, WORKSPACE_BYTES).decode
    module = program.load(cake_backend.device_target(index))
    expected = _run(p)
    torch.cuda.synchronize(device)
    assert expected.isfinite().all()
    out = torch.empty_like(expected)
    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    stop = threading.Event()
    errors = []
    queries = [0, 0]
    ready = [threading.Event(), threading.Event()]

    def query(worker):
        torch.cuda.set_device(device)
        while not stop.is_set():
            try:
                module.max_active_clusters(
                    index, *program.block, *program.cluster, 65536, False
                )
            except Exception as e:  # noqa: BLE001
                errors.append(e)
                break
            queries[worker] += 1
            ready[worker].set()
        ready[worker].set()

    threads = [threading.Thread(target=query, args=(w,)) for w in range(2)]
    for t in threads:
        t.start()
    try:
        for worker, event in enumerate(ready):
            assert event.wait(timeout=30), f"worker {worker} made no query in 30 s"
        assert errors == []
        before = sum(queries)
        for i in range(20000):
            out.fill_(float("nan"))
            _run(p, out, workspace)
            if i % 100 == 99:
                assert torch.equal(out, expected), f"decode {i}"
        during = sum(queries) - before
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert errors == []
    assert during > 0, "no occupancy query ran during the decodes"


@pytest.mark.parametrize("shape", [(0, 64, 576), (0, 1, 64, 576)])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_a_cache_without_rows_gives_zeros(dtype, shape) -> None:
    """With no row in the cache every entry reads as zeros, and so does every
    token's output, whatever its length."""
    device = _device_or_skip()
    p = _problem(device, dtype, batch=2, seq_lens=[0, 4], top_k=4, seq_len=64)
    p["kv_cache"] = torch.empty(shape, dtype=dtype, device=device)
    p["block_tables"].fill_(-1)
    out = _run(p)
    torch.cuda.synchronize(device)
    assert (out == 0).all()


# The ends of the scale range: bmm1_scale * log2(e) at 2^-125 and 2^125.
SCALE_ENDS = [
    math.nextafter(2.0**-125 / cake_backend.LOG2E, math.inf),
    math.nextafter(2.0**125 / cake_backend.LOG2E, 0.0),
]


@pytest.mark.parametrize(
    "scale",
    [
        0.0,
        -0.05,
        -100.0,
        float("nan"),
        float("inf"),
        1e-50,
        5e-39,
        8e-39,
        math.nextafter(SCALE_ENDS[0], 0.0) * 0.999,
        math.nextafter(SCALE_ENDS[1], math.inf) * 1.001,
        1e39,
    ],
)
def test_a_scale_outside_the_fp32_range_is_refused(scale) -> None:
    """The softmax subtracts each row's largest raw score, the largest scaled
    one only for a positive scale.  It runs in base 2 on the FP32
    ``bmm1_scale * log2(e)``, which must be normal (5e-39 is subnormal) and
    whose 4 / x must be finite (not at 8e-39); 1e39 is an FP32 infinity."""
    device = _device_or_skip()
    p = _problem(device, torch.float8_e4m3fn)
    out = torch.full((16, 1, 128, 512), 7.0, dtype=torch.bfloat16, device=device)
    with pytest.raises(
        ValueError,
        match=r"bmm1_scale must be positive, with bmm1_scale \* log2\(e\) in \[2\^-125, 2\^125\]",
    ):
        cake_backend.rubin_dsv32_sparse_mla_decode(
            p["query"], p["kv_cache"], p["block_tables"], p["seq_lens"], out,
            torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device),
            max_seq_len=p["max_seq_len"], sparse_mla_top_k=p["sparse_mla_top_k"],
            bmm1_scale=scale, enable_pdl=False,
        )  # fmt: skip
    torch.cuda.synchronize(device)
    assert (out == 7.0).all()


@pytest.mark.parametrize("scale", [*SCALE_ENDS, 1e-30, 576**-0.5, 1e30])
@pytest.mark.parametrize("batch", [2, 16])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_one_attended_row_at_any_scale_of_the_range_is_that_row(
    dtype, batch, scale
) -> None:
    """A token that attends one row of its 64 entries gets that row's V at
    every scale of the range, its ends included.  64 entries are one tile, so
    both batches run whole: the split routes are the next test's."""
    device = _device_or_skip()
    assert 2.0**-125 <= scale * cake_backend.LOG2E <= 2.0**125
    g = torch.Generator(device="cpu").manual_seed(4)
    query = torch.randn(batch, 1, 128, 576, generator=g).clamp(-1, 1)
    kv = torch.randn(1, batch * 64, 576, generator=g).clamp(-1, 1).to(dtype)
    idx = torch.arange(batch * 64, dtype=torch.int32).view(batch, 1, 64)
    out = torch.full(
        (batch, 1, 128, 512), float("nan"), dtype=torch.bfloat16, device=device
    )
    cake_backend.rubin_dsv32_sparse_mla_decode(
        query.to(dtype).to(device), kv.to(device), idx.to(device),
        torch.ones(batch, dtype=torch.int32, device=device), out,
        torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device),
        max_seq_len=64, sparse_mla_top_k=64, bmm1_scale=scale, enable_pdl=False,
    )  # fmt: skip
    torch.cuda.synchronize(device)
    want = kv.view(batch, 64, 576)[:, 0, :512].to(torch.bfloat16)
    assert torch.equal(
        out.view(batch, 128, 512).cpu(), want[:, None].expand(-1, 128, -1)
    )


@pytest.mark.parametrize("scale", [*SCALE_ENDS, 576**-0.5])
@pytest.mark.parametrize("batch", [2, 16])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_one_attended_row_at_the_scale_ends_on_split_routes(
    dtype, batch, scale
) -> None:
    """A token that attends one row of its 2048 entries (16 tiles) gets that
    row's V at both ends of the scale range on the split routes: batch 2 takes
    the in-cluster merge of 8 splits and batch 16 the split merge on a 212-SM
    device.  A split carries an FP32 log-sum-exp, so every scaled logit must
    be finite in FP32: the query is small enough for that at 2^125."""
    device = _device_or_skip()
    index = device.index
    name = "e4m3" if dtype == torch.float8_e4m3fn else "bf16"
    r = cake_backend.route(name, batch, 16, index, WORKSPACE_BYTES)
    if r.splits == 1:
        pytest.skip(f"{cake_backend.sm_count(index)} SMs: {batch} tokens run whole")
    assert batch == 2 or r.merge
    g = torch.Generator(device="cpu").manual_seed(8)
    query = (torch.randn(batch, 1, 128, 576, generator=g).clamp(-1, 1) / 128).to(dtype)
    kv = torch.randn(1, batch * 2048, 576, generator=g).clamp(-1, 1).to(dtype)
    idx = torch.arange(batch * 2048, dtype=torch.int32).view(batch, 1, 2048)
    rows = kv.view(batch, 2048, 576)[:, 0].double()
    logits = torch.einsum("bhd,bd->bh", query.view(batch, 128, 576).double(), rows)
    assert (logits.abs() * scale * cake_backend.LOG2E).max() < 2.0**127
    out = torch.full(
        (batch, 1, 128, 512), float("nan"), dtype=torch.bfloat16, device=device
    )
    cake_backend.rubin_dsv32_sparse_mla_decode(
        query.to(device), kv.to(device), idx.to(device),
        torch.ones(batch, dtype=torch.int32, device=device), out,
        torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device),
        max_seq_len=2048, sparse_mla_top_k=2048, bmm1_scale=scale, enable_pdl=False,
    )  # fmt: skip
    torch.cuda.synchronize(device)
    want = kv.view(batch, 2048, 576)[:, 0, :512].to(torch.bfloat16)
    assert torch.equal(
        out.view(batch, 128, 512).cpu(), want[:, None].expand(-1, 128, -1)
    )


@pytest.mark.parametrize("top_k", [2**31 - 124, 2**31 - 4])
def test_a_top_k_past_the_kernels_int32_tile_count_is_refused(top_k) -> None:
    """The kernels round ``top_k`` up to whole tiles in int32, which
    overflows past 2^31 - 128: refused before any launch."""
    device = _device_or_skip()
    p = _problem(device, torch.float8_e4m3fn)
    out = torch.full((16, 1, 128, 512), 7.0, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="of at most 2147483520"):
        cake_backend.rubin_dsv32_sparse_mla_decode(
            p["query"], p["kv_cache"], p["block_tables"], p["seq_lens"], out,
            torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device),
            max_seq_len=256, sparse_mla_top_k=top_k, bmm1_scale=576**-0.5,
            enable_pdl=False,
        )  # fmt: skip
    torch.cuda.synchronize(device)
    assert (out == 7.0).all()


@pytest.mark.parametrize("max_seq_len", [256, 2**31 - 128])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_the_largest_top_k_matches_the_reference(dtype, max_seq_len) -> None:
    """``top_k`` 2^31 - 128, the largest served, of which one token attends
    256 entries: the reference over those rows."""
    device = _device_or_skip()
    if torch.cuda.get_device_properties(device).total_memory < 32 << 30:
        pytest.skip("needs 32 GiB of device memory")
    top_k = 2**31 - 128
    g = torch.Generator(device="cpu").manual_seed(3)
    query = torch.randn(1, 1, 128, 576, generator=g).clamp(-1, 1).to(dtype).to(device)
    kv = torch.randn(1, 256, 576, generator=g).clamp(-1, 1).to(dtype).to(device)
    idx = torch.full((1, 1, top_k), -1, dtype=torch.int32, device=device)
    idx[0, 0, :256] = torch.arange(256, dtype=torch.int32, device=device)
    out = torch.full(
        (1, 1, 128, 512), float("nan"), dtype=torch.bfloat16, device=device
    )
    cake_backend.rubin_dsv32_sparse_mla_decode(
        query, kv, idx, torch.full((1,), 256, dtype=torch.int32, device=device), out,
        torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device),
        max_seq_len=max_seq_len, sparse_mla_top_k=top_k, bmm1_scale=576**-0.5,
        enable_pdl=False,
    )  # fmt: skip
    torch.cuda.synchronize(device)
    expected = _reference(query, kv, idx[..., :256], 576**-0.5)
    del idx
    torch.testing.assert_close(
        out.view(-1, 128, 512).float(), expected, **TOLERANCE[dtype]
    )


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_every_split_takes_the_tiles_the_plan_gave_it(dtype) -> None:
    """Four tokens of ``top_k`` 2048 over 512 rows plan 4 tiles a token.
    The kernels size each split from the plan's tile count: when the plan
    splits, every piece holds a tile (a finite log-sum-exp in the workspace),
    and the output matches the reference."""
    device = _device_or_skip()
    index = device.index
    batch, top_k, seq_len = 4, 2048, 512
    name = "e4m3" if dtype == torch.float8_e4m3fn else "bf16"
    r = cake_backend.route(name, batch, 4, index, WORKSPACE_BYTES)
    g = torch.Generator(device="cpu").manual_seed(6)
    query = torch.randn(batch, 1, 128, 576, generator=g).clamp(-1, 1).to(dtype)
    kv = torch.randn(1, batch * seq_len, 576, generator=g).clamp(-1, 1).to(dtype)
    idx = torch.full((batch, 1, top_k), -1, dtype=torch.int32)
    for b in range(batch):
        idx[b, 0, :seq_len] = torch.randperm(seq_len, generator=g).int() + b * seq_len
    query, kv, idx = query.to(device), kv.to(device), idx.to(device)
    out = torch.full(
        (batch, 1, 128, 512), float("nan"), dtype=torch.bfloat16, device=device
    )
    workspace = torch.full((WORKSPACE_BYTES,), 255, dtype=torch.uint8, device=device)
    cake_backend.rubin_dsv32_sparse_mla_decode(
        query, kv, idx, torch.full((batch,), seq_len, dtype=torch.int32, device=device),
        out, workspace, max_seq_len=seq_len, sparse_mla_top_k=top_k,
        bmm1_scale=576**-0.5, enable_pdl=False,
    )  # fmt: skip
    torch.cuda.synchronize(device)
    expected = _reference(query, kv, idx[..., :seq_len], 576**-0.5)
    torch.testing.assert_close(
        out.view(-1, 128, 512).float(), expected, **TOLERANCE[dtype]
    )
    if r.merge:
        pieces = batch * r.splits * 128
        pad = -workspace.data_ptr() % cake_backend.PARTIAL_ALIGN
        at = pad + pieces * cake_backend.PIECE_ROW_BYTES
        lse = workspace[at : at + pieces * 4].view(torch.float32)
        assert lse.isfinite().all(), f"{int((~lse.isfinite()).sum())} empty pieces"


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_tokens_past_2_31_output_elements(dtype) -> None:
    """A token's output is 2^16 elements, so token 32768's starts at element
    2^31.  Of 32771 one-token requests, the last eight are checked: tokens
    32763-32768 attend four rows each (32768 at the boundary), and 32769-32770
    attend none and get exact zeros past it."""
    device = _device_or_skip()
    if torch.cuda.get_device_properties(device).total_memory < 32 << 30:
        pytest.skip("needs 32 GiB of device memory")
    batch = 32771
    assert (batch - 3) * 128 * 512 == 2**31
    g = torch.Generator(device="cpu").manual_seed(5)
    kv = torch.randn(1, 64, 576, generator=g).clamp(-1, 1).to(dtype).to(device)
    query = torch.zeros(batch, 1, 128, 576, dtype=dtype, device=device)
    query[-8:] = (
        torch.randn(8, 1, 128, 576, generator=g).clamp(-1, 1).to(dtype).to(device)
    )
    idx = torch.randint(0, 64, (batch, 1, 4), generator=g).int().to(device)
    lens = torch.full((batch,), 4, dtype=torch.int32, device=device)
    lens[-2:] = 0
    out = torch.full(
        (batch, 1, 128, 512), float("nan"), dtype=torch.bfloat16, device=device
    )
    cake_backend.rubin_dsv32_sparse_mla_decode(
        query, kv, idx, lens, out, torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device),
        max_seq_len=4, sparse_mla_top_k=4, bmm1_scale=576**-0.5, enable_pdl=False,
    )  # fmt: skip
    torch.cuda.synchronize(device)
    tail = slice(batch - 8, batch)
    valid = [4] * 6 + [0, 0]
    expected = _reference(query[tail], kv, idx[tail], 576**-0.5, valid)
    # Four attended rows: each probability rounded to the operand dtype moves
    # the output by up to 2^-8 of |V| (BF16), more than the 2048-row tolerance.
    torch.testing.assert_close(
        out[tail].view(-1, 128, 512).float(), expected, rtol=2e-2, atol=1e-1
    )
    assert out[batch - 3].abs().max() > 0
    assert (out[batch - 2 :] == 0).all()
    assert not out[: batch - 8].isnan().any()


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_one_attended_row_of_large_logits_is_that_row(dtype) -> None:
    """A token that attends one row gets that row's V, however large its logit
    (here q . k = 448 * 416 * 576 at scale 1, past 2^26 in base 2)."""
    device = _device_or_skip()
    query = torch.full((1, 1, 128, 576), 448.0).to(dtype).to(device)
    kv = torch.full((1, 64, 576), 416.0).to(dtype).to(device)
    idx = torch.tensor([[[0, 1, 2, 3]]], dtype=torch.int32, device=device)
    out = torch.zeros(1, 1, 128, 512, dtype=torch.bfloat16, device=device)
    cake_backend.rubin_dsv32_sparse_mla_decode(
        query, kv, idx, torch.ones(1, dtype=torch.int32, device=device), out,
        torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device),
        max_seq_len=1, sparse_mla_top_k=4, bmm1_scale=1.0, enable_pdl=False,
    )  # fmt: skip
    torch.cuda.synchronize(device)
    assert (out == 416.0).all()
