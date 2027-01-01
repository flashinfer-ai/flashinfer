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
"""Paged output of ``top_k_varlen`` (gvr_2, decode mode): every selected column
``c`` of request ``q`` is returned as the physical KV slot
``page_table[q, c // page_size] * page_size + c % page_size``, fused into the
kernels' index emit (the SGLang DSA decode contract; same mapping as
``top_k_page_table_transform``).

Contract under test: paged output == page-table transform of the window-local
output, row by row as a set (the engines' emit order is not fixed, and two
launches may keep different columns among those tied at the K-th score), on every
engine family (register, clustered-register, cluster, streaming slab), with
mixed / short / empty rows, ``next_n > 1`` (one table row per request),
``compress_ratio = 4`` (compressed column units), page sizes 1 / 64 / 4096,
``warmup_varlen(page_size=)`` + CUDA-graph replay, the reference engine, and
the API admission rules.
"""

import pytest
import torch

try:
    import flashinfer
    from flashinfer.topk_varlen.kernels import gvr2_topk_host as _host
    from flashinfer.utils import get_compute_capability

    _FLASHINFER_AVAILABLE = True
except ImportError:
    _FLASHINFER_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not (_FLASHINFER_AVAILABLE and torch.cuda.is_available()),
    reason="flashinfer + CUDA required",
)
_DEV = "cuda"


def _cc() -> int:
    major, minor = get_compute_capability(torch.device(_DEV))
    return major * 10 + minor


requires_gvr2 = pytest.mark.skipif(
    not _FLASHINFER_AVAILABLE
    or not torch.cuda.is_available()
    or not flashinfer.top_k_varlen.is_backend_supported("gvr_2", _cc()),
    reason="gvr_2 unsupported on this device",
)


def _page_table(batch, ncols, page_size, seed):
    """One distinct random physical page per (request, page): injective per row,
    so set equality of transformed rows is a faithful check."""
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    pages = (ncols + page_size - 1) // page_size
    pool = 4 * pages + 7
    pt = torch.stack(
        [torch.randperm(pool, generator=gen, device=_DEV)[:pages] for _ in range(batch)]
    ).to(torch.int32)
    return pt.contiguous()


def _expected(local, pt, next_n, page_size):
    """Page-table transform of window-local indices (pads stay -1)."""
    rows = local.shape[0]
    shift = page_size.bit_length() - 1
    req = (torch.arange(rows, device=_DEV) // next_n).unsqueeze(1)
    l64 = local.to(torch.int64)
    phys = (pt.to(torch.int64)[req, (l64 >> shift).clamp_min(0)] << shift) | (
        l64 & (page_size - 1)
    )
    return torch.where(local >= 0, phys.to(torch.int32), local)


def _require_cluster_plan(clus):
    """The cluster size of a SPLIT plan (``_main_engine``'s cluster kwargs), or a
    skip: a part whose planner makes no cluster plan (no cluster occupancy, or
    the occupancy query failed) never runs the clustered paths these tests cover,
    and its non-cluster launches are covered by the other tests."""
    if not clus.get("clus_cs"):
        pytest.skip("no SPLIT cluster plan on this device")
    return clus["clus_cs"]


def _same_rows(a, b):
    return torch.equal(torch.sort(a, dim=1).values, torch.sort(b, dim=1).values)


def _columns(out, pt, page_size, next_n):
    """Paged slots -> window-local columns through each request's page-table row
    (injective, see _page_table); -1 pads stay -1, a slot on no page of the
    request's row becomes -2."""
    dev = out.device
    shift = page_size.bit_length() - 1
    s = out.to(torch.int64)
    pages = pt.to(torch.int64)
    inv = torch.full(
        (pages.shape[0], int(pages.max()) + 1), -1, dtype=torch.int64, device=dev
    )
    inv.scatter_(
        1,
        pages,
        torch.arange(pages.shape[1], device=dev).expand_as(pages).contiguous(),
    )
    req = (torch.arange(out.shape[0], device=dev) // next_n).unsqueeze(1)
    page = inv[req, (s >> shift).clamp(0, inv.shape[1] - 1)]
    page = torch.where((s >> shift) < inv.shape[1], page, -1)
    col = (page << shift) | (s & (page_size - 1))
    return torch.where(s < 0, -1, torch.where(page < 0, -2, col))


def _live_cols(lens, rows, next_n=1, cr=1):
    """Each row's valid column count, per top_k_varlen's compress_ratio
    docstring: max(0, (seq_lens[q] - next_n + t + 1) // compress_ratio) for row
    t of request q."""
    ln = lens.tolist()
    return [
        max(0, (ln[r // next_n] - next_n + r % next_n + 1) // cr) for r in range(rows)
    ]


def _same_rows_up_to_ties(a, b, lg, lens, pt=None, page_size=1, next_n=1, cr=1):
    """_same_rows for two launches' outputs in one frame (paged slots when pt is
    given, else window-local columns): each row the same set, except that the
    two may keep different columns among those tied at the row's K-th score
    (the API contract: which tied column is kept may differ between launches).
    A row whose sets differ passes only if both hold K distinct columns, the
    columns in one and not the other are as many on each side, lie inside the
    row's valid columns (from lens, next_n and cr), and every one of them
    scores exactly the lowest score either row keeps, which both rows share.
    Rows with -1 padding (fewer valid columns than K) have no tie choice and
    must match exactly, and no output may hold a negative value other than -1."""
    if bool((a < -1).any()) or bool((b < -1).any()):
        return False
    if _same_rows(a, b):
        return True
    live = _live_cols(lens, a.shape[0], next_n, cr)
    ca = _columns(a, pt, page_size, next_n) if pt is not None else a.to(torch.int64)
    cb = _columns(b, pt, page_size, next_n) if pt is not None else b.to(torch.int64)
    for r in range(a.shape[0]):
        if torch.equal(ca[r].sort().values, cb[r].sort().values):
            continue
        x, y = ca[r], cb[r]
        k = x.numel()
        if bool((x < 0).any()) or bool((y < 0).any()):
            return False  # padding or a slot outside the request's pages
        if x.unique().numel() != k or y.unique().numel() != k:
            return False
        sx, sy = set(x.tolist()), set(y.tolist())
        only_x, only_y = sorted(sx - sy), sorted(sy - sx)
        if len(only_x) != len(only_y) or max(only_x + only_y) >= live[r]:
            return False
        kth = lg[r, x].min()
        if not torch.equal(kth, lg[r, y].min()):
            return False
        diff = torch.tensor(only_x + only_y, dtype=torch.int64, device=lg.device)
        if not bool((lg[r, diff] == kth).all()):
            return False
    return True


def _mixed_lens(batch, ncols, top_k, next_n, seed):
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    lens = torch.randint(top_k + 1, ncols + 1, (batch,), generator=gen, device=_DEV)
    # short / boundary / empty requests (identity path, -1 rows)
    if batch >= 4:
        lens[0] = top_k // 2
        lens[1] = top_k
        lens[2] = max(next_n - 1, 0)  # every row of the request empty
        lens[3] = top_k + 1
    return lens.to(torch.int32)


def _run_pair(lg, lens, top_k, pt, page_size, next_n=1, cr=1):
    """Window-local and paged output of the same launch shape, each written into
    a buffer poisoned with -7 first: no slot of either may stay unwritten (the
    API's own torch.empty buffer could already hold a valid answer)."""
    kw = dict(next_n=next_n, compress_ratio=cr, backend="gvr_2")
    loc = torch.full((lg.shape[0], top_k), -7, dtype=torch.int32, device=_DEV)
    pg = torch.full_like(loc, -7)
    flashinfer.top_k_varlen(lg, lens, top_k, out_indices=loc, **kw)
    flashinfer.top_k_varlen(
        lg, lens, top_k, out_indices=pg, page_table=pt, page_size=page_size, **kw
    )
    torch.cuda.synchronize()
    assert int((loc == -7).sum()) == 0, "unwritten slots in the local output"
    assert int((pg == -7).sum()) == 0, "unwritten slots in the paged output"
    _assert_exact_local(loc, lg, lens, next_n, cr)
    return loc, pg


def _assert_exact_local(loc, lg, lens, next_n=1, cr=1):
    """The window-local output against torch.topk on each row's valid columns
    (_live_cols): min(n, K) distinct columns inside the row, -1 after them, and
    for rows of more than K columns the scores of torch.topk (ties at the K-th
    score in any choice). The paged checks compare against this output, so it
    must be right on its own."""
    rows, top_k = loc.shape
    live = torch.tensor(_live_cols(lens, rows, next_n, cr), device=lg.device)
    idx = loc.to(torch.int64)
    valid = idx >= 0
    assert bool((loc >= -1).all()), "local output holds a negative value other than -1"
    assert torch.equal(valid.sum(1), live.clamp(max=top_k)), "valid count != min(n, K)"
    assert bool((idx < live.unsqueeze(1)).all()), "a column outside the row"
    srt = idx.sort(dim=1).values
    dup = (srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)
    assert not bool(dup.any()), "a column repeated within a row"
    full = live > top_k
    if bool(full.any()):
        cols = torch.arange(lg.shape[1], device=lg.device)
        masked = lg[full].masked_fill(
            cols.unsqueeze(0) >= live[full].unsqueeze(1), float("-inf")
        )
        ref = torch.topk(masked, top_k, dim=1).values.sort(dim=1).values
        got = lg[full].gather(1, idx[full]).sort(dim=1).values
        assert torch.equal(got, ref), "local output is not the top-K of its row"


def _launcher_key(rows, ncols, top_k, page_shift, next_n=1):
    """Cache key of a hint-free decode launch at the full-width envelope."""
    return (
        rows,
        ncols,
        top_k,
        ncols,
        next_n,
        1,
        True,
        page_shift,
        _host._arch_token(),
        _host._sm_count(),
        torch.cuda.current_device(),
    )


# rows x columns shapes spanning the four engine families of the varlen router
_SHAPES = [(4, 4096), (8, 32768), (96, 65536), (640, 16384)]


@requires_gvr2
@pytest.mark.parametrize("shape", _SHAPES, ids=lambda s: f"r{s[0]}n{s[1]}")
@pytest.mark.parametrize("top_k", [512, 2048], ids=lambda k: f"k{k}")
def test_paged_matches_transformed_local(top_k, shape):
    rows, ncols = shape
    page_size = 64
    lg = torch.randn((rows, ncols), dtype=torch.float32, device=_DEV)
    lens = _mixed_lens(rows, ncols, top_k, 1, seed=rows + ncols)
    pt = _page_table(rows, ncols, page_size, seed=7)
    loc, pg = _run_pair(lg, lens, top_k, pt, page_size)
    assert torch.equal(pg < 0, loc < 0) or _same_rows(pg < 0, loc < 0)
    assert _same_rows_up_to_ties(
        pg, _expected(loc, pt, 1, page_size), lg, lens, pt, page_size
    )


@requires_gvr2
def test_paged_engine_families_covered():
    """The shape grid above reaches at least three of the four engine families."""
    fams = set()
    for rows, ncols in _SHAPES:
        lc = _host._varlen_launcher(rows, ncols, 512, ncols, 1, 1, True, 6)
        fams.add(lc[0])
    assert len(fams) >= 3, fams


@requires_gvr2
@pytest.mark.parametrize("page_size", [1, 4096], ids=lambda p: f"ps{p}")
def test_paged_page_sizes(page_size):
    rows, ncols, top_k = 16, 8192, 512
    lg = torch.randn((rows, ncols), dtype=torch.float32, device=_DEV)
    lens = _mixed_lens(rows, ncols, top_k, 1, seed=3)
    pt = _page_table(rows, ncols, page_size, seed=11)
    loc, pg = _run_pair(lg, lens, top_k, pt, page_size)
    assert _same_rows_up_to_ties(
        pg, _expected(loc, pt, 1, page_size), lg, lens, pt, page_size
    )


@requires_gvr2
@pytest.mark.parametrize(
    "rows,ncols,top_k,next_n",
    [
        (9, 131136, 512, 1),
        (9, 131136, 2048, 1),
        (16, 131136, 512, 1),
        (32, 131136, 2048, 1),
        (128, 131136, 512, 1),
        (160, 65600, 2048, 1),
        (18, 131136, 2048, 2),
        (27, 131136, 2048, 3),
        (128, 131136, 512, 2),
        (160, 65600, 2048, 2),
    ],
    ids=[
        "split9-k512",
        "split9-k2048",
        "split16-k512",
        "split32-k2048",
        "cta1024-k512",
        "cta512-k2048",
        "split18-k2048-n2",
        "split27-k2048-n3",
        "cta1024-k512-n2",
        "cta512-k2048-n2",
    ],
)
@pytest.mark.parametrize("page_size", [1, 64, 128], ids=lambda p: f"ps{p}")
def test_paged_main_register_rows(rows, ncols, top_k, next_n, page_size):
    """Main-engine launches (capacity-wide logits) whose rows mostly fit the
    in-kernel register path: that path stages its own page-table slice, sized
    from the register capacity (none at page size 1), and must map through the
    request's row like the streaming path. With next_n > 1 every row of a
    request maps through that request's page-table row (row // next_n): the
    table has one row per request."""
    plan = _host.route_streaming(rows, ncols, ncols, top_k, force_main=True)
    cap = (
        plan["tpl"][0] * _host._main_reg_vpt(plan["tpl"][0], plan["tpl"][5], ncols) * 4
    )
    assert cap > 0
    batch = rows // next_n
    lg = torch.randn((rows, ncols), dtype=torch.float32, device=_DEV)
    gen = torch.Generator(device=_DEV).manual_seed(rows + page_size)
    last = torch.randint(top_k + 1, cap + 1, (batch,), generator=gen, device=_DEV)
    # the last row of each request: band edges, the VPT 2 / VPT 4 boundary, a
    # short row, a streaming row, and short register rows (k + 1, 2048, 2049);
    # row j of a request has next_n - 1 - j columns fewer
    last[0], last[1], last[2], last[3] = cap, cap + 1, top_k, ncols
    last[4], last[5] = cap // 2, cap // 2 + 1
    last[6], last[7], last[8] = top_k + 1, 2048, 2049
    lens = last.to(torch.int32)  # seq_lens of request q: its last row's columns
    n_r = [
        max(int(lens[r // next_n]) - (next_n - 1 - r % next_n), 0) for r in range(rows)
    ]
    pt = _page_table(batch, ncols, page_size, seed=41)
    # drop the paged launcher first, so the family read below is the launch's
    key = _launcher_key(rows, ncols, top_k, page_size.bit_length() - 1, next_n)
    _host._VARLEN_CACHE.pop(key, None)
    loc, pg = _run_pair(lg, lens, top_k, pt, page_size, next_n=next_n)
    lc = _host._VARLEN_CACHE.get(key)
    assert lc is not None, f"launcher not cached for {key}"
    # the family on 148-SM parts (B200), where these shapes plan the main engines
    assert _host._sm_count() != 148 or lc[0] == "main", f"{key}: {lc[0]}"
    for r in range(rows):  # the local output itself is the exact top-k
        n = n_r[r]
        if n > top_k:
            idx = loc[r].to(torch.int64)
            assert (
                int(idx.min()) >= 0
                and int(idx.max()) < n
                and idx.unique().numel() == top_k
            )
            ref = torch.topk(lg[r, :n], top_k).values.sort().values
            assert torch.equal(lg[r, idx].sort().values, ref), f"row {r} inexact"
    assert _same_rows_up_to_ties(
        pg, _expected(loc, pt, next_n, page_size), lg, lens, pt, page_size, next_n
    )


@requires_gvr2
@pytest.mark.parametrize(
    "rows,ncols,top_k",
    [(4, 262208, 512), (16, 262208, 1024), (8, 1048640, 2048), (32, 1048640, 2048)],
    ids=["split4-k512", "split16-k1024", "split8-k2048", "split32-k2048"],
)
@pytest.mark.parametrize("page_size", [1, 64, 128], ids=lambda p: f"ps{p}")
def test_paged_main_cluster_rows(rows, ncols, top_k, page_size):
    """Clustered SPLIT launches (capacity-wide logits) whose rows sit between the
    register path and the cluster's registers: the clustered register body maps
    its winners through the request's row like the other paths, from rank 0's
    staged epilogue or (K = 2048 below 16 rows) every rank's own emit."""
    tpl, _, clus, _ = _host._main_engine(rows, ncols, ncols, top_k, True)
    reg_cap, cap = tpl[0] * 16, _require_cluster_plan(clus) * tpl[0] * 16
    lg = torch.randn((rows, ncols), dtype=torch.float32, device=_DEV)
    gen = torch.Generator(device=_DEV).manual_seed(rows + page_size)
    lens = torch.randint(reg_cap + 1, cap + 1, (rows,), generator=gen, device=_DEV)
    # band edges, a register row and a short one
    lens[0], lens[1], lens[2], lens[3] = cap, cap + 1, reg_cap + 1, top_k
    lens = lens.to(torch.int32)
    pt = _page_table(rows, ncols, page_size, seed=43)
    loc, pg = _run_pair(lg, lens, top_k, pt, page_size)
    page_shift = page_size.bit_length() - 1
    assert (
        _host._varlen_launcher(rows, ncols, top_k, ncols, 1, 1, True, page_shift)[0]
        == "main"
    )
    for r in range(rows):  # the local output itself is the exact top-k
        n = int(lens[r])
        if n > top_k:
            idx = loc[r].to(torch.int64)
            assert (
                int(idx.min()) >= 0
                and int(idx.max()) < n
                and idx.unique().numel() == top_k
            )
            ref = torch.topk(lg[r, :n], top_k).values.sort().values
            assert torch.equal(lg[r, idx].sort().values, ref), f"row {r} inexact"
    assert _same_rows_up_to_ties(
        pg, _expected(loc, pt, 1, page_size), lg, lens, pt, page_size
    )


@requires_gvr2
@pytest.mark.parametrize(
    "rows,ncols,top_k",
    [(1, 262208, 1024), (4, 1048832, 512), (12, 262208, 512), (32, 1048640, 2048)],
    ids=["split1-k1024", "split4-k512", "split12-k512", "split32-k2048"],
)
@pytest.mark.parametrize("page_size", [1, 64, 128], ids=lambda p: f"ps{p}")
def test_paged_main_slab_rows(rows, ncols, top_k, page_size):
    """Clustered SPLIT launches whose rows are longer than the cluster band: the
    slab's last arrival maps its winners and its crossing-bin refinement through
    the request's page-table row like the other paths."""
    tpl, _, clus, _ = _host._main_engine(rows, ncols, ncols, top_k, True)
    cap = _require_cluster_plan(clus) * tpl[0] * 16
    lg = torch.randn((rows, ncols), dtype=torch.float32, device=_DEV)
    gen = torch.Generator(device=_DEV).manual_seed(rows + page_size + 5)
    lens = torch.randint(cap + 1, ncols + 1, (rows,), generator=gen, device=_DEV)
    lens[0] = cap + 1
    if rows >= 4:  # the envelope, a band row and a short one
        lens[1], lens[2], lens[3] = ncols, cap, top_k
    lens = lens.to(torch.int32)
    pt = _page_table(rows, ncols, page_size, seed=47)
    loc, pg = _run_pair(lg, lens, top_k, pt, page_size)
    page_shift = page_size.bit_length() - 1
    assert (
        _host._varlen_launcher(rows, ncols, top_k, ncols, 1, 1, True, page_shift)[0]
        == "main"
    )
    for r in range(rows):  # the local output itself is the exact top-k
        n = int(lens[r])
        if n > top_k:
            idx = loc[r].to(torch.int64)
            assert (
                int(idx.min()) >= 0
                and int(idx.max()) < n
                and idx.unique().numel() == top_k
            )
            ref = torch.topk(lg[r, :n], top_k).values.sort().values
            assert torch.equal(lg[r, idx].sort().values, ref), f"row {r} inexact"
    assert _same_rows_up_to_ties(
        pg, _expected(loc, pt, 1, page_size), lg, lens, pt, page_size
    )


@requires_gvr2
def test_paged_next_n_shares_the_request_table():
    """next_n rows per request all map through the request's page-table row."""
    batch, next_n, ncols, top_k = 12, 3, 8192, 1024
    rows = batch * next_n
    lg = torch.randn((rows, ncols), dtype=torch.float32, device=_DEV)
    lens = _mixed_lens(batch, ncols, top_k, next_n, seed=5)
    pt = _page_table(batch, ncols, 64, seed=13)
    loc, pg = _run_pair(lg, lens, top_k, pt, 64, next_n=next_n)
    assert _same_rows_up_to_ties(
        pg, _expected(loc, pt, next_n, 64), lg, lens, pt, 64, next_n
    )


@requires_gvr2
def test_paged_compressed_columns():
    """compress_ratio=4: columns and page_size are in compressed units."""
    rows, ncols, top_k, cr = 8, 4096, 512, 4
    lg = torch.randn((rows, ncols), dtype=torch.float32, device=_DEV)
    gen = torch.Generator(device=_DEV).manual_seed(9)
    lens = torch.randint(
        (top_k + 1) * cr, ncols * cr + 1, (rows,), generator=gen, device=_DEV
    ).to(torch.int32)
    pt = _page_table(rows, ncols, 64, seed=17)
    loc, pg = _run_pair(lg, lens, top_k, pt, 64, cr=cr)
    assert _same_rows_up_to_ties(pg, _expected(loc, pt, 1, 64), lg, lens, pt, 64, cr=cr)


@requires_gvr2
def test_paged_reference_engine_parity():
    rows, ncols, top_k = 6, 4096, 512
    lg = torch.randn((rows, ncols), dtype=torch.float32, device=_DEV)
    lens = _mixed_lens(rows, ncols, top_k, 1, seed=21)
    pt = _page_table(rows, ncols, 64, seed=23)
    o1 = torch.empty(rows, top_k, dtype=torch.int32, device=_DEV)
    o2 = torch.empty_like(o1)
    _host.run_varlen(
        lg, None, lens, o1, top_k=top_k, max_seq_len=ncols, page_table=pt, page_size=64
    )
    _host.run_varlen(
        lg,
        None,
        lens,
        o2,
        top_k=top_k,
        max_seq_len=ncols,
        engine="reference",
        page_table=pt,
        page_size=64,
    )
    torch.cuda.synchronize()
    # each is the exact top-k of its rows through the same injective table
    _assert_exact_local(_columns(o1, pt, 64, 1), lg, lens)
    _assert_exact_local(_columns(o2, pt, 64, 1), lg, lens)
    assert _same_rows_up_to_ties(o1, o2, lg, lens, pt, 64)


@requires_gvr2
def test_paged_warmup_and_cuda_graph_replay():
    rows, ncols, top_k, page_size = 32, 8192, 512, 64
    _host.warmup_varlen(top_k, ncols, num_rows_list=(rows,), page_size=page_size)
    lg = torch.randn((rows, ncols), dtype=torch.float32, device=_DEV)
    lens = torch.full((rows,), ncols, dtype=torch.int32, device=_DEV)
    pt = _page_table(rows, ncols, page_size, seed=29)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        flashinfer.top_k_varlen(
            lg,
            lens,
            top_k,
            out_indices=out,
            backend="gvr_2",
            page_table=pt,
            page_size=page_size,
        )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        flashinfer.top_k_varlen(
            lg,
            lens,
            top_k,
            out_indices=out,
            backend="gvr_2",
            page_table=pt,
            page_size=page_size,
        )
    torch.cuda.current_stream().wait_stream(s)
    # new scores, lengths AND page table between replays
    lg.normal_()
    lens.copy_(_mixed_lens(rows, ncols, top_k, 1, seed=31))
    pt.copy_(_page_table(rows, ncols, page_size, seed=37))
    g.replay()
    torch.cuda.synchronize()
    loc, _ = flashinfer.top_k_varlen(lg, lens, top_k, backend="gvr_2")
    torch.cuda.synchronize()
    assert _same_rows_up_to_ties(
        out, _expected(loc, pt, 1, page_size), lg, lens, pt, page_size
    )


@requires_gvr2
@pytest.mark.parametrize("rows", [32, 64], ids=lambda r: f"r{r}")
def test_paged_cluster_rows_far_below_envelope(rows):
    """Cluster family (CS = 4 / 2) at a large envelope with every row far
    below it (solo rows), through capture and a replay with longer lengths
    (cluster rows), against the transformed local output, which is itself
    checked against torch.topk."""
    ncols, top_k, page_size = 131072, 512, 64
    fam = _host._varlen_launcher(rows, ncols, top_k, ncols, 1, 1, True, 6)[0]
    assert _host._sm_count() != 148 or fam == "clus", fam  # the B200 plan
    lg = torch.randn((rows, ncols), dtype=torch.float32, device=_DEV)
    gen = torch.Generator(device=_DEV).manual_seed(rows)
    lens = torch.randint(top_k - 8, 9000, (rows,), generator=gen, device=_DEV)
    lens = lens.to(torch.int32)
    pt = _page_table(rows, ncols, page_size, seed=41)

    def exact_pair():
        loc, pg = _run_pair(lg, lens, top_k, pt, page_size)
        for r in range(rows):
            n = int(lens[r])
            if n <= top_k:  # the whole row, then -1 padding
                want = torch.arange(n, dtype=torch.int32, device=_DEV)
                assert torch.equal(loc[r, :n].sort().values, want), f"row {r}"
                assert bool((loc[r, n:] == -1).all()), f"row {r} padding"
                continue
            idx = loc[r].to(torch.int64)
            assert int(idx.min()) >= 0 and int(idx.max()) < n
            assert idx.unique().numel() == top_k, f"row {r} duplicates"
            ref = torch.topk(lg[r, :n], top_k).values.sort().values
            assert torch.equal(lg[r, idx].sort().values, ref), f"row {r} inexact"
        return loc, pg

    loc, pg = exact_pair()
    assert _same_rows_up_to_ties(
        pg, _expected(loc, pt, 1, page_size), lg, lens, pt, page_size
    )
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    kw = dict(out_indices=out, backend="gvr_2", page_table=pt, page_size=page_size)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        flashinfer.top_k_varlen(lg, lens, top_k, **kw)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        flashinfer.top_k_varlen(lg, lens, top_k, **kw)
    torch.cuda.current_stream().wait_stream(s)
    lens.copy_(torch.randint(20000, ncols + 1, (rows,), generator=gen, device=_DEV))
    out.fill_(-7)
    g.replay()
    torch.cuda.synchronize()
    loc, _ = exact_pair()
    assert _same_rows_up_to_ties(
        out, _expected(loc, pt, 1, page_size), lg, lens, pt, page_size
    )


@requires_gvr2
@pytest.mark.parametrize("rows", [32, 64], ids=lambda r: f"r{r}")
@pytest.mark.parametrize("page_size", [1, 64, 128], ids=lambda p: f"ps{p}")
def test_paged_cluster_register_rows(rows, page_size):
    """Cluster-family launches whose rows mostly fit the in-kernel register path
    (rank 0 ranks them with the register family's body): that body stages its
    own page-table slice, sized from its capacity (none at page size 1), and must
    map through the request's row like the streaming path."""
    ncols, top_k = 131072, 512
    cap = 1024 * 4 * _host._CLUS_REG_VPT
    assert (
        _host._varlen_launcher(
            rows, ncols, top_k, ncols, 1, 1, True, page_size.bit_length() - 1
        )[0]
        == "clus"
    )
    lg = torch.randn((rows, ncols), dtype=torch.float32, device=_DEV)
    gen = torch.Generator(device=_DEV).manual_seed(rows + page_size)
    lens = torch.randint(top_k + 1, cap + 1, (rows,), generator=gen, device=_DEV)
    # k + 1, the capacity's edges, a short row, a streaming row
    edges = [top_k + 1, cap, cap + 1, top_k, ncols]
    lens[: len(edges)] = torch.tensor(edges, device=_DEV)
    lens = lens.to(torch.int32)
    pt = _page_table(rows, ncols, page_size, seed=41)
    loc, pg = _run_pair(lg, lens, top_k, pt, page_size)
    for r in range(rows):  # the local output itself is the exact top-k
        n = int(lens[r])
        if n > top_k:
            idx = loc[r].to(torch.int64)
            assert (
                int(idx.min()) >= 0
                and int(idx.max()) < n
                and idx.unique().numel() == top_k
            )
            ref = torch.topk(lg[r, :n], top_k).values.sort().values
            assert torch.equal(lg[r, idx].sort().values, ref), f"row {r} inexact"
    assert _same_rows_up_to_ties(
        pg, _expected(loc, pt, 1, page_size), lg, lens, pt, page_size
    )


def test_paged_api_validation():
    rows, ncols, k = 8, 4096, 512
    lg = torch.randn((rows, ncols), dtype=torch.float32, device=_DEV)
    lens = torch.full((rows,), ncols, dtype=torch.int32, device=_DEV)
    pt = torch.zeros((rows, ncols // 64), dtype=torch.int32, device=_DEV)
    # page_size is a paged-output argument: any value without page_table is
    # refused by the API body, on every GPU (decode admission is universal)
    for ps in (64, 1):
        with pytest.raises(ValueError, match="page_size requires page_table"):
            flashinfer.top_k_varlen(lg, lens, k, page_size=ps)
    if not flashinfer.top_k_varlen.is_backend_supported("gvr_2", _cc()):
        from flashinfer.utils import BackendSupportedError

        with pytest.raises((BackendSupportedError, ValueError)):
            flashinfer.top_k_varlen(lg, lens, k, page_table=pt, page_size=64)
        return
    from flashinfer.utils import BackendSupportedError

    bad = [
        dict(page_table=pt, page_size=48),  # not a power of two
        dict(page_table=pt, page_size=64, return_values=True),
        dict(page_table=pt[:4], page_size=64),  # wrong request count
        dict(page_table=pt.to(torch.int64), page_size=64),
        dict(page_table=pt[:, :10], page_size=64),  # too few pages for the width
    ]
    for kw in bad:
        with pytest.raises(ValueError, match="page_table|page_size"):
            flashinfer.top_k_varlen(lg, lens, k, **kw)
    # None is the omitted form: the same paged output as page_size=1
    pt1 = _page_table(rows, ncols, 1, seed=3)
    out_none, _ = flashinfer.top_k_varlen(lg, lens, k, page_table=pt1)
    out_one, _ = flashinfer.top_k_varlen(lg, lens, k, page_table=pt1, page_size=1)
    torch.cuda.synchronize()
    assert _same_rows_up_to_ties(out_none, out_one, lg, lens, pt1, 1)
    # mode conflicts are refused by the API body with a ValueError, under auto
    # and an explicit gvr_2 alike (the checker admits the call for that)
    for kw in (
        dict(row_starts=torch.zeros(rows, dtype=torch.int32, device=_DEV)),
        dict(pre_idx=torch.zeros((rows, k), dtype=torch.int32, device=_DEV)),
    ):
        for extra in ({}, {"backend": "gvr_2"}):
            with pytest.raises(ValueError, match="page_table"):
                flashinfer.top_k_varlen(
                    lg, lens, k, page_table=pt, page_size=64, **kw, **extra
                )
    # other backends refuse it explicitly
    with pytest.raises((BackendSupportedError, ValueError)):
        flashinfer.top_k_varlen(
            lg, lens, k, backend="radix", page_table=pt, page_size=64
        )


@pytest.mark.gpu_resources(count=2)
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_paged_on_non_current_device():
    """logits, lengths and page table on a device that is not the current one:
    the host re-enters itself under that device and must forward page_table
    and page_size, otherwise the call silently returns raw columns."""
    other = torch.device("cuda:1")
    cc = get_compute_capability(other)
    if not flashinfer.top_k_varlen.is_backend_supported("gvr_2", cc[0] * 10 + cc[1]):
        pytest.skip("gvr_2 unsupported on cuda:1")
    torch.cuda.set_device(0)
    rows, ncols, top_k, page_size = 8, 4096, 512, 64
    gen = torch.Generator(device=other).manual_seed(9)
    lg = torch.randn((rows, ncols), generator=gen, dtype=torch.float32, device=other)
    lens = torch.randint(top_k + 1, ncols + 1, (rows,), generator=gen, device=other).to(
        torch.int32
    )
    pages = (ncols + page_size - 1) // page_size
    pt = torch.stack(
        [
            torch.randperm(4 * pages + 7, generator=gen, device=other)[:pages]
            for _ in range(rows)
        ]
    ).to(torch.int32)
    loc, _ = flashinfer.top_k_varlen(lg, lens, top_k, backend="gvr_2")
    pg, _ = flashinfer.top_k_varlen(
        lg, lens, top_k, backend="gvr_2", page_table=pt, page_size=page_size
    )
    torch.cuda.synchronize(other)
    assert pg.device == other and loc.device == other
    shift = page_size.bit_length() - 1
    l64 = loc.to(torch.int64)
    phys = (
        pt.to(torch.int64)[
            torch.arange(rows, device=other).unsqueeze(1), (l64 >> shift).clamp_min(0)
        ]
        << shift
    ) | (l64 & (page_size - 1))
    expected = torch.where(loc >= 0, phys.to(torch.int32), loc)
    assert _same_rows_up_to_ties(pg, expected, lg, lens, pt, page_size)


@requires_gvr2
@pytest.mark.gpu_resources(count=2)
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_split_cluster_plan_is_per_device(monkeypatch):
    """A SPLIT launch's cluster plan rests on the launch device's cluster
    occupancy (_max_clusters), so the launcher one device cached must not serve
    another. Device 1 is given no cluster occupancy: the same launch shape must
    build its own launcher there, without clusters, and both devices' outputs
    must be exact."""
    rows, ncols, top_k, page_size = 32, 131136, 2048, 128
    for d in (0, 1):
        cc = get_compute_capability(torch.device(f"cuda:{d}"))
        if not flashinfer.top_k_varlen.is_backend_supported(
            "gvr_2", cc[0] * 10 + cc[1]
        ):
            pytest.skip(f"gvr_2 unsupported on cuda:{d}")
    torch.cuda.set_device(0)
    if not _host._main_engine(rows, ncols, ncols, top_k, True)[2]:
        pytest.skip("this shape plans no SPLIT clusters on cuda:0")
    for cs in (2, 4, 8):
        monkeypatch.setitem(_host._MAX_CLUSTERS, (1, cs), 0)
    key_args = (rows, ncols, top_k, page_size.bit_length() - 1)
    for d in (0, 1):  # both devices' launchers, dropped before either launch
        with torch.cuda.device(d):
            _host._VARLEN_CACHE.pop(_launcher_key(*key_args), None)
    launchers = []
    for d in (0, 1):
        with torch.cuda.device(d):
            gen = torch.Generator(device=_DEV).manual_seed(17)
            lg = torch.randn((rows, ncols), generator=gen, device=_DEV)
            lens = torch.randint(16385, 65537, (rows,), generator=gen, device=_DEV)
            lens = lens.to(torch.int32)
            pt = _page_table(rows, ncols, page_size, seed=29)
            loc, pg = _run_pair(lg, lens, top_k, pt, page_size)
            assert _same_rows_up_to_ties(
                pg, _expected(loc, pt, 1, page_size), lg, lens, pt, page_size
            )
            lc = _host._VARLEN_CACHE.get(_launcher_key(*key_args))
            assert lc is not None and lc[0] == "main", lc
            launchers.append(lc)
    with torch.cuda.device(1):
        assert not _host._main_engine(rows, ncols, ncols, top_k, True)[2]
    assert launchers[1][1] is not launchers[0][1], "cuda:1 reused cuda:0's cluster plan"


def test_same_rows_up_to_ties_planted_outputs():
    """The two-launch check itself, on hand-built outputs (no kernel launch).
    Row 0 has 6 valid columns of 8 and its K-th score (2.0) at columns 3 and 4,
    plus a 2.0 at column 6, outside the row; row 1 has 2 valid columns, so its
    K = 4 output ends in -1 padding."""
    lg = torch.tensor(
        [[5.0, 4.0, 3.0, 2.0, 2.0, 0.0, 2.0, -1.0], [1.0, 0.5, 9.0, 9.0, 0, 0, 0, 0]],
        device=_DEV,
    )
    lens = torch.tensor([6, 2], dtype=torch.int32)
    ref = torch.tensor([[0, 1, 2, 3], [0, 1, -1, -1]], dtype=torch.int32, device=_DEV)

    def variant(row0, row1):
        return torch.tensor([row0, row1], dtype=torch.int32, device=_DEV)

    # the other tied column of the row: a valid choice
    assert _same_rows_up_to_ties(ref, variant([0, 1, 2, 4], [0, 1, -1, -1]), lg, lens)
    # a tied score outside the row's valid columns is not a valid choice
    assert not _same_rows_up_to_ties(
        ref, variant([0, 1, 2, 6], [0, 1, -1, -1]), lg, lens
    )
    # padding other than -1, in either frame
    assert not _same_rows_up_to_ties(
        ref, variant([0, 1, 2, 3], [0, 1, -2, -2]), lg, lens
    )
    pt = torch.arange(16, dtype=torch.int32, device=_DEV).view(2, 8)
    paged = _expected(ref, pt, 1, 1)
    assert _same_rows_up_to_ties(paged, paged.clone(), lg, lens, pt, 1)
    bad = paged.clone()
    bad[1, 2:] = -2
    assert not _same_rows_up_to_ties(paged, bad, lg, lens, pt, 1)


def test_paged_boundary_ties_tie_aware_check():
    """Boundary ties under paged output (reviewer's case): 1024 equal scores,
    K=512, an identity page table and page_size=1 make every 512-subset a correct
    answer. The kernel's choice is valid, the trace checker accepts it and any
    other tied set through the page map, and still rejects a slot outside the
    request's pages or a selection below the K-th value; a non-identity table
    exercises the inversion, and a table padded past a shorter request's pages
    with a live page id inverts only the spanned pages."""
    if not flashinfer.top_k_varlen.is_backend_supported("gvr_2", _cc()):
        pytest.skip("gvr_2 not supported here")
    from flashinfer.trace.templates.topk import _top_k_varlen_check as check

    rows, n, k = 2, 1024, 512
    lg = torch.ones((rows, n), dtype=torch.float32, device=_DEV)
    lens = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    pt = torch.arange(n, dtype=torch.int32, device=_DEV).repeat(rows, 1).contiguous()
    out, _ = flashinfer.top_k_varlen(
        lg, lens, k, page_table=pt, page_size=1, backend="gvr_2"
    )
    torch.cuda.synchronize()
    for r in range(rows):  # 512 distinct slots inside the row
        v = out[r][out[r] >= 0]
        assert v.numel() == k and v.unique().numel() == k and int(v.max()) < n
    kw = dict(logits=lg, seq_lens=lens, top_k=k, page_table=pt, page_size=1)
    lo = torch.arange(k, dtype=torch.int32, device=_DEV).repeat(rows, 1)
    hi = (torch.arange(k, dtype=torch.int32, device=_DEV) + k).repeat(rows, 1)
    assert check(
        lo, out, **kw
    )  # the kernel's tied set against a reference that chose 0..511
    assert check(lo, hi, **kw)  # two different tied sets are both correct
    bad = hi.clone()
    bad[0, 0] = n + 5  # a slot outside the request's pages
    assert not check(lo, bad, **kw)
    lg2 = lg.clone()
    lg2[:, k:] = 0.0  # now 0..511 are the only winners: 512..1023 is wrong
    assert not check(
        lo, hi, logits=lg2, seq_lens=lens, top_k=k, page_table=pt, page_size=1
    )
    # a non-identity page map with 64-column pages: the kernel's slots invert
    # back to columns through the map and pass the value check
    pt64 = _page_table(rows, n, 64, seed=5)
    out64, _ = flashinfer.top_k_varlen(
        lg, lens, k, page_table=pt64, page_size=64, backend="gvr_2"
    )
    torch.cuda.synchronize()
    assert check(
        out64, out64, logits=lg, seq_lens=lens, top_k=k, page_table=pt64, page_size=64
    )
    # a shorter request whose table is padded past its live pages with one of
    # them (serving tables carry such padding): only the spanned pages invert
    lens2 = torch.tensor([n, 640], dtype=torch.int32, device=_DEV)
    pt_pad = pt64.clone()
    pt_pad[1, 10:] = pt_pad[
        1, 0
    ]  # ceil(640 / 64) = 10 live pages, the rest repeat page 0
    out_pad, _ = flashinfer.top_k_varlen(
        lg, lens2, k, page_table=pt_pad, page_size=64, backend="gvr_2"
    )
    torch.cuda.synchronize()
    assert check(
        out_pad,
        out_pad,
        logits=lg,
        seq_lens=lens2,
        top_k=k,
        page_table=pt_pad,
        page_size=64,
    )


def test_paged_empty_row_tie_aware_check():
    """A request with seq_len 0 under paged output (reviewer's case: width 1024,
    K=512, identity table, page_size=1) spans no pages and comes back all -1.
    The trace checker accepts that row without touching the page map, and
    rejects a slot in it instead of raising on an empty reduction; the same
    through a random 64-column map."""
    if not flashinfer.top_k_varlen.is_backend_supported("gvr_2", _cc()):
        pytest.skip("gvr_2 not supported here")
    from flashinfer.trace.templates.topk import _top_k_varlen_check as check

    rows, n, k = 2, 1024, 512
    lg = torch.randn((rows, n), dtype=torch.float32, device=_DEV)
    lens = torch.tensor(
        [0, n], dtype=torch.int32, device=_DEV
    )  # empty request, then a full one
    identity = (
        torch.arange(n, dtype=torch.int32, device=_DEV).repeat(rows, 1).contiguous()
    )
    for page_size, pt in ((1, identity), (64, _page_table(rows, n, 64, seed=7))):
        out, _ = flashinfer.top_k_varlen(
            lg, lens, k, page_table=pt, page_size=page_size, backend="gvr_2"
        )
        torch.cuda.synchronize()
        assert bool((out[0] == -1).all()), "an empty request must come back all -1"
        kw = dict(logits=lg, seq_lens=lens, top_k=k, page_table=pt, page_size=page_size)
        assert check(out, out, **kw)
        bad = out.clone()
        bad[0, 0] = 0  # a slot for a request that spans no pages
        assert not check(out, bad, **kw)
