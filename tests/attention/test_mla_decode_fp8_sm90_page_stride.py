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
"""

import gc

import pytest
import torch

from flashinfer.mla import BatchMLAPagedAttentionWrapper, MLAPlanMetadata
from flashinfer.mla._batch_mla._decode_fp8_sm90 import (
    _mla_dec_fp8q_sm90_stats,
    _packed_fp8_view,
    _reset_mla_dec_fp8q_sm90_stats,
)

NH, CKV, KPE, PAGE = 8, 512, 64, 64
DIMQ = CKV + KPE
PAGE_BYTES = PAGE * DIMQ  # 36864 bytes
SM_SCALE = DIMQ**-0.5
RTOL, ATOL, MATCHED = 0.12, 0.02, 0.98


@pytest.fixture(autouse=True)
def _clean():
    _reset_mla_dec_fp8q_sm90_stats()
    yield
    _reset_mla_dec_fp8q_sm90_stats()


def _sm90_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("SM90 required")


def _make_strided_kv(
    total_pages: int,
    page_stride: int,
    device: torch.device,
    *,
    seed: int = 0,
    fill_padding_nan: bool = True,
    as_4d: bool = False,
):
    """Allocate a (total_pages, page_stride) uint8/fp8 slab and return a
    strided (total_pages, 64, [1,] 576) float8_e4m3fn view."""
    assert page_stride >= PAGE_BYTES
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    slab = torch.empty((total_pages, page_stride), dtype=torch.uint8, device=device)
    if fill_padding_nan and page_stride > PAGE_BYTES:
        # 0x7f is fp8 e4m3 NaN; ensures padding bytes never leak into output.
        slab[:, PAGE_BYTES:].fill_(0x7F)
    kv_data = (
        torch.randn((total_pages, PAGE, DIMQ), generator=g, device=device) * 0.5
    ).to(torch.float8_e4m3fn)
    kv_view = (
        slab[:, :PAGE_BYTES]
        .view(torch.float8_e4m3fn)
        .as_strided((total_pages, PAGE, DIMQ), (page_stride, DIMQ, 1))
    )
    kv_view.copy_(kv_data)
    if as_4d:
        kv_view = kv_view.unsqueeze(2)
    return slab, kv_view


def _make_workload(
    kv_lens,
    ql: int,
    page_stride: int,
    device: torch.device,
    *,
    seed: int = 0,
    total_pages: int | None = None,
    page_ids_override: list[int] | None = None,
    as_4d: bool = False,
):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    B = len(kv_lens)
    pprs = [(k + PAGE - 1) // PAGE for k in kv_lens]
    needed_pages = sum(pprs)
    if total_pages is None:
        total_pages = needed_pages
    pps = max(pprs)
    bt = torch.zeros((B, pps), dtype=torch.int32, device=device)
    indptr = [0]
    indices: list[int] = []
    if page_ids_override is not None:
        assert len(page_ids_override) >= needed_pages
        pool = page_ids_override
    else:
        pool = list(range(needed_pages))
    cursor = 0
    for i, ppr in enumerate(pprs):
        req_pages = pool[cursor : cursor + ppr]
        bt[i, :ppr] = torch.tensor(req_pages, dtype=torch.int32, device=device)
        indices.extend(req_pages)
        indptr.append(indptr[-1] + ppr)
        cursor += ppr

    slab, kv = _make_strided_kv(
        total_pages, page_stride, device, seed=seed + 1, as_4d=as_4d
    )
    q = (torch.randn((B * ql, NH, DIMQ), generator=g, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    return dict(
        q=q,
        slab=slab,
        kv=kv,
        qo_indptr=torch.arange(0, (B + 1) * ql, ql, dtype=torch.int32, device=device),
        kv_indptr=torch.tensor(indptr, dtype=torch.int32, device=device),
        kv_indices=torch.tensor(indices, dtype=torch.int32, device=device),
        kv_len_arr=torch.tensor(kv_lens, dtype=torch.int32, device=device),
        block_table=bt,
    )


def _reference(batch, q_scale=1.0, kv_scale=1.0):
    device = batch["q"].device
    q = batch["q"].float() * q_scale
    kv_3d = batch["kv"]
    if kv_3d.dim() == 4:
        kv_3d = kv_3d.squeeze(2)
    kv_lens = batch["kv_len_arr"].tolist()
    bt = batch["block_table"]
    B = len(kv_lens)
    ql = batch["q"].shape[0] // B
    out = torch.empty((B * ql, NH, CKV), dtype=torch.bfloat16, device=device)
    for r in range(B):
        kvl = kv_lens[r]
        npages = (kvl + PAGE - 1) // PAGE
        pages = bt[r, :npages].long()
        # Index page-by-page so strided pools work without materializing the full buffer.
        k = kv_3d[pages].float().reshape(-1, DIMQ)[:kvl] * kv_scale
        v = k[:, :CKV]
        qr = q[r * ql : (r + 1) * ql]
        sc = torch.einsum("qhd,ld->qhl", qr, k) * SM_SCALE
        vis = (kvl - ql) + torch.arange(ql, device=device) + 1
        mask = torch.arange(kvl, device=device).view(1, 1, kvl) >= vis.view(ql, 1, 1)
        sc = sc.masked_fill(mask, float("-inf"))
        p = torch.nan_to_num(torch.softmax(sc, -1), nan=0.0)
        out[r * ql : (r + 1) * ql] = torch.einsum("qhl,ld->qhd", p, v).to(
            torch.bfloat16
        )
    return out


def _plan_wrapper(batch, device, *, fp8q_backend="specialized", use_cuda_graph=False):
    ws = torch.zeros(160 * 1024 * 1024, dtype=torch.uint8, device=device)
    graph_kwargs = {}
    if use_cuda_graph:
        graph_kwargs = dict(
            qo_indptr=batch["qo_indptr"].clone(),
            kv_indptr=batch["kv_indptr"].clone(),
            kv_indices=torch.zeros(
                max(len(batch["kv_indices"]), 64), dtype=torch.int32, device=device
            ),
            kv_len_arr=batch["kv_len_arr"].clone(),
        )
    w = BatchMLAPagedAttentionWrapper(
        float_workspace_buffer=ws,
        backend="auto",
        fp8q_backend=fp8q_backend,
        use_cuda_graph=use_cuda_graph,
        **graph_kwargs,
    )
    md = MLAPlanMetadata.csr(
        qo_indptr=batch["qo_indptr"],
        kv_indptr=batch["kv_indptr"],
        kv_indices=batch["kv_indices"],
        kv_len_arr=batch["kv_len_arr"],
    )
    w.plan(
        metadata=md,
        num_heads=NH,
        head_dim_ckv=CKV,
        head_dim_kpe=KPE,
        page_size=PAGE,
        causal=True,
        sm_scale=SM_SCALE,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
    )
    return w


def _matched_ratio(y, ref):
    yf, rf = y.float(), ref.float()
    ok = (yf - rf).abs() <= (ATOL + RTOL * rf.abs())
    return float(ok.float().mean().item())


# --------------------------------------------------------------------------
# CPU unit tests for page-strided view reconstruction
# --------------------------------------------------------------------------


def test_strided_kv_view_reconstruction_and_rejection():
    P, page_stride = 4, PAGE_BYTES + 256
    slab = torch.zeros((P, page_stride), dtype=torch.uint8)
    kv = slab[:, :PAGE_BYTES].view(torch.float8_e4m3fn).view(P, PAGE, DIMQ)

    # Packed 3D strided view
    pv = _packed_fp8_view(kv, (CKV, KPE), "kv_cache", allow_page_stride=True)
    assert pv is not None
    assert tuple(pv.shape) == (P, PAGE, DIMQ)
    assert pv.stride() == (page_stride, DIMQ, 1)
    assert pv.data_ptr() == kv.data_ptr()

    # Packed 4D (P, 64, 1, 576) strided view
    kv4 = kv.unsqueeze(2)
    pv4 = _packed_fp8_view(kv4, (CKV, KPE), "kv_cache", allow_page_stride=True)
    assert pv4 is not None and pv4.stride() == (page_stride, DIMQ, 1)

    # Zero-copy adjacent split (3D and 4D)
    ckv, kpe = kv[..., :CKV], kv[..., CKV:]
    ps = _packed_fp8_view((ckv, kpe), (CKV, KPE), "kv_cache", allow_page_stride=True)
    assert ps is not None and ps.data_ptr() == kv.data_ptr()
    assert ps.stride() == (page_stride, DIMQ, 1)

    ps4 = _packed_fp8_view(
        (ckv.unsqueeze(2), kpe.unsqueeze(2)),
        (CKV, KPE),
        "kv_cache",
        allow_page_stride=True,
    )
    assert ps4 is not None and ps4.data_ptr() == kv.data_ptr()
    assert ps4.stride() == (page_stride, DIMQ, 1)

    # Non-adjacent copies must be rejected
    assert (
        _packed_fp8_view(
            (ckv.contiguous(), kpe.contiguous()),
            (CKV, KPE),
            "kv_cache",
            allow_page_stride=True,
        )
        is None
    )
    # Query must still reject non-contiguous page strides
    assert _packed_fp8_view(kv, (CKV, KPE), "query") is None


# --------------------------------------------------------------------------
# Device tests (SM90): kernel families, split views, >4GiB, graphs, guards
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ql,kv_lens",
    [
        # mla_kernel<1> (MT=1): B=1 ql=1, B=1 ql=2, B=2 ql=2, B=1 ql=4 short
        (1, [2048]),
        (2, [2048]),
        (2, [1536, 2560]),
        (4, [512]),
        # mla_kernel<2> (MT=2): B=2 ql=4
        (4, [1536, 2560]),
        # mla_kernel_tmaproducer (MT=3): B=1 single-split, B=1 multi-split, B=2 rect
        (6, [128]),
        (6, [2983]),
        (6, [2983, 4097]),
        # mla_kernel_dual (MT=3, B>=5)
        (6, [1500, 658, 760, 341, 863]),
    ],
)
@pytest.mark.parametrize("pad_bytes", [16, 4096])
def test_padded_page_stride_matches_reference_and_contiguous(ql, kv_lens, pad_bytes):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    padded_stride = PAGE_BYTES + pad_bytes
    batch_pad = _make_workload(kv_lens, ql, padded_stride, device, seed=11)
    batch_ctg = _make_workload(kv_lens, ql, PAGE_BYTES, device, seed=11)
    # Verify underlying data is identical so padded and contiguous outputs match bitwise.
    kv_ctg = batch_ctg["kv"]
    assert torch.equal(batch_pad["kv"], kv_ctg)

    w = _plan_wrapper(batch_pad, device)
    out_pad = w.run(
        query=batch_pad["q"],
        kv_cache=batch_pad["kv"],
        q_scale=1.0,
        ckv_scale=1.0,
        kpe_scale=1.0,
    )
    out_ctg = w.run(
        query=batch_ctg["q"],
        kv_cache=batch_ctg["kv"],
        q_scale=1.0,
        ckv_scale=1.0,
        kpe_scale=1.0,
    )
    assert _mla_dec_fp8q_sm90_stats()["runs_dispatched"] == 2
    assert torch.equal(out_pad, out_ctg)
    ref = _reference(batch_pad)
    assert _matched_ratio(out_pad, ref) >= MATCHED


@pytest.mark.parametrize("as_4d", [False, True])
@pytest.mark.parametrize("kv_lens,ql", [([2983], 6), ([1500, 658, 760, 341, 863], 6)])
def test_zero_copy_adjacent_split_with_page_stride(kv_lens, ql, as_4d):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    page_stride = PAGE_BYTES + 1024
    batch = _make_workload(kv_lens, ql, page_stride, device, seed=7, as_4d=as_4d)
    kv = batch["kv"]
    ckv, kpe = kv[..., :CKV], kv[..., CKV:]
    w = _plan_wrapper(batch, device)
    out_split = w.run(
        query=(batch["q"][..., :CKV], batch["q"][..., CKV:]),
        kv_cache=(ckv, kpe),
        q_scale=1.0,
        ckv_scale=1.0,
        kpe_scale=1.0,
    )
    assert _mla_dec_fp8q_sm90_stats()["runs_dispatched"] == 1
    ref = _reference(batch)
    assert _matched_ratio(out_split, ref) >= MATCHED


def test_over_4gib_page_local_kv_buffer():
    """Physical page offsets > 4 GiB must work across MT<=2 (64-bit pointer math)
    and MT=3 (3D TMA with 40-bit global page stride)."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < 5 * (1 << 30):
        pytest.skip("Insufficient free VRAM for >4 GiB KV buffer test")

    # 170 pages * ~28.04 MiB = ~4.65 GiB; place active pages at 150..165 (>4.10 GiB).
    total_pages = 170
    page_stride = 28 * 1024 * 1024 + PAGE_BYTES
    assert page_stride % 16 == 0 and page_stride < (1 << 40)
    slab = torch.empty((total_pages, page_stride), dtype=torch.uint8, device=device)
    try:
        kv = (
            slab[:, :PAGE_BYTES].view(torch.float8_e4m3fn).view(total_pages, PAGE, DIMQ)
        )
        g = torch.Generator(device=device)
        g.manual_seed(42)

        active_pages = list(range(150, 166))
        assert active_pages[0] * page_stride > (1 << 32)
        kv[active_pages] = (
            torch.randn((len(active_pages), PAGE, DIMQ), generator=g, device=device)
            * 0.5
        ).to(torch.float8_e4m3fn)

        for ql, kv_lens in [
            (1, [512]),  # mla_kernel<1>
            (4, [256, 256]),  # mla_kernel<2>
            (6, [512]),  # mla_kernel_tmaproducer
            (6, [128, 128, 128, 128, 128]),  # mla_kernel_dual
        ]:
            B = len(kv_lens)
            pprs = [(k + PAGE - 1) // PAGE for k in kv_lens]
            indptr = [0]
            indices = []
            bt = torch.zeros((B, max(pprs)), dtype=torch.int32, device=device)
            cur = 0
            for i, ppr in enumerate(pprs):
                pages = active_pages[cur : cur + ppr]
                bt[i, :ppr] = torch.tensor(pages, dtype=torch.int32, device=device)
                indices.extend(pages)
                indptr.append(indptr[-1] + ppr)
                cur += ppr
            q = (torch.randn((B * ql, NH, DIMQ), generator=g, device=device) * 0.5).to(
                torch.float8_e4m3fn
            )
            batch = dict(
                q=q,
                kv=kv,
                qo_indptr=torch.arange(
                    0, (B + 1) * ql, ql, dtype=torch.int32, device=device
                ),
                kv_indptr=torch.tensor(indptr, dtype=torch.int32, device=device),
                kv_indices=torch.tensor(indices, dtype=torch.int32, device=device),
                kv_len_arr=torch.tensor(kv_lens, dtype=torch.int32, device=device),
                block_table=bt,
            )
            w = _plan_wrapper(batch, device)
            out = w.run(
                query=q,
                kv_cache=kv,
                q_scale=1.0,
                ckv_scale=1.0,
                kpe_scale=1.0,
            )
            ref = _reference(batch)
            assert _matched_ratio(out, ref) >= MATCHED
    finally:
        del slab
        gc.collect()
        torch.cuda.empty_cache()


def test_cuda_graph_capture_replan_replay_with_page_stride():
    _sm90_or_skip()
    device = torch.device("cuda:0")
    page_stride = PAGE_BYTES + 512
    total_pages = 32
    kv_lens_1 = [500, 600]
    batch = _make_workload(
        kv_lens_1, 6, page_stride, device, seed=19, total_pages=total_pages
    )
    w = _plan_wrapper(batch, device, use_cuda_graph=True)
    out = torch.empty((2 * 6, NH, CKV), dtype=torch.bfloat16, device=device)

    # Eager warmup before capture
    w.run(
        query=batch["q"],
        kv_cache=batch["kv"],
        q_scale=1.0,
        ckv_scale=1.0,
        kpe_scale=1.0,
        out=out,
    )
    ref1 = _reference(batch)
    assert _matched_ratio(out, ref1) >= MATCHED

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        w.run(
            query=batch["q"],
            kv_cache=batch["kv"],
            q_scale=1.0,
            ckv_scale=1.0,
            kpe_scale=1.0,
            out=out,
        )
    out.zero_()
    graph.replay()
    assert _matched_ratio(out, ref1) >= MATCHED

    # Replan with different page IDs and lengths (same B, ql, pps=10 geometry)
    kv_lens_2 = [620, 450]
    bt2 = torch.zeros_like(batch["block_table"])
    bt2[0, :10] = torch.arange(10, 20, dtype=torch.int32, device=device)
    bt2[1, :8] = torch.arange(20, 28, dtype=torch.int32, device=device)
    indptr2 = torch.tensor([0, 10, 18], dtype=torch.int32, device=device)
    indices2 = torch.cat([bt2[0, :10], bt2[1, :8]])
    kv_len_arr2 = torch.tensor(kv_lens_2, dtype=torch.int32, device=device)
    w.plan(
        metadata=MLAPlanMetadata.csr(
            qo_indptr=batch["qo_indptr"],
            kv_indptr=indptr2,
            kv_indices=indices2,
            kv_len_arr=kv_len_arr2,
        ),
        num_heads=NH,
        head_dim_ckv=CKV,
        head_dim_kpe=KPE,
        page_size=PAGE,
        causal=True,
        sm_scale=SM_SCALE,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
    )
    batch2 = dict(batch, block_table=bt2, kv_len_arr=kv_len_arr2)
    out.zero_()
    graph.replay()
    ref2 = _reference(batch2)
    assert _matched_ratio(out, ref2) >= MATCHED
    assert _mla_dec_fp8q_sm90_stats()["replans_refreshed_captured"] == 1


@pytest.mark.parametrize(
    "kv_lens",
    [
        [1024],  # mla_kernel_tmaproducer
        [512, 512, 512, 512, 512],  # mla_kernel_dual
    ],
)
def test_same_pointer_page_stride_change_invalidates_tmap_cache(kv_lens):
    """Two KV views sharing the exact same base pointer and total_pages but with
    different page_strides must re-encode the cached TMA descriptor."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    pprs = [(k + PAGE - 1) // PAGE for k in kv_lens]
    total_pages = sum(pprs)
    stride_a = PAGE_BYTES
    stride_b = PAGE_BYTES + 2048

    # Raw flat buffer large enough for total_pages * stride_b
    raw = torch.empty(total_pages * stride_b, dtype=torch.uint8, device=device)
    raw.fill_(0x7F)

    kv_a = (
        raw[: total_pages * stride_a]
        .view(total_pages, stride_a)[:, :PAGE_BYTES]
        .view(torch.float8_e4m3fn)
        .view(total_pages, PAGE, DIMQ)
    )
    g = torch.Generator(device=device)
    g.manual_seed(99)
    data_a = (
        torch.randn((total_pages, PAGE, DIMQ), generator=g, device=device) * 0.5
    ).to(torch.float8_e4m3fn)
    kv_a.copy_(data_a)

    batch_a = _make_workload(kv_lens, 6, stride_a, device, seed=123)
    batch_a["kv"] = kv_a
    w = _plan_wrapper(batch_a, device)
    out_a = w.run(
        query=batch_a["q"],
        kv_cache=kv_a,
        q_scale=1.0,
        ckv_scale=1.0,
        kpe_scale=1.0,
    )
    ref_a = _reference(batch_a)
    assert _matched_ratio(out_a, ref_a) >= MATCHED

    # Now build kv_b at the SAME base pointer and SAME total_pages, different page_stride!
    kv_b = (
        raw[: total_pages * stride_b]
        .view(total_pages, stride_b)[:, :PAGE_BYTES]
        .view(torch.float8_e4m3fn)
        .view(total_pages, PAGE, DIMQ)
    )
    assert kv_b.data_ptr() == kv_a.data_ptr()
    assert kv_b.shape == kv_a.shape
    data_b = (
        torch.randn((total_pages, PAGE, DIMQ), generator=g, device=device) * 0.5
    ).to(torch.float8_e4m3fn)
    kv_b.copy_(data_b)

    batch_b = dict(batch_a, kv=kv_b)
    out_b = w.run(
        query=batch_b["q"],
        kv_cache=kv_b,
        q_scale=1.0,
        ckv_scale=1.0,
        kpe_scale=1.0,
    )
    ref_b = _reference(batch_b)
    assert _matched_ratio(out_b, ref_b) >= MATCHED
    assert not torch.equal(out_a, out_b)


@pytest.mark.parametrize("bad_pad", [1, 8])
def test_non_16b_aligned_page_stride_fails_closed(bad_pad):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    bad_stride = PAGE_BYTES + bad_pad

    # Single-page: auto falls back cleanly to dequant+stock and produces valid output;
    # specialized raises RuntimeError.
    batch1 = _make_workload([64], 6, bad_stride, device, seed=5, total_pages=1)
    w_auto = _plan_wrapper(batch1, device, fp8q_backend="auto")
    out_auto = w_auto.run(
        query=batch1["q"],
        kv_cache=batch1["kv"],
        q_scale=1.0,
        ckv_scale=1.0,
        kpe_scale=1.0,
    )
    stats = _mla_dec_fp8q_sm90_stats()
    assert stats["runs_dispatched"] == 0
    assert stats["runs_ineligible"] == 1
    assert stats["runs_dequant_fallback"] == 1
    assert _matched_ratio(out_auto, _reference(batch1)) >= MATCHED

    w_spec = _plan_wrapper(batch1, device, fp8q_backend="specialized")
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        w_spec.run(
            query=batch1["q"],
            kv_cache=batch1["kv"],
            q_scale=1.0,
            ckv_scale=1.0,
            kpe_scale=1.0,
        )

    # Multi-page: specialized raises RuntimeError; auto falls back and wrapper refuses
    # misaligned KV strides before launching FA3.
    batch2 = _make_workload([128], 6, bad_stride, device, seed=6, total_pages=2)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        w_spec.run(
            query=batch2["q"],
            kv_cache=batch2["kv"],
            q_scale=1.0,
            ckv_scale=1.0,
            kpe_scale=1.0,
        )
    w_auto2 = _plan_wrapper(batch2, device, fp8q_backend="auto")
    _reset_mla_dec_fp8q_sm90_stats()
    with pytest.raises(ValueError, match="16-byte aligned"):
        w_auto2.run(
            query=batch2["q"],
            kv_cache=batch2["kv"],
            q_scale=1.0,
            ckv_scale=1.0,
            kpe_scale=1.0,
        )
    stats2 = _mla_dec_fp8q_sm90_stats()
    assert stats2["runs_dispatched"] == 0
    assert stats2["runs_dequant_fallback"] == 1


def test_tma_40bit_stride_bound_fails_closed():
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_workload([64], 6, PAGE_BYTES, device, seed=8, total_pages=1)
    # 1-page as_strided view with stride(0) == (1 << 40) touches only page 0 (in bounds).
    kv_huge = batch["kv"].as_strided((1, PAGE, DIMQ), (1 << 40, DIMQ, 1))
    w_spec = _plan_wrapper(batch, device, fp8q_backend="specialized")
    with pytest.raises(RuntimeError, match="40-bit TMA limit"):
        w_spec.run(
            query=batch["q"],
            kv_cache=kv_huge,
            q_scale=1.0,
            ckv_scale=1.0,
            kpe_scale=1.0,
        )
    w_auto = _plan_wrapper(batch, device, fp8q_backend="auto")
    out = w_auto.run(
        query=batch["q"],
        kv_cache=kv_huge,
        q_scale=1.0,
        ckv_scale=1.0,
        kpe_scale=1.0,
    )
    assert _mla_dec_fp8q_sm90_stats()["runs_dispatched"] == 0
    assert _matched_ratio(out, _reference(batch)) >= MATCHED


def test_repair_split_with_padded_page_stride():
    """Splits >= 3 pages can overflow the packed-FP16 PV accumulator on a
    3-to-1 same-sign run (192 * 448 = 86016 > 65504) and trigger
    repair_split(). Assert the split planner reaches >= 4 pages/split and
    recomputes accurately in FP32 (mean ~224 instead of saturated 448 or NaN)
    while honoring padded page_stride."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    sm = torch.cuda.get_device_properties(device).multi_processor_count
    pages = 4 * sm
    pps_split = (((pages + sm - 1) // sm) + 1) & ~1
    assert pps_split >= 4, (
        f"expected >= 3 pages/split to arm REPAIR_CHECK, got {pps_split}"
    )
    page_stride = PAGE_BYTES + 1024
    kv_lens = [pages * PAGE]
    batch = _make_workload(kv_lens, 6, page_stride, device, seed=31)
    batch["q"].zero_()
    # 3 pages of +448 followed by 1 page of -448 per 4-page split: FP16 WGMMA
    # saturates to +inf after 3 pages (~86k), whereas FP32 repair_split recovers
    # the exact balanced average of ~224.
    sign = torch.where((torch.arange(pages, device=device) % 4) < 3, 448.0, -448.0)
    batch["kv"][..., :CKV] = (
        sign.view(pages, 1, 1).expand_as(batch["kv"][..., :CKV]).to(torch.float8_e4m3fn)
    )
    batch["kv"][..., CKV:].fill_(0.0)
    ref = _reference(batch)
    w = _plan_wrapper(batch, device, fp8q_backend="specialized")
    out = w.run(
        query=batch["q"],
        kv_cache=batch["kv"],
        q_scale=1.0,
        ckv_scale=1.0,
        kpe_scale=1.0,
    )
    assert _mla_dec_fp8q_sm90_stats()["runs_dispatched"] == 1
    assert torch.isfinite(out).all()
    assert out.float().mean().item() < 300.0
    assert _matched_ratio(out, ref) >= MATCHED
