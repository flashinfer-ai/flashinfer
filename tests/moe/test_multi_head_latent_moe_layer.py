# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Blackwell (SM100/SM103) E2E Multi-Head Latent MoE Layer outer, norm, and dense kernels."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from flashinfer.fused_moe.multi_head_latent_moe import compute_modality_runs


def _is_blackwell() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() in ((10, 0), (10, 3))


def _rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> float:
    a = actual.float()
    r = ref.float()
    return float((a - r).norm() / r.norm().clamp_min(1e-12))


def _ref_swiglu7(
    up: torch.Tensor, alpha: float = 1.702, limit: float = 7.0
) -> torch.Tensor:
    g, u = up.float().chunk(2, dim=-1)
    g = g.clamp(max=limit)
    u = u.clamp(-limit, limit) + 1.0
    return (g * torch.sigmoid(alpha * g) * u).bfloat16()


def test_compute_modality_runs_cpu():
    from flashinfer.fused_moe.multi_head_latent_moe._layer import (
        _validate_modality_runs,
    )

    ids = torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.int64)
    runs = compute_modality_runs(ids)
    assert runs == [(0, 3, 0), (3, 2, 1), (5, 1, 2)]
    assert _validate_modality_runs(runs, 6) == runs
    assert compute_modality_runs(torch.empty(0, dtype=torch.int64)) == []
    with pytest.raises(ValueError):
        compute_modality_runs(torch.zeros((2, 2), dtype=torch.int64))
    with pytest.raises(ValueError):
        _validate_modality_runs([], 6)
    with pytest.raises(ValueError):
        _validate_modality_runs([(0, 2, 0), (3, 3, 1)], 6)  # gap
    with pytest.raises(ValueError):
        _validate_modality_runs([(0, 4, 0), (3, 3, 1)], 6)  # overlap
    with pytest.raises(ValueError):
        _validate_modality_runs([(0, 6, 3)], 6)  # invalid modality id
    with pytest.raises(ValueError):
        _validate_modality_runs([(0, 5, 0)], 6)  # incomplete partition
    with pytest.raises(TypeError):
        _validate_modality_runs([(0, True, 0)], 1)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        _validate_modality_runs([torch.tensor([0, 1, 0])], 1)  # type: ignore[list-item]


def test_validate_inputs_asymmetric_collective_cpu(monkeypatch: pytest.MonkeyPatch):
    """Verify validate_inputs always reaches all_gather_into_tensor on local/peer errors."""
    import torch.distributed as dist

    from flashinfer.fused_moe.multi_head_latent_moe._layer import (
        MultiHeadLatentMoELayer,
    )

    layer = object.__new__(MultiHeadLatentMoELayer)
    layer.device = torch.device("cpu")
    layer.world_size = 4
    layer.max_local_rows = 64
    layer.group = object()  # type: ignore[assignment]

    # Case 1: local non-tensor input (x=None) still participates in collective before raising
    called = []

    def _fake_gather_local_err(out: torch.Tensor, inp: torch.Tensor, group=None):
        called.append(int(inp.item()))
        out.copy_(torch.tensor([int(inp.item()), 16, 16, 16], dtype=torch.int64))

    monkeypatch.setattr(dist, "all_gather_into_tensor", _fake_gather_local_err)
    with pytest.raises(TypeError):
        layer.validate_inputs(None, None, [])  # type: ignore[arg-type]
    assert called == [-1]

    # Case 2: peer supplies unequal row count -> raises ValueError on this rank too
    called.clear()
    monkeypatch.setattr(
        layer,
        "_check_forward_args",
        lambda x, ids, runs: (16, [(0, 16, 0)]),
    )

    def _fake_gather_mismatch(out: torch.Tensor, inp: torch.Tensor, group=None):
        called.append(int(inp.item()))
        out.copy_(torch.tensor([16, 16, 32, 16], dtype=torch.int64))

    monkeypatch.setattr(dist, "all_gather_into_tensor", _fake_gather_mismatch)
    ids = torch.zeros(16, dtype=torch.int64)
    with pytest.raises(ValueError, match="equal local row counts"):
        layer.validate_inputs(torch.empty(0), ids, [(0, 16, 0)])
    assert called == [16]

    # Case 3: peer failed locally (-1) while this rank is valid -> raises ValueError
    def _fake_gather_peer_invalid(out: torch.Tensor, inp: torch.Tensor, group=None):
        out.copy_(torch.tensor([16, -1, 16, 16], dtype=torch.int64))

    monkeypatch.setattr(dist, "all_gather_into_tensor", _fake_gather_peer_invalid)
    with pytest.raises(ValueError, match="One or more ranks supplied invalid"):
        layer.validate_inputs(torch.empty(0), ids, [(0, 16, 0)])


@pytest.mark.skipif(not _is_blackwell(), reason="Requires Blackwell SM100/SM103 GPU")
@pytest.mark.parametrize("peers", [4, 8])
@pytest.mark.parametrize("rows", [17, 257, 3162])
def test_fused_split_pack_and_unpack_merge(peers: int, rows: int):
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._fused_outer import (
        fused_merge_add_three,
        fused_split_pack,
        fused_unpack_merge,
        make_counter,
    )
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._p2p_exchange import (
        add_three,
        transpose_heads,
    )

    torch.manual_seed(42)
    width = 8192 // peers
    x = torch.randn((rows, 6144), device="cuda", dtype=torch.bfloat16) * (6144**-0.5)
    w_split = torch.randn((8192, 6144), device="cuda", dtype=torch.bfloat16) * (
        6144**-0.5
    )
    w_merge = torch.randn((6144, 8192), device="cuda", dtype=torch.bfloat16) * (
        8192**-0.5
    )
    shared = torch.randn((rows, 6144), device="cuda", dtype=torch.bfloat16) * 0.1
    specific = torch.randn((rows, 6144), device="cuda", dtype=torch.bfloat16) * 0.1

    cnt_sp = make_counter()
    send = fused_split_pack(x, w_split, peers, counter=cnt_sp)
    ref_proj = F.linear(x, w_split).view(rows, peers, width)
    ref_send = transpose_heads(ref_proj, inverse=False)
    assert torch.isfinite(send).all()
    assert _rel_l2(send, ref_send) < 2e-3
    assert torch.equal(
        send.view(torch.int16),
        fused_split_pack(x, w_split, peers, counter=cnt_sp).view(torch.int16),
    )

    # Unpack + merge + 3-way residual sum (auto + explicit N192 + explicit 256x256 + 1-CTA)
    cnt_um = make_counter()
    ref_unpacked = transpose_heads(send, inverse=True).view(rows, 8192)
    ref_merged = F.linear(ref_unpacked, w_merge)
    ref_out = add_three(ref_merged, shared, specific)
    assert torch.equal(
        ref_out.view(torch.int16),
        (ref_merged + (shared + specific)).view(torch.int16),
    )

    for kw in (
        {},
        {"use_1cta": False, "use_n192": False},
        {"use_1cta": False, "use_n192": True},
        {"use_1cta": True, "use_n192": False},
    ):
        out = fused_unpack_merge(send, w_merge, shared, specific, counter=cnt_um, **kw)
        assert torch.isfinite(out).all()
        assert _rel_l2(out, ref_out) < 2e-3

    out_m2d = fused_merge_add_three(
        ref_unpacked, w_merge, shared, specific, counter=cnt_um
    )
    assert _rel_l2(out_m2d, ref_out) < 2e-3


@pytest.mark.skipif(not _is_blackwell(), reason="Requires Blackwell SM100/SM103 GPU")
@pytest.mark.parametrize("peers,rows", [(8, 257), (8, 3162), (4, 6324), (4, 12288)])
def test_fused_norm_split_pack_tiers_and_graph_replay(peers: int, rows: int):
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._fused_outer import (
        fused_split_pack,
        make_counter,
    )
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._norm_split_pack import (
        fused_norm_split_pack,
        make_norm_split_state,
        modality_rmsnorm,
    )

    torch.manual_seed(7)
    x = torch.randn((rows, 6144), device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros(rows, device="cuda", dtype=torch.int64)
    if rows >= 200:
        ids[-180:-25] = 1
        ids[-25:] = 2
    runs = compute_modality_runs(ids)
    w_norm = torch.randn((3, 6144), device="cuda", dtype=torch.float32) * 0.1 + 1.0
    w_split = torch.randn((8192, 6144), device="cuda", dtype=torch.bfloat16) * (
        6144**-0.5
    )

    state = make_norm_split_state(rows)
    normed, send = fused_norm_split_pack(x, ids, w_norm, w_split, peers, state=state)
    ref_normed = modality_rmsnorm(x, w_norm, runs)
    ref_send = fused_split_pack(ref_normed, w_split, peers, counter=make_counter())
    assert torch.isfinite(normed).all() and torch.isfinite(send).all()
    assert _rel_l2(normed, ref_normed) < 1e-3
    assert _rel_l2(send, ref_send) < 2e-3

    # CUDA Graph replay with mutated inputs verifies self-resetting state buffer
    x_buf = x.clone()
    norm_buf = torch.empty_like(x_buf)
    send_buf = x_buf.new_empty((peers, rows, 8192 // peers))
    for _ in range(2):
        fused_norm_split_pack(
            x_buf,
            ids,
            w_norm,
            w_split,
            peers,
            state=state,
            normed=norm_buf,
            send=send_buf,
        )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_norm_split_pack(
            x_buf,
            ids,
            w_norm,
            w_split,
            peers,
            state=state,
            normed=norm_buf,
            send=send_buf,
        )
    x_buf.copy_(torch.randn_like(x_buf))
    g.replay()
    torch.cuda.synchronize()
    eager_n, eager_s = fused_norm_split_pack(
        x_buf, ids, w_norm, w_split, peers, state=state
    )
    assert torch.equal(norm_buf.view(torch.int16), eager_n.view(torch.int16))
    assert torch.equal(send_buf.view(torch.int16), eager_s.view(torch.int16))


@pytest.mark.skipif(not _is_blackwell(), reason="Requires Blackwell SM100/SM103 GPU")
@pytest.mark.parametrize("rows", [300, 3162])
def test_dense_mlp_native_tanh_and_multimod(rows: int):
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._dense_mlp import (
        add_two,
        fast_specific_mlp,
        fast_swiglu7,
        fused_down_proj,
        fused_gate_up_swiglu7,
        make_counter,
    )

    torch.manual_seed(13)
    x = torch.randn((rows, 6144), device="cuda", dtype=torch.bfloat16) * 0.5
    w_up = torch.randn((4096, 6144), device="cuda", dtype=torch.bfloat16) * (6144**-0.5)
    w_dn = torch.randn((6144, 2048), device="cuda", dtype=torch.bfloat16) * (2048**-0.5)

    # 1) Standalone fast_swiglu7
    up_ref = F.linear(x, w_up)
    act_ref = _ref_swiglu7(up_ref)
    act_fast = fast_swiglu7(up_ref)
    assert _rel_l2(act_fast, act_ref) < 3e-3

    # 2) FusedGateUpSwiGLU7 + FusedDownAdd (stages=6 co-shared & coherent in-place residual)
    cnt0, cnt1 = make_counter(), make_counter()
    act_fused = fused_gate_up_swiglu7(x, w_up, counter=cnt0)
    assert _rel_l2(act_fused, act_ref) < 4e-3
    assert torch.equal(
        act_fused.view(torch.int16),
        fused_gate_up_swiglu7(x, w_up, counter=cnt0).view(torch.int16),
    )

    res = torch.randn((rows, 6144), device="cuda", dtype=torch.bfloat16) * 0.1
    out_dn = fused_down_proj(
        act_fused, w_dn, counter=cnt1, stages=6, epi_wgs=1, group_n=24
    )
    ref_dn = F.linear(act_fused, w_dn)
    assert _rel_l2(out_dn, ref_dn) < 2e-3

    res_inplace = res.clone()
    fused_down_proj(
        act_fused, w_dn, counter=cnt1, residual=res_inplace, out=res_inplace, stages=7
    )
    assert _rel_l2(res_inplace, add_two(res, ref_dn)) < 2e-3

    # 3) MultiMod fast_specific_mlp (3 modalities: Video + Audio + Text)
    w_up_3d = torch.randn((3, 4096, 6144), device="cuda", dtype=torch.bfloat16) * (
        6144**-0.5
    )
    w_dn_3d = torch.randn((3, 6144, 2048), device="cuda", dtype=torch.bfloat16) * (
        2048**-0.5
    )
    c_text = 27
    c_audio = 180 if rows >= 500 else 40
    c_video = rows - c_audio - c_text
    runs = [(0, c_video, 0), (c_video, c_audio, 1), (c_video + c_audio, c_text, 2)]

    aux = torch.cuda.Stream()
    c_u, c_d, c_au, c_ad = (make_counter() for _ in range(4))
    out_mm = fast_specific_mlp(
        w_up_3d,
        w_dn_3d,
        x,
        runs,
        cnt_up=c_u,
        cnt_dn=c_d,
        cnt_aux_up=c_au,
        cnt_aux_dn=c_ad,
        aux_stream=aux,
    )
    ref_mm = torch.empty_like(out_mm)
    for s, c, m in runs:
        u = F.linear(x.narrow(0, s, c), w_up_3d[m])
        ref_mm.narrow(0, s, c).copy_(F.linear(_ref_swiglu7(u), w_dn_3d[m]))
    assert torch.isfinite(out_mm).all()
    assert _rel_l2(out_mm, ref_mm) < 4e-3
    assert torch.equal(
        out_mm.view(torch.int16),
        fast_specific_mlp(
            w_up_3d,
            w_dn_3d,
            x,
            runs,
            cnt_up=c_u,
            cnt_dn=c_d,
            cnt_aux_up=c_au,
            cnt_aux_dn=c_ad,
            aux_stream=aux,
        ).view(torch.int16),
    )


@pytest.mark.skipif(not _is_blackwell(), reason="Requires Blackwell SM100/SM103 GPU")
def test_dense_swiglu7_nan_propagation():
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._dense_mlp import (
        fast_swiglu7,
        fused_gate_up_swiglu7,
        make_counter,
    )

    up_nan = torch.zeros((4, 4096), device="cuda", dtype=torch.bfloat16)
    up_nan[0, 0] = float("nan")  # gate NaN
    up_nan[1, 2048] = float("nan")  # up NaN
    out_sw = fast_swiglu7(up_nan)
    assert torch.isnan(out_sw[0, 0])
    assert torch.isnan(out_sw[1, 0])

    x_nan = torch.zeros((256, 6144), device="cuda", dtype=torch.bfloat16)
    x_nan[0, 0] = float("nan")
    w_up = torch.ones((4096, 6144), device="cuda", dtype=torch.bfloat16) * 0.01
    out_gu = fused_gate_up_swiglu7(x_nan, w_up, counter=make_counter())
    assert torch.isnan(out_gu[0]).all()


@pytest.mark.skipif(not _is_blackwell(), reason="Requires Blackwell SM100/SM103 GPU")
def test_fused_unpack_merge_a_evict_first_parity_and_guards():
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._fused_outer import (
        _resolve_unpack_a_evict_first,
        fused_unpack_merge,
        make_counter,
    )

    # Verify exact policy selection at 4096/4097 boundary and explicit overrides.
    assert (
        _resolve_unpack_a_evict_first(64, use_n192=False, a_evict_first=None) is False
    )
    assert (
        _resolve_unpack_a_evict_first(4096, use_n192=False, a_evict_first=None) is False
    )
    assert (
        _resolve_unpack_a_evict_first(4097, use_n192=False, a_evict_first=None) is True
    )
    assert _resolve_unpack_a_evict_first(64, use_n192=True, a_evict_first=None) is True
    assert (
        _resolve_unpack_a_evict_first(4096, use_n192=True, a_evict_first=False) is False
    )
    assert _resolve_unpack_a_evict_first(64, use_n192=False, a_evict_first=True) is True

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(777)
    w_merge = torch.randn(
        (6144, 8192), dtype=torch.bfloat16, device=device, generator=rng
    ).mul_(8192**-0.5)
    cnt = make_counter(device)
    recv_small = torch.randn(
        (8, 64, 1024), dtype=torch.bfloat16, device=device, generator=rng
    )
    with pytest.raises(ValueError, match="a_evict_first"):
        fused_unpack_merge(recv_small, w_merge, a_evict_first="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="a_evict_first"):
        fused_unpack_merge(recv_small, w_merge, a_evict_first=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="a_evict_first"):
        fused_unpack_merge(recv_small, w_merge, use_1cta=True, a_evict_first=True)

    for rows_ef in (64, 4096, 4097):
        recv_ef = torch.randn(
            (8, rows_ef, 1024), dtype=torch.bfloat16, device=device, generator=rng
        )
        sh_ef = torch.randn(
            (rows_ef, 6144), dtype=torch.bfloat16, device=device, generator=rng
        )
        sp_ef = torch.randn(
            (rows_ef, 6144), dtype=torch.bfloat16, device=device, generator=rng
        )
        for use_n192_flag in (False, True):
            o_norm = fused_unpack_merge(
                recv_ef,
                w_merge,
                sh_ef,
                sp_ef,
                counter=cnt,
                use_1cta=False,
                use_n192=use_n192_flag,
                a_evict_first=False,
            )
            torch.cuda.synchronize()
            assert torch.equal(cnt, torch.zeros_like(cnt))
            o_ef = fused_unpack_merge(
                recv_ef,
                w_merge,
                sh_ef,
                sp_ef,
                counter=cnt,
                use_1cta=False,
                use_n192=use_n192_flag,
                a_evict_first=True,
            )
            torch.cuda.synchronize()
            assert torch.equal(cnt, torch.zeros_like(cnt))
            o_auto = fused_unpack_merge(
                recv_ef,
                w_merge,
                sh_ef,
                sp_ef,
                counter=cnt,
                use_1cta=False,
                use_n192=use_n192_flag,
            )
            torch.cuda.synchronize()
            assert torch.equal(cnt, torch.zeros_like(cnt))
            assert torch.equal(o_norm.view(torch.int16), o_ef.view(torch.int16))
            assert torch.equal(o_norm.view(torch.int16), o_auto.view(torch.int16))


def test_mxfp8_gather4_adaptive_policy_and_sm103_parity():
    from flashinfer.fused_moe.multi_head_latent_moe import _plan_cute
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused import (
        _resolve_mxfp8_qg4_warps,
    )
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._dispatch import (
        fast_scan,
    )
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._mxfp8_gather4 import (
        _QG4_X_EF_MAX_ROWS,
        _resolve_mxfp8_qg4_rpw,
        fast_quantize_gather4_mxfp8,
    )

    # Verify exact adaptive policy boundaries across 200_000 / 200_001 and co_resident modes.
    assert _QG4_X_EF_MAX_ROWS == 200_000
    for n_rows, exp_w4, exp_w8 in (
        (1, 1, 1),
        (2, 2, 1),
        (131, 2, 1),
        (200_000, 2, 1),
        (200_001, 2, 2),
    ):
        assert _resolve_mxfp8_qg4_rpw(4, n_rows) == exp_w4
        assert _resolve_mxfp8_qg4_rpw(8, n_rows) == exp_w8
    for co_res, heads_c, n_rows, exp_w in (
        (False, 2, 50_592, 4),
        (False, 4, 200_001, 4),
        (True, 2, 50_592, 4),
        (True, 2, 200_000, 4),
        (True, 2, 200_001, 8),
        (True, 4, 101_184, 8),
        (True, 4, 200_001, 8),
        (True, 1, 10_000, 8),
    ):
        assert _resolve_mxfp8_qg4_warps(co_res, heads_c, n_rows) == exp_w

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        return

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(909)
    dim, experts, top_k = 512, 256, 8
    for tokens, heads in ((128, 2), (131, 1)):
        n_rows = tokens * heads
        flat_x = torch.randn(
            (n_rows, dim), dtype=torch.bfloat16, device=device, generator=rng
        )
        idx = torch.randint(
            0,
            experts,
            (n_rows, top_k),
            dtype=torch.int32,
            device=device,
            generator=rng,
        )
        counts = torch.zeros(heads * experts, dtype=torch.int32, device=device)
        ranks = torch.empty_like(idx)
        idx_h = idx.view(tokens, heads, top_k).cpu()
        rk_h = torch.empty_like(idx_h)
        for h_i in range(heads):
            seen = [0] * experts
            for t_i in range(tokens):
                for k_i in range(top_k):
                    e = int(idx_h[t_i, h_i, k_i])
                    rk_h[t_i, h_i, k_i] = seen[e]
                    seen[e] += 1
            counts[h_i * experts : (h_i + 1) * experts] = torch.tensor(
                seen, dtype=torch.int32, device=device
            )
        ranks.copy_(rk_h.view_as(ranks).to(device))
        offs = torch.empty_like(counts)
        ends = torch.empty_like(counts)
        fast_scan(counts, offs, ends)
        cap = _plan_cute.max_sorted_rows(n_rows * top_k, heads * experts, 128)

        def _run(warps: int, rpw: int | None):
            pos = torch.empty(n_rows * top_k, dtype=torch.int32, device=device)
            src = torch.zeros(cap, dtype=torch.int32, device=device)
            q_src = torch.empty((n_rows, dim), dtype=torch.uint8, device=device)
            q_sf = torch.empty((n_rows, dim // 32), dtype=torch.uint8, device=device)
            fast_quantize_gather4_mxfp8(
                flat_x,
                idx.view(-1),
                ranks.view(-1),
                offs,
                pos,
                src,
                q_src,
                q_sf,
                heads=heads,
                warps=warps,
                rows_per_warp=rpw,
            )
            torch.cuda.synchronize()
            return pos, src, q_src, q_sf

        ref = _run(4, 1)
        for w, rpw in ((4, 2), (8, 1), (8, 2), (8, None)):
            cand = _run(w, rpw)
            for a, b in zip(ref, cand, strict=True):
                assert torch.equal(a, b)


def test_fused_unpack_merge_v5_policy_peel_and_gn12():
    """Verify N192-over-1CTA priority, N256 small-T group_n=12 policy, and N192 peel bit-exactness."""
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._fused_outer import (
        _compile_unpack_merge_n192,
        _grid_ctas,
        _resolve_unpack_n256_group_n,
        _resolve_unpack_variant,
        fused_unpack_merge,
        make_counter,
    )

    # On 152-SM rows=3162, auto prefers 2-CTA n192 over 1cta; use_n192=False falls back to 1cta.
    assert (
        _resolve_unpack_variant(3162, 6144, 152, use_1cta=None, use_n192=None) == "n192"
    )
    assert (
        _resolve_unpack_variant(3162, 6144, 152, use_1cta=None, use_n192=False)
        == "1cta"
    )
    assert (
        _resolve_unpack_variant(3162, 6144, 152, use_1cta=True, use_n192=None) == "1cta"
    )
    assert (
        _resolve_unpack_variant(3162, 6144, 152, use_1cta=False, use_n192=False)
        == "n256"
    )
    # Small-T N256 group_n=12 boundary at rows=16384/16385 and a_evict_first gating.
    assert (
        _resolve_unpack_n256_group_n(6324, 6144, a_evict_first=True, group_n=None) == 12
    )
    assert (
        _resolve_unpack_n256_group_n(16384, 6144, a_evict_first=True, group_n=None)
        == 12
    )
    assert (
        _resolve_unpack_n256_group_n(16385, 6144, a_evict_first=True, group_n=None) == 8
    )
    assert (
        _resolve_unpack_n256_group_n(6324, 6144, a_evict_first=False, group_n=None) == 8
    )
    assert _resolve_unpack_n256_group_n(6324, 6144, a_evict_first=True, group_n=6) == 6

    if not _is_blackwell():
        return

    device = torch.device("cuda")
    arch = torch.cuda.get_device_capability(device)
    rng = torch.Generator(device=device).manual_seed(2026)
    w_merge = torch.randn(
        (6144, 8192), dtype=torch.bfloat16, device=device, generator=rng
    ).mul_(8192**-0.5)
    for peers, rows in ((8, 3162), (4, 6324), (8, 11725)):
        width = 8192 // peers
        recv = torch.randn(
            (peers, rows, width), dtype=torch.bfloat16, device=device, generator=rng
        )
        sh = torch.randn(
            (rows, 6144), dtype=torch.bfloat16, device=device, generator=rng
        )
        sp = torch.randn(
            (rows, 6144), dtype=torch.bfloat16, device=device, generator=rng
        )
        cnt = make_counter(device)
        got_auto = fused_unpack_merge(recv, w_merge, sh, sp, counter=cnt)
        got_n256 = fused_unpack_merge(
            recv, w_merge, sh, sp, counter=cnt, use_1cta=False, use_n192=False
        )
        torch.cuda.synchronize()
        assert torch.equal(cnt, torch.zeros_like(cnt))
        assert torch.equal(got_auto.view(torch.int16), got_n256.view(torch.int16))
        if rows <= 6324:
            m_tiles = (rows + 255) // 256
            gctas = _grid_ctas(device, m_tiles * 32)
            # Exercise every stage count 1..8 (including non-divisors 3, 5, 6, 7 of 128 K-tiles)
            # for both peel=False and peel=True to verify barrier slot/phase wraparound.
            for stg in (1, 2, 3, 4, 5, 6, 7, 8):
                for peel in (False, True):
                    out = torch.empty_like(got_auto)
                    _compile_unpack_merge_n192(
                        arch, peers, width, 6144, True, stg, 16, True, peel
                    )(
                        recv.view(-1),
                        w_merge.view(-1),
                        sh.view(-1),
                        sp.view(-1),
                        out.view(-1),
                        cnt,
                        rows,
                        gctas,
                    )
                    torch.cuda.synchronize()
                    assert torch.equal(cnt, torch.zeros_like(cnt))
                    assert torch.equal(
                        out.view(torch.int16), got_auto.view(torch.int16)
                    )
    # Explicitly overprovisioned grid (more clusters than total_units -> empty clusters with unit_idx == -1)
    # under peel=True and non-divisor stages=5 verifies clean termination and self-resetting counter.
    recv_tiny = torch.randn(
        (8, 17, 1024), dtype=torch.bfloat16, device=device, generator=rng
    )
    sh_tiny = torch.randn(
        (17, 6144), dtype=torch.bfloat16, device=device, generator=rng
    )
    sp_tiny = torch.randn(
        (17, 6144), dtype=torch.bfloat16, device=device, generator=rng
    )
    cnt_tiny = make_counter(device)
    ref_tiny = fused_unpack_merge(
        recv_tiny,
        w_merge,
        sh_tiny,
        sp_tiny,
        counter=cnt_tiny,
        use_1cta=False,
        use_n192=False,
    )
    out_over = torch.empty_like(ref_tiny)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    over_ctas = max((sms // 2) * 2, 68)  # strictly > 32 total_units * 2 = 64 CTAs
    _compile_unpack_merge_n192(arch, 8, 1024, 6144, True, 5, 16, True, True)(
        recv_tiny.view(-1),
        w_merge.view(-1),
        sh_tiny.view(-1),
        sp_tiny.view(-1),
        out_over.view(-1),
        cnt_tiny,
        17,
        over_ctas,
    )
    torch.cuda.synchronize()
    assert torch.equal(cnt_tiny, torch.zeros_like(cnt_tiny))
    assert torch.equal(out_over.view(torch.int16), ref_tiny.view(torch.int16))


def test_routed_scratch_prezero_guards_and_layer_behavior(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify _resolve_routed_scratch validation, zero-mutation on error, and behavioral prezero ordering."""
    from contextlib import nullcontext

    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused import (
        _resolve_routed_scratch,
        mxfp8_backend,
        nvfp4_backend,
    )
    from flashinfer.fused_moe.multi_head_latent_moe._layer import (
        MultiHeadLatentMoELayer,
    )

    dev = torch.device("cpu")
    cnt = torch.full((256,), 7, dtype=torch.int32, device=dev)
    ctr = torch.full((1,), 5, dtype=torch.int32, device=dev)
    pd = torch.zeros((2,), dtype=torch.int32, device=dev)

    # Validation failures must NOT mutate caller-owned buffers before raising.
    with pytest.raises(ValueError, match="must not alias"):
        _resolve_routed_scratch(dev, 256, cnt, ctr, False, peak_done=cnt[:2])
    assert int(cnt[0].item()) == 7 and int(ctr[0].item()) == 5

    with pytest.raises(ValueError, match="must not alias"):
        _resolve_routed_scratch(dev, 256, cnt, cnt[:1], False)
    assert int(cnt[0].item()) == 7

    with pytest.raises(ValueError, match="counter"):
        _resolve_routed_scratch(dev, 256, cnt, torch.zeros(2, dtype=torch.int32), False)
    assert int(cnt[0].item()) == 7

    with pytest.raises(TypeError, match="counts"):
        _resolve_routed_scratch(dev, 256, "bad", ctr, False)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="counter"):
        _resolve_routed_scratch(dev, 256, cnt, "bad", False)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="peak_done"):
        _resolve_routed_scratch(dev, 256, cnt, ctr, False, peak_done="bad")  # type: ignore[arg-type]

    # prezeroed=False zeros caller-owned buffers; prezeroed=True preserves caller-zeroed state.
    c_out, k_out = _resolve_routed_scratch(dev, 256, cnt, ctr, False, peak_done=pd)
    assert c_out is cnt and k_out is ctr
    assert int(cnt.abs().sum().item()) == 0 and int(ctr.abs().sum().item()) == 0

    cnt.fill_(9)
    ctr.fill_(3)
    c_out2, k_out2 = _resolve_routed_scratch(dev, 256, cnt, ctr, True, peak_done=pd)
    assert c_out2 is cnt and k_out2 is ctr
    assert int(cnt[0].item()) == 9 and int(ctr[0].item()) == 3

    with pytest.raises(ValueError, match="prezeroed must be a bool"):
        _resolve_routed_scratch(dev, 256, cnt, ctr, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prezeroed=True requires"):
        _resolve_routed_scratch(dev, 256, None, ctr, True)
    with pytest.raises(ValueError, match="prezeroed=True requires"):
        _resolve_routed_scratch(dev, 256, cnt, None, True)
    with pytest.raises(ValueError, match="counts"):
        _resolve_routed_scratch(
            dev, 256, torch.zeros(128, dtype=torch.int32), ctr, False
        )
    with pytest.raises(ValueError, match="peak_done"):
        _resolve_routed_scratch(
            dev, 256, cnt, ctr, False, peak_done=torch.zeros(3, dtype=torch.int32)[1:]
        )

    # Multi-stage counter range validation (SM103 NVFP4 BF16 combine overlap) preserves zero-mutation on error.
    ctr4 = torch.full((4,), 6, dtype=torch.int32, device=dev)
    c_m, k_m = _resolve_routed_scratch(
        dev, 256, cnt, ctr4, False, min_counters=1, max_counters=4
    )
    assert c_m is cnt and k_m is ctr4 and int(ctr4.abs().sum().item()) == 0
    cnt.fill_(13)
    with pytest.raises(ValueError, match="counter"):
        _resolve_routed_scratch(
            dev, 256, cnt, ctr, False, min_counters=2, max_counters=4
        )
    assert int(cnt[0].item()) == 13
    with pytest.raises(ValueError, match="counter"):
        _resolve_routed_scratch(
            dev,
            256,
            cnt,
            torch.zeros(5, dtype=torch.int32, device=dev),
            False,
            min_counters=2,
            max_counters=4,
        )
    assert int(cnt[0].item()) == 13
    _, k_alloc = _resolve_routed_scratch(
        dev, 256, None, None, False, min_counters=4, max_counters=4
    )
    assert k_alloc.shape == (4,) and int(k_alloc.abs().sum().item()) == 0
    ro_buf = torch.full((1024,), 31, dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="must not alias"):
        _resolve_routed_scratch(
            dev,
            256,
            cnt,
            ro_buf[:4],
            False,
            min_counters=2,
            max_counters=4,
            readonly_inputs=(("b1", ro_buf),),
        )
    assert int(cnt[0].item()) == 13 and int(ro_buf[0].item()) == 31
    with pytest.raises(ValueError, match="must not alias"):
        _resolve_routed_scratch(
            dev,
            256,
            ro_buf[:256],
            ctr4,
            False,
            min_counters=1,
            max_counters=4,
            readonly_inputs=(("b1", ro_buf),),
        )
    assert int(ro_buf[0].item()) == 31

    # Behavioral verification of _exchange_in hidden P2P prezero ordering:
    # _prezero_routed must run AFTER exchange_1d & _run_shared enqueue and BEFORE main.wait_stream(comm).
    events: list[str] = []

    class _FakeTensor:
        def __init__(self, name: str):
            self.name = name

        def record_stream(self, s):
            events.append(f"{self.name}.record_stream({s.name})")

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_stream(self, other):
            events.append(f"{self.name}.wait_stream({other.name})")

    comm_s = _FakeStream("comm")
    dense_s = _FakeStream("dense")
    main_s = _FakeStream("main")

    class _FakeP2P:
        comm_stream = comm_s

        def exchange_1d(self, _send):
            events.append("p2p.exchange_1d")
            return _FakeTensor("local")

    layer = object.__new__(MultiHeadLatentMoELayer)
    layer.overlap = True
    layer._dense_stream = dense_s  # type: ignore[assignment]
    layer.p2p = _FakeP2P()  # type: ignore[assignment]
    layer._routed_counts = torch.full((256,), 11, dtype=torch.int32, device=dev)
    layer._routed_counter = torch.full((4,), 22, dtype=torch.int32, device=dev)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: nullcontext())

    def _fake_run_shared(_normed):
        events.append("run_shared")
        return _FakeTensor("shared")

    monkeypatch.setattr(layer, "_run_shared", _fake_run_shared)

    def _tracked_prezero():
        events.append("prezero_routed")
        MultiHeadLatentMoELayer._prezero_routed(layer)

    layer._exchange_in(
        _FakeTensor("send"),  # type: ignore[arg-type]
        _FakeTensor("normed"),  # type: ignore[arg-type]
        main_s,  # type: ignore[arg-type]
        pre_wait_fn=_tracked_prezero,
    )
    assert events.index("p2p.exchange_1d") < events.index("prezero_routed")
    assert events.index("run_shared") < events.index("prezero_routed")
    assert events.index("prezero_routed") < events.index("main.wait_stream(comm)")
    assert int(layer._routed_counts.abs().sum().item()) == 0
    assert int(layer._routed_counter.abs().sum().item()) == 0

    # On Blackwell GPU, verify real backend run_full bitwise parity between default and prezeroed caller-owned scratch
    # across two consecutive calls with mutated inputs (both NVFP4 1-wave and MXFP8).
    if not _is_blackwell():
        return
    from flashinfer.fused_moe.multi_head_latent_moe import (
        prepare_multi_head_latent_moe_weights,
    )

    gpu = torch.device("cuda")
    rng = torch.Generator(device=gpu).manual_seed(2026)
    tokens, heads, dim, inter, experts = 64, 2, 512, 2048, 256
    groups = heads * experts
    w_gate = torch.randn(
        (groups, dim, inter), dtype=torch.bfloat16, device=gpu, generator=rng
    ).mul_(dim**-0.5)
    w_up = torch.randn(
        (groups, dim, inter), dtype=torch.bfloat16, device=gpu, generator=rng
    ).mul_(dim**-0.5)
    w_down = torch.randn(
        (groups, inter, dim), dtype=torch.bfloat16, device=gpu, generator=rng
    ).mul_(inter**-0.5)
    w_router = torch.randn(
        (heads, experts, dim), dtype=torch.float32, device=gpu, generator=rng
    ).mul_(dim**-0.5)
    bias = torch.randn(
        (heads, experts), dtype=torch.float32, device=gpu, generator=rng
    ).mul_(0.05)

    for quant, backend in (("nvfp4", nvfp4_backend), ("mxfp8", mxfp8_backend)):
        w_prep = prepare_multi_head_latent_moe_weights(
            w_gate, w_up, w_down, w_router, quantization=quant
        )
        cnt_gpu = torch.zeros(groups, dtype=torch.int32, device=gpu)
        ctr_gpu = torch.zeros(1, dtype=torch.int32, device=gpu)
        pd_gpu = torch.zeros(2, dtype=torch.int32, device=gpu)
        for scale in (1.0, 1e-4):
            x_in = torch.randn(
                (tokens, heads, dim), dtype=torch.bfloat16, device=gpu, generator=rng
            ).mul_(scale)
            ref_y, ref_idx, ref_p = backend.run_full(
                x_in,
                w_prep.router3,
                bias,
                w_prep.experts,
                route_scale=5.16,
                norm_eps=1e-12,
                fc2_output_format="int8_b64",
            )
            cnt_gpu.zero_()
            ctr_gpu.zero_()
            extra = {"peak_done": pd_gpu} if quant == "nvfp4" else {}
            got_y, got_idx, got_p = backend.run_full(
                x_in,
                w_prep.router3,
                bias,
                w_prep.experts,
                route_scale=5.16,
                norm_eps=1e-12,
                fc2_output_format="int8_b64",
                counts=cnt_gpu,
                counter=ctr_gpu,
                prezeroed=True,
                **extra,
            )
            torch.cuda.synchronize()
            assert torch.equal(got_y.view(torch.int16), ref_y.view(torch.int16))
            assert torch.equal(got_idx, ref_idx)
            assert torch.equal(got_p.view(torch.int32), ref_p.view(torch.int32))
            if quant == "nvfp4":
                assert pd_gpu.cpu().tolist() == [0, 0]
