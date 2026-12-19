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

"""Unit and SM103 numerical parity tests for SM103 cluster-split KDA verify."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from flashinfer.cute_dsl.availability import is_cute_dsl_available
from flashinfer.kda_kernels import kda_cluster_verify as kcv
from flashinfer.kda_kernels.kda_cluster_verify import (
    KdaClusterSplit,
    PreparedKdaClusterVerify,
    decode_conv_weight,
    early_verify_schedule,
    fused_kda_cluster_verify_sm103,
    select_decode_schedule,
    select_verify_schedule,
)


def _is_sm103_ready() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (10, 3)
        and is_cute_dsl_available()
    )


_requires_sm103 = pytest.mark.skipif(
    not _is_sm103_ready(),
    reason="Requires SM103 CUDA device and nvidia-cutlass-dsl",
)


def test_decode_conv_weight_accepts_all_canonical_layouts():
    heads = 4
    dim = heads * 128
    w_2d = torch.randn(3 * dim, 4, dtype=torch.bfloat16)
    w_3d = w_2d.unsqueeze(1)
    expected = w_2d.view(3, dim, 4).transpose(1, 2).contiguous().float()

    assert torch.equal(decode_conv_weight(w_2d), expected)
    assert torch.equal(decode_conv_weight(w_3d), expected)
    assert torch.equal(decode_conv_weight(expected), expected)

    with pytest.raises(ValueError, match="conv_weight"):
        decode_conv_weight(torch.randn(3 * dim, 3))
    with pytest.raises(ValueError, match="conv_weight"):
        decode_conv_weight(torch.randn(3, 4, 64))


@pytest.mark.parametrize(
    "heads,requests,queries,expected_c",
    [
        (8, 1, 5, 8),
        (8, 4, 5, 4),
        (8, 8, 5, 2),
        (12, 1, 8, 8),
        (12, 4, 8, 4),
        (16, 1, 5, 4),
        (16, 8, 5, 2),
        (32, 1, 5, 4),
        (32, 4, 5, 2),
        (64, 1, 5, 4),
        (64, 2, 5, 2),
        (6, 1, 8, 4),
    ],
)
def test_select_verify_schedule_calibrated_clusters(
    heads, requests, queries, expected_c
):
    sched = select_verify_schedule(heads=heads, requests=requests, queries=queries)
    assert sched is not None
    early, lanes, occ, cluster = sched
    assert early == 0
    assert lanes == 8
    assert occ in (0, 1, 2, 3)
    assert cluster == expected_c


def test_select_verify_schedule_bounds_and_early_rule():
    assert select_verify_schedule(16, 1, 1) is None
    assert select_verify_schedule(16, 1, 17) is None
    assert select_verify_schedule(16, 0, 5) is None
    assert select_verify_schedule(64, 8, 5) is None
    assert select_verify_schedule(64, 8, 5, allow_large_grid_c2=True) == (0, 8, 2, 2)

    # Early applies iff queries == cluster and schedule[0] == 0.
    assert early_verify_schedule(1, 8, (0, 8, 2, 8)) == (1, 8, 2, 8)
    assert early_verify_schedule(1, 8, (0, 8, 2, 0)) == (1, 8, 2, 0)
    assert early_verify_schedule(2, 4, (0, 8, 2, 0)) == (1, 8, 2, 0)
    assert early_verify_schedule(2, 5, (0, 8, 2, 4)) == (0, 8, 2, 4)
    assert early_verify_schedule(1, 8, (3, 8, 2, 8)) == (3, 8, 2, 8)

    assert select_verify_schedule(16, 1, 4, prefer_early=True) == (1, 8, 0, 4)
    assert select_verify_schedule(16, 1, 5, prefer_early=True) == (0, 8, 0, 4)

    assert select_decode_schedule(8, 1) == (0, 8, 2, 8)
    assert select_decode_schedule(16, 2) == (0, 8, 2, 4)
    assert select_decode_schedule(32, 4) == (0, 8, 2, 2)
    assert select_decode_schedule(64, 4) is None


def test_kda_cluster_split_config_validation():
    k_owned = KdaClusterSplit(
        heads=16,
        batch=1,
        schedule=(1, 8, 0, 4),
        tokens=4,
        replayssm=True,
        separate_ring_index=True,
        fuse_fb_proj=False,
    )
    assert k_owned.owned_tokens is True
    assert k_owned.rows == 32
    assert k_owned.separate_ring_index is True
    assert k_owned.fuse_fb_proj is False

    # ReplaySSM requires tokens > 1.
    with pytest.raises(ValueError, match="tokens > 1"):
        KdaClusterSplit(
            heads=8, batch=1, schedule=(0, 8, 0, 8), tokens=1, replayssm=True
        )
    # ReplaySSM early requires tokens == cluster and unstaged (early == 1).
    with pytest.raises(ValueError, match="early"):
        KdaClusterSplit(
            heads=8, batch=1, schedule=(1, 8, 0, 4), tokens=5, replayssm=True
        )
    with pytest.raises(ValueError, match="early"):
        KdaClusterSplit(
            heads=8, batch=1, schedule=(2, 8, 0, 4), tokens=4, replayssm=True
        )
    # Unfused raw_gate requires gate_mode == 0.
    with pytest.raises(ValueError, match="gate_mode"):
        KdaClusterSplit(
            heads=8,
            batch=1,
            gate_mode=1,
            schedule=(0, 8, 0, 4),
            tokens=4,
            replayssm=True,
            fuse_fb_proj=False,
        )
    # Unsupported cluster size.
    with pytest.raises(ValueError, match="cluster"):
        KdaClusterSplit(
            heads=8, batch=1, schedule=(0, 8, 0, 1), tokens=4, replayssm=True
        )


def _make_cpu_verify_tensors(
    heads: int = 2,
    requests: int = 2,
    query_width: int = 5,
    *,
    conv_dim_first: bool = False,
):
    dim = heads * 128
    tokens = requests * query_width
    conv_tail = (3 * dim, 3) if conv_dim_first else (3, 3 * dim)
    return dict(
        mixed_qkv=torch.zeros((tokens, 3 * dim), dtype=torch.bfloat16),
        f_a=torch.zeros((tokens, 128), dtype=torch.bfloat16),
        raw_gate=torch.zeros((tokens, dim), dtype=torch.bfloat16),
        beta=torch.zeros((tokens, heads), dtype=torch.bfloat16),
        onorm_g=torch.zeros((tokens, dim), dtype=torch.bfloat16),
        conv_weight=torch.zeros((3 * dim, 1, 4), dtype=torch.float32),
        f_b_weight=torch.zeros((dim, 128), dtype=torch.bfloat16),
        a_log=torch.zeros((heads,), dtype=torch.float32),
        dt_bias=torch.zeros((dim,), dtype=torch.float32),
        norm_weight=torch.ones((128,), dtype=torch.float32),
        conv_state=torch.zeros((16, *conv_tail), dtype=torch.bfloat16),
        ssm_state=torch.zeros((16, heads, 128, 128), dtype=torch.float32),
        state_slots=torch.tensor([7, 9, 0], dtype=torch.int32),
        scratch_rows=torch.tensor([0, 1, 2], dtype=torch.int32),
        ring_indices=torch.tensor([11, -1, 3], dtype=torch.int32),
        conv_window=torch.zeros((4, query_width, *conv_tail), dtype=torch.bfloat16),
        rings=(
            torch.zeros((16, heads, query_width, 128), dtype=torch.bfloat16),
            torch.zeros((16, heads, query_width, 128), dtype=torch.bfloat16),
            torch.zeros((16, heads, query_width, 128), dtype=torch.float32),
            torch.zeros((16, heads, query_width), dtype=torch.float32),
        ),
    )


def _patch_fake_cute(monkeypatch):
    compile_records: list[tuple] = []
    launch_records: list[tuple] = []
    stream_token = object()

    class _FakeCutlass:
        @staticmethod
        def Float32(v):
            return float(v)

    fake_deps = (
        _FakeCutlass,
        None,
        None,
        None,
        lambda x: (tuple(x.shape), tuple(x.stride()), x.dtype),
        lambda dev: stream_token,
        lambda x, align: x,
    )

    def _fake_compile(*args):
        compile_records.append(args)
        return lambda *launch_args: launch_records.append(launch_args)

    monkeypatch.setattr(kcv, "_require_sm103", lambda dev: None)
    monkeypatch.setattr(kcv, "_cute_deps", lambda: fake_deps)
    monkeypatch.setattr(kcv, "_compile_executable", _fake_compile)
    return compile_records, launch_records, stream_token


def _run_verify(exe, t, *, query_width=5, schedule=(0, 8, 0, 4), **overrides):
    return exe.run(
        overrides.get("mixed_qkv", t["mixed_qkv"]),
        overrides.get("gate_input", t["f_a"]),
        overrides.get("beta", t["beta"]),
        overrides.get("onorm_g", t["onorm_g"]),
        out=overrides.get("out"),
        conv_state=t["conv_state"],
        ssm_state=t["ssm_state"],
        state_slots=t["state_slots"],
        scratch_rows=t["scratch_rows"],
        conv_window=t["conv_window"],
        rings=t["rings"],
        query_width=query_width,
        ring_indices=overrides.get("ring_indices"),
        schedule=schedule,
    )


def _call_fused(t, *, query_width=5, **kwargs):
    return fused_kda_cluster_verify_sm103(
        t["mixed_qkv"],
        t["conv_weight"],
        t["conv_state"],
        kwargs.pop("beta", t["beta"]),
        t["a_log"],
        t["dt_bias"],
        t["ssm_state"],
        t["state_slots"],
        t["scratch_rows"],
        t["conv_window"],
        t["rings"],
        kwargs.pop("onorm_g", t["onorm_g"]),
        t["norm_weight"],
        query_width=query_width,
        **kwargs,
    )


def test_prepared_verify_operand_wiring_ring_indices_and_fb_modes(monkeypatch):
    t = _make_cpu_verify_tensors(heads=2, requests=2, query_width=5)
    compile_records, launch_records, fake_stream = _patch_fake_cute(monkeypatch)

    exe_fused = PreparedKdaClusterVerify(
        conv_weight=t["conv_weight"],
        f_b_weight=t["f_b_weight"],
        a_log=t["a_log"],
        dt_bias=t["dt_bias"],
        norm_weight=t["norm_weight"],
    )
    _run_verify(exe_fused, t, ring_indices=t["ring_indices"])
    _run_verify(exe_fused, t, ring_indices=None)
    _call_fused(
        t,
        beta=t["beta"].unsqueeze(0),
        onorm_g=t["onorm_g"].view(1, 10, 2, 128),
        raw_gate=t["raw_gate"].view(1, 10, 2, 128),
        ring_indices=t["ring_indices"],
        schedule=(0, 8, 0, 4),
    )

    assert len(compile_records) == 3
    # compile_records[i]: (specs, heads, batch, tokens, replayssm, gate_mode,
    #                      has_bias, dev_idx, schedule, fast_math,
    #                      separate_ring_index, zero_slot_valid, fuse_fb_proj)
    assert (compile_records[0][10], compile_records[0][12]) == (True, True)
    assert (compile_records[1][10], compile_records[1][12]) == (False, True)
    assert (compile_records[2][10], compile_records[2][12]) == (True, False)

    assert torch.equal(launch_records[0][8], t["state_slots"][:2])
    assert torch.equal(launch_records[0][17], t["scratch_rows"][:2])
    assert tuple(launch_records[0][18].shape) == (4, 5, 3 * 256, 3)
    assert torch.equal(launch_records[0][23], t["ring_indices"][:2])
    assert launch_records[0][24] is fake_stream

    assert torch.equal(launch_records[1][23], t["state_slots"][:2])
    assert tuple(launch_records[2][4].shape) == (10, 256)
    assert torch.equal(launch_records[2][23], t["ring_indices"][:2])


def test_prepared_verify_conv_dim_first_and_validation_guards(monkeypatch):
    t = _make_cpu_verify_tensors(
        heads=2, requests=2, query_width=5, conv_dim_first=True
    )
    _, launched, _ = _patch_fake_cute(monkeypatch)

    exe = PreparedKdaClusterVerify(
        conv_weight=t["conv_weight"],
        f_b_weight=t["f_b_weight"],
        a_log=t["a_log"],
        dt_bias=t["dt_bias"],
        norm_weight=t["norm_weight"],
        conv_dim_first=True,
    )
    _run_verify(exe, t)
    assert tuple(launched[0][3].shape) == (16, 3 * 256, 3)
    assert tuple(launched[0][18].shape) == (4, 5, 3 * 256, 3)

    with pytest.raises(ValueError, match="ring_indices"):
        _run_verify(exe, t, ring_indices=t["ring_indices"].to(torch.int64))
    with pytest.raises(ValueError, match="ring_indices"):
        _run_verify(exe, t, ring_indices=t["ring_indices"][:1])

    unaligned_out = torch.zeros((10, 257), dtype=torch.bfloat16)[:, :256]
    with pytest.raises(ValueError, match="16-byte aligned"):
        _run_verify(exe, t, out=unaligned_out)

    with pytest.raises(ValueError, match="not both"):
        _call_fused(
            t,
            f_a=t["f_a"],
            f_b_weight=t["f_b_weight"],
            raw_gate=t["raw_gate"],
            conv_dim_first=True,
        )
    with pytest.raises(ValueError, match="Must provide"):
        _call_fused(t, conv_dim_first=True)


def test_non_sm103_cpu_rejected():
    t = _make_cpu_verify_tensors(heads=2, requests=1, query_width=4)
    with pytest.raises(NotImplementedError, match="SM103"):
        _call_fused(
            t,
            query_width=4,
            f_a=t["f_a"],
            f_b_weight=t["f_b_weight"],
            schedule=(0, 8, 0, 4),
        )


@torch.no_grad()
def _reference_kda_cluster_verify(
    *,
    mixed_qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    state_slots: torch.Tensor,
    scratch_rows: torch.Tensor,
    conv_window: torch.Tensor,
    rings: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    onorm_g: torch.Tensor,
    norm_weight: torch.Tensor,
    query_width: int,
    f_a: torch.Tensor | None = None,
    f_b_weight: torch.Tensor | None = None,
    raw_gate: torch.Tensor | None = None,
    ring_indices: torch.Tensor | None = None,
    lower_bound: float = -5.0,
    scale: float = 128**-0.5,
    eps: float = 1e-5,
):
    """FP32 reference implementation matching KdaClusterSplit ReplaySSM verify."""
    heads = a_log.numel()
    dim = heads * 128
    total_tokens = mixed_qkv.shape[0]
    requests = total_tokens // query_width
    dev = mixed_qkv.device

    out = torch.zeros((total_tokens, dim), dtype=torch.bfloat16, device=dev)
    ref_conv_win = conv_window.clone()
    ref_rawv, ref_rawk, ref_g, ref_beta = (r.clone() for r in rings)

    # conv_weight [3, 4, D] -> taps [3*D, 4]
    w_decoded = decode_conv_weight(conv_weight)
    taps = w_decoded.permute(0, 2, 1).reshape(3 * dim, 4).float()
    a_exp = a_log.float().exp().view(heads, 1)
    dt_2d = dt_bias.float().view(heads, 128)
    nw = norm_weight.float().view(1, 128)

    if f_b_weight is not None:
        assert f_a is not None
        raw_g_all = F.linear(f_a, f_b_weight).to(torch.bfloat16).float()
    else:
        assert raw_gate is not None
        raw_g_all = raw_gate.reshape(total_tokens, dim).float()

    for b in range(requests):
        slot = int(state_slots[b].item())
        scratch = int(scratch_rows[b].item())
        r_slot = int(ring_indices[b].item()) if ring_indices is not None else slot
        if slot < 0 or scratch < 0 or (ring_indices is not None and r_slot < 0):
            continue

        # conv_state is [S, 3, 3*D]
        history = conv_state[slot].transpose(0, 1).float()  # [3*D, 3]
        state = ssm_state[slot].float().clone()  # [H, 128, 128]

        for t in range(query_width):
            row = b * query_width + t
            cur_x = mixed_qkv[row].float()  # [3*D]
            win = torch.cat((history, cur_x.unsqueeze(-1)), dim=-1)  # [3*D, 4]
            history = win[:, 1:]
            ref_conv_win[scratch, t] = history.transpose(0, 1).to(torch.bfloat16)

            conv_out = (win * taps).sum(dim=-1)
            qkv = F.silu(conv_out)
            q, k, v = qkv.view(3, heads, 128).unbind(0)

            beta_t = torch.sigmoid(beta[row].float())  # [H]
            g_raw_t = raw_g_all[row].view(heads, 128)
            log_decay = lower_bound * torch.sigmoid(a_exp * (g_raw_t + dt_2d))
            decay = torch.exp(log_decay)

            ref_rawv[r_slot, :, t, :] = v.to(torch.bfloat16)
            ref_rawk[r_slot, :, t, :] = k.to(torch.bfloat16)
            ref_g[r_slot, :, t, :] = log_decay
            ref_beta[r_slot, :, t] = beta_t

            q_norm = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * scale
            k_norm = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)

            state = state * decay.unsqueeze(-2)
            u = torch.einsum("hvk,hk->hv", state, k_norm)
            state = state + ((v - u) * beta_t.unsqueeze(-1)).unsqueeze(
                -1
            ) * k_norm.unsqueeze(-2)
            o_raw = torch.einsum("hvk,hk->hv", state, q_norm)

            rstd = torch.rsqrt(o_raw.square().mean(-1, keepdim=True) + eps)
            o_gate = torch.sigmoid(onorm_g[row].float().view(heads, 128))
            out[row] = (o_raw * rstd * nw * o_gate).reshape(dim).to(torch.bfloat16)

    return out, ref_conv_win, (ref_rawv, ref_rawk, ref_g, ref_beta)


def _make_cuda_verify_inputs(
    heads: int,
    requests: int,
    query_width: int,
    *,
    separate_ring_index: bool,
    include_padded: bool,
    seed: int = 123,
):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(seed)
    dim = heads * 128
    tokens = requests * query_width
    num_slots = requests + 4
    num_ring_slots = requests + 5

    def randn(*shape, scale: float = 1.0, dtype=torch.float32):
        return (
            torch.randn(*shape, device=dev, dtype=torch.float32, generator=gen) * scale
        ).to(dtype)

    state_slots = torch.arange(requests, dtype=torch.int32, device=dev)
    scratch_rows = torch.arange(requests, dtype=torch.int32, device=dev)
    ring_indices = (
        torch.arange(requests, dtype=torch.int32, device=dev) + 2
        if separate_ring_index
        else None
    )
    if include_padded and requests >= 2:
        if separate_ring_index and ring_indices is not None:
            ring_indices[-1] = -1
        else:
            state_slots[-1] = -1

    ring_shape = (num_ring_slots, heads, query_width, 128)
    rings = (
        torch.full(ring_shape, -3.0, dtype=torch.bfloat16, device=dev),
        torch.full(ring_shape, -3.0, dtype=torch.bfloat16, device=dev),
        torch.full(ring_shape, -3.0, dtype=torch.float32, device=dev),
        torch.full(ring_shape[:3], -3.0, dtype=torch.float32, device=dev),
    )
    return dict(
        mixed_qkv=randn(tokens, 3 * dim, scale=0.5, dtype=torch.bfloat16),
        f_a=randn(tokens, 128, scale=0.5, dtype=torch.bfloat16),
        f_b_weight=randn(dim, 128, scale=0.08, dtype=torch.bfloat16),
        raw_gate=randn(tokens, dim, scale=0.5, dtype=torch.bfloat16),
        beta=randn(tokens, heads, scale=0.5, dtype=torch.bfloat16),
        onorm_g=randn(tokens, dim, scale=0.5, dtype=torch.bfloat16),
        conv_weight=randn(3 * dim, 1, 4, scale=0.3, dtype=torch.float32),
        a_log=randn(heads, scale=0.3, dtype=torch.float32),
        dt_bias=randn(dim, scale=0.3, dtype=torch.float32),
        norm_weight=1.0 + randn(128, scale=0.1, dtype=torch.float32),
        conv_state=randn(num_slots, 3, 3 * dim, scale=0.5, dtype=torch.bfloat16),
        ssm_state=randn(num_slots, heads, 128, 128, scale=0.05, dtype=torch.float32),
        state_slots=state_slots,
        scratch_rows=scratch_rows,
        ring_indices=ring_indices,
        conv_window=torch.full(
            (requests + 2, query_width, 3, 3 * dim),
            -2.0,
            dtype=torch.bfloat16,
            device=dev,
        ),
        rings=rings,
    )


@_requires_sm103
@pytest.mark.parametrize(
    "heads,requests,query_width,fuse_fb_proj,separate_ring_index,include_padded",
    [
        (8, 1, 8, True, False, False),  # token-owned prologue (T == C == 8)
        (16, 2, 5, True, True, True),  # separate ring_indices + padded request + slot 0
        (16, 2, 4, False, True, False),  # unfused raw_gate + token-owned (T == C == 4)
        (
            8,
            1,
            12,
            True,
            False,
            False,
        ),  # T > 8 (deferred norm gate + two-tile gate MMA)
    ],
)
def test_kda_cluster_verify_sm103_parity(
    heads,
    requests,
    query_width,
    fuse_fb_proj,
    separate_ring_index,
    include_padded,
):
    inp = _make_cuda_verify_inputs(
        heads,
        requests,
        query_width,
        separate_ring_index=separate_ring_index,
        include_padded=include_padded,
    )
    conv_state_before = inp["conv_state"].clone()
    ssm_state_before = inp["ssm_state"].clone()

    ref_out, ref_cw, ref_rings = _reference_kda_cluster_verify(
        mixed_qkv=inp["mixed_qkv"],
        conv_weight=inp["conv_weight"],
        conv_state=inp["conv_state"],
        beta=inp["beta"],
        a_log=inp["a_log"],
        dt_bias=inp["dt_bias"],
        ssm_state=inp["ssm_state"],
        state_slots=inp["state_slots"],
        scratch_rows=inp["scratch_rows"],
        conv_window=inp["conv_window"],
        rings=inp["rings"],
        onorm_g=inp["onorm_g"],
        norm_weight=inp["norm_weight"],
        query_width=query_width,
        f_a=inp["f_a"] if fuse_fb_proj else None,
        f_b_weight=inp["f_b_weight"] if fuse_fb_proj else None,
        raw_gate=None if fuse_fb_proj else inp["raw_gate"],
        ring_indices=inp["ring_indices"],
    )

    out = _call_fused(
        inp,
        query_width=query_width,
        f_a=inp["f_a"] if fuse_fb_proj else None,
        f_b_weight=inp["f_b_weight"] if fuse_fb_proj else None,
        raw_gate=None if fuse_fb_proj else inp["raw_gate"],
        ring_indices=inp["ring_indices"],
    )
    torch.cuda.synchronize()

    assert torch.equal(inp["conv_state"], conv_state_before)
    assert torch.equal(inp["ssm_state"], ssm_state_before)

    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    assert torch.equal(inp["conv_window"], ref_cw)
    for got_r, exp_r in zip(inp["rings"], ref_rings, strict=True):
        torch.testing.assert_close(got_r, exp_r, atol=2e-2, rtol=2e-2)


@_requires_sm103
def test_kda_cluster_verify_sm103_custom_stream_and_cuda_graph():
    heads, requests, query_width = 16, 2, 5
    inp = _make_cuda_verify_inputs(
        heads,
        requests,
        query_width,
        separate_ring_index=True,
        include_padded=False,
        seed=99,
    )
    exe = PreparedKdaClusterVerify(
        conv_weight=inp["conv_weight"],
        f_b_weight=inp["f_b_weight"],
        a_log=inp["a_log"],
        dt_bias=inp["dt_bias"],
        norm_weight=inp["norm_weight"],
    )
    out = torch.empty(
        (requests * query_width, heads * 128), dtype=torch.bfloat16, device="cuda"
    )

    custom_stream = torch.cuda.Stream()
    custom_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(custom_stream):
        _run_verify(
            exe,
            inp,
            query_width=query_width,
            schedule=None,
            out=out,
            ring_indices=inp["ring_indices"],
        )
    torch.cuda.current_stream().wait_stream(custom_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=custom_stream):
        _run_verify(
            exe,
            inp,
            query_width=query_width,
            schedule=None,
            out=out,
            ring_indices=inp["ring_indices"],
        )

    # Mutate inputs in place and replay the captured graph.
    inp["mixed_qkv"].mul_(0.75)
    inp["f_a"].mul_(0.5)
    out.zero_()
    ref_out, ref_cw, ref_rings = _reference_kda_cluster_verify(
        mixed_qkv=inp["mixed_qkv"],
        conv_weight=inp["conv_weight"],
        conv_state=inp["conv_state"],
        beta=inp["beta"],
        a_log=inp["a_log"],
        dt_bias=inp["dt_bias"],
        ssm_state=inp["ssm_state"],
        state_slots=inp["state_slots"],
        scratch_rows=inp["scratch_rows"],
        conv_window=inp["conv_window"].clone(),
        rings=tuple(r.clone() for r in inp["rings"]),
        onorm_g=inp["onorm_g"],
        norm_weight=inp["norm_weight"],
        query_width=query_width,
        f_a=inp["f_a"],
        f_b_weight=inp["f_b_weight"],
        ring_indices=inp["ring_indices"],
    )
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    assert torch.equal(inp["conv_window"], ref_cw)
    for got_r, exp_r in zip(inp["rings"], ref_rings, strict=True):
        torch.testing.assert_close(got_r, exp_r, atol=2e-2, rtol=2e-2)
