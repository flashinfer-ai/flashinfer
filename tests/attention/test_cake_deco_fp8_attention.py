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
"""End-to-end GPU tests for Cake FP8 DeCo-Attention across SM90/SM100/SM103/SM107."""

from __future__ import annotations

import math

import pytest
import torch

import flashinfer
from flashinfer.cake_deco_fp8_attention import (
    DecoFP8AttentionRunner,
    deco_fp8_attention_workspace_bytes,
    is_cake_deco_fp8_attention_available,
)
from flashinfer.jit import cake_deco_fp8_attention as deco_jit
from flashinfer.jit import cake_program


def _current_target() -> str:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    cap = torch.cuda.get_device_capability(0)
    target = cake_program.CAPABILITY_TARGET.get((int(cap[0]), int(cap[1])))
    if target not in ("sm_90a", "sm_100a", "sm_103a", "sm_107a"):
        pytest.skip(f"Cake FP8 DeCo-Attention is not supported on capability {cap}")
    return target


def _make_dit_qkv(
    batch_size: int,
    seqlen_q: int,
    seqlen_kv: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    layout: str = "NHD",
    regime: str = "dit_hard",
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if device is None:
        device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(seed)
    group = num_q_heads // num_kv_heads
    qs, ks, vs = [], [], []
    for _ in range(batch_size):
        if regime == "dit_hard":
            idx = torch.arange(1, head_dim + 1, device=device, dtype=torch.float32)
            sv = idx.pow(-0.85)
            sv = sv / sv.pow(2).mean().sqrt()
            nb = max(1, (seqlen_kv + 127) // 128)
            q_h, k_h, v_h = [], [], []
            for _ in range(num_kv_heads):
                u_s, _ = torch.linalg.qr(
                    torch.randn((head_dim, head_dim), generator=g, device=device)
                )
                u_p, _ = torch.linalg.qr(
                    torch.randn((head_dim, head_dim), generator=g, device=device)
                )
                ch = torch.randperm(head_dim, generator=g, device=device)[:6]
                zk = torch.randn((seqlen_kv, head_dim), generator=g, device=device)
                k = (zk * sv) @ u_s.T
                if seqlen_kv > 0:
                    k[:, ch] *= 12.0
                    k = k + torch.randn((1, head_dim), generator=g, device=device) * 1.2
                k = (k * 1.35).bfloat16()
                vm = torch.randn((nb, 1, head_dim), generator=g, device=device) * 1.5
                vr = torch.randn((nb, 128, head_dim), generator=g, device=device)
                v = (
                    (vm + vr).reshape(-1, head_dim)[:seqlen_kv]
                    * torch.exp(
                        torch.randn((1, head_dim), generator=g, device=device) * 0.6
                    )
                ).bfloat16()
                k_h.append(k)
                v_h.append(v)
                for _ in range(group):
                    zq = torch.randn((seqlen_q, head_dim), generator=g, device=device)
                    q = (zq * sv) @ (math.sqrt(0.76) * u_s.T + math.sqrt(0.24) * u_p.T)
                    if seqlen_q > 0:
                        q[:, ch] *= 12.0
                    q_h.append((q * 1.35).bfloat16())
            qs.append(torch.stack(q_h))
            ks.append(torch.stack(k_h))
            vs.append(torch.stack(v_h))
        else:
            q_b = torch.randn(
                (num_q_heads, seqlen_q, head_dim),
                generator=g,
                device=device,
                dtype=torch.bfloat16,
            )
            k_b = torch.randn(
                (num_kv_heads, seqlen_kv, head_dim),
                generator=g,
                device=device,
                dtype=torch.bfloat16,
            )
            v_b = torch.randn(
                (num_kv_heads, seqlen_kv, head_dim),
                generator=g,
                device=device,
                dtype=torch.bfloat16,
            )
            qs.append(q_b)
            ks.append(k_b)
            vs.append(v_b)
    q = torch.stack(qs)
    k = torch.stack(ks)
    v = torch.stack(vs)
    if layout == "NHD":
        q = q.permute(0, 2, 1, 3).contiguous()
        k = k.permute(0, 2, 1, 3).contiguous()
        v = v.permute(0, 2, 1, 3).contiguous()
    else:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
    return q, k, v


def _exact_attention_dense(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    layout: str,
    causal: bool,
    scale: float,
) -> torch.Tensor:
    qf = q.double() if layout == "HND" else q.permute(0, 2, 1, 3).double()
    kf = k.double() if layout == "HND" else k.permute(0, 2, 1, 3).double()
    vf = v.double() if layout == "HND" else v.permute(0, 2, 1, 3).double()
    B, H_q, S_q, D = qf.shape
    H_kv, S_kv = kf.shape[1], kf.shape[2]
    group = H_q // H_kv
    kf = kf.repeat_interleave(group, dim=1)
    vf = vf.repeat_interleave(group, dim=1)
    logits = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if causal:
        rows = torch.arange(S_q, device=q.device)[:, None]
        cols = torch.arange(S_kv, device=q.device)[None, :]
        mask = cols > (rows + (S_kv - S_q))
        logits = logits.masked_fill(mask[None, None], float("-inf"))
        valid_row = (~mask).any(dim=-1)
        probs = torch.where(
            valid_row[None, None, :, None],
            logits.softmax(dim=-1),
            torch.zeros_like(logits),
        )
    else:
        probs = logits.softmax(dim=-1)
    out = torch.matmul(probs, vf).to(torch.bfloat16)
    return out if layout == "HND" else out.permute(0, 2, 1, 3).contiguous()


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float(
        (af - bf).pow(2).sum().sqrt().item() / max(1e-12, bf.pow(2).sum().sqrt().item())
    )


def test_loader_aot_specs_cover_all_targets() -> None:
    for target in ("sm_90a", "sm_100a", "sm_103a", "sm_107a"):
        specs = deco_jit.aot_specs(target)
        assert len(specs) > 0


@pytest.mark.parametrize("head_dim", [128, 64])
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 256, 256, 4, 4),
        (2, 300, 410, 8, 2),
        (1, 150, 70, 4, 2),
    ],
    ids=["mha_256", "gqa_cross_300x410", "gqa_sq_gt_skv"],
)
def test_deco_fp8_attention_dense(
    head_dim: int,
    kv_layout: str,
    causal: bool,
    shape: tuple[int, int, int, int, int],
) -> None:
    target = _current_target()
    assert is_cake_deco_fp8_attention_available(head_dim=head_dim)
    B, sq, skv, H_q, H_kv = shape
    rank = 32 if target == "sm_107a" else 16
    q, k, v = _make_dit_qkv(
        B, sq, skv, H_q, H_kv, head_dim, layout=kv_layout, regime="randn", seed=17
    )
    out = flashinfer.deco_fp8_attention(
        q, k, v, causal=causal, kv_layout=kv_layout, rank=rank, backend="cake"
    )
    ref = _exact_attention_dense(
        q, k, v, layout=kv_layout, causal=causal, scale=head_dim**-0.5
    )
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert bool(torch.isfinite(out).all())
    assert _rel_l2(out, ref) < 0.08


@pytest.mark.parametrize("head_dim", [128, 64])
@pytest.mark.parametrize(
    "rank,v_smooth",
    [(0, "head"), (16, "head"), (16, "block"), (32, "head"), (32, "block")],
)
def test_deco_fp8_attention_cluster_tail(
    head_dim: int, rank: int, v_smooth: str
) -> None:
    """Exercise unused slots and wraparound in each two-CTA attention program."""
    target = _current_target()
    if target == "sm_90a" or (target == "sm_107a" and rank == 16):
        pytest.skip("No two-CTA program for this target and rank")

    # A single Q row leaves a Q stage unused. The KV ring has 3, 4 or 5
    # stages depending on the program, so exercise both sides of every wrap.
    for skv in (64, 2049):
        q, k, v = _make_dit_qkv(1, 1, skv, 4, 2, head_dim, regime="randn", seed=17)
        out = flashinfer.deco_fp8_attention(
            q, k, v, causal=True, rank=rank, v_smooth=v_smooth, backend="cake"
        )
        ref = _exact_attention_dense(
            q, k, v, layout="NHD", causal=True, scale=head_dim**-0.5
        )
        assert _rel_l2(out, ref) < 0.08


@pytest.mark.parametrize("head_dim", [128, 64])
@pytest.mark.parametrize("causal", [False, True])
def test_deco_fp8_attention_varlen_gqa(head_dim: int, causal: bool) -> None:
    target = _current_target()
    rank = 32 if target == "sm_107a" else 16
    q_lens = (1, 77, 0, 260, 130)
    kv_lens = (1, 140, 0, 260, 200)
    H_q, H_kv = 8, 2
    dev = torch.device("cuda")

    qs, ks, vs, refs = [], [], [], []
    cu_q, cu_kv = [0], [0]
    for i, (sq, sk) in enumerate(zip(q_lens, kv_lens, strict=True)):
        qb, kb, vb = _make_dit_qkv(
            1, sq, sk, H_q, H_kv, head_dim, layout="NHD", regime="randn", seed=100 + i
        )
        qs.append(qb.squeeze(0))
        ks.append(kb.squeeze(0))
        vs.append(vb.squeeze(0))
        if sq > 0 and sk > 0:
            refs.append(
                _exact_attention_dense(
                    qb, kb, vb, layout="NHD", causal=causal, scale=head_dim**-0.5
                ).squeeze(0)
            )
        else:
            refs.append(
                torch.zeros((sq, H_q, head_dim), dtype=torch.bfloat16, device=dev)
            )
        cu_q.append(cu_q[-1] + sq)
        cu_kv.append(cu_kv[-1] + sk)

    q = torch.cat(qs, dim=0).contiguous()
    k = torch.cat(ks, dim=0).contiguous()
    v = torch.cat(vs, dim=0).contiguous()
    ref = torch.cat(refs, dim=0)
    cu_seqlens_q = torch.tensor(cu_q, dtype=torch.int32, device=dev)
    cu_seqlens_kv = torch.tensor(cu_kv, dtype=torch.int32, device=dev)

    out = flashinfer.deco_fp8_attention(
        q,
        k,
        v,
        causal=causal,
        rank=rank,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        max_seqlen_q=max(q_lens),
        max_seqlen_kv=max(kv_lens),
        backend="cake",
    )
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert bool(torch.isfinite(out).all())
    assert _rel_l2(out, ref) < 0.08


@pytest.mark.parametrize("head_dim", [128, 64])
def test_deco_compensation_reduces_error_on_dit_hard(head_dim: int) -> None:
    target = _current_target()
    q, k, v = _make_dit_qkv(
        1, 512, 512, 8, 8, head_dim, layout="NHD", regime="dit_hard", seed=42
    )
    ref = _exact_attention_dense(
        q, k, v, layout="NHD", causal=False, scale=head_dim**-0.5
    )
    o_r0 = flashinfer.deco_fp8_attention(q, k, v, rank=0, backend="cake")
    o_r32 = flashinfer.deco_fp8_attention(q, k, v, rank=32, backend="cake")
    err_r0 = _rel_l2(o_r0, ref)
    err_r32 = _rel_l2(o_r32, ref)
    assert err_r32 < 0.055 and err_r32 < err_r0 * 0.7, (
        f"expected rank=32 ({err_r32:.4f}) to substantially beat rank=0 ({err_r0:.4f}) on {target}"
    )
    rank_blk = 32 if target == "sm_107a" else 16
    o_blk = flashinfer.deco_fp8_attention(
        q, k, v, rank=rank_blk, v_smooth="block", backend="cake"
    )
    assert bool(torch.isfinite(o_blk).all())
    assert _rel_l2(o_blk, ref) < 0.055


@pytest.mark.parametrize("v_smooth", ["head", "block"])
def test_deco_runner_workspace_cached_basis_and_cuda_graph_bitwise(
    v_smooth: str,
) -> None:
    target = _current_target()
    rank = 32 if target == "sm_107a" else 16
    B, sq, skv, H_q, H_kv, D = 2, 320, 400, 8, 2, 128
    q, k, v = _make_dit_qkv(
        B, sq, skv, H_q, H_kv, D, layout="NHD", regime="dit_hard", seed=9
    )
    ws_bytes = deco_fp8_attention_workspace_bytes(
        B, sq, skv, H_q, H_kv, D, rank=rank, v_smooth=v_smooth, device=q.device
    )
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=q.device)
    out = torch.empty_like(q)
    runner = DecoFP8AttentionRunner(
        batch_size=B,
        max_seqlen_q=sq,
        max_seqlen_kv=skv,
        num_q_heads=H_q,
        num_kv_heads=H_kv,
        head_dim=D,
        rank=rank,
        v_smooth=v_smooth,
        causal=True,
        kv_layout="NHD",
        workspace_buffer=ws,
        device=q.device,
    )
    eager = runner.run(q, k, v, out=out).clone()
    cached_b = runner.b_rot.clone()
    torch.cuda.synchronize()
    # Passing precomputed b_rot skips Stage 3 and must match eager output bit-for-bit.
    runner.b_rot.fill_(float("nan"))
    out_cached = runner.run(q, k, v, out=out, b_rot=cached_b).clone()
    torch.cuda.synchronize()
    assert bool(torch.isnan(runner.b_rot).all())
    assert torch.equal(out_cached, eager)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        runner.run(q, k, v, out=out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            runner.run(q, k, v, out=out)
    torch.cuda.synchronize()
    for _ in range(2):
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)
