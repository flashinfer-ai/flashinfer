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
"""CPU contract tests and SM120 GPU verification for deterministic NVFP4 MoE decode."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from flashinfer.fused_moe.sm120_det_decode import (
    SM120_DET_DECODE_MAX_TOKENS,
    SM120_DET_DECODE_MAX_TOPK,
    SM120DetMoEWorkspace,
    SM120DetNVFP4MoEDecoder,
    _get_sm120_det_moe_cu_path,
    det_decode_workspace_sizes,
    is_sm120_det_decode_supported,
    sm120_direct_micro_cutover_pairs,
)


def _is_sm120_cuda_13() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from flashinfer.jit.cpp_ext import get_cuda_version
        from flashinfer.utils import get_compute_capability

        return (
            get_compute_capability(torch.device("cuda")) == (12, 0)
            and get_cuda_version().major >= 13
        )
    except Exception:
        return False


def _is_cute_dsl_available() -> bool:
    try:
        from flashinfer.cute_dsl import is_cute_dsl_available

        return bool(is_cute_dsl_available())
    except Exception:
        return False


sm120_cu13_required = pytest.mark.skipif(
    not _is_sm120_cuda_13(),
    reason="Requires SM120 GPU with CUDA 13+",
)
cute_dsl_required = pytest.mark.skipif(
    not _is_cute_dsl_available(),
    reason="Requires CUTLASS CuTe-DSL",
)


# ---------------------------------------------------------------------------
# CPU-only contract & routing-policy tests (no GPU or CuTe-DSL required)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # Valid shapes: Qwen3.8 TP1 I=640, TP2 I=320, Qwen3.5 I=512, generic I=768
        (dict(num_tokens=1, hidden_size=2560, intermediate_size=640, top_k=10), True),
        (dict(num_tokens=8, hidden_size=2560, intermediate_size=640, top_k=10), True),
        (dict(num_tokens=4, hidden_size=2560, intermediate_size=320, top_k=10), True),
        (dict(num_tokens=2, hidden_size=2560, intermediate_size=768, top_k=8), True),
        (
            dict(
                num_tokens=4,
                hidden_size=2560,
                intermediate_size=640,
                top_k=10,
                state_E=512,
                weight_E=512,
                local_expert_offset=0,
            ),
            True,
        ),
        # Invalid token / top-k bounds
        (dict(num_tokens=0, hidden_size=2560, intermediate_size=640, top_k=10), False),
        (
            dict(
                num_tokens=SM120_DET_DECODE_MAX_TOKENS + 1,
                hidden_size=2560,
                intermediate_size=640,
                top_k=10,
            ),
            False,
        ),
        (dict(num_tokens=1, hidden_size=2560, intermediate_size=640, top_k=0), False),
        (
            dict(
                num_tokens=1,
                hidden_size=2560,
                intermediate_size=640,
                top_k=SM120_DET_DECODE_MAX_TOPK + 1,
            ),
            False,
        ),
        # Invalid alignment
        (dict(num_tokens=1, hidden_size=2600, intermediate_size=640, top_k=10), False),
        (dict(num_tokens=1, hidden_size=2560, intermediate_size=608, top_k=10), False),
        # Exceeds SM120 dynamic shared memory budget (8 * 10240 * 1.25 = 102,400 B > 96 KB)
        (dict(num_tokens=8, hidden_size=10240, intermediate_size=640, top_k=10), False),
        (dict(num_tokens=1, hidden_size=10240, intermediate_size=640, top_k=10), True),
        # Non-SiLU or non-NVFP4
        (
            dict(
                num_tokens=1,
                hidden_size=2560,
                intermediate_size=640,
                top_k=10,
                activation="relu2",
            ),
            False,
        ),
        (
            dict(
                num_tokens=1,
                hidden_size=2560,
                intermediate_size=640,
                top_k=10,
                quant_mode="mxfp4",
            ),
            False,
        ),
        # EP safety guards
        (
            dict(
                num_tokens=1,
                hidden_size=2560,
                intermediate_size=640,
                top_k=10,
                state_E=64,
                weight_E=512,
            ),
            False,
        ),
        (
            dict(
                num_tokens=1,
                hidden_size=2560,
                intermediate_size=640,
                top_k=10,
                state_E=512,
                weight_E=512,
                local_expert_offset=64,
            ),
            False,
        ),
    ],
)
def test_sm120_det_decode_eligibility(kwargs, expected):
    assert is_sm120_det_decode_supported(**kwargs) is expected


@pytest.mark.parametrize(
    ("sm_count", "expected_pairs"),
    [
        (188, 65),  # RTX PRO 6000 Blackwell
        (170, 65),  # RTX 5090
        (110, 44),  # mid-size SM120
        (36, 20),  # RTX 5060 Ti (clamped to floor 20)
        (0, 20),
    ],
)
def test_sm120_direct_micro_cutover_pairs_scales_with_sm_count(
    sm_count, expected_pairs
):
    assert sm120_direct_micro_cutover_pairs(sm_count) == expected_pairs


def test_sm120_det_moe_cu_source_exists_and_exports_tvm_ffi():
    cu_path = _get_sm120_det_moe_cu_path()
    assert cu_path.is_file()
    source = cu_path.read_text(encoding="utf-8")
    assert "TVM_FFI_DLL_EXPORT_TYPED_FUNC(sm120_det_nvfp4_moe_decode" in source
    assert "sm120_det_moe_gemm1_kernel" in source
    assert "sm120_det_moe_gemm2_kernel" in source


def test_sm120_det_workspace_allocation_and_validation_cpu():
    hq_n, hsf_n, part_n, done_n = det_decode_workspace_sizes(
        hidden_size=2560, intermediate_size=640, top_k=10, max_t=8
    )
    assert hq_n == 8 * 10 * 8 * (640 // 8)
    assert hsf_n == 8 * 10 * 8 * (640 // 16)
    assert part_n == 8 * 10 * 8 * 2560
    assert done_n == 2560 // 64

    ws = SM120DetMoEWorkspace.allocate(
        hidden_size=256, intermediate_size=128, top_k=4, max_t=4, device="cpu"
    )
    assert ws.hq.dtype == torch.int32
    assert ws.hsf.dtype == torch.float32
    assert ws.part_out.dtype == torch.float32
    assert ws.done.dtype == torch.int32
    assert torch.count_nonzero(ws.done).item() == 0
    assert ws.out.shape == (4, 256)
    assert ws.out.dtype == torch.bfloat16

    with pytest.raises(ValueError, match="max_t"):
        det_decode_workspace_sizes(
            hidden_size=256, intermediate_size=128, top_k=4, max_t=9
        )
    with pytest.raises(ValueError, match="top_k"):
        det_decode_workspace_sizes(
            hidden_size=256, intermediate_size=128, top_k=17, max_t=4
        )
    with pytest.raises(ValueError, match="hidden_size"):
        det_decode_workspace_sizes(
            hidden_size=192, intermediate_size=128, top_k=4, max_t=4
        )
    with pytest.raises(ValueError, match="intermediate_size"):
        det_decode_workspace_sizes(
            hidden_size=256, intermediate_size=96, top_k=4, max_t=4
        )


# ---------------------------------------------------------------------------
# SM120 GPU verification tests
# ---------------------------------------------------------------------------


def _swizzle_blockscale(scale: torch.Tensor) -> torch.Tensor:
    e_dim, m_dim, kb = scale.shape
    m_pad = ((m_dim + 127) // 128) * 128
    kb_pad = ((kb + 3) // 4) * 4
    if m_pad != m_dim or kb_pad != kb:
        padded = torch.zeros(
            (e_dim, m_pad, kb_pad), dtype=scale.dtype, device=scale.device
        )
        padded[:, :m_dim, :kb] = scale
        scale = padded
    s = (
        scale.reshape(e_dim, m_pad // 128, 4, 32, kb_pad // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
    )
    return s.reshape(e_dim, m_pad, kb_pad)


def _dequant_nvfp4(
    wq: torch.Tensor, sf_linear: torch.Tensor, s2: torch.Tensor
) -> torch.Tensor:
    lut = torch.tensor(
        [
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
        ],
        device=wq.device,
        dtype=torch.float32,
    )
    lo = (wq & 0xF).long()
    hi = ((wq >> 4) & 0xF).long()
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(wq.shape[0], -1)
    return vals * sf_linear.float().repeat_interleave(16, dim=-1) * s2


def _ref_moe_fp32(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    up_w: torch.Tensor,
    up_sf: torch.Tensor,
    gate_w: torch.Tensor,
    gate_sf: torch.Tensor,
    s2_w1: torch.Tensor,
    down_w: torch.Tensor,
    down_sf: torch.Tensor,
    s2_w2: torch.Tensor,
) -> torch.Tensor:
    t_dim, h_dim = x.shape
    k_dim = ids.shape[1]
    e_dim = up_w.shape[0]
    out = torch.zeros((t_dim, h_dim), device=x.device, dtype=torch.float32)
    for t in range(t_dim):
        for k in range(k_dim):
            e = int(ids[t, k].item())
            if e < 0 or e >= e_dim:
                continue
            g = x[t].float() @ _dequant_nvfp4(gate_w[e], gate_sf[e], s2_w1[e]).T
            u = x[t].float() @ _dequant_nvfp4(up_w[e], up_sf[e], s2_w1[e]).T
            h = F.silu(g) * u
            out[t] += weights[t, k].float() * (
                h @ _dequant_nvfp4(down_w[e], down_sf[e], s2_w2[e]).T
            )
    return out


def _rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> float:
    denom = ref.float().norm().item()
    if denom == 0.0:
        return actual.float().norm().item()
    return ((actual.float() - ref.float()).norm() / denom).item()


def _make_nvfp4_moe_problem(
    e_dim: int, h_dim: int, i_dim: int, device: str = "cuda", seed: int = 42
):
    torch.manual_seed(seed)
    up_w = torch.randint(
        0, 256, (e_dim, i_dim, h_dim // 2), dtype=torch.uint8, device=device
    )
    gate_w = torch.randint(
        0, 256, (e_dim, i_dim, h_dim // 2), dtype=torch.uint8, device=device
    )
    down_w = torch.randint(
        0, 256, (e_dim, h_dim, i_dim // 2), dtype=torch.uint8, device=device
    )

    up_sf = (torch.rand((e_dim, i_dim, h_dim // 16), device=device) * 0.5 + 0.05).to(
        torch.float8_e4m3fn
    )
    gate_sf = (torch.rand((e_dim, i_dim, h_dim // 16), device=device) * 0.5 + 0.05).to(
        torch.float8_e4m3fn
    )
    down_sf = (torch.rand((e_dim, h_dim, i_dim // 16), device=device) * 0.5 + 0.05).to(
        torch.float8_e4m3fn
    )

    s2_w1 = (
        torch.rand((e_dim,), device=device, dtype=torch.float32) * 0.04 + 0.01
    ).contiguous()
    s2_w2 = (
        torch.rand((e_dim,), device=device, dtype=torch.float32) * 0.04 + 0.01
    ).contiguous()

    w13_input_scale = torch.tensor(0.05, device=device, dtype=torch.float32)
    w2_input_scale = torch.tensor(0.05, device=device, dtype=torch.float32)
    w13 = torch.cat([up_w, gate_w], dim=1).contiguous()
    w13_sf_swiz = _swizzle_blockscale(torch.cat([up_sf, gate_sf], dim=1).contiguous())
    w2_sf_swiz = _swizzle_blockscale(down_sf)
    return dict(
        up_w=up_w,
        gate_w=gate_w,
        down_w=down_w,
        up_sf=up_sf,
        gate_sf=gate_sf,
        down_sf=down_sf,
        s2_w1=s2_w1,
        s2_w2=s2_w2,
        w13=w13,
        w13_sf_swiz=w13_sf_swiz,
        w2=down_w.contiguous(),
        w2_sf_swiz=w2_sf_swiz,
        w13_input_scale=w13_input_scale,
        w2_input_scale=w2_input_scale,
        a1_gs=(1.0 / w13_input_scale).contiguous(),
        a2_gs=(1.0 / w2_input_scale).contiguous(),
        g1_alphas=(w13_input_scale * s2_w1).contiguous(),
        g2_alphas=(w2_input_scale * s2_w2).contiguous(),
    )


@sm120_cu13_required
@pytest.mark.parametrize(
    ("e_dim", "h_dim", "i_dim", "top_k"),
    [
        (32, 2560, 640, 10),
        (32, 2560, 320, 10),
        (32, 2560, 768, 8),
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8])
@pytest.mark.parametrize("input_scales_are_reciprocal", [True, False])
def test_sm120_det_decode_accuracy_and_determinism(
    e_dim, h_dim, i_dim, top_k, num_tokens, input_scales_are_reciprocal
):
    w = _make_nvfp4_moe_problem(e_dim, h_dim, i_dim)
    x = torch.randn(
        (num_tokens, h_dim), dtype=torch.bfloat16, device="cuda"
    ).contiguous()
    ids = torch.stack(
        [
            torch.randperm(e_dim, device="cuda", dtype=torch.int32)[:top_k]
            for _ in range(num_tokens)
        ]
    ).contiguous()
    tw = (
        torch.softmax(torch.randn((num_tokens, top_k), device="cuda"), dim=-1)
        .float()
        .contiguous()
    )

    dec = SM120DetNVFP4MoEDecoder(
        hidden_size=h_dim,
        intermediate_size=i_dim,
        top_k=top_k,
        g2_rows=64,
        pipeline_w1=True,
        input_scales_are_reciprocal=input_scales_are_reciprocal,
    )
    a1_arg = (
        w["a1_gs"]
        if input_scales_are_reciprocal
        else w["w13_input_scale"].expand(e_dim).contiguous()
    )
    a2_arg = (
        w["a2_gs"]
        if input_scales_are_reciprocal
        else w["w2_input_scale"].expand(e_dim).contiguous()
    )

    def _run():
        return dec.run(
            x=x,
            topk_ids=ids,
            topk_w=tw,
            w13=w["w13"],
            w13_sf=w["w13_sf_swiz"].view(torch.uint8),
            g1_alpha=w["g1_alphas"],
            a1_gs=a1_arg,
            w2=w["w2"],
            w2_sf=w["w2_sf_swiz"].view(torch.uint8),
            g2_alpha=w["g2_alphas"],
            a2_gs=a2_arg,
        ).clone()

    out0 = _run()
    ref = _ref_moe_fp32(
        x,
        ids,
        tw,
        w["up_w"],
        w["up_sf"],
        w["gate_w"],
        w["gate_sf"],
        w["s2_w1"],
        w["down_w"],
        w["down_sf"],
        w["s2_w2"],
    )
    assert _rel_l2(out0, ref) < 0.25
    for _ in range(9):
        assert torch.equal(out0, _run())
    assert torch.count_nonzero(dec.ws.done).item() == 0


@sm120_cu13_required
def test_sm120_det_decode_edge_cases_and_cuda_graph():
    e_dim, h_dim, i_dim, top_k = 32, 2560, 640, 10
    w = _make_nvfp4_moe_problem(e_dim, h_dim, i_dim)
    x = torch.randn((4, h_dim), dtype=torch.bfloat16, device="cuda").contiguous()

    dec = SM120DetNVFP4MoEDecoder(
        hidden_size=h_dim,
        intermediate_size=i_dim,
        top_k=top_k,
        g2_rows=64,
        pipeline_w1=True,
        input_scales_are_reciprocal=True,
    )

    def _run(decoder, x_in, ids_in, tw_in):
        return decoder.run(
            x=x_in,
            topk_ids=ids_in,
            topk_w=tw_in,
            w13=w["w13"],
            w13_sf=w["w13_sf_swiz"].view(torch.uint8),
            g1_alpha=w["g1_alphas"],
            a1_gs=w["a1_gs"],
            w2=w["w2"],
            w2_sf=w["w2_sf_swiz"].view(torch.uint8),
            g2_alpha=w["g2_alphas"],
            a2_gs=w["a2_gs"],
        )

    # 1. All-padded (-1) -> exact zeros
    ids_pad = torch.full((4, top_k), -1, dtype=torch.int32, device="cuda")
    tw_pad = torch.full((4, top_k), 1.0 / top_k, dtype=torch.float32, device="cuda")
    out_pad = _run(dec, x, ids_pad, tw_pad)
    assert torch.equal(out_pad, torch.zeros_like(out_pad))

    # 2. Partial out-of-range expert IDs (-1 and >= E)
    ids_ep = torch.randint(0, e_dim, (4, top_k), dtype=torch.int32, device="cuda")
    ids_ep[:, ::2] = -1
    ids_ep[:, 1] = e_dim + 3
    out_ep = _run(dec, x, ids_ep, tw_pad)
    ref_ep = _ref_moe_fp32(
        x,
        ids_ep,
        tw_pad,
        w["up_w"],
        w["up_sf"],
        w["gate_w"],
        w["gate_sf"],
        w["s2_w1"],
        w["down_w"],
        w["down_sf"],
        w["s2_w2"],
    )
    assert _rel_l2(out_ep, ref_ep) < 0.25

    # 3. Duplicate experts within a single token
    ids_dup = torch.zeros((2, top_k), dtype=torch.int32, device="cuda")
    ids_dup[0, :] = 3
    ids_dup[1, :] = 7
    out_dup = _run(dec, x[:2], ids_dup, tw_pad[:2])
    ref_dup = _ref_moe_fp32(
        x[:2],
        ids_dup,
        tw_pad[:2],
        w["up_w"],
        w["up_sf"],
        w["gate_w"],
        w["gate_sf"],
        w["s2_w1"],
        w["down_w"],
        w["down_sf"],
        w["s2_w2"],
    )
    assert _rel_l2(out_dup, ref_dup) < 0.25

    # 4. Concurrent 2-stream execution with independent workspaces
    dec_a = SM120DetNVFP4MoEDecoder(
        hidden_size=h_dim,
        intermediate_size=i_dim,
        top_k=top_k,
        input_scales_are_reciprocal=True,
    )
    dec_b = SM120DetNVFP4MoEDecoder(
        hidden_size=h_dim,
        intermediate_size=i_dim,
        top_k=top_k,
        input_scales_are_reciprocal=True,
    )
    ids_a = torch.randint(0, e_dim, (4, top_k), dtype=torch.int32, device="cuda")
    ids_b = torch.randint(0, e_dim, (4, top_k), dtype=torch.int32, device="cuda")
    ref_a = _run(dec_a, x, ids_a, tw_pad).clone()
    ref_b = _run(dec_b, x, ids_b, tw_pad).clone()
    torch.cuda.synchronize()
    sa, sb = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(sa):
        conc_a = _run(dec_a, x, ids_a, tw_pad).clone()
    with torch.cuda.stream(sb):
        conc_b = _run(dec_b, x, ids_b, tw_pad).clone()
    torch.cuda.synchronize()
    assert torch.equal(conc_a, ref_a)
    assert torch.equal(conc_b, ref_b)

    # 5. CUDA graph capture & replay bit-exactness + clean done counter
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = _run(dec, x, ids_a, tw_pad)
    for _ in range(3):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, ref_a)
    assert torch.count_nonzero(dec.ws.done).item() == 0


def _make_decode_inputs(num_tokens, top_k, e_dim, h_dim, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(
        (num_tokens, h_dim), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    ids = torch.stack(
        [
            torch.randperm(e_dim, device="cuda", generator=gen)[:top_k]
            for _ in range(num_tokens)
        ]
    ).to(torch.int32)
    tw = torch.softmax(
        torch.randn((num_tokens, top_k), device="cuda", generator=gen), dim=-1
    ).float()
    return x, ids, tw


def _run_decoder(dec, w, x, ids, tw, **overrides):
    kwargs = dict(
        x=x,
        topk_ids=ids,
        topk_w=tw,
        w13=w["w13"],
        w13_sf=w["w13_sf_swiz"].view(torch.uint8),
        g1_alpha=w["g1_alphas"],
        a1_gs=w["a1_gs"],
        w2=w["w2"],
        w2_sf=w["w2_sf_swiz"].view(torch.uint8),
        g2_alpha=w["g2_alphas"],
        a2_gs=w["a2_gs"],
    )
    kwargs.update(overrides)
    return dec.run(**kwargs)


def _ref_for(w, x, ids, tw):
    return _ref_moe_fp32(
        x,
        ids,
        tw,
        w["up_w"],
        w["up_sf"],
        w["gate_w"],
        w["gate_sf"],
        w["s2_w1"],
        w["down_w"],
        w["down_sf"],
        w["s2_w2"],
    )


def _offset_copy(t: torch.Tensor, offset_elems: int) -> torch.Tensor:
    """Contiguous copy of ``t`` that starts ``offset_elems`` elements into its storage."""
    buf = torch.zeros(t.numel() + 64, dtype=t.dtype, device=t.device)
    view = buf[offset_elems : offset_elems + t.numel()].view(t.shape)
    view.copy_(t)
    assert view.is_contiguous()
    return view


@sm120_cu13_required
def test_sm120_det_decode_rejects_misaligned_and_undersized_buffers():
    e_dim, h_dim, i_dim, top_k, num_tokens = 4, 256, 640, 2, 2
    w = _make_nvfp4_moe_problem(e_dim, h_dim, i_dim)
    x, ids, tw = _make_decode_inputs(num_tokens, top_k, e_dim, h_dim)
    dec = SM120DetNVFP4MoEDecoder(
        hidden_size=h_dim,
        intermediate_size=i_dim,
        top_k=top_k,
        input_scales_are_reciprocal=True,
    )
    expected = _run_decoder(dec, w, x, ids, tw).clone()

    # A 16-byte aligned sub-view is still accepted and gives the same output.
    out_ok = _run_decoder(dec, w, _offset_copy(x, 8), ids, tw).clone()
    assert torch.equal(out_ok, expected)

    # BF16 views that start one element into their storage must be rejected.
    with pytest.raises(RuntimeError, match="x must be 16-byte aligned"):
        _run_decoder(dec, w, _offset_copy(x, 1), ids, tw)
    out_bad = _offset_copy(torch.empty_like(expected), 1)
    with pytest.raises(RuntimeError, match="out must be 8-byte aligned"):
        _run_decoder(dec, w, x, ids, tw, out=out_bad)

    # Scale storage holding only expert 0 must be rejected for both GEMMs.
    w13_sf_one = w["w13_sf_swiz"][:1].contiguous().view(torch.uint8)
    with pytest.raises(RuntimeError, match="w13_sf must be"):
        _run_decoder(dec, w, x, ids, tw, w13_sf=w13_sf_one)
    w2_sf_one = w["w2_sf_swiz"][:1].contiguous().view(torch.uint8)
    with pytest.raises(RuntimeError, match="w2_sf must be"):
        _run_decoder(dec, w, x, ids, tw, w2_sf=w2_sf_one)

    torch.cuda.synchronize()
    assert torch.count_nonzero(dec.ws.done).item() == 0
    assert torch.equal(_run_decoder(dec, w, x, ids, tw), expected)


@sm120_cu13_required
@pytest.mark.parametrize(
    ("h_dim", "i_dim"),
    [
        # T=8: GEMM1 requests 48,640 dynamic bytes (< 48 KiB) but its static
        # shared memory pushes the total over the default limit.
        (4864, 640),
        # Same for GEMM2 (I=4864).
        (256, 4864),
    ],
)
def test_sm120_det_decode_dynamic_smem_counts_static_smem(h_dim, i_dim):
    e_dim, top_k, num_tokens = 4, 2, 8
    w = _make_nvfp4_moe_problem(e_dim, h_dim, i_dim)
    x, ids, tw = _make_decode_inputs(num_tokens, top_k, e_dim, h_dim)
    dec = SM120DetNVFP4MoEDecoder(
        hidden_size=h_dim,
        intermediate_size=i_dim,
        top_k=top_k,
        input_scales_are_reciprocal=True,
    )
    out = _run_decoder(dec, w, x, ids, tw).clone()
    assert _rel_l2(out, _ref_for(w, x, ids, tw)) < 0.25
    assert torch.equal(out, _run_decoder(dec, w, x, ids, tw))


@sm120_cu13_required
def test_sm120_det_decode_smem_limit_is_per_kernel():
    # (H, g2_rows) = (6144, 64) and (5120, 128) share one generic GEMM1 kernel;
    # configuring the smaller request must not lower the larger one's limit.
    e_dim, i_dim, top_k, num_tokens = 4, 640, 2, 8
    outs = {}
    for h_dim, g2_rows in ((6144, 64), (5120, 128), (6144, 64)):
        w = _make_nvfp4_moe_problem(e_dim, h_dim, i_dim)
        x, ids, tw = _make_decode_inputs(num_tokens, top_k, e_dim, h_dim)
        dec = SM120DetNVFP4MoEDecoder(
            hidden_size=h_dim,
            intermediate_size=i_dim,
            top_k=top_k,
            g2_rows=g2_rows,
            input_scales_are_reciprocal=True,
        )
        out = _run_decoder(dec, w, x, ids, tw).clone()
        torch.cuda.synchronize()
        if (h_dim, g2_rows) in outs:
            assert torch.equal(out, outs[(h_dim, g2_rows)])
        else:
            assert _rel_l2(out, _ref_for(w, x, ids, tw)) < 0.25
            outs[(h_dim, g2_rows)] = out


@cute_dsl_required
@sm120_cu13_required
@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8])
def test_b12x_wrapper_routes_i640_decode_deterministically(monkeypatch, num_tokens):
    from flashinfer import B12xMoEWrapper
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

    e_dim, h_dim, i_dim, top_k = 32, 2560, 640, 10
    w = _make_nvfp4_moe_problem(e_dim, h_dim, i_dim)
    b12x_w1_sf = convert_sf_to_mma_layout(
        w["w13_sf_swiz"].reshape(
            e_dim * w["w13_sf_swiz"].shape[1], w["w13_sf_swiz"].shape[2]
        ),
        m=2 * i_dim,
        k=h_dim,
        num_groups=e_dim,
    )
    b12x_w2_sf = convert_sf_to_mma_layout(
        w["w2_sf_swiz"].reshape(
            e_dim * w["w2_sf_swiz"].shape[1], w["w2_sf_swiz"].shape[2]
        ),
        m=h_dim,
        k=i_dim,
        num_groups=e_dim,
    )
    x = torch.randn(
        (num_tokens, h_dim), dtype=torch.bfloat16, device="cuda"
    ).contiguous()
    ids = torch.stack(
        [
            torch.randperm(e_dim, device="cuda", dtype=torch.int32)[:top_k]
            for _ in range(num_tokens)
        ]
    ).contiguous()
    tw = (
        torch.softmax(torch.randn((num_tokens, top_k), device="cuda"), dim=-1)
        .float()
        .contiguous()
    )

    wrapper = B12xMoEWrapper(
        num_experts=e_dim,
        top_k=top_k,
        hidden_size=h_dim,
        intermediate_size=i_dim,
        use_cuda_graph=True,
        max_num_tokens=8,
    )
    run_kwargs = dict(
        x=x,
        w1_weight=w["w13"],
        w1_weight_sf=b12x_w1_sf,
        w1_alpha=w["s2_w1"],
        input_global_scale=w["w13_input_scale"].expand(e_dim).contiguous(),
        fc2_input_scale=w["w2_input_scale"].reshape(1).contiguous(),
        w2_weight=w["w2"],
        w2_weight_sf=b12x_w2_sf,
        w2_alpha=w["g2_alphas"],
        token_selected_experts=ids,
        token_final_scales=tw,
    )

    monkeypatch.setattr(md, "_FORCED_BACKEND", None)
    auto_out = wrapper.run(**run_kwargs).clone()
    for _ in range(9):
        assert torch.equal(auto_out, wrapper.run(**run_kwargs))

    monkeypatch.setattr(md, "_FORCED_BACKEND", "det_decode")
    forced_det = wrapper.run(**run_kwargs).clone()
    assert torch.equal(auto_out, forced_det)

    monkeypatch.setattr(md, "_FORCED_BACKEND", "static")
    static_out = wrapper.run(**run_kwargs).clone()
    assert _rel_l2(auto_out, static_out) < 0.05


@cute_dsl_required
@sm120_cu13_required
def test_b12x_wrapper_forced_det_decode_single_slice_intermediate(monkeypatch):
    # n=128 runs on the 256-aligned static family copies, so the det_decode
    # planes must be sized for I=256.
    from flashinfer import B12xMoEWrapper
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

    e_dim, h_dim, i_dim, top_k, num_tokens = 32, 2560, 128, 4, 8
    w = _make_nvfp4_moe_problem(e_dim, h_dim, i_dim)
    b12x_w1_sf = convert_sf_to_mma_layout(
        w["w13_sf_swiz"].reshape(
            e_dim * w["w13_sf_swiz"].shape[1], w["w13_sf_swiz"].shape[2]
        ),
        m=2 * i_dim,
        k=h_dim,
        num_groups=e_dim,
    )
    b12x_w2_sf = convert_sf_to_mma_layout(
        w["w2_sf_swiz"].reshape(
            e_dim * w["w2_sf_swiz"].shape[1], w["w2_sf_swiz"].shape[2]
        ),
        m=h_dim,
        k=i_dim,
        num_groups=e_dim,
    )
    x, ids, tw = _make_decode_inputs(num_tokens, top_k, e_dim, h_dim)
    wrapper = B12xMoEWrapper(
        num_experts=e_dim,
        top_k=top_k,
        hidden_size=h_dim,
        intermediate_size=i_dim,
        use_cuda_graph=True,
        max_num_tokens=8,
    )
    run_kwargs = dict(
        x=x,
        w1_weight=w["w13"],
        w1_weight_sf=b12x_w1_sf,
        w1_alpha=w["s2_w1"],
        input_global_scale=w["w13_input_scale"].expand(e_dim).contiguous(),
        fc2_input_scale=w["w2_input_scale"].reshape(1).contiguous(),
        w2_weight=w["w2"],
        w2_weight_sf=b12x_w2_sf,
        w2_alpha=w["g2_alphas"],
        token_selected_experts=ids,
        token_final_scales=tw,
    )

    monkeypatch.setattr(md, "_FORCED_BACKEND", "det_decode")
    forced_det = wrapper.run(**run_kwargs).clone()
    for _ in range(3):
        assert torch.equal(forced_det, wrapper.run(**run_kwargs))

    monkeypatch.setattr(md, "_FORCED_BACKEND", "static")
    static_out = wrapper.run(**run_kwargs).clone()
    assert _rel_l2(forced_det, static_out) < 0.05
