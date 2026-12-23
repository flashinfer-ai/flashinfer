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
"""flashinfer.deco_attention against an fp32 reference, and the inputs it declines.

DeCo attention quantizes QK to NVFP4 (with low-rank compensation) and PV to FP8 or NVFP4, so its error is far above
BF16 attention's: the bounds below are the measured relative L2 error per PV format and input distribution plus margin.
Every accuracy test runs each PV format the GPU offers: "fp8" on SM100/103/107/120, "nvfp4" on SM120.

Which GPUs are covered is decided from the compute capability and the installed nvidia-cutlass-dsl, not by asking the
operator, so an implementation that fails to load on a covered GPU fails the tests instead of skipping them.
"""

import pytest
import torch

import flashinfer

D = 128
# Relative L2 error of O vs the fp32 reference: max measured over B200, B300, Rubin and RTX PRO 6000 at these shapes
# (fp8: randn 0.126, outlier 0.107, peaky 0.282; nvfp4: 0.177, 0.139, 0.297), x ~1.3.
REL_L2_BOUND = {
    "fp8": {"randn": 0.17, "outlier": 0.14, "peaky": 0.37},
    "nvfp4": {"randn": 0.23, "outlier": 0.18, "peaky": 0.39},
}
PV_FORMATS_BY_CC = {
    (10, 0): ("fp8",),
    (10, 3): ("fp8",),
    (10, 7): ("fp8",),
    (12, 0): ("fp8", "nvfp4"),
}
MIN_DSL = "4.8.0"


def _covered() -> bool:
    """A GPU the kernels target (CUDA device 0 fixes the target) with a DSL they import with."""
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability(0) not in PV_FORMATS_BY_CC:
        return False
    try:
        import cutlass
        from packaging.version import Version
    except ImportError:
        return False
    return Version(getattr(cutlass, "__version__", "0")) >= Version(MIN_DSL)


def _offered() -> tuple:
    return PV_FORMATS_BY_CC.get(torch.cuda.get_device_capability(0), ())


requires_deco = pytest.mark.skipif(
    not _covered(), reason="not a DeCo attention GPU, or no nvidia-cutlass-dsl >= 4.8"
)


def _skip_unless_offered(pv_format):
    if pv_format not in _offered():
        pytest.skip(f"pv_format {pv_format!r} is not offered on this GPU")


def _inputs(B, S, H, dist, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = (torch.randn(B, S, H, D, device="cuda", generator=g) for _ in range(3))
    if dist == "outlier":
        ch = torch.randperm(D, generator=torch.Generator().manual_seed(seed))[:4].cuda()
        q[..., ch] *= 10
        k[..., ch] *= 10
    elif dist == "peaky":
        q *= 2
        k *= 2
    return tuple(t.to(torch.bfloat16) for t in (q, k, v))


def _reference(q, k, v, n=None):
    """fp32 softmax(q k^T / sqrt(D)) v per batch element and head over the first n tokens."""
    B, S, H, _ = q.shape
    n = S if n is None else n
    qf, kf, vf = (x[:, :n].float().transpose(1, 2) for x in (q, k, v))
    s = (qf @ kf.transpose(-1, -2)) * D**-0.5
    return (torch.softmax(s, dim=-1) @ vf).transpose(1, 2)


def _rel_l2(o, ref):
    return (
        torch.linalg.vector_norm(o.float() - ref) / torch.linalg.vector_norm(ref)
    ).item()


@requires_deco
@pytest.mark.parametrize("pv_format", ["fp8", "nvfp4"])
@pytest.mark.parametrize("dist", ["randn", "outlier", "peaky"])
@pytest.mark.parametrize("B,S,H", [(1, 4096, 4), (2, 1000, 2)])
def test_deco_attention_vs_fp32(B, S, H, dist, pv_format):
    _skip_unless_offered(pv_format)
    q, k, v = _inputs(B, S, H, dist)
    out = flashinfer.deco_attention(q, k, v, pv_format=pv_format)
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    bound = REL_L2_BOUND[pv_format][dist]
    err = _rel_l2(out, _reference(q, k, v))
    assert err < bound, f"rel L2 {err:.4f} >= {bound} ({pv_format}, {dist})"


@requires_deco
def test_deco_attention_two_step_matches_one_call():
    B, S, H = 1, 2048, 2
    q, k, v = _inputs(B, S, H, "randn", seed=1)
    ws = torch.empty(
        flashinfer.deco_attention_workspace_size(B, S, H, q.device),
        dtype=torch.uint8,
        device="cuda",
    )
    out = torch.empty_like(q)
    ops = flashinfer.deco_attention_prepare(q, k, v, ws)
    assert isinstance(ops, flashinfer.DecoAttentionOperands)
    flashinfer.deco_attention_run(ops, out)
    assert torch.equal(out, flashinfer.deco_attention(q, k, v, workspace=ws))


@requires_deco
@pytest.mark.parametrize("pv_format", ["fp8", "nvfp4"])
def test_deco_attention_valid_seq_lens(pv_format):
    _skip_unless_offered(pv_format)
    B, S, H, n = 2, 2048, 2, 1500
    q, k, v = _inputs(B, S, H, "randn", seed=2)
    lens = torch.tensor([S, n], dtype=torch.int32, device="cuda")
    out = flashinfer.deco_attention(q, k, v, pv_format=pv_format, valid_seq_lens=lens)
    bound = REL_L2_BOUND[pv_format]["randn"]
    assert torch.all(out[1, n:] == 0)
    assert _rel_l2(out[1:, :n], _reference(q[1:], k[1:], v[1:], n)) < bound
    assert _rel_l2(out[:1], _reference(q[:1], k[:1], v[:1])) < bound


@requires_deco
@pytest.mark.parametrize(
    "options",
    [
        {"rank": [16, 48]},
        {"rank": (None, 16)},
        {"rank": 0},
        {"bases": "separate"},
        {"rescale_threshold": 0.0},
    ],
    ids=["rank_list", "rank_default_q", "rank_0", "bases_separate", "rescale_0"],
)
def test_deco_attention_backend_options(options):
    q, k, v = _inputs(1, 2048, 2, "outlier", seed=4)
    out = flashinfer.deco_attention(q, k, v, backend_options=options)
    assert torch.isfinite(out).all()
    # rank 0 drops the compensation: NVFP4 QK alone.
    bound = REL_L2_BOUND["fp8"]["outlier"] * (2 if options.get("rank") == 0 else 1)
    assert _rel_l2(out, _reference(q, k, v)) < bound


@requires_deco
def test_deco_attention_basis_reuse_matches():
    B, S, H = 1, 2048, 2
    q, k, v = _inputs(B, S, H, "randn", seed=5)
    size = flashinfer.deco_attention_workspace_size(B, S, H, q.device)
    ws1, ws2 = (torch.empty(size, dtype=torch.uint8, device="cuda") for _ in range(2))
    out1, out2 = torch.empty_like(q), torch.empty_like(q)
    ops = flashinfer.deco_attention_prepare(q, k, v, ws1)
    flashinfer.deco_attention_run(ops, out1)
    basis = ops.operands.basis.clone()
    reuse = flashinfer.deco_attention_prepare(
        q, k, v, ws2, backend_options={"basis": basis}
    )
    flashinfer.deco_attention_run(reuse, out2)
    assert torch.equal(out1, out2)


@requires_deco
def test_deco_attention_caller_rows_with_valid_seq_lens():
    # TensorRT-LLM VisualGen's draw (1/64 of the tokens, at least 1024) within each valid prefix.
    from flashinfer.cute_dsl.attention.deco_attention import sample_rows

    B, S, H, n = 2, 4096, 2, 3000
    q, k, v = _inputs(B, S, H, "randn", seed=6)
    lens = torch.tensor([S, n], dtype=torch.int32, device="cuda")
    tokens = torch.arange(S, device="cuda")[None] < lens[:, None]
    rows = sample_rows(S, q.device, None, tokens, rate=1 / 64, min_rows=1024)
    out = flashinfer.deco_attention(
        q, k, v, valid_seq_lens=lens, backend_options={"rows": rows}
    )
    bound = REL_L2_BOUND["fp8"]["randn"]
    assert torch.all(out[1, n:] == 0)
    assert _rel_l2(out[1:, :n], _reference(q[1:], k[1:], v[1:], n)) < bound
    assert _rel_l2(out[:1], _reference(q[:1], k[:1], v[:1])) < bound


@requires_deco
def test_deco_attention_single_token_strides():
    # Contiguous with S == 1 but stride(1) != H * D: is_contiguous() ignores the stride of a size-1 dimension.
    B, H = 3, 2
    q, k, v = _inputs(B, 1, H, "randn", seed=3)
    odd = [
        torch.empty(1, B, H, D, dtype=x.dtype, device=x.device).transpose(0, 1).copy_(x)
        for x in (q, k, v)
    ]
    assert all(x.is_contiguous() and x.stride(1) != H * D for x in odd)
    # SM120's FP8-PV kernel takes at least one key tile; its NVFP4-PV kernel takes one token.
    pv = "nvfp4" if "nvfp4" in _offered() else "fp8"
    assert torch.equal(
        flashinfer.deco_attention(*odd, pv_format=pv),
        flashinfer.deco_attention(q, k, v, pv_format=pv),
    )


@requires_deco
@pytest.mark.parametrize(
    "case",
    ["head_dim_64", "fp16", "backend_name", "backend_option", "pv_format"],
)
def test_deco_attention_declines(case):
    q, k, v = _inputs(1, 512, 1, "randn")
    kwargs = {}
    exc, match = ValueError, None
    if case == "head_dim_64":
        q, k, v = (x[..., :64].contiguous() for x in (q, k, v))
        match = "shape"
    elif case == "fp16":
        q, k, v = (x.half() for x in (q, k, v))
        match = "BF16"
    elif case == "backend_name":
        kwargs["backend"] = "cute_dsl"
        match = "backend"
    elif case == "backend_option":
        kwargs["backend_options"] = {"not_an_option": 1}
        exc, match = NotImplementedError, "backend_options"
    elif case == "pv_format":
        kwargs["pv_format"] = "int8" if "nvfp4" in _offered() else "nvfp4"
        exc, match = NotImplementedError, "pv_format"
    with pytest.raises(exc, match=match):
        flashinfer.deco_attention(q, k, v, **kwargs)


@pytest.mark.skipif(
    not torch.cuda.is_available() or _covered(),
    reason="covers GPUs without an implementation",
)
def test_deco_attention_unsupported_gpu_declines():
    with pytest.raises(NotImplementedError):
        flashinfer.deco_attention_workspace_size(1, 256, 1)
