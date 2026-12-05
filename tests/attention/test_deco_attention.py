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
BF16 attention's: the bounds below are the measured relative L2 error per input distribution plus margin.
"""

import pytest
import torch

import flashinfer

D = 128
# Relative L2 error of O vs the fp32 reference. Max measured on B300 at these shapes: randn 0.126, outlier 0.107,
# peaky 0.282; bound = measured x ~1.3.
REL_L2_BOUND = {"randn": 0.17, "outlier": 0.14, "peaky": 0.37}


def _supported() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        flashinfer.deco_attention_workspace_size(1, 256, 1)
    except NotImplementedError:
        return False
    return True


requires_deco = pytest.mark.skipif(
    not _supported(), reason="no DeCo attention implementation for this GPU / DSL"
)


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
@pytest.mark.parametrize("dist", ["randn", "outlier", "peaky"])
@pytest.mark.parametrize("B,S,H", [(1, 4096, 4), (2, 1000, 2)])
def test_deco_attention_vs_fp32(B, S, H, dist):
    q, k, v = _inputs(B, S, H, dist)
    out = flashinfer.deco_attention(q, k, v)
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    err = _rel_l2(out, _reference(q, k, v))
    assert err < REL_L2_BOUND[dist], (
        f"rel L2 {err:.4f} >= {REL_L2_BOUND[dist]} ({dist})"
    )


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
def test_deco_attention_valid_seq_lens():
    B, S, H, n = 2, 2048, 2, 1500
    q, k, v = _inputs(B, S, H, "randn", seed=2)
    lens = torch.tensor([S, n], dtype=torch.int32, device="cuda")
    out = flashinfer.deco_attention(q, k, v, valid_seq_lens=lens)
    assert torch.all(out[1, n:] == 0)
    assert (
        _rel_l2(out[1:, :n], _reference(q[1:], k[1:], v[1:], n)) < REL_L2_BOUND["randn"]
    )
    assert _rel_l2(out[:1], _reference(q[:1], k[:1], v[:1])) < REL_L2_BOUND["randn"]


@requires_deco
@pytest.mark.parametrize(
    "case",
    ["head_dim_64", "fp16", "backend_name", "backend_option"],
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
    with pytest.raises(exc, match=match):
        flashinfer.deco_attention(q, k, v, **kwargs)


@pytest.mark.skipif(
    not torch.cuda.is_available() or _supported(),
    reason="covers GPUs without an implementation",
)
def test_deco_attention_unsupported_gpu_declines():
    with pytest.raises(NotImplementedError):
        flashinfer.deco_attention_workspace_size(1, 256, 1)
