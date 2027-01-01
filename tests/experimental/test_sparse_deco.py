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

import itertools

import pytest
import torch

from flashinfer.sparse_deco import sparse_deco_attention
from flashinfer.utils import get_compute_capability


@pytest.mark.parametrize(
    "q_block, kv_block", [(64, 128), (128, 64), (64, 64), (256, 128)]
)
def test_block_sizes(q_block, kv_block):
    t = torch.empty(0)
    with pytest.raises(ValueError, match="both be 128"):
        sparse_deco_attention(t, t, t, t, q_block_size=q_block, kv_block_size=kv_block)


def _unpack(codes, scales):
    # Invert the NVFP4 scale-atom layout independently of the kernel.
    b, s, h, _ = codes.shape
    data = codes.transpose(1, 2)[..., :96].int()
    idx = torch.stack((data & 15, data >> 4), -1).flatten(-2)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=data.device)
    elem = lut[idx & 7] * (1 - 2 * (idx >> 3))
    sf = scales.view(torch.float8_e4m3fn).float().reshape(b, h, -1, 3, 32, 4, 4)
    sf = sf.permute(0, 1, 2, 5, 4, 3, 6).reshape(b, h, s, 12)
    return (elem * sf.repeat_interleave(16, -1)).view(b, h, -1, 128, 192)


def _reference(buf, ids, skip_mass, skip_mean):
    q, k = [_unpack(buf[name + "4"], buf[name + "_sf"]) for name in ("q", "k")]
    b, h, n, _, _ = q.shape
    v = buf["v8"].transpose(1, 2).float().reshape(b, h, n, 128, 128)
    sm120 = "v_flags" in buf
    means = buf["v_mean"][:, :, ::8] if sm120 else buf["v_mean"]
    shift = 4
    out = torch.zeros_like(v)
    mass = torch.zeros_like(out[..., 0])
    anchor = torch.full_like(mass, -torch.inf)
    bi = torch.arange(b, device=ids.device)[:, None, None]
    hi = torch.arange(h, device=ids.device)[None, :, None]
    for index in ids.long().unbind(-1):
        block = (bi, hi, index)
        score = (q @ k[block].transpose(-1, -2)) * buf["score_scale"]
        maximum = score.amax(-1)
        # Both paths use lazy rescaling and I-ExpCast. Interpolate in the
        # bit pattern of a half, then round the landed values to E4M3.
        new = torch.where(maximum > anchor + shift, maximum, anchor)
        bias = ((15 + shift - new[..., None]) * 1024).round()
        bits = (score * 1024 + bias).round()
        p = bits.clamp(0, 0x7BFF).short().view(torch.float16).float()
        p = p.to(torch.float8_e4m3fn).float()
        alpha = torch.exp2(anchor - new)
        weight = p.sum(-1)
        correction = weight
        if sm120:
            # The warp builds its normalizer in half2 and casts the
            # reduce-scattered 16-key sums to BF16 for the means MMA.
            x = p.half().unflatten(-1, (4, 2, 2, 4, 2))
            x = x[..., 0] + x[..., 1]
            x = x[..., 0, :] + x[..., 1, :]
            lo = x[..., 0] + x[..., 2]
            upper = x[..., 1] + x[..., 3]
            correction = (lo + upper).bfloat16().float().sum((-1, -2))
            a, b1, c, d = x.unbind(-3)
            weight = ((a + b1) + (c + d)).float().sum((-1, -2))
        mass = mass * alpha
        if skip_mass:
            rows = 16 if sm120 else 128
            fragments = p.reshape(b, h, n, -1, rows, 4, 32)
            threshold = 0.0008 * mass.reshape(b, h, n, -1, rows, 1)
            active = (fragments.sum(-1) > threshold).any(-2, keepdim=True)
            p = (fragments * active[..., None]).reshape_as(p)
        pv = p @ v[block]
        if not skip_mean:
            pv += correction[..., None] * means.float()[block].unsqueeze(-2)
        out = out * alpha[..., None] + pv
        mass += weight
        anchor = new
    out = out * (buf["v8_scale"] / mass)[..., None]
    lse = (anchor - shift + mass.log2()) * 0.6931471805599453
    return out.flatten(2, 3).transpose(1, 2), lse.flatten(2, 3)


def _inputs(blocks, keep):
    torch.manual_seed(101)
    q, k, v = torch.randn(
        3, 2, blocks * 128, 2, 128, device="cuda", dtype=torch.bfloat16
    )
    ids = (
        torch.rand(2, 2, blocks, blocks, device=q.device)
        .topk(keep)
        .indices.sort()
        .values.int()
    )
    return q, k, v, ids


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3), (12, 0)),
    reason="requires SM100, SM103 or SM120",
)
class TestSparseDeco:
    @pytest.mark.parametrize("blocks,keep", [(1, 1), (5, 3), (4, 4), (17, 9)])
    @pytest.mark.parametrize(
        "skip_mass,skip_mean", itertools.product((False, True), repeat=2)
    )
    def test_reference(self, blocks, keep, skip_mass, skip_mean):
        from flashinfer.experimental.deco_bsa import prepare

        q, k, v, ids = _inputs(blocks, keep)
        v.add_(3)
        buf = prepare(q, k, v, None, skip_mean)
        expected, z = _reference(buf, ids, skip_mass, skip_mean)
        out, lse = sparse_deco_attention(
            q, k, v, ids, pv_mass_skip=skip_mass, skip_v_mean_compensation=skip_mean
        )
        torch.testing.assert_close(out.float(), expected, rtol=0.005, atol=0.001)
        torch.testing.assert_close(lse, z, rtol=1e-5, atol=5e-4)

    def test_long_lists(self):
        # Stress repeated reuse of the K/V stages and the last, odd step.
        # With zero logits each complete block has equal weight.
        blocks, keep = 263, 251
        q = torch.zeros(1, blocks * 128, 1, 128, device="cuda", dtype=torch.bfloat16)
        values = (torch.arange(blocks, device=q.device) % 16).float()
        v = (
            values.repeat_interleave(128)
            .view(1, -1, 1, 1)
            .expand_as(q)
            .bfloat16()
            .contiguous()
        )
        ids = (
            torch.rand(1, 1, blocks, blocks, device=q.device)
            .topk(keep)
            .indices.sort()
            .values.int()
        )
        out, lse = sparse_deco_attention(q, q.clone(), v, ids)
        expected = values[ids.long()].mean(-1).repeat_interleave(128, -1)
        torch.testing.assert_close(
            out,
            expected.transpose(1, 2).unsqueeze(-1).expand_as(out).bfloat16(),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(lse, torch.full_like(lse, keep * 128).log())

    def test_invalid_lists(self):
        q, k, v, ids = _inputs(4, 2)
        ids[0, 0, :, :] = torch.tensor(
            [[-1, 1], [2, 2], [1, 4], [2, 0]], device=q.device
        )
        out, lse = sparse_deco_attention(q, k, v, ids)
        assert out[0, :, 0].isnan().all() and lse[0, 0].isnan().all()
        assert out[0, :, 1].isfinite().all() and lse[0, 1].isfinite().all()

    def test_graph(self):
        q, k, v, ids = _inputs(4, 2)

        def run():
            return sparse_deco_attention(
                q, k, v, ids, pv_mass_skip=True, skip_v_mean_compensation=True
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out, lse = run()
            q.neg_()
            ids.copy_(ids.flip(2))
            graph.replay()
            expected, z = run()
            torch.testing.assert_close(out, expected, atol=0, rtol=0)
            torch.testing.assert_close(lse, z, atol=0, rtol=0)
        torch.cuda.current_stream().wait_stream(stream)

    @pytest.mark.parametrize("skip_mean", [False, True])
    def test_low_mass_fragments(self, skip_mean):
        from flashinfer.experimental.deco_bsa import attention, prepare

        # Log2 scores by tile: [0], [-12, 0, 0, 0], [-12]. The second
        # tile loses exactly one fragment, the last loses all four.
        q, k, v, ids = _inputs(3, 3)
        buf = prepare(q, k, v, None, False)
        buf["score_scale"].fill_(1 / 16)
        buf["v8_scale"].fill_(1)
        buf["q4"].fill_(0x22)
        buf["k4"].zero_()
        buf["k4"][:, 128:160].fill_(0xAA)
        buf["k4"][:, 256:].fill_(0xAA)
        buf["q_sf"].fill_(0x38)
        buf["k_sf"].fill_(0x38)
        buf["v8"].zero_()
        buf["v8"][:, 128:160].fill_(448)
        buf["v8"][:, 256:].fill_(448)
        buf["v_mean"].zero_()
        if not skip_mean:
            if "v_flags" in buf:
                buf["v_mean"][:, :, 16:24].fill_(128)
            else:
                buf["v_mean"][:, :, 2].fill_(128)
        default, z0 = attention(buf, ids, False, skip_mean)
        actual, z = attention(buf, ids, True, skip_mean)
        expected, expected_z = _reference(buf, ids, True, skip_mean)
        assert torch.all(default > actual)
        torch.testing.assert_close(actual, expected.bfloat16(), atol=0, rtol=0)
        torch.testing.assert_close(z, z0, atol=1e-6, rtol=0)
        torch.testing.assert_close(z, expected_z, atol=1e-6, rtol=0)

    def test_raw_v(self):
        # An uncentered quantizer must retain a constant V even with no correction.
        q, k, v, ids = _inputs(3, 2)
        q.zero_()
        for value in (0, 1024):
            v.fill_(value)
            out, lse = sparse_deco_attention(
                q, k, v, ids, skip_v_mean_compensation=True
            )
            torch.testing.assert_close(out, v, rtol=0, atol=0)
            torch.testing.assert_close(lse, torch.full_like(lse, 256).log())

    def test_metadata(self):
        q, k, v, ids = _inputs(3, 2)
        with pytest.raises(ValueError, match="block_indices"):
            sparse_deco_attention(q, k, v, ids.long())
        with pytest.raises(ValueError, match="block_indices"):
            sparse_deco_attention(q, k, v, ids[..., :0])
        with pytest.raises(ValueError, match="divisible by 128"):
            sparse_deco_attention(q[:, :-1], k, v, ids)
        with pytest.raises(ValueError, match="BF16"):
            sparse_deco_attention(q, k.float(), v, ids)
