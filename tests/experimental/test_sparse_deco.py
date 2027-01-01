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
import math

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
    if sm120:
        j = torch.arange(128, device=ids.device)
        # The four 8-key groups have lane rotations 0, 4, 3, 7 in
        # logical key order. Match both levels of the half2 sum tree.
        perm = j ^ (j // 16 % 2 * 3) ^ (j // 8 % 2 * 4)
    pending = pending_mean = None
    for step, index in enumerate(ids.long().unbind(-1)):
        block = (bi, hi, index)
        score = (q @ k[block].transpose(-1, -2)) * buf["score_scale"]
        maximum = score.amax(-1)
        # Both paths use lazy rescaling and I-ExpCast. Interpolate in the
        # bit pattern of a half, then round the landed values to E4M3.
        move = maximum > anchor + shift
        if sm120:
            # A warp checks overflow in rounded half bits, and only
            # then computes exact peaks for its sixteen query rows.
            limit = (
                maximum.double() * 1024
                + ((15 + shift - anchor.double()) * 1024).round()
            ).round()
            overflow = (limit > (15 + 2 * shift) * 1024).unflatten(-1, (8, 16)).any(-1)
            move &= overflow.repeat_interleave(16, -1)
        new = torch.where(move, maximum, anchor)
        # A subnormal FMA rounds directly onto the integer grid. FP32
        # addition followed by round() can round twice near a midpoint.
        bias = ((15 + shift - new[..., None].double()) * 1024).round()
        bits = (score.double() * 1024 + bias).round()
        p = bits.clamp(0, 0x7BFF).short().view(torch.float16).float()
        p = p.to(torch.float8_e4m3fn).float()
        alpha = torch.exp2(anchor - new)
        weight = p.sum(-1)
        correction = weight
        if sm120:
            # Reproduce the denominator's FP16 partials over 16 keys.
            x = p.index_select(-1, perm).half().unflatten(-1, (4, 2, 2, 4, 2))
            x = x[..., 0, :, :] + x[..., 1, :, :]
            x = x[..., 0] + x[..., 1]
            a, b1, c, d = x.unbind(-3)
            weight = ((a + b1) + (c + d)).float().sum((-1, -2))
            # Only the prologue and optional vote use a separate
            # reduce-scatter. The default loop retains FP32 partials.
            correction = weight
            if step == 0 or skip_mass:
                lo = x[..., 0] + x[..., 2]
                upper = x[..., 1] + x[..., 3]
                parts = (lo + upper).bfloat16().float()
                correction = parts.sum((-1, -2))
            if skip_mass and not skip_mean:
                if step % 2:
                    scaled = pending * alpha[..., None, None]
                    residual = (scaled.bfloat16().float() - scaled).sum((-1, -2))
                else:
                    pending, pending_mean = parts, means[block].float()
        mass = mass * alpha
        if skip_mass:
            rows = 16 if sm120 else 128
            fragments = p.reshape(b, h, n, -1, rows, 4, 32)
            threshold = 0.0008 * mass.reshape(b, h, n, -1, rows, 1)
            sums = (
                parts.sum(-1).reshape_as(fragments[..., 0])
                if sm120
                else fragments.sum(-1)
            )
            active = (sums > threshold).any(-2, keepdim=True)
            p = (fragments * active[..., None]).reshape_as(p)
        pv = p @ v[block]
        if not skip_mean:
            pv += correction[..., None] * means.float()[block].unsqueeze(-2)
            if sm120 and skip_mass and step % 2:
                pv += residual[..., None] * pending_mean.unsqueeze(-2)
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


# Even a CUDA runner without the target SM can check the public API before JIT.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors")
def test_metadata():
    q, k, v, ids = _inputs(3, 2)
    with pytest.raises(ValueError, match="block_indices"):
        sparse_deco_attention(q, k, v, ids.long())
    with pytest.raises(ValueError, match="block_indices"):
        sparse_deco_attention(q, k, v, ids[..., :0])
    with pytest.raises(ValueError, match="divisible by 128"):
        sparse_deco_attention(q[:, :-1], k, v, ids)
    for bad in (
        ids[0],
        ids.expand(2, 2, 3, 2).transpose(1, 2),
        ids[..., :1],
        ids.repeat(1, 1, 1, 2),
    ):
        with pytest.raises(ValueError, match="block_indices"):
            sparse_deco_attention(q, k, v, bad)
    with pytest.raises(ValueError, match="BF16"):
        sparse_deco_attention(q, k.float(), v, ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors")
@pytest.mark.parametrize("which", range(4), ids=["q", "k", "v", "block_indices"])
def test_workspace_overlap(which):
    args = list(_inputs(3, 2))
    x = args[which]
    storage = torch.empty(x.nbytes + 512, device=x.device, dtype=torch.uint8)
    # An interior slice catches implementations that only compare base pointers.
    args[which] = storage[256:-256].view(x.dtype).view_as(x)
    args[which].copy_(x)
    with pytest.raises(ValueError, match="workspace must not overlap"):
        sparse_deco_attention(*args, workspace=storage)
    assert torch.equal(args[which], x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors")
def test_workspace_metadata():
    args = _inputs(3, 2)
    storage = torch.empty(512, dtype=torch.uint8, device="cuda")
    for bad in (
        storage[1:],
        storage[::2],
        storage.view(2, -1),
        storage.float(),
        storage.cpu(),
    ):
        with pytest.raises(ValueError, match="workspace"):
            sparse_deco_attention(*args, workspace=bad)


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

    @pytest.mark.parametrize(
        "b,h,n,keep",
        [(1, 1, 2, 1), (3, 1, 7, 4), (1, 3, 11, 5), (1, 8, 13, 3), (2, 1, 33, 9)],
    )
    def test_packed(self, b, h, n, keep):
        from flashinfer.experimental.deco_bsa import attention, prepare

        # Cover the range of legal E2M1 nibbles, including signed zeros
        # and half-way rounding in the first tile's I-ExpCast bias.
        torch.manual_seed(589)
        x = torch.zeros(b, n * 128, h, 128, device="cuda", dtype=torch.bfloat16)
        buf = prepare(x, x, x, None, False)
        for key in ("q4", "k4"):
            buf[key].random_(0, 256)
        for key in ("q_sf", "k_sf"):
            buf[key].random_(0, 3).mul_(8).add_(40)
        buf["score_scale"].fill_(1 / 32)
        buf["v8_scale"].fill_(1 / 32)
        buf["v8"].copy_(torch.randn_like(x) * 32)
        means = buf["v_mean"]
        mu = torch.randn(b, h, n, 128, device=x.device, dtype=x.dtype) * 8
        means.copy_(mu.repeat_interleave(8, 2) if "v_flags" in buf else mu)
        ids = (
            torch.rand(b, h, n, n, device=x.device)
            .topk(keep)
            .indices.sort()
            .values.int()
        )
        ref, z = _reference(buf, ids, False, False)
        out, lse = attention(buf, ids, False, False)
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=5e-3)
        torch.testing.assert_close(lse, z, atol=5e-5, rtol=1e-5)
        again, z2 = attention(buf, ids, False, False)
        assert torch.equal(again, out) and torch.equal(lse, z2)

    @pytest.mark.parametrize("offset", [-1, 0, 1])
    def test_expcast_rounding(self, offset):
        from flashinfer.experimental.deco_bsa import attention, prepare

        # Straddle a half-integer on the I-ExpCast grid by one FP32 ULP.
        # Head 0 exercises score landing, head 1 the anchor bias. Rounding
        # the sum first in FP32 erases the distinction at offset +1.
        scale = (64.5 + offset * 2**-17) / 1024
        x = torch.zeros(1, 128, 2, 128, device="cuda", dtype=torch.bfloat16)
        buf = prepare(x, x, x, None, False)
        for name in ("q_sf", "k_sf"):
            buf[name].fill_(0x38)
        buf["q4"].zero_()[..., 0] = 0x02  # one +1 per query
        buf["k4"].zero_()
        buf["k4"][:, 64:, 0, 0] = 0x0A  # scores (0, -scale)
        buf["k4"][:, :64, 1, 0] = 0x02  # scores (scale, 0)
        buf["score_scale"].fill_(scale)
        buf["v8_scale"].fill_(1)
        buf["v_mean"].zero_()
        x[:, :64] = 1
        x[:, 64:] = -1
        buf["v8"].copy_(x)
        ids = torch.zeros(1, 2, 1, 1, device=x.device, dtype=torch.int32)
        out, lse = attention(buf, ids, False, False)

        # The first half has weight 16. The second lands on 15.5 (ties
        # to 16 in E4M3), or one half-precision step below it (rounds to 15).
        low = 15 if offset > 0 else 16
        expected = torch.full_like(out, (16 - low) / (16 + low))
        assert torch.equal(out, expected)
        z = torch.full_like(lse, math.log(64 * (16 + low) / 16))
        z[:, 1] += scale * math.log(2)
        torch.testing.assert_close(lse, z, rtol=0, atol=2e-6)

    @pytest.mark.parametrize("b,n,h", [(1, 1, 1), (8, 17, 1), (3, 5, 7), (1, 16, 8)])
    def test_v_encoding(self, b, n, h):
        from flashinfer.experimental.deco_bsa import prepare
        from flashinfer.deco import (
            deco_attention_prepare,
            deco_attention_workspace_size,
        )

        torch.manual_seed(17)
        q, k, v = torch.randn(
            3, b, n * 128, h, 128, device="cuda", dtype=torch.bfloat16
        )
        v[:, ::5, :, 0] = 0
        v[0, :128, 0, 1] = 2**16
        v[..., 2] = 0
        sz = deco_attention_workspace_size(b, n * 128, h, q.device, "fp8")
        w = torch.empty(sz, dtype=torch.uint8, device=q.device)
        ref = deco_attention_prepare(q, k, v, w, "fp8").operands.buffers
        got = prepare(q, k, v, None, False)
        for name in ("v_mean", "v8", "v8_scale", "score_scale", "q_sf", "k_sf"):
            assert torch.equal(
                ref[name].view(torch.uint8), got[name].view(torch.uint8)
            ), name

    @pytest.mark.parametrize("keep", [31, 32])
    def test_alternating_row_anchors(self, keep):
        from flashinfer.experimental.deco_bsa import attention, prepare

        # The packed dot products rise by six, three, zero or minus six
        # per tile on adjacent rows. Their anchors move every tile, every
        # other tile, or only on the first tile. Exercise both final writers.
        n = 32
        x = torch.zeros(1, n * 128, 1, 128, device="cuda", dtype=torch.bfloat16)
        buf = prepare(x, x, x, None, False)
        for row, code in enumerate((0x22, 0x11, 0x00, 0xAA)):
            buf["q4"][:, row::4].fill_(code)
        buf["k4"].zero_()
        for tile in range(n):
            buf["k4"][:, tile * 128 : (tile + 1) * 128, :, : 3 * (tile + 1)].fill_(0x22)
        buf["q_sf"].fill_(0x38)
        buf["k_sf"].fill_(0x38)
        buf["score_scale"].fill_(1)
        buf["v8"].zero_()
        buf["v8_scale"].fill_(1)
        means = torch.arange(n, device=x.device, dtype=x.dtype) + 1
        if "v_flags" in buf:
            means = means.repeat_interleave(8)
        buf["v_mean"].copy_(means[:, None])
        ids = (
            torch.arange(keep, dtype=torch.int32, device=x.device)
            .expand(1, 1, n, keep)
            .contiguous()
        )
        expected, z = _reference(buf, ids, False, False)
        out, lse = attention(buf, ids, False, False)
        torch.testing.assert_close(out.float(), expected, atol=1e-3, rtol=5e-3)
        torch.testing.assert_close(lse, z, atol=5e-5, rtol=1e-5)

    @pytest.mark.parametrize("keep", [7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33])
    @pytest.mark.parametrize("skip_mass", [False, True])
    def test_mean_batch_boundaries(self, keep, skip_mass):
        from flashinfer.experimental.deco_bsa import attention, prepare

        # Exercise short and long lists, partial groups, and reuse of a
        # mean buffer. A single elevated score makes the probability
        # sum inexact in BF16. The large key moves the anchor mid-batch.
        n = max(keep, 25)
        x = torch.zeros(1, 128 * n, 2, 128, device="cuda", dtype=torch.bfloat16)
        buf = prepare(x, x, x, None, False)
        buf["q4"].fill_(0x22)
        buf["k4"].zero_()
        buf["k4"][:, ::128, :, :32].fill_(0x22)
        buf["k4"][:, 5 * 128, 1, :96].fill_(0x77)
        buf["q_sf"].fill_(0x38)
        buf["k_sf"].fill_(0x38)
        buf["score_scale"].fill_(1 / 256)
        buf["v8"].zero_()
        buf["v8_scale"].fill_(1)
        means = torch.arange(n, device=x.device, dtype=x.dtype) - 12
        if "v_flags" in buf:
            means = means.repeat_interleave(8)
        buf["v_mean"].copy_(means[:, None])
        ids = (
            torch.arange(keep, device=x.device, dtype=torch.int32)
            .expand(1, 2, n, keep)
            .contiguous()
        )
        expected, z = _reference(buf, ids, skip_mass, False)
        out, lse = attention(buf, ids, skip_mass, False)
        torch.testing.assert_close(out.float(), expected, atol=1e-3, rtol=5e-3)
        torch.testing.assert_close(lse, z, atol=5e-5, rtol=1e-5)

    @pytest.mark.parametrize("skip_mass", [False, True])
    @pytest.mark.parametrize("tiny", [False, True])
    def test_full_weight_cancellation(self, tiny, skip_mass):
        from flashinfer.experimental.deco_bsa import attention, prepare

        x = torch.zeros(1, 256, 1, 128, device="cuda", dtype=torch.bfloat16)
        buf = prepare(x, x, x, None, False)
        for name in ("q_sf", "k_sf"):
            buf[name].fill_(0x38)
        buf["q4"].fill_(0x22)
        keys = buf["k4"].zero_()
        buf["score_scale"].fill_(1)
        buf["v8_scale"].fill_(1)
        buf["v8"].zero_()
        means = buf["v_mean"].zero_().unflatten(2, (2, -1))
        if tiny:
            # The second tile raises the anchor by 120 binades. Scaling
            # the first tile's mass gives 2^-109. Its large mean makes
            # the contribution visible even after BF16 output rounding.
            keys[:, 128, :, :60] = 0x22
            means[:, :, 0] = float(2**110)
            value = 2.0 / 16
        else:
            # The masses are 1777 + 2^-9 and 1777. Each starts with
            # 111 * 16 + 1. Opposite V means cancel the high and middle
            # BF16 components, leaving only the third component.
            # Keep the small value in a separate 16-key group so it
            # is also representable by SM120's native partial sums.
            keys[:, 111::128, :, :2] = 0xAA
            keys[:, 112:128, :, :8] = 0xAA
            keys[:, 240:256, :, :8] = 0xAA
            keys[:, 112, :, 6] = 0x0A
            keys[:, 112, :, 7] = 0
            means[:, :, 0] = 1
            means[:, :, 1] = -1
            value = 2**-9 / (3554 + 2**-9)
        ids = torch.tensor([0, 1], dtype=torch.int32, device=x.device)
        ids = ids.expand(1, 1, 2, 2).contiguous()
        out, lse = attention(buf, ids, skip_mass, False)
        assert torch.equal(out, torch.full_like(out, value))
        assert torch.isfinite(lse).all()

    def test_sm120_reuse_normalizer_partials(self):
        from flashinfer.experimental.deco_bsa import attention, prepare

        if get_compute_capability(torch.device("cuda")) != (12, 0):
            pytest.skip("SM120 partial-sum layout")
        x = torch.zeros(1, 256, 1, 128, device="cuda", dtype=torch.bfloat16)
        buf = prepare(x, x, x, None, False)
        for name in ("q_sf", "k_sf"):
            buf[name].fill_(0x38)
        buf["q4"].fill_(0x22)
        buf["k4"].zero_()
        # One score on the second tile is -36/32. I-ExpCast gives
        # 7.5 instead of 16. The normalizer retains that half unit,
        # whereas rounding a separate 247.5 partial to BF16 loses it.
        buf["k4"][:, 128, :, :18] = 0xAA
        buf["score_scale"].fill_(1 / 32)
        buf["v8_scale"].fill_(1)
        buf["v8"].zero_()
        means = buf["v_mean"].unflatten(2, (2, -1))
        means[:, :, 0] = 1
        means[:, :, 1] = -1
        ids = torch.tensor([0, 1], dtype=torch.int32, device=x.device)
        ids = ids.expand(1, 1, 2, 2).contiguous()
        out, lse = attention(buf, ids, False, False)
        mass = 255 * 16 + 7.5
        assert torch.equal(out, torch.full_like(out, (16 - 7.5) / mass))
        assert torch.isfinite(lse).all()

    @pytest.mark.parametrize("keep", [1, 8, 9, 16, 17])
    def test_selected_blocks_only(self, keep):
        from flashinfer.experimental.deco_bsa import attention, prepare

        # A changed global scale can affect even the selected blocks, so
        # perturb the excluded keys and values *after* packing. Each half
        # of the query blocks uses a different, disjoint list.
        n = 2 * keep
        torch.manual_seed(271)
        q, k, v = torch.randn(
            3, 1, n * 128, 1, 128, device="cuda", dtype=torch.bfloat16
        )
        buf = prepare(q, k, v, None, False)
        ids = torch.arange(n, device=q.device, dtype=torch.int32)
        ids = ids.view(1, 1, 2, keep).repeat_interleave(keep, dim=2)
        before, z = attention(buf, ids, False, False)
        split = 128 * keep
        buf["k4"][:, split:].zero_()
        buf["v8"][:, split:].zero_()
        buf["v_mean"].unflatten(2, (n, -1))[:, :, keep:].fill_(16)
        after, z2 = attention(buf, ids, False, False)
        assert torch.equal(before[:, :split], after[:, :split])
        assert torch.equal(z[:, :, :split], z2[:, :, :split])
        assert not torch.equal(before[:, split:], after[:, split:])
        assert not torch.equal(z[:, :, split:], z2[:, :, split:])
        assert torch.isfinite(after).all() and torch.isfinite(z2).all()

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

    @pytest.mark.parametrize("keep", [443, 511, 512, 513, 1024, 1025])
    def test_invalid_final_index(self, keep):
        # Each CTA must continue validation beyond the first thread
        # sweep. An invalid tail must not poison adjacent query blocks.
        from flashinfer.experimental.deco_bsa import prepare, attention

        # Straddle both architecture-specific index cache sizes.
        n = keep + 6
        v = torch.ones(1, n * 128, 1, 128, device="cuda", dtype=torch.bfloat16)
        buf = prepare(v, v, v, None, False)
        ids = (
            torch.arange(keep, dtype=torch.int32, device=v.device)
            .expand(1, 1, n, keep)
            .contiguous()
        )
        ids[0, 0, -2, -1] = 2**31 - 1
        ids[0, 0, 1, -1] = -(2**31)
        out, z = attention(buf, ids, False, False)
        bad = torch.zeros(n, dtype=torch.bool, device=v.device)
        bad[[1, -2]] = True
        bad = bad.repeat_interleave(128)
        assert torch.isnan(out[0, bad]).all() and torch.isnan(z[0, 0, bad]).all()
        assert (
            torch.isfinite(out[0, ~bad]).all() and torch.isfinite(z[0, 0, ~bad]).all()
        )

    def test_invalid_lists(self):
        q, k, v, ids = _inputs(4, 2)
        ids[0, 0, :, :] = torch.tensor(
            [[-1, 1], [2, 2], [1, 4], [2, 0]], device=q.device
        )
        out, lse = sparse_deco_attention(q, k, v, ids)
        assert out[0, :, 0].isnan().all() and lse[0, 0].isnan().all()
        assert out[0, :, 1].isfinite().all() and lse[0, 1].isfinite().all()

    @pytest.mark.parametrize(
        "skip_mass,skip_mean", itertools.product((False, True), repeat=2)
    )
    def test_preallocated_outputs(self, skip_mass, skip_mean):
        from flashinfer.experimental.deco_bsa import _attention_into, attention, prepare

        q, k, v, ids = _inputs(3, 2)
        buf = prepare(q, k, v, None, skip_mean)
        out = torch.full_like(q, torch.nan)
        lse = torch.full((2, 2, 384), torch.nan, device=q.device)
        for rows in (ids, ids.flip(2)):
            expected, z = attention(buf, rows, skip_mass, skip_mean)
            result, logsum = _attention_into(buf, rows, skip_mass, skip_mean, out, lse)
            assert result is out and logsum is lse
            assert torch.equal(out, expected) and torch.equal(lse, z)

    @pytest.mark.parametrize(
        "skip_mass,skip_mean", itertools.product((False, True), repeat=2)
    )
    def test_graph(self, skip_mass, skip_mean):
        q, k, v, ids = _inputs(4, 2)

        def run():
            return sparse_deco_attention(
                q, k, v, ids, pv_mass_skip=skip_mass, skip_v_mean_compensation=skip_mean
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

    def test_sm120_selected_flags(self):
        from flashinfer.experimental.deco_bsa import attention, prepare

        q, k, v, ids = _inputs(3, 2)
        if get_compute_capability(q.device) != (12, 0):
            pytest.skip("SM120 V flags")
        buf = prepare(q, k, v, None, False)
        ids.copy_(torch.tensor([[0, 1], [0, 2], [0, 1]], device=q.device))
        # Both secondary tiles have low mass. Only row 1 of head (0, 1)
        # reads the flagged tile, so only that row must disable skipping.
        buf["score_scale"].fill_(1 / 16)
        buf["v8_scale"].fill_(1)
        buf["q4"].fill_(0x22)
        buf["k4"].zero_()
        buf["k4"][:, 128:].fill_(0xAA)
        buf["q_sf"].fill_(0x38)
        buf["k_sf"].fill_(0x38)
        buf["v8"].zero_()
        buf["v8"][:, 128:].fill_(448)
        buf["v_mean"].zero_()
        buf["v_flags"].zero_()
        full, z = attention(buf, ids, False, False)
        assert (full > 0).all()
        buf["v_flags"][0, 1, 2] = 1
        row = (0, slice(128, 256), 1)
        expected = torch.zeros_like(full)
        expected[row] = full[row]
        actual, lse = attention(buf, ids, True, False)
        assert torch.equal(actual, expected) and torch.equal(lse, z)

        buf["v8"].view(torch.uint8)[0, 256:, 1].fill_(0x7F)
        actual, lse = attention(buf, ids, True, False)
        expected[row] = torch.nan
        torch.testing.assert_close(actual, expected, equal_nan=True, atol=0, rtol=0)
        assert torch.equal(lse, z)

        # Flag gathering must be in bounds even for malformed indices.
        ids[0, 0, 0] = torch.tensor([-(2**31), 2**31 - 1], device=q.device)
        actual, lse = attention(buf, ids, True, False)
        assert actual[0, :128, 0].isnan().all() and lse[0, 0, :128].isnan().all()
        assert actual[0, 128:, 0].eq(0).all()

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

    @pytest.mark.parametrize("skip_mean", [False, True])
    def test_vote_reuse(self, skip_mean):
        from flashinfer.experimental.deco_bsa import attention, prepare

        # Cycle through all four-bit masks, including a completely omitted
        # PV tile. A ring slot must never retain votes from a previous use.
        n = 17
        x = torch.zeros(1, n * 128, 1, 128, device="cuda", dtype=torch.bfloat16)
        buf = prepare(x, x, x, None, False)
        buf["score_scale"].fill_(1 / 16)
        buf["v8_scale"].fill_(1)
        buf["q4"].fill_(0x22)
        buf["q_sf"].fill_(0x38)
        buf["k_sf"].fill_(0x38)
        buf["k4"].zero_()
        buf["v8"].zero_()
        buf["v_mean"].fill_(0 if skip_mean else 0.125)
        for i in range(16):
            for frag in range(4):
                if not (i & (1 << frag)):
                    start = (i + 1) * 128 + frag * 32
                    buf["k4"][:, start : start + 32].fill_(0xAA)
                    buf["v8"][:, start : start + 32].fill_(448)
        ids = (
            torch.arange(n, device=x.device, dtype=torch.int32)
            .expand(1, 1, n, n)
            .contiguous()
        )
        for _ in range(2):
            y, z = attention(buf, ids, True, skip_mean)
            # Every nonzero V is in a skipped fragment. Its probability
            # still contributes to the denominator and the mean.
            torch.testing.assert_close(
                y, torch.full_like(y, 0 if skip_mean else 0.125), atol=0, rtol=0
            )
            assert torch.isfinite(z).all()

    @pytest.mark.parametrize("blocks", [2559, 2560, 3071, 3072, 3073])
    def test_long_single_head(self, blocks):
        # Exercise the SM103 and SM100 dispatch boundaries and the last block of
        # every sample. One V tile per sample has a different mean.
        keep = 513
        q = torch.zeros(8, blocks * 128, 1, 128, device="cuda", dtype=torch.bfloat16)
        k, v = torch.zeros_like(q), torch.zeros_like(q)
        values = torch.arange(1, 9, device=q.device).view(8, 1, 1, 1)
        v[:, -128:] = values
        ids = torch.arange(keep, device=q.device, dtype=torch.int32)
        ids[-1] = blocks - 1
        ids = ids.repeat(8, 1, blocks, 1)
        ids[-1, 0, -1, -1] = blocks
        y, z = sparse_deco_attention(q, k, v, ids)
        assert y[-1, -128:].isnan().all() and z[-1, :, -128:].isnan().all()
        expected = (values / keep).to(q.dtype)
        assert (y[:, :-128] == expected).all()
        assert (y[:-1, -128:] == expected[:-1]).all()
        torch.testing.assert_close(
            z.flatten()[:-128],
            torch.full_like(z.flatten()[:-128], math.log(128 * keep)),
        )

    def test_single_head_graph(self):
        # Exercise the V stream with changing scale and tile means.
        q = torch.zeros(2, 65536, 1, 128, device="cuda", dtype=torch.bfloat16)
        k, v = torch.zeros_like(q), torch.ones_like(q)
        ids = (
            torch.arange(512, device=q.device, dtype=torch.int32)
            .view(1, 1, -1, 1)
            .repeat(2, 1, 1, 1)
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            sparse_deco_attention(q, k, v, ids)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y, z = sparse_deco_attention(q, k, v, ids)
            for size in (64, 0.125):
                v[:, ::2].fill_(size)
                v[:, 1::2].fill_(-size / 2)
                graph.replay()
                assert (y == size / 4).all()
                torch.testing.assert_close(z, torch.full_like(z, math.log(128)))
        torch.cuda.current_stream().wait_stream(stream)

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

    def test_workspace_slices(self):
        from flashinfer.deco import deco_attention_workspace_size

        q, k, v, ids = _inputs(3, 2)
        size = deco_attention_workspace_size(*q.shape[:3], q.device, "fp8")
        storage = torch.empty(size + 256, device=q.device, dtype=torch.uint8)
        adjacent = storage[: ids.nbytes].view(torch.int32).view_as(ids)
        adjacent.copy_(ids)
        expected = sparse_deco_attention(q, k, v, ids)
        actual = sparse_deco_attention(q, k, v, adjacent, workspace=storage[256:])
        assert torch.equal(adjacent, ids)
        for x, y in zip(actual, expected, strict=True):
            assert torch.equal(x, y)
        with pytest.raises(ValueError, match="workspace"):
            sparse_deco_attention(
                q,
                k,
                v,
                ids,
                workspace=torch.empty(1, device=q.device, dtype=torch.uint8),
            )
