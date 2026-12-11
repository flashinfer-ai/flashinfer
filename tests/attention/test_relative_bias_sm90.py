"""BatchPrefillWithRelativeBiasWrapper (fa3, SM90) against an fp32 reference."""

import math

import pytest
import torch

import flashinfer
from flashinfer.utils import is_sm90a_supported

HEAD_DIM = 128
PAGE_SIZE = 16


def _shear(bias, q_lens, kv_lens, width):
    """Lay out ``bias[t, h, dist]`` in the wrapper's sheared ``[t, h, width]`` table."""
    total_q, num_heads, extent = bias.shape
    # Columns outside the band are never added, so fill them with NaN.
    out = torch.full(
        (total_q, width, num_heads), float("nan"), dtype=bias.dtype, device=bias.device
    )
    src = bias.permute(0, 2, 1)
    dist = torch.arange(extent, device=bias.device)
    t0 = 0
    for qo_len, kv_len in zip(q_lens, kv_lens, strict=True):
        tok = torch.arange(qo_len, device=bias.device)
        tile_end = torch.clamp((tok // 128 + 1) * 128, max=qo_len)
        base = (kv_len - qo_len + tile_end + 127) // 128 * 128 - width
        key = (kv_len - qo_len + tok)[:, None] - dist[None, :]
        ok = key >= 0
        rows = (t0 + tok)[:, None].expand(-1, extent)
        col = key - base[:, None]
        out[rows[ok], col[ok]] = src[rows[ok], dist.expand(qo_len, -1)[ok]]
        t0 += qo_len
    return out.permute(0, 2, 1).contiguous()


def _reference(q, k, v, bias, q_lens, kv_lens, causal, window_left, sm_scale):
    """fp32 output ``[t, h, d]`` and base-2 LSE ``[t, h]``."""
    group = q.shape[1] // k[0].shape[1]
    extent = bias.shape[2]
    outs, lses, t0 = [], [], 0
    for b, (qo_len, kv_len) in enumerate(zip(q_lens, kv_lens, strict=True)):
        qb = q[t0 : t0 + qo_len].float()
        kb = k[b].float().repeat_interleave(group, 1)
        vb = v[b].float().repeat_interleave(group, 1)
        s = torch.einsum("qhd,khd->hqk", qb, kb) * sm_scale
        dist = (torch.arange(qo_len, device=q.device) + kv_len - qo_len)[
            :, None
        ] - torch.arange(kv_len, device=q.device)[None, :]
        band = (dist >= 0) & (dist < extent)
        rel = bias[t0 : t0 + qo_len].float().permute(1, 0, 2)
        s = s + torch.where(
            band,
            rel.gather(2, dist.clamp(0, extent - 1).expand(rel.shape[0], -1, -1)),
            0.0,
        )
        visible = dist >= 0 if causal else torch.ones_like(band)
        if window_left >= 0:
            visible &= dist <= window_left
        s = s.masked_fill(~visible, float("-inf"))
        lses.append((torch.logsumexp(s, -1) / math.log(2)).t())
        outs.append(torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), vb))
        t0 += qo_len
    return torch.cat(outs), torch.cat(lses)


@pytest.mark.parametrize("num_qo_heads,num_kv_heads", [(24, 8), (6, 1)])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize(
    "window_left,rel_extent", [(-1, 1024), (1023, 1024), (-1, 512)]
)
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [([2048], [2048]), ([700, 1300, 1, 129], [700, 2200, 3000, 129])],
)
def test_relative_bias_paged_prefill(
    num_qo_heads, num_kv_heads, causal, window_left, rel_extent, q_lens, kv_lens
):
    if not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("SM90A is not supported")
    if not causal and window_left >= 0:
        pytest.skip("Inkling's local layers are causal")
    torch.manual_seed(0)
    dev, dtype = "cuda", torch.bfloat16
    total_q = sum(q_lens)
    q = torch.randn(total_q, num_qo_heads, HEAD_DIM, device=dev, dtype=dtype)
    k = [
        torch.randn(n, num_kv_heads, HEAD_DIM, device=dev, dtype=dtype) for n in kv_lens
    ]
    v = [
        torch.randn(n, num_kv_heads, HEAD_DIM, device=dev, dtype=dtype) for n in kv_lens
    ]
    bias = torch.randn(total_q, num_qo_heads, rel_extent, device=dev, dtype=dtype)

    num_pages = [-(-n // PAGE_SIZE) for n in kv_lens]
    pages = torch.randperm(sum(num_pages), device=dev, dtype=torch.int32)
    cache = torch.zeros(
        sum(num_pages), 2, PAGE_SIZE, num_kv_heads, HEAD_DIM, device=dev, dtype=dtype
    )
    off = 0
    for b, n in enumerate(kv_lens):
        idx = pages[off : off + num_pages[b]].long()
        pad = num_pages[b] * PAGE_SIZE - n
        for j, x in enumerate((k[b], v[b])):
            cache[idx, j] = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, pad)).view(
                -1, PAGE_SIZE, num_kv_heads, HEAD_DIM
            )
        off += num_pages[b]
    i32 = dict(device=dev, dtype=torch.int32)
    qo_indptr = torch.tensor([0] + q_lens, **i32).cumsum(0, dtype=torch.int32)
    kv_indptr = torch.tensor([0] + num_pages, **i32).cumsum(0, dtype=torch.int32)
    last = torch.tensor(
        [n - (p - 1) * PAGE_SIZE for n, p in zip(kv_lens, num_pages, strict=True)],
        **i32,
    )

    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = flashinfer.BatchPrefillWithRelativeBiasWrapper(
        workspace, window_left=window_left
    )
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        pages,
        last,
        num_qo_heads,
        num_kv_heads,
        HEAD_DIM,
        PAGE_SIZE,
        causal=causal,
        window_left=window_left,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    sm_scale = HEAD_DIM**-0.5
    sheared = _shear(bias, q_lens, kv_lens, rel_extent + 256)
    o, lse = wrapper.run(q, cache, sheared, rel_extent, sm_scale, return_lse=True)

    o_ref, lse_ref = _reference(
        q, k, v, bias, q_lens, kv_lens, causal, window_left, sm_scale
    )
    torch.testing.assert_close(o.float(), o_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-3)


def test_relative_bias_rejects_unsupported_options():
    if not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("SM90A is not supported")
    dev = "cuda"
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = flashinfer.BatchPrefillWithRelativeBiasWrapper(workspace)
    i32 = dict(device=dev, dtype=torch.int32)
    plan_args = (
        torch.tensor([0, 4], **i32),
        torch.tensor([0, 1], **i32),
        torch.tensor([0], **i32),
        torch.tensor([4], **i32),
        8,
        8,
        HEAD_DIM,
        PAGE_SIZE,
    )
    for bad in (
        {"window_left": 1023},
        {"logits_soft_cap": 30.0},
        {"pos_encoding_mode": "ROPE_LLAMA"},
        {"q_data_type": torch.float16},
        {"head_dim_vo": 64},
        {"sm_scale": 0.0},
        {"use_fp16_qk_reduction": True},
        {"custom_mask": torch.ones(16, dtype=torch.bool, device=dev)},
        {"prefix_len_ptr": torch.tensor([0], device=dev, dtype=torch.uint32)},
    ):
        with pytest.raises(ValueError):
            wrapper.plan(*plan_args, causal=True, **bad)
    # window_left is the parent plan's 16th parameter.
    with pytest.raises(ValueError):
        wrapper.plan(*plan_args, None, None, None, True, "NONE", False, None, 1023)

    # Omitted or None dtypes take the constructor's (bf16); run() uses the planned scale.
    wrapper.plan(*plan_args, causal=True, kv_data_type=None, sm_scale=0.5)
    q = torch.randn(4, 8, HEAD_DIM, device=dev, dtype=torch.bfloat16)
    cache = torch.randn(1, 2, PAGE_SIZE, 8, HEAD_DIM, device=dev, dtype=torch.bfloat16)
    bias = torch.zeros(4, 8, 1280, device=dev, dtype=torch.bfloat16)
    o = wrapper.run(q, cache, bias, 1024)
    torch.testing.assert_close(o, wrapper.run(q, cache, bias, 1024, sm_scale=0.5))
    assert not torch.allclose(
        o, wrapper.run(q, cache, bias, 1024, sm_scale=HEAD_DIM**-0.5)
    )
    with pytest.raises(ValueError):
        wrapper.run(q, cache, bias, 1024, sm_scale=0.0)
    with pytest.raises(ValueError):
        wrapper.run(q, cache, bias.cpu(), 1024)
    with pytest.raises(ValueError):  # rows not 16-byte aligned
        wrapper.run(
            q, cache, torch.zeros(4, 8, 1281, device=dev, dtype=torch.bfloat16), 1024
        )
