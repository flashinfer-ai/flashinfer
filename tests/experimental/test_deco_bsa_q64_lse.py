# SPDX-License-Identifier: Apache-2.0
import math

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)


def _bf16_lse(q, k, indices, counts, q_sizes, k_sizes, scale, sinks):
    batch, sq, hq, _ = q.shape
    hkv = k.shape[2]
    result = torch.full(
        (batch, hq, sq), -math.inf, device=q.device, dtype=torch.float32
    )
    for b in range(batch):
        for h in range(hq):
            for tile in range(indices.shape[-2]):
                first = tile * 64
                last = first + q_sizes[b][tile]
                query = q[b, first:last, h].float()
                active = indices[b, h, tile, : int(counts[b, h, tile])].tolist()
                keys = [
                    k[b, key * 64 : key * 64 + k_sizes[b][key], h // (hq // hkv)]
                    for key in active
                ]
                if keys:
                    logits = (query @ torch.cat(keys).float().T) * scale
                else:
                    logits = query.new_empty((query.shape[0], 0))
                if sinks is not None:
                    logits = torch.cat(
                        (logits, sinks[h].float().expand(query.shape[0], 1)), dim=-1
                    )
                result[b, h, first:last] = torch.logsumexp(logits, dim=-1)
    return result


@pytest.mark.parametrize("backend", ["cake", "cute_dsl"])
@pytest.mark.parametrize("mha", [True, False])
@pytest.mark.parametrize(
    "options", [(False, False), (True, False), (False, True), (True, True)]
)
def test_deco_lse_against_sparse_bf16(backend, mha, options):
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import bsa_attn_sm120_blk64_deco_fwd

    device = torch.device("cuda")
    dtype = torch.bfloat16
    rng = torch.Generator(device=device).manual_seed(340)
    batch, sq, sk, hq, hkv = (1, 256, 256, 3, 3) if mha else (2, 193, 211, 4, 1)
    q = (
        torch.randn((batch, sq, hq, 128), device=device, dtype=dtype, generator=rng)
        * 0.35
    )
    k = (
        torch.randn((batch, sk, hkv, 128), device=device, dtype=dtype, generator=rng)
        * 0.35
    )
    v = torch.randn(k.shape, device=device, dtype=dtype, generator=rng)
    q_sizes = [[64, 64, 64, 29]] if mha else [[64, 44, 63, 1], [31, 64, 59, 1]]
    k_sizes = [[64, 64, 64, 29]] if mha else [[64, 50, 57, 16], [48, 64, 32, 19]]
    indices = torch.tensor(
        [[0, 1], [1, 3], [0, 2], [0, 3]], device=device, dtype=torch.int32
    )
    indices = indices.view(1, 1, 4, 2).expand(batch, hq, -1, -1).contiguous()
    counts = torch.full((batch, hq, 4), 2, device=device, dtype=torch.int32)
    counts[:, 0, 1] = 0
    sinks = None
    scale = 128**-0.5 if mha else 0.11
    args = dict(
        backend=backend,
        softmax_scale=scale,
        pv_mass_skip=options[0],
        skip_v_mean_compensation=options[1],
    )
    if mha:
        sinks = torch.tensor([1.0, -0.5, 102.0], device=device, dtype=dtype)
        args.update(valid_tokens=221, sinks=sinks, sorted_unique=True)
    else:
        args.update(
            q_block_sizes=torch.tensor(q_sizes, device=device, dtype=torch.int32),
            kv_block_sizes=torch.tensor(k_sizes, device=device, dtype=torch.int32),
        )

    out = bsa_attn_sm120_blk64_deco_fwd(q, k, v, indices, counts, **args)
    got, lse = bsa_attn_sm120_blk64_deco_fwd(
        q, k, v, indices, counts, return_lse=True, **args
    )
    assert lse.shape == (batch, hq, sq) and lse.dtype == torch.float32
    for b, lengths in enumerate(q_sizes):
        valid = torch.cat(
            [torch.arange(n, device=device) + 64 * i for i, n in enumerate(lengths)]
        )
        assert torch.equal(
            out[b, valid].contiguous().view(torch.uint8),
            got[b, valid].contiguous().view(torch.uint8),
        )
    expected = _bf16_lse(q, k, indices, counts, q_sizes, k_sizes, scale, sinks)
    assert torch.equal(torch.isneginf(lse), torch.isneginf(expected))
    valid = torch.isfinite(expected)
    # ExpCast accumulates E4M3 weights; the returned LSE uses that
    # approximate denominator rather than the BF16 reference weights.
    torch.testing.assert_close(lse[valid], expected[valid], atol=0.10, rtol=0.0)
