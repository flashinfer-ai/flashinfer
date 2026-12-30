# SPDX-License-Identifier: Apache-2.0
import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)


@pytest.mark.parametrize(("q_heads", "kv_heads"), [(2, 2), (4, 1), (64, 8)])
@pytest.mark.parametrize(
    ("pv_mass_skip", "skip_v_mean_compensation"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_cake_default_routes_and_flags(
    q_heads, kv_heads, pv_mass_skip, skip_v_mean_compensation
):
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import bsa_attn_sm120_blk64_deco_fwd
    from flashinfer.experimental.deco_bsa_q64.cake import support

    rng = torch.Generator(device="cuda").manual_seed(482)
    dtype = torch.bfloat16
    mha = q_heads == kv_heads
    sq, sk = (256, 256) if mha else (193, 225)
    q = torch.randn((1, sq, q_heads, 128), device="cuda", dtype=dtype, generator=rng)
    k = torch.randn((1, sk, kv_heads, 128), device=q.device, dtype=dtype, generator=rng)
    v = torch.randn(k.shape, device=q.device, dtype=dtype, generator=rng)
    indices = (
        torch.tensor(
            [[0, 2], [0, 3], [1, 2], [1, 3]], device=q.device, dtype=torch.int32
        )
        .view(1, 1, 4, 2)
        .expand(1, q_heads, 4, 2)
        .contiguous()
    )
    counts = torch.full(indices.shape[:-1], 2, device=q.device, dtype=torch.int32)
    valid = 201 if mha else sq
    options = dict(
        pv_mass_skip=pv_mass_skip, skip_v_mean_compensation=skip_v_mean_compensation
    )
    if mha:
        options.update(
            valid_tokens=valid, sorted_unique=True, sinks=q.new_zeros(q_heads)
        )
        reason = support.mha_unsupported_reason(
            q, indices, counts, valid, options["sinks"], True
        )
    else:
        reason = support.gqa_unsupported_reason(sk, indices.shape[-1])
    assert reason is None

    explicit = bsa_attn_sm120_blk64_deco_fwd(
        q, k, v, indices, counts, backend="cake", **options
    )
    default = bsa_attn_sm120_blk64_deco_fwd(q, k, v, indices, counts, **options)
    ref = bsa_attn_sm120_blk64_deco_fwd(
        q, k, v, indices, counts, backend="cute_dsl", **options
    )
    assert torch.isfinite(default[:, :valid]).all()
    assert torch.equal(
        default[:, :valid].contiguous().view(torch.uint8),
        explicit[:, :valid].contiguous().view(torch.uint8),
    )
    # The two implementations can round differently with approximate PV skipping.
    a, b = default[:, :valid].float(), ref[:, :valid].float()
    assert (a - b).norm() / b.norm() < 0.02
