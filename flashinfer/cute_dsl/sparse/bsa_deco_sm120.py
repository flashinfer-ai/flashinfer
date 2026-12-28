# SPDX-License-Identifier: Apache-2.0
"""Experimental SM120 DeCo Q64/K64 block-sparse attention."""

from ...api_logging import flashinfer_experimental_api


@flashinfer_experimental_api
def bsa_attn_sm120_blk64_deco_fwd(
    q, k, v, indices, counts, *, out=None, valid_tokens=None, sinks=None,
    sorted_unique=False, backend="cute_dsl", pv_mass_skip=False,
    skip_v_mean_compensation=False, q_block_sizes=None, kv_block_sizes=None,
    softmax_scale=None,
):
    """Run NVFP4 QK and FP8 PV with BF16 BSHD inputs on SM120.

    Hq == Hkv selects MHA. Otherwise Hq must be a multiple of Hkv and each
    consecutive group of Hq // Hkv query heads shares one KV head.

    Pass int32 indices [B, Hq, ceil(Sq/64), capacity] and counts with the
    same leading dimensions. Active entries must be in bounds and refer
    to nonempty KV blocks. Each row lists the selected blocks in traversal
    order. The return shape equals Q. The contents of masked GQA query
    rows are unspecified.

    MHA uses a common sequence length already padded to a multiple of 128.
    valid_tokens can mask its last block or padded rows. It supports
    optional sinks and the independently opt-in pv_mass_skip and
    skip_v_mean_compensation flags. sorted_unique is an MHA optimization.

    GQA pads separate Q and KV lengths internally. For partial blocks supply
    the optional int32 per-block valid prefix sizes, shared across heads,
    or use valid_tokens for a common prefix. GQA supports an optional custom
    softmax_scale. Its end-to-end basis calculation takes place in eager mode.
    """
    if backend != "cute_dsl":
        raise ValueError("DeCo blk64 supports backend='cute_dsl'")
    from ...experimental.deco_bsa_q64 import run

    return run(
        q, k, v, indices, counts, out=out, valid_tokens=valid_tokens,
        sinks=sinks, sorted_unique=sorted_unique, pv_mass_skip=pv_mass_skip,
        skip_v_mean_compensation=skip_v_mean_compensation,
        q_block_sizes=q_block_sizes, kv_block_sizes=kv_block_sizes,
        softmax_scale=softmax_scale,
    )
