# SPDX-License-Identifier: Apache-2.0
"""Experimental SM120 DeCo Q64/K64 block-sparse attention."""

from ...api_logging import flashinfer_experimental_api


@flashinfer_experimental_api
def bsa_attn_sm120_blk64_deco_fwd(
    q,
    k,
    v,
    indices,
    counts,
    *,
    out=None,
    valid_tokens=None,
    sinks=None,
    sorted_unique=False,
    backend="cute_dsl",
    pv_mass_skip=False,
    skip_v_mean_compensation=False,
    q_block_sizes=None,
    kv_block_sizes=None,
    softmax_scale=None,
):
    """Run NVFP4 QK and FP8 PV with BF16 BSHD inputs on SM120.

    Hq == Hkv selects MHA. Otherwise Hq must be a multiple of Hkv and each
    consecutive group of Hq // Hkv query heads shares one KV head.

    Pass int32 indices [B, Hq, ceil(Sq/64), capacity] and counts
    [B, Hq, ceil(Sq/64)] on the Q device. Each count must be in
    [0, capacity]. Each active index must be in [0, ceil(Sk/64)) and
    refer to a nonempty KV block. The kernels trust these metadata values.
    Each row lists the selected blocks in traversal order. The result has
    the same shape as Q. Masked GQA query rows have unspecified contents.
    GQA can return a strided view when it pads Q internally. Pass a
    contiguous BF16 out tensor to write into a contiguous result.

    MHA uses a common sequence length already padded to a multiple of 128.
    valid_tokens can mask its last block or padded rows. It supports
    optional sinks. Enable sorted_unique only when every active index row is
    strictly increasing. It applies to MHA.

    Both paths accept the independent pv_mass_skip and
    skip_v_mean_compensation options, which default to False. pv_mass_skip
    may skip low-mass 32-key FP8 PV fragments. skip_v_mean_compensation
    quantizes uncentered V directly and omits the BF16 mean correction.

    GQA pads separate Q and KV lengths internally. For partial blocks supply
    the optional device int32 per-block valid prefix sizes [blocks] or
    [B, blocks], shared across heads. Each length must be within its
    physical block. Alternatively use valid_tokens for a common prefix.
    GQA accepts a finite positive softmax_scale. The full GQA API with
    quantization requires eager execution.
    """
    if backend != "cute_dsl":
        raise ValueError("DeCo blk64 supports backend='cute_dsl'")
    from ...experimental.deco_bsa_q64 import run

    return run(
        q,
        k,
        v,
        indices,
        counts,
        out=out,
        valid_tokens=valid_tokens,
        sinks=sinks,
        sorted_unique=sorted_unique,
        pv_mass_skip=pv_mass_skip,
        skip_v_mean_compensation=skip_v_mean_compensation,
        q_block_sizes=q_block_sizes,
        kv_block_sizes=kv_block_sizes,
        softmax_scale=softmax_scale,
    )
