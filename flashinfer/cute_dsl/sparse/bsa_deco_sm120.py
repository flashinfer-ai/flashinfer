# SPDX-License-Identifier: Apache-2.0
"""Experimental SM120 DeCo Q64/K64 block-sparse attention."""

import torch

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
    backend="auto",
    pv_mass_skip=False,
    skip_v_mean_compensation=False,
    q_block_sizes=None,
    kv_block_sizes=None,
    gqa_block_plan=None,
    softmax_scale=None,
    return_lse=False,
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

    When return_lse is True, return (out, lse) with natural-log FP32
    normalization statistics of shape [B, Hq, Sq]. LSE includes the MHA
    attention sink when supplied. Masked query rows have LSE -inf.

    The default backend="auto" prefers Cake for supported inputs and uses
    CuTe DSL for other inputs. Select either backend explicitly with
    backend="cake" or backend="cute_dsl". Cake MHA requires a single document,
    sorted unique indices with capacity at most 908, fewer than 128 padding
    tokens, and a contiguous BF16 sink per head. Cake GQA supports up to 400
    selected KV blocks per row and up to 32768 padded KV tiles.

    Both paths accept the independent pv_mass_skip and
    skip_v_mean_compensation options, which default to False. pv_mass_skip
    may skip low-mass 32-key FP8 PV fragments. skip_v_mean_compensation
    quantizes uncentered V directly and omits the BF16 mean correction.

    GQA pads separate Q and KV lengths internally. For partial blocks supply
    the optional device int32 per-block valid prefix sizes [blocks] or
    [B, blocks], shared across heads. Each length must be within its
    physical block. Alternatively use valid_tokens for a common prefix.
    GQA accepts a finite positive softmax_scale. For CUDA Graph, run once
    eagerly with the same launch configuration and order its completion
    before capture. With explicit block sizes, pass a gqa_block_plan from
    prepare_deco_gqa_block_plan instead of q_block_sizes or kv_block_sizes.
    Keep tensor addresses fixed for replay and update their contents in place.
    """
    if backend not in ("auto", "cake", "cute_dsl"):
        raise ValueError("DeCo blk64 supports backend='auto', 'cake' or 'cute_dsl'")
    from ...experimental.deco_bsa_q64 import run

    return run(
        q,
        k,
        v,
        indices,
        counts,
        backend=backend,
        out=out,
        valid_tokens=valid_tokens,
        sinks=sinks,
        sorted_unique=sorted_unique,
        pv_mass_skip=pv_mass_skip,
        skip_v_mean_compensation=skip_v_mean_compensation,
        q_block_sizes=q_block_sizes,
        kv_block_sizes=kv_block_sizes,
        gqa_block_plan=gqa_block_plan,
        softmax_scale=softmax_scale,
        return_lse=return_lse,
    )


@flashinfer_experimental_api
def prepare_deco_gqa_block_plan(q, k, *, q_block_sizes=None, kv_block_sizes=None):
    """Snapshot GQA block sizes and prepare sampling rows before CUDA Graph capture.

    Pass q and k with the shapes and device that will be used by attention.
    Only their metadata is used. If block lengths change, build a new plan
    and recapture. Warm the attention call eagerly with this plan before capture.
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("expected Q [B, Sq, Hq, 128] and K [B, Sk, Hkv, 128]")
    batch, sq, hq, d = q.shape
    bk, sk, hkv, dk = k.shape
    if (
        batch != bk
        or min(batch, sq, sk, hkv) <= 0
        or d != 128
        or dk != d
        or hq <= hkv
        or hq % hkv
    ):
        raise ValueError(
            "DeCo GQA requires positive sizes, head dim 128 and Hq multiple of Hkv"
        )
    if (
        q.device.type != "cuda"
        or k.device != q.device
        or (torch.cuda.get_device_capability(q.device) != (12, 0))
    ):
        raise ValueError("DeCo GQA requires Q and K on the same SM120 CUDA device")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        raise ValueError("DeCo GQA requires BF16 Q and K")
    from ...experimental.deco_bsa_q64.gqa import GQABlockPlan

    return GQABlockPlan(q, k, q_block_sizes, kv_block_sizes)
