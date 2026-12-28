# SPDX-License-Identifier: Apache-2.0
"""Experimental SM120 DeCo Q64/K64 attention."""

import math
from numbers import Real

import torch


def run(
    q,
    k,
    v,
    indices,
    counts,
    *,
    out,
    valid_tokens,
    sinks,
    sorted_unique,
    pv_mass_skip,
    skip_v_mean_compensation,
    q_block_sizes,
    kv_block_sizes,
    softmax_scale,
):
    if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("expected Q [B, Sq, Hq, 128] and K/V [B, Sk, Hkv, 128]")
    batch, sq, hq, dim = q.shape
    bk, sk, hkv, dk = k.shape
    if (
        batch != bk
        or dim != 128
        or dk != dim
        or min(batch, sq, sk, hq, hkv) <= 0
        or hq % hkv
    ):
        raise ValueError(
            "DeCo requires positive sizes, head dim 128 and Hq divisible by Hkv"
        )
    if softmax_scale is not None and (
        not isinstance(softmax_scale, Real)
        or isinstance(softmax_scale, bool)
        or not math.isfinite(softmax_scale)
        or softmax_scale <= 0
    ):
        raise ValueError("softmax_scale must be a finite positive real number")
    device = q.device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
        raise ValueError("DeCo blk64 requires an SM120 CUDA device")
    if any(x.device != device or x.dtype != torch.bfloat16 for x in (q, k, v)):
        raise ValueError("Q/K/V must be BF16 tensors on the same CUDA device")
    if out is not None and (
        out.shape != q.shape
        or out.device != device
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or out.data_ptr() % 16
    ):
        raise ValueError(
            "out must be contiguous aligned BF16 with the same shape and device as Q"
        )
    scale = dim**-0.5
    with torch.cuda.device(device):
        if hq != hkv:
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("DeCo GQA with quantization requires eager execution")
            from .gqa import run as run_gqa

            if sinks is not None or pv_mass_skip or skip_v_mean_compensation:
                raise ValueError(
                    "GQA does not support sinks, pv_mass_skip or skip_v_mean_compensation"
                )
            if valid_tokens is not None:
                if q_block_sizes is not None or kv_block_sizes is not None:
                    raise ValueError("use valid_tokens or explicit block sizes")
                if not isinstance(valid_tokens, int) or not 0 < valid_tokens <= min(
                    sq, sk
                ):
                    raise ValueError("valid_tokens must fit both GQA sequence lengths")

                def valid_sizes(length):
                    offsets = torch.arange(
                        0, length, 64, device=device, dtype=torch.int32
                    )
                    return (valid_tokens - offsets).clamp_(0, 64)

                q_block_sizes = valid_sizes(sq)
                kv_block_sizes = valid_sizes(sk)
            return run_gqa(
                q,
                k,
                v,
                indices,
                counts,
                q_block_sizes=q_block_sizes,
                kv_block_sizes=kv_block_sizes,
                softmax_scale=scale if softmax_scale is None else softmax_scale,
                out=out,
            )

        from .cutedsl.launch import run as launch
        from .prep import CompactPrep

        if q_block_sizes is not None or kv_block_sizes is not None:
            raise ValueError("MHA accepts valid_tokens rather than per-block lengths")
        if softmax_scale is not None and softmax_scale != scale:
            raise ValueError("MHA requires the default scale 1/sqrt(128)")
        prep = CompactPrep(
            q,
            k,
            v,
            valid_tokens=valid_tokens,
            skip_v_mean_compensation=skip_v_mean_compensation,
        )
        if out is None:
            out = torch.empty(q.shape, device=device, dtype=torch.bfloat16)
        launch(
            prep.run(),
            out,
            indices,
            counts,
            valid_tokens=valid_tokens,
            sinks=sinks,
            sorted_unique=sorted_unique,
            pv_mass_skip=pv_mass_skip,
            skip_v_mean_compensation=skip_v_mean_compensation,
        )
        return out
