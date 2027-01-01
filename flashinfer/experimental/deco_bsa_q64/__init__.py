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
    gqa_block_plan,
    softmax_scale,
    backend,
    return_lse=False,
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
            from .gqa import GQABlockPlan
            from .gqa import run as run_gqa

            explicit_sizes = q_block_sizes is not None or kv_block_sizes is not None
            if gqa_block_plan is not None:
                if not isinstance(gqa_block_plan, GQABlockPlan):
                    raise TypeError(
                        "gqa_block_plan must be a prepared DeCo GQA block plan"
                    )
                if valid_tokens is not None or explicit_sizes:
                    raise ValueError(
                        "gqa_block_plan cannot be combined with other block lengths"
                    )
            if explicit_sizes and torch.cuda.is_current_stream_capturing():
                raise ValueError(
                    "prepare a gqa_block_plan before capturing explicit block sizes"
                )

            if sinks is not None:
                raise ValueError("GQA does not support attention sinks")
            if valid_tokens is not None:
                if q_block_sizes is not None or kv_block_sizes is not None:
                    raise ValueError("use valid_tokens or explicit block sizes")
                if not isinstance(valid_tokens, int) or not 0 < valid_tokens <= min(
                    sq, sk
                ):
                    raise ValueError("valid_tokens must fit both GQA sequence lengths")

            return run_gqa(
                q,
                k,
                v,
                indices,
                counts,
                backend=backend,
                return_lse=return_lse,
                q_block_sizes=q_block_sizes,
                kv_block_sizes=kv_block_sizes,
                valid_tokens=valid_tokens,
                gqa_block_plan=gqa_block_plan,
                softmax_scale=scale if softmax_scale is None else softmax_scale,
                out=out,
                pv_mass_skip=pv_mass_skip,
                skip_v_mean_compensation=skip_v_mean_compensation,
            )

        from .prep import CompactPrep

        if gqa_block_plan is not None:
            raise ValueError("gqa_block_plan is only supported for GQA")
        if q_block_sizes is not None or kv_block_sizes is not None:
            raise ValueError("MHA accepts valid_tokens rather than per-block lengths")
        if softmax_scale is not None and not math.isclose(
            softmax_scale, scale, rel_tol=1e-12, abs_tol=0.0
        ):
            raise ValueError("MHA requires the default scale 1/sqrt(128)")
        from .cake.support import mha_unsupported_reason, use_cake

        options = dict(
            valid_tokens=valid_tokens,
            sinks=sinks,
            pv_mass_skip=pv_mass_skip,
            skip_v_mean_compensation=skip_v_mean_compensation,
        )
        if use_cake(
            backend,
            mha_unsupported_reason,
            q,
            indices,
            counts,
            valid_tokens,
            sinks,
            sorted_unique,
        ):
            from .cake.launch import run_mha as launch
        else:
            from .cutedsl.launch import run as launch

            options["sorted_unique"] = sorted_unique

        prep = CompactPrep(
            q,
            k,
            v,
            valid_tokens=valid_tokens,
            skip_v_mean_compensation=skip_v_mean_compensation,
        )
        if out is None:
            out = torch.empty(q.shape, device=device, dtype=torch.bfloat16)
        lse = None
        if return_lse:
            if sinks is None:
                lse = torch.full(
                    (batch, hq, sq), -math.inf, device=device, dtype=torch.float32
                )
            else:
                lse = sinks.float().reshape(1, hq, 1).expand(batch, hq, sq).clone()
                if valid_tokens is not None:
                    lse[..., valid_tokens:].fill_(-math.inf)
        launch(
            prep.run(),
            out,
            indices,
            counts,
            lse=lse,
            **options,
        )
        return (out, lse) if return_lse else out
