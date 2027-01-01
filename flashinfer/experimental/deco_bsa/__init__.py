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

import functools
from pathlib import Path

import torch

from ...jit.core import (
    gen_jit_spec,
    sm100a_nvcc_flags,
    sm103a_nvcc_flags,
    sm120a_nvcc_flags,
)
from ...utils import get_compute_capability


@functools.cache
def _module(cc):
    flags = {
        (10, 0): sm100a_nvcc_flags,
        # Share the SM103 launch geometry between host and device code.
        (10, 3): [*sm103a_nvcc_flags, "-DFLASHINFER_DECO_SM103"],
        (12, 0): sm120a_nvcc_flags,
    }[cc]
    src = Path(__file__).parent / "csrc"
    sources = [src / "raw_v.cu"]
    if cc != (12, 0):
        sources.append(src / "sparse_deco.cu")
    return gen_jit_spec(
        f"deco_bsa_sm{cc[0]}{cc[1]}",
        sources,
        extra_cuda_cflags=list(flags),
    ).build_and_load()


def prepare(q, k, v, workspace, skip_mean, *, indices=None):
    if workspace is not None:
        if (
            not torch.is_tensor(workspace)
            or workspace.device != q.device
            or workspace.dtype != torch.uint8
            or workspace.ndim != 1
            or not workspace.is_contiguous()
            or workspace.data_ptr() % 256
        ):
            raise ValueError(
                "expected a contiguous 256-byte aligned uint8 workspace on q.device"
            )
        # Preparation writes scratch before the kernel reads the block list.
        # Compare byte ranges so disjoint views of one allocation remain valid.
        start = workspace.data_ptr()
        end = start + workspace.nbytes
        for x in (q, k, v, indices):
            if x is None:
                continue
            ptr = x.data_ptr()
            if ptr < end and start < ptr + x.nbytes:
                raise ValueError("workspace must not overlap q, k, v or block_indices")
    cc = get_compute_capability(q.device)
    if cc not in ((10, 0), (10, 3), (12, 0)):
        raise ValueError("sparse DeCo requires SM100, SM103 or SM120")

    from ...cute_dsl.attention import deco_attention as deco
    from ...cute_dsl.attention.deco_attention import target

    if (target.arch().major, target.arch().minor) != cc:
        raise ValueError("CuTe DSL target does not match the CUDA device")
    b, s, h, _ = q.shape
    if workspace is None:
        size = deco.workspace_size(b, s, h, q.device, "fp8", rank=32)
        workspace = torch.empty(size, dtype=torch.uint8, device=q.device)
    # One independently reordered head per batch entry leaves only 16
    # active lanes in the generic V pass. Parallelize over full tiles.
    if skip_mean or (cc != (12, 0) and h == 1):
        if cc == (12, 0):
            from .sm120 import prepare_raw_v

            return prepare_raw_v(q, k, v, workspace, _module(cc))
        from .raw_v import prepare_v

        return prepare_v(q, k, v, workspace, _module(cc), skip_mean)
    return deco.prepare(q, k, v, workspace, pv="fp8", rank=32).buffers


def attention(buffers, indices, skip_mass, skip_mean):
    out = torch.empty_like(buffers["q4"], dtype=torch.bfloat16)
    b, s, h, _ = out.shape
    lse = torch.empty((b, h, s), dtype=torch.float32, device=out.device)
    return _attention_into(buffers, indices, skip_mass, skip_mean, out, lse)


def _attention_into(buffers, indices, skip_mass, skip_mean, out, lse):
    """Run on prepared operands with caller-owned output and LSE buffers."""
    if get_compute_capability(out.device) == (12, 0):
        from . import sm120

        sm120.run(buffers, indices, out, lse, skip_mass, skip_mean)
        return out, lse
    _module(get_compute_capability(out.device)).run(
        buffers["q4"],
        buffers["k4"],
        buffers["q_sf"],
        buffers["k_sf"],
        buffers["v8"].view(torch.uint8),
        buffers["v_mean"],
        buffers["score_scale"],
        buffers["v8_scale"],
        indices,
        out,
        lse,
        skip_mass,
        skip_mean,
    )
    return out, lse


def run(q, k, v, indices, skip_mass, skip_mean, workspace):
    if not torch.is_tensor(q) or not q.is_cuda:
        raise ValueError("sparse DeCo requires CUDA input tensors")
    if q.ndim != 4 or q.shape[-1] != 128 or q.shape[1] % 128 or min(q.shape) < 1:
        raise ValueError("expected [B, S, H, 128] with S divisible by 128")
    b, s, h, _ = q.shape
    # The CTA grid flattens batch and heads into y. DeCo's QK pass
    # indexes two sets of tiles with a signed 32-bit counter.
    if b * h > 65535 or s >= 2**31 or 2 * b * h * (s // 128) >= 2**31:
        raise ValueError("shape exceeds the grid or DeCo preparation limits")
    if any(
        not torch.is_tensor(x)
        or x.dtype != torch.bfloat16
        or x.shape != q.shape
        or x.device != q.device
        or not x.is_contiguous()
        or x.data_ptr() % 256
        for x in (q, k, v)
    ):
        raise ValueError("expected matching contiguous 256-byte aligned BF16 q, k, v")
    if (
        not torch.is_tensor(indices)
        or indices.ndim != 4
        or indices.shape[:3] != (b, h, s // 128)
        or not 1 <= indices.shape[-1] <= s // 128
        or indices.dtype != torch.int32
        or indices.device != q.device
        or not indices.is_contiguous()
    ):
        raise ValueError(
            "expected contiguous int32 block_indices [B, H, S/128, keep] on q.device"
        )
    with torch.cuda.device(q.device):
        buffers = prepare(q, k, v, workspace, skip_mean, indices=indices)
        return attention(buffers, indices, skip_mass, skip_mean)
