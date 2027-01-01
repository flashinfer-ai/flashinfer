# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Explicit single-sequence BF16 GVA prefill backend with dyadic FP32 decay."""

import torch

# Per-(chunk, head) scratch: 1024 packed BF16 entries + 32 BF16 betas + 32 FP32 prefixes.
_WORK_BF16 = 1056
_TILE_BF16 = 1120


def try_prefill(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens=None,
    initial_state=None,
    output_state=None,
    state_indices=None,
    output_state_indices=None,
    output=None,
    scale=None,
    *,
    gate_domain="linear",
    use_qk_l2norm_in_kernel=False,
):
    """Trust [0, N] offsets and in-range slots. -1 reads zero or skips a write."""
    if not q.is_cuda or torch.version.hip or v.ndim != 3 or g is None or beta is None:
        return None
    n, h, d = v.shape
    shape = (h, 128, 128)
    if (
        not h
        or h % 2
        or d != 128
        or n == 0
        or q.shape != (n, h // 2, d)
        or k.shape != q.shape
        or g.shape != v.shape[:2]
        or beta.shape != g.shape
        or gate_domain not in ("linear", "log")
        or any(x.dtype != torch.bfloat16 for x in (q, k, v))
        or (output is not None and (output.shape != v.shape or output.dtype != v.dtype))
    ):
        return None
    for x in (q, k, v, g, beta, output, initial_state, output_state):
        if x is not None and (
            x.device != q.device
            or x.stride(-1) != 1
            or x.dtype not in (torch.bfloat16, torch.float32)
        ):
            return None
    for pool in (initial_state, output_state):
        if pool is not None and (
            pool.ndim != 4
            or not len(pool)
            or pool.shape[1:] != shape
            or pool.stride()[1:] != (16384, 128, 1)
            or (len(pool) > 1 and (state_indices is None or pool.stride(0) < h * 16384))
        ):
            return None
    for idx, size in ((cu_seqlens, 2), (state_indices, 1), (output_state_indices, 1)):
        if idx is not None and (
            idx.shape != (size,)
            or idx.device != q.device
            or idx.dtype not in (torch.int32, torch.int64)
        ):
            return None
    dest = state_indices if output_state_indices is None else output_state_indices
    if dest is not None and (state_indices is None or output_state is None):
        return None
    if output is None:
        output = v.new_empty(v.shape)
    elif any(output.data_ptr() == x.data_ptr() for x in (q, k, v)):
        return None
    if output_state is None:
        dtype = initial_state.dtype if initial_state is not None else torch.float32
        output_state = v.new_empty((1, *shape), dtype=dtype)

    try:
        import triton

        from .kernel import _consume, _produce
    except ModuleNotFoundError as exc:
        if exc.name == "triton":
            return None
        raise

    chunks = triton.cdiv(n, 32)
    norm = use_qk_l2norm_in_kernel
    log = gate_domain == "log"
    scale = 128**-0.5 if scale is None else float(scale)
    strides = (q.stride()[:2], k.stride()[:2], g.stride(0))
    with torch.cuda.device(q.device):
        from ...utils import _get_stream_cache_buf

        tiles = chunks * h
        # Captures can replay concurrently, so give each graph private scratch.
        if torch.cuda.is_current_stream_capturing():
            buf = v.new_empty(tiles * _TILE_BF16)
        else:
            capacity = triton.next_power_of_2(tiles)
            buf = _get_stream_cache_buf(
                "gdn_dyadic", capacity * _TILE_BF16 * 2, q.device
            ).view(v.dtype)
        work = buf[: tiles * _WORK_BF16]
        vec = buf[tiles * _WORK_BF16 :].view(torch.float32)
        common = (q, k, g, work, vec, n, h, log, norm, *strides)
        _produce[(chunks, h // 2)](*common, beta, beta.stride(0))

        _consume[(h, 4)](
            *common,
            v,
            scale,
            initial_state,
            output_state,
            state_indices,
            dest,
            output,
            v.stride()[:2],
            output.stride()[:2],
            initial_state.stride(0) if initial_state is not None else 0,
            output_state.stride(0),
        )
    return output, output_state
