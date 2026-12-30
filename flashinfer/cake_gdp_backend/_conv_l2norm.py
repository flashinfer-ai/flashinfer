"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

The front end of a Cake GDP prefill on SM100 / SM103: the causal conv (width 4, SiLU), the head split and the q / k
L2 norm in one pass over the conv input rows, then the update of each sequence's conv state window.

The kernels are built for one layer shape: 120 value heads of 64 and 120 key and 40 query heads of 128 conv
channels, BF16 activations and conv state, with the conv input read from projection rows ``ROW_STRIDE`` elements
apart.  For each token they write value ``[T, 120, 64]`` and the L2-normalized key ``[T, 120, 128]`` and query
``[T, 40, 128]``, as a causal conv1d with SiLU followed by the split and ``x * rsqrt(sum(x^2) + 1e-6)`` per 128-wide
head.  Not bit-identical to that sequence of kernels: SiLU is ``h + h * tanh(h)`` with ``h = x / 2`` and the hardware
tanh approximation, and the norm uses an approximate rsqrt; every output is within one BF16 step of the exact form.

One launch per call, chosen by the token count T: ``direct_small`` (T <= 160) and ``direct`` (T <= 448) keep a
warp's rows in registers; ``staged`` streams the rows through a two-stage shared-memory ring filled by bulk async
copies, with L2 prefetches ahead of the streams.  The kernels read each sequence's incoming conv window from the
state pool through its strides and do not write it, since a sequence's first rows can sit in two blocks that both
read its slot; a second (Triton) launch then writes the new windows.  The libraries are built through FlashInfer's
JIT, named by the digest of their sources.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path
from typing import Any, Optional

import torch
import triton
import triton.language as tl

HEADS = (120, 120, 40)  # value (64 wide), key and query (128 wide) heads
HEAD_SIZE_V = 64
HEAD_SIZE_K = 128
CHANNELS = HEADS[0] * HEAD_SIZE_V + (HEADS[1] + HEADS[2]) * HEAD_SIZE_K
# The projection row width the kernels are built for: [gate | conv input | b | a].
ROW_STRIDE = 40 * HEAD_SIZE_V + CHANNELS + 4 * 40
WIDTH = 4
STATE_LEN = WIDTH - 1

_ARCH_BY_CAPABILITY = {(10, 0): "100a", (10, 3): "103a"}
_CSRC = Path(__file__).with_name("csrc")
# (kernel, source, nvcc flags): ``direct_small`` is ``direct`` built for more resident blocks per SM.
_KERNELS: tuple[tuple[str, str, list[str]], ...] = (
    ("direct_small", "cake_gdp_conv_l2norm_direct", ["-DLAUNCH_MIN_BLOCKS=7"]),
    ("direct", "cake_gdp_conv_l2norm_direct", ["-DLAUNCH_MIN_BLOCKS=6"]),
    ("staged", "cake_gdp_conv_l2norm_staged", []),
)
_DIRECT_SMALL_MAX_T = 160
_DIRECT_MAX_T = 448
_DIRECT_ROWS = 4  # rows per warp of the direct kernels
_COLUMNS = 110  # 256-channel columns
_STAGED_WARPS = 2
_PREFETCH_STREAMS = 10
_PREFETCH_MIN_T = 4096
_TAIL_PREFETCH_ROWS = 704
_TAIL_PREFETCH_MIN_T = 2048
_HEAD_STREAMS = 22
_MAX_GRID_Y = 65535
_STATE_BLOCK = 1024


def _arch(device: torch.device) -> Optional[str]:
    if device.type != "cuda":
        return None
    return _ARCH_BY_CAPABILITY.get(tuple(torch.cuda.get_device_capability(device)))


def is_supported(
    device: torch.device,
    num_heads: tuple[int, int, int],
    head_size_v: int,
    head_size_k: int,
    kernel_size: int,
    row_stride: int,
    dtype: torch.dtype,
) -> bool:
    """Whether the kernels serve a layer of these shapes on ``device``."""
    return (
        tuple(num_heads) == HEADS
        and (head_size_v, head_size_k, kernel_size, row_stride)
        == (HEAD_SIZE_V, HEAD_SIZE_K, WIDTH, ROW_STRIDE)
        and dtype == torch.bfloat16
        and _arch(device) is not None
    )


@functools.lru_cache(maxsize=4096)
def plan(
    num_tokens: int, num_seqs: int
) -> tuple[str, tuple[int, ...], tuple[int, int, int]]:
    """(kernel, its scalar arguments, grid) of a call."""
    steps = max(num_seqs - 1, 0).bit_length()
    if num_tokens <= _DIRECT_MAX_T:
        name = "direct_small" if num_tokens <= _DIRECT_SMALL_MAX_T else "direct"
        grid_y = triton.cdiv(num_tokens, 4 * _DIRECT_ROWS)
        return name, (num_tokens, num_seqs, steps), (_COLUMNS, grid_y, 1)
    rows = 16  # rows per stream; doubled until the grid fits
    while triton.cdiv(num_tokens, rows) > _MAX_GRID_Y:
        rows *= 2
    head_streams = min(_HEAD_STREAMS, num_tokens // (2 * rows))
    grid_y = head_streams + triton.cdiv(num_tokens - 2 * rows * head_streams, rows)
    if num_tokens >= _PREFETCH_MIN_T:
        prefetch_from = 0
    elif num_tokens >= _TAIL_PREFETCH_MIN_T:
        prefetch_from = num_tokens - _TAIL_PREFETCH_ROWS
    else:
        prefetch_from = num_tokens
    scalars = (
        num_tokens,
        num_seqs,
        steps,
        rows,
        _PREFETCH_STREAMS,
        prefetch_from,
        head_streams,
    )
    return "staged", scalars, (_COLUMNS // _STAGED_WARPS, grid_y, 1)


@functools.cache
def _module(name: str, arch: str) -> Any:
    """The loaded library of kernel ``name`` for ``arch``."""
    from flashinfer.jit.core import gen_jit_spec

    source, flags = next((s, f) for n, s, f in _KERNELS if n == name)
    sources = [_CSRC / f"{source}_kernel.cu", _CSRC / f"{source}_binding.cu"]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()[:16]
    spec = gen_jit_spec(
        f"cake_gdp_conv_l2norm_{name}_sm{arch}_{digest}",
        sources,
        extra_cuda_cflags=[f"-gencode=arch=compute_{arch},code=sm_{arch}", *flags],
        extra_include_paths=[_CSRC],
        use_fast_math=False,
    )
    return spec.build_and_load()


@triton.jit
def _window_position(x, s_x, window, s_pos, start, length, initial, c, mask, p, K):
    # Position p of a sequence's new conv window: its input row length - K + p, or its old window's position
    # p + length (zeros without one) before the first row.
    src = length - K + p
    new = tl.load(x + (start + src).to(tl.int64) * s_x + c, mask=mask & (src >= 0))
    old = tl.load(
        window + (p + length) * s_pos, mask=mask & (src < 0) & initial, other=0.0
    )
    return tl.where(src < 0, old, new)


@triton.jit(do_not_specialize=["s_x", "s_slot", "s_dim", "s_pos"])
def _state_update_kernel(
    x,
    s_x,
    state,
    s_slot,
    s_dim,
    s_pos,
    slots,
    has_initial_state,
    query_start_loc,
    DIM: tl.constexpr,
    K: tl.constexpr,
    NULL_SLOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # The conv window (K = 3 positions) of every non-empty sequence b on a slot that is neither the null slot nor
    # negative (padding). Each thread reads its channels' old positions before it overwrites them.
    b = tl.program_id(0)
    slot = tl.load(slots + b).to(tl.int64)
    start = tl.load(query_start_loc + b)
    length = tl.load(query_start_loc + b + 1) - start
    if (length > 0) & (slot != NULL_SLOT) & (slot >= 0):
        initial = tl.load(has_initial_state + b) != 0
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = c < DIM
        w = state + slot * s_slot + c * s_dim
        v0 = _window_position(x, s_x, w, s_pos, start, length, initial, c, mask, 0, K)
        v1 = _window_position(x, s_x, w, s_pos, start, length, initial, c, mask, 1, K)
        v2 = _window_position(x, s_x, w, s_pos, start, length, initial, c, mask, 2, K)
        tl.store(w, v0, mask=mask)
        tl.store(w + s_pos, v1, mask=mask)
        tl.store(w + 2 * s_pos, v2, mask=mask)


def conv_l2norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    null_slot: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(value, key, query) of the conv, head split and q / k L2 norm of ``x``, with each non-empty sequence's conv
    window updated in ``conv_state``; see :func:`flashinfer.cake_gdp.cake_gdp_prefill_conv_l2norm`."""
    import tvm_ffi

    arch = _arch(x.device)
    if arch is None:
        raise ValueError("cake_gdp_prefill_conv_l2norm supports SM100 and SM103 only")
    num_tokens, num_seqs = x.size(0), query_start_loc.numel() - 1
    value = x.new_empty((num_tokens, HEADS[0], HEAD_SIZE_V))
    key = x.new_empty((num_tokens, HEADS[1], HEAD_SIZE_K))
    query = x.new_empty((num_tokens, HEADS[2], HEAD_SIZE_K))
    if num_tokens == 0:
        return value, key, query
    name, scalars, grid = plan(num_tokens, num_seqs)
    cache_indices = cache_indices.contiguous()
    initial = has_initial_state.view(torch.uint8)
    # The elements the rows span, from the first one of the conv input.
    rows = x.as_strided(((num_tokens - 1) * ROW_STRIDE + CHANNELS,), (1,))
    with tvm_ffi.use_torch_stream():
        _module(name, arch).run(
            rows,
            weight,
            conv_state,
            cache_indices,
            initial,
            query_start_loc,
            value,
            key,
            query,
            *scalars,
            *grid,
        )
    _state_update_kernel[(num_seqs, triton.cdiv(CHANNELS, _STATE_BLOCK))](
        x,
        x.stride(0),
        conv_state,
        *conv_state.stride(),
        cache_indices,
        initial,
        query_start_loc,
        CHANNELS,
        STATE_LEN,
        null_slot,
        _STATE_BLOCK,
    )
    return value, key, query


def warmup(device: torch.device) -> None:
    """Build every kernel and launch each once on ``device``.  CUDA loads a kernel at its first launch, which would
    otherwise happen inside the first prefill that takes it (or inside a CUDA graph capture)."""
    weight = torch.zeros(CHANNELS, WIDTH, dtype=torch.bfloat16, device=device)
    state = torch.zeros(2, CHANNELS, STATE_LEN, dtype=weight.dtype, device=device)
    slots = torch.ones(1, dtype=torch.int32, device=device)
    has_initial_state = torch.ones(1, dtype=torch.bool, device=device)
    for num_tokens in (
        1,
        _DIRECT_SMALL_MAX_T + 1,
        _DIRECT_MAX_T + 1,
    ):  # direct_small, direct, staged
        rows = torch.zeros(num_tokens, ROW_STRIDE, dtype=weight.dtype, device=device)
        query_start_loc = torch.tensor(
            [0, num_tokens], dtype=torch.int32, device=device
        )
        conv_l2norm(
            rows[:, :CHANNELS], weight, state, slots, has_initial_state, query_start_loc
        )
    torch.cuda.synchronize(device)
