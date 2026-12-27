# Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
All-gather matmul fused using a push-wait algorithm.

For testing, see test_all_gather_matmul.py.

Problem:
    Each rank holds a local input of shape (M, K) and a weight tensor of shape (K, N).
    The goal is to compute output of shape (M * world_size, N), where slice [i] is
    input[i] @ weight.

Algorithm (push-wait):
    1. Push: each rank writes its local input into the symmetric memory buffer of every
       peer rank, chunk by chunk, and sets a per-chunk ready signal on the destination.
    2. Wait-matmul: the matmul kernel on each rank iterates over all peers. For the local
       input chunks it starts immediately; for remote chunks it spin-waits on the
       corresponding signal before loading and computing the tile.

    A barrier kernel (one block per peer) is used to synchronize the start of the push
    phase: each block deposits a signal to its peer and waits for the peer's deposit,
    ensuring all ranks have entered the kernel before any pushing begins.

Routing:
    - SM >= 100 (Blackwell+): cuTile implementation (all_gather_matmul_cutile)
      when the cuTile toolchain can compile for the device, Triton otherwise
    - SM <  100             : Triton implementation  (all_gather_matmul_triton)
    - ``backend="cake"``    : exact source-built SM100/SM103 implementation

Example (run with torchrun or mp.spawn across all GPU ranks)::

    import torch
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem
    from flashinfer.comm import all_gather_matmul

    # --- per-rank setup ---
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    group = dist.group.WORLD

    # --- inputs ---
    M, K, N = 16384, 8192, 2048
    dtype = torch.bfloat16
    inp = symm_mem.empty(M, K, device=device, dtype=dtype).normal_()
    w   = torch.randn(K, N, device=device, dtype=dtype)

    # --- fused all-gather matmul ---
    # out shape: (M * world_size, N)
    out = all_gather_matmul(inp, w, group)
"""

import functools
from typing import Callable, Optional

import torch
import torch.distributed as dist

from flashinfer.utils import register_custom_op


@functools.cache
def _cutile_toolchain_ready(device) -> bool:
    # cuda-tile can be installed without its tileiras compiler (the CUDA 12
    # images); is_cuda_tile_available probes the binary, so cache the answer.
    from flashinfer.cutile import is_cuda_tile_available

    return is_cuda_tile_available(device)


@register_custom_op(
    "flashinfer::all_gather_matmul",
    mutates_args=[],
)
def all_gather_matmul(
    inp: torch.Tensor,
    w: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    backend: str = "auto",
    verbose: bool = False,
):
    """Run push-wait all-gather matmul.

    ``backend="auto"`` runs cuTile on Blackwell when its toolchain can compile
    for the device, and Triton otherwise. ``backend="cake"`` selects the exact
    source-built Blackwell implementation and rejects unsupported inputs.
    """
    if backend == "cake":
        from .cake_all_gather_matmul import all_gather_matmul_cake

        return all_gather_matmul_cake(inp, w, group, backend="cake", verbose=verbose)
    if backend != "auto":
        raise ValueError("backend must be exactly 'auto' or 'cake'")
    major, _ = torch.cuda.get_device_capability(inp.device)
    if major >= 10 and _cutile_toolchain_ready(inp.device):
        from .all_gather_matmul_cutile import all_gather_matmul_cutile

        return all_gather_matmul_cutile(inp, w, group, verbose=verbose)
    from .all_gather_matmul_triton import all_gather_matmul_triton

    return all_gather_matmul_triton(inp, w, group, verbose=verbose)


def prepare_all_gather_matmul(
    inp: torch.Tensor,
    w: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    backend: str = "auto",
    max_rows: Optional[int] = None,
    verbose: bool = False,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Prepare a capacity-bound Cake all-gather matmul launcher.

    The returned callable binds ``w`` and ``group`` and accepts any contiguous
    input with the dtype, device and ``K`` of ``inp`` and at most ``max_rows``
    rows (default: ``inp.shape[0]``); the symmetric scratch is sized for that
    capacity in this one collective, so later calls with fewer rows perform no
    collective. ``w`` is the logical ``[8192, N]`` weight, contiguous or the
    transposed view of a contiguous ``[N, 8192]`` parameter, with ``N`` a
    positive multiple of 256. Both ``backend="auto"`` and ``backend="cake"``
    select the Cake route (SM100 or SM103, bfloat16 or float16, two-, four- or
    eight-rank NCCL groups, torch's default CUDA or NVSHMEM symmetric-memory
    backend). The launcher is CUDA-graph capturable once prepared. Unsupported
    inputs raise during preparation instead of falling back to another
    implementation.
    """
    if backend not in {"auto", "cake"}:
        raise ValueError("backend must be exactly 'auto' or 'cake'")

    from .cake_all_gather_matmul import _prepare_all_gather_matmul_cake

    return _prepare_all_gather_matmul_cake(
        inp, w, group, max_rows=max_rows, verbose=verbose
    )
