# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Latent projection and Shared-add operators with prepared output buffers."""

from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda
import torch

from flashinfer.utils import ceil_div
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_epilogue import (
    R2GWgEpiConfig,
)
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_kernel_builder import (
    LoadABConfig,
)
from .kernel_latent_up_add import CuteDslSm120LatentUpAdd


class CuteDslSm120LatentUpMmaConfig:
    def __init__(self):
        self.math_warps = 8
        self.dtype = cutlass.BFloat16

    def make_tiled_mma(self):
        op = cute.nvgpu.warp.MmaF16BF16Op(self.dtype, cutlass.Float32, (16, 8, 16))
        return cute.make_tiled_mma(
            op, cute.make_layout((4, 2, 1)), permutation_mnk=(64, 32, 16)
        )

    def make_s2r_a(self, tiled_mma):
        atom = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), self.dtype
        )
        return cute.make_tiled_copy_A(atom, tiled_mma)

    def make_s2r_b(self, tiled_mma):
        atom = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), self.dtype
        )
        return cute.make_tiled_copy_B(atom, tiled_mma)


class CuteDslSm120LatentUpAddConfig:
    def __init__(self, *, peer_count=1):
        if peer_count not in (1, 3):
            raise ValueError("latent UpAdd requires one or three peer planes")
        self.peer_count = peer_count
        self.tile = (128, 128, 64)
        self.ab_stages = 2
        self.ab_shift = self.ab_stages.bit_length() - 1
        self.shared_piece_rows = 512
        self.mma = CuteDslSm120LatentUpMmaConfig()
        self.math_threads = self.mma.math_warps * 32
        self.threads = self.math_threads + 32
        self.load_ab = LoadABConfig(
            self.tile, self.ab_stages, cutlass.BFloat16, cutlass.BFloat16
        )
        self.epi = R2GWgEpiConfig(cutlass.BFloat16, self.math_threads)
        self.epi_bar_id = 2
        self.shared_threads = 32
        self.threads += self.shared_threads
        self.shared_copy_bits = 128
        self.shared_read_bits = 32

    def shared_layout_atom(self):
        return cute.nvgpu.warpgroup.make_smem_layout_atom(
            cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16
        )

    def make_shared_smem_layout(self):
        return cute.tile_to_shape(
            self.shared_layout_atom(), self.tile[:2], order=(0, 1)
        )

    def make_shared_copy_atom(self):
        return cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.BFloat16,
            num_bits_per_copy=self.shared_copy_bits,
        )

    def make_shared_copy(self):
        vector_elements = self.shared_copy_bits // cutlass.BFloat16.width
        threads_n = (
            cute.size(self.shared_layout_atom().outer, mode=[1]) // vector_elements
        )
        assert self.shared_threads % threads_n == 0
        threads_m = self.shared_threads // threads_n
        return cute.make_tiled_copy_tv(
            self.make_shared_copy_atom(),
            cute.make_layout((threads_m, threads_n), stride=(threads_n, 1)),
            cute.make_layout((1, vector_elements)),
        )

    def make_shared_s2r(self, tiled_mma):
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.BFloat16,
            num_bits_per_copy=self.shared_read_bits,
        )
        return cute.make_tiled_copy_C(atom, tiled_mma)


class CuteDslSm120LatentUpAddOp:
    def __init__(self, *, peer_count=1):
        self.cfg = CuteDslSm120LatentUpAddConfig(peer_count=peer_count)

    def build(self) -> CuteDslSm120LatentUpAdd:
        return CuteDslSm120LatentUpAdd(self.cfg)


_COMPILED: dict[tuple[str, int | None, int], tuple[Any, CuteDslSm120LatentUpAddOp]] = {}


def _matrix(tensor):
    return (
        from_dlpack(tensor, assumed_align=16)
        .mark_layout_dynamic(leading_dim=1)
        .mark_compact_shape_dynamic(mode=1, stride_order=(0, 1), divisibility=8)
    )


def _ready(tensor):
    return from_dlpack(tensor, assumed_align=16).mark_layout_dynamic(leading_dim=1)


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _arguments(normalized, weight, shared_local, shared_peer, ready, out):
    return (
        _matrix(normalized),
        _matrix(weight),
        _matrix(shared_local),
        _matrix(shared_peer),
        _ready(ready),
        _matrix(out),
    )


def _validate(normalized, weight, shared_local, shared_peer, ready, out, grid, config):
    matrices = normalized, weight, shared_local, shared_peer, out
    if any(
        not isinstance(tensor, torch.Tensor)
        or not tensor.is_cuda
        or tensor.ndim != 2
        or tensor.dtype != torch.bfloat16
        or not tensor.is_contiguous()
        or tensor.data_ptr() % 16
        for tensor in matrices
    ):
        raise ValueError("latent UpAdd requires aligned contiguous CUDA BF16 matrices")
    rows, latent_size = normalized.shape
    hidden_size = out.shape[1]
    if (
        rows <= 0
        or latent_size <= 0
        or hidden_size <= 0
        or latent_size % config.tile[2]
        or hidden_size % config.tile[1]
        or weight.shape != (hidden_size, latent_size)
        or any(tensor.shape != (rows, hidden_size) for tensor in (shared_local, out))
        or shared_peer.shape != (config.peer_count * rows, hidden_size)
    ):
        raise ValueError(
            "latent UpAdd shapes must match local matrices and stacked peer planes"
        )
    if any(tensor.device != normalized.device for tensor in matrices):
        raise ValueError("latent UpAdd matrices must be on one device")
    pieces = ceil_div(rows, config.shared_piece_rows)
    if (
        not isinstance(ready, torch.Tensor)
        or ready.device != normalized.device
        or ready.dtype != torch.int32
        or ready.ndim != 2
        or ready.shape[1] != 1
        or ready.shape[0] < config.peer_count * pieces
        or ready.stride(0) < 1
        or ready.stride(1) != 1
        or ready.data_ptr() % 16
    ):
        raise ValueError(
            "latent UpAdd requires an aligned int32 ready view for every Shared piece"
        )
    if type(grid) is not int or grid <= 0:
        raise ValueError("latent UpAdd grid must be a positive integer")
    start, end = out.data_ptr(), out.data_ptr() + out.numel() * out.element_size()
    for tensor in (normalized, weight, shared_local, shared_peer):
        first, last = (
            tensor.data_ptr(),
            tensor.data_ptr() + tensor.numel() * tensor.element_size(),
        )
        if first < end and start < last:
            raise ValueError("latent UpAdd output must not alias readonly inputs")
    first = ready.data_ptr()
    last = first + ((ready.shape[0] - 1) * ready.stride(0) + 1) * ready.element_size()
    if first < end and start < last:
        raise ValueError("latent UpAdd output must not alias ready flags")


def compiled_kernel(normalized, weight, shared_local, shared_peer, ready, out, *, grid):
    if not isinstance(normalized, torch.Tensor) or not normalized.is_cuda:
        raise ValueError("latent UpAdd requires a CUDA normalized matrix")
    if (
        normalized.ndim != 2
        or normalized.shape[0] <= 0
        or not isinstance(shared_peer, torch.Tensor)
        or shared_peer.ndim != 2
        or shared_peer.shape[0] % normalized.shape[0]
    ):
        raise ValueError(
            "latent UpAdd requires stacked peer planes matching the local row count"
        )
    device = normalized.device
    peer_count = shared_peer.shape[0] // normalized.shape[0]
    key = "up_add", device.index, peer_count
    cached = _COMPILED.get(key)
    op = (
        CuteDslSm120LatentUpAddOp(peer_count=peer_count)
        if cached is None
        else cached[1]
    )
    _validate(normalized, weight, shared_local, shared_peer, ready, out, grid, op.cfg)
    if cached is None:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("build latent UpAdd before CUDA Graph capture")
            if torch.cuda.get_device_capability(device) != (12, 0):
                raise ValueError("latent UpAdd requires SM120")
            args = _arguments(normalized, weight, shared_local, shared_peer, ready, out)
            cached = (cute.compile(op.build(), *args, grid, _stream()), op)
            _COMPILED[key] = cached
    return cached[0]


def latent_up_add(normalized, weight, shared_local, shared_peer, ready, out, *, grid):
    """Inputs and ready flags remain live until current-stream completion."""
    kernel = compiled_kernel(
        normalized, weight, shared_local, shared_peer, ready, out, grid=grid
    )
    with torch.cuda.device(normalized.device):
        kernel(
            *_arguments(normalized, weight, shared_local, shared_peer, ready, out),
            grid,
            _stream(),
        )
    return out
