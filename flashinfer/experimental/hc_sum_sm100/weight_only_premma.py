# SPDX-License-Identifier: Apache-2.0
"""HC adapter for FlashInfer's persistent SM100 mixed-input pipeline."""

import functools
import hashlib
from pathlib import Path
from typing import Any

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
import torch

from flashinfer.gemm.kernels.cute_dsl import (
    w8a16_fp8_gemm_sm100,
    w8a16_fp8_gemm_sm100_utils,
)
from flashinfer.gemm.w8a16_fp8_dispatch import (
    _addresses,
    _compile_pointers,
    _max_active_clusters,
    _raw_stream,
)
from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel
from flashinfer.utils import get_compute_capability


class HCFp8Gemm(w8a16_fp8_gemm_sm100.Sm100W8A16Fp8GemmKernel):
    """FP8 E4M3FN weights, FP32 row scales and independent HC branch planes.

    The scheduler plane denotes a branch and K partition. Weight branches are
    stacked along rows, activation branches along K, and output planes along tokens.
    This keeps the TensorMaps two-dimensional without copying residuals.
    """

    def __init__(self, tile, *, batches, logical_k, two_sm, swizzle=1, k_splits=1):
        if type(k_splits) is not int or k_splits < 1:
            raise ValueError("K partitions must be a positive integer")
        super().__init__(
            mma_tiler_mnk=tile,
            use_2cta_instrs=two_sm,
            cluster_shape_mn=(2, 1) if two_sm else (1, 1),
            has_bias=False,
            swizzle_size=swizzle,
            raster_along_m=True,
            transform_fragment_size=32,
            enable_pdl=False,
        )
        if logical_k % k_splits or (
            batches * k_splits > 1 and (logical_k // k_splits) % tile[2]
        ):
            raise ValueError("interleaved branches must end at a K tile boundary")
        self.batches = batches
        self.logical_k = logical_k // k_splits
        self.weight_batches = True
        self.weight_k_splits = k_splits
        self.scale_per_row = True
        # Up and Down read their first weight tile from DRAM right after the
        # prologue: warm it in L2 during the prologue.
        self.prefetch_first_weight_tile = True

    @cute.jit
    def wrapper(
        self,
        weight_ptr: cute.Pointer,
        activation_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        n: cutlass.Int64,
        m: cutlass.Int64,
        weight_k: cutlass.Int64,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        self.splits = self.batches * self.weight_k_splits
        activation_k = self.splits * self.logical_k if self.batches > 1 else weight_k
        weight = cute.make_tensor(
            weight_ptr,
            cute.make_ordered_layout((n * self.batches, weight_k, 1), order=(1, 0, 2)),
        )
        activation = cute.make_tensor(
            activation_ptr,
            cute.make_ordered_layout((m, activation_k, 1), order=(1, 0, 2)),
        )
        output = cute.make_tensor(
            output_ptr,
            cute.make_ordered_layout((n, m * self.splits, 1), order=(0, 1, 2)),
        )
        scale = cute.make_tensor(scale_ptr, cute.make_layout((n * self.batches,)))
        return self(
            weight, activation, scale, scale, output, max_active_clusters, stream
        )


_KERNELS: dict[tuple, Any] = {}


def _source_files():
    return (
        __file__,
        w8a16_fp8_gemm_sm100.__file__,
        w8a16_fp8_gemm_sm100_utils.__file__,
    )


@functools.cache
def _module_name():
    digest = hashlib.sha256()
    for name in _source_files():
        digest.update(Path(name).read_bytes())
    # Keep each source revision's exported artifacts available for comparison.
    return "hc_sum_fp8_premma_" + digest.hexdigest()[:16]


def launch_gemm(
    activation, weight, scale, output, *, batches, logical_k, tile, k_splits=1
):
    """Launch one branch-batched or ordinary GEMM on the current stream."""
    if (
        type(batches) is not int
        or batches < 1
        or type(logical_k) is not int
        or logical_k < 1
        or type(k_splits) is not int
        or k_splits < 1
    ):
        raise ValueError(
            "HC pre-MMA requires positive batch count, logical K and partitions"
        )
    if logical_k % k_splits or (
        batches * k_splits > 1 and (logical_k // k_splits) % tile[2]
    ):
        raise ValueError("HC pre-MMA partitions must end at a K tile boundary")
    if activation.ndim != 2 or weight.ndim < 2 or scale.numel() % batches:
        raise ValueError("invalid HC pre-MMA tensor dimensions")
    device = activation.device
    rows = activation.shape[0]
    if (
        device.type != "cuda"
        or activation.dtype != torch.bfloat16
        or weight.dtype != torch.uint8
        or scale.dtype != torch.float32
        or output.dtype not in (torch.float32, torch.bfloat16)
        or any(
            t.device != device or not t.is_contiguous()
            for t in (activation, weight, scale, output)
        )
    ):
        raise ValueError("HC pre-MMA requires contiguous same-device CUDA operands")
    if (
        any(t.data_ptr() % 16 for t in (activation, weight, output))
        or scale.data_ptr() % 4
    ):
        raise ValueError("misaligned HC pre-MMA operand")
    if rows == 0:
        return
    n = scale.numel() // batches
    weight_k = weight.shape[-1]
    activation_k = batches * logical_k if batches > 1 else weight_k
    if (
        n < 1
        or weight_k < logical_k
        or weight_k % 16
        or activation.shape[1] != activation_k
        or weight.numel() != batches * n * weight_k
        or output.numel() != batches * k_splits * rows * n
        or n % (16 // output.element_size())
    ):
        raise ValueError("inconsistent HC pre-MMA logical/physical shape")
    target = get_compute_capability(device)
    if target not in ((10, 0), (10, 3)):
        raise ValueError("HC pre-MMA GEMM requires SM100/SM103")
    two_sm = tile[0] == 256
    if rows * batches * k_splits >= 2**31 - tile[1] or n * batches >= 2**31 - tile[0]:
        raise ValueError("HC pre-MMA coordinates exceed int32 bounds")
    work_tiles = (
        batches
        * k_splits
        * ((rows + tile[1] - 1) // tile[1])
        * ((n + tile[0] - 1) // tile[0])
    )
    if work_tiles >= 2**31:
        raise ValueError("HC pre-MMA tile grid exceeds int32 bounds")
    cluster_size = 2 if two_sm else 1
    max_clusters = _max_active_clusters(device.index, cluster_size)
    output_type = cutlass.Float32 if output.dtype == torch.float32 else cutlass.BFloat16
    pointer_specs = (
        (cutlass.Uint8, weight.data_ptr(), 16),
        (cutlass.BFloat16, activation.data_ptr(), 16),
        (cutlass.Float32, scale.data_ptr(), 4),
        (output_type, output.data_ptr(), 16),
    )
    stream = _raw_stream(device)
    key = (target, tile, batches, logical_k, k_splits, output.dtype, max_clusters)
    compiled = _KERNELS.get(key)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm HC pre-MMA GEMMs before CUDA Graph capture")
        kernel = HCFp8Gemm(
            tile, batches=batches, logical_k=logical_k, two_sm=two_sm, k_splits=k_splits
        )
        suffix = "f32" if output.dtype == torch.float32 else "bf16"
        name = (
            f"sm{target[0]}{target[1]}_b{batches}_k{logical_k}_s{k_splits}"
            f"_m{tile[0]}n{tile[1]}k{tile[2]}_{suffix}_c{max_clusters}"
        )
        compiled = build_and_load_cute_dsl_kernel(
            _module_name(),
            name,
            lambda: cute.compile(
                kernel.wrapper,
                *_compile_pointers(pointer_specs),
                n,
                rows,
                weight_k,
                max_active_clusters=max_clusters,
                stream=stream,
                options="--opt-level 2 --enable-tvm-ffi",
            ),
            extra_key_files=_source_files(),
        )
        _KERNELS[key] = compiled
    compiled(*_addresses(pointer_specs), n, rows, weight_k, stream)
