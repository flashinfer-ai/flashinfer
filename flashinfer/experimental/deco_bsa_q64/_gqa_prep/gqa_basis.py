# SPDX-License-Identifier: Apache-2.0
"""Apply the native SM120 top-32 eigensolver to normalized GQA Gram matrices."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass import Int32, Int64
import torch

from flashinfer.cute_dsl.attention.deco_attention.inputs import hadamard
from flashinfer.cute_dsl.attention.deco_attention.runtime import (
    current_stream,
    not_under_capture,
)

from ..prep.basis_stacked import EIG_THREADS
from .basis_stacked import eig_gqa
from ..prep.finish_basis import BASIS_STRIDE, FINISH_THREADS, finish_basis


@cute.jit
def _solve(
    gram: Int64,
    scratch: Int64,
    rotation: Int64,
    out: Int64,
    problems: Int32,
    stream: cuda.CUstream,
):
    eig_gqa(gram, scratch).launch(
        grid=(problems, 1, 1), block=(EIG_THREADS, 1, 1), stream=stream
    )
    finish_basis(rotation, scratch, out).launch(
        grid=(problems * 32, 1, 1),
        block=(FINISH_THREADS, 1, 1),
        stream=stream,
    )


@cache
def _compile(device_index):
    not_under_capture(torch.device("cuda", device_index), "GQA basis kernel")
    return cute.compile(
        _solve, *[Int64(0)] * 4, Int32(1), cute.runtime.make_fake_stream()
    )


class GQANativeBasis:
    """Reusable scratch and BF16 compensation basis, one problem per KV head."""

    def __init__(self, batch, kv_heads, device):
        self.problems = batch * kv_heads
        self.scratch = torch.empty(
            (self.problems, BASIS_STRIDE), dtype=torch.uint8, device=device
        )
        self.out = torch.empty(
            (batch, kv_heads, 32, 128), dtype=torch.bfloat16, device=device
        )
        self.rotation = hadamard(device)

    def __call__(self, gram):
        device = gram.device
        _compile(device.index)(
            gram.data_ptr(),
            self.scratch.data_ptr(),
            self.rotation.data_ptr(),
            self.out.data_ptr(),
            self.problems,
            current_stream(device),
        )
        return self.out
