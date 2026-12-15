# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compile sparse stages from tensor layouts without retaining layer storage."""

from functools import lru_cache
import torch
import cutlass
import cutlass.cute as cute
from ...api import DTYPES
from .scoring import SparseScore
from ....._compile_cache import disk_cached_compile


def compile_call(kernel_type, args, *config, sms=None, **kwargs):
    signature = tuple(
        ("f32", None) if isinstance(t, float) else (t.dtype, t.ndim) for t in args
    )
    return _compile_call(
        args[0].device,
        kernel_type,
        signature,
        config,
        tuple(sorted(kwargs.items())),
        sms,
    )


@lru_cache(maxsize=128)
@disk_cached_compile("sparse_call")
def _compile_call(device, kernel_type, signature, config, kwargs, sms):
    kernel = kernel_type(*config, **dict(kwargs))
    if sms is not None:
        kernel.sms = sms
    tensors = [
        cutlass.Float32(1.0)
        if rank is None
        else cute.runtime.make_fake_compact_tensor(
            DTYPES[dtype],
            tuple(cute.sym_int() for _ in range(rank)),
            stride_order=tuple(reversed(range(rank))),
            assumed_align=16,
        )
        for dtype, rank in signature
    ]
    with torch.cuda.device(device):
        return cute.compile(
            kernel,
            *tensors,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )


def compile_score(
    args,
    sms,
    stage,
    pdl,
    pointers,
    request_kv,
    *,
    bounds=None,
    math_mode=None,
    weight_bytes=2,
):
    def layout(t, *, static_rows=False):
        shape = tuple(t.shape) if static_rows else (None, *t.shape[1:])
        return t.dtype, shape, tuple(t.stride())

    return _compile_score(
        args[0].device,
        sms,
        stage,
        pdl,
        math_mode,
        weight_bytes,
        # The packed BF16 scheduler uses Q rows as its persistent task count.
        (layout(args[0], static_rows=math_mode is None), *map(layout, args[1:])),
        layout(pointers) if pointers is not None else None,
        tuple(map(layout, request_kv)) if request_kv is not None else None,
        # A non-tensor bound is the runtime Int32 K extent.
        tuple(layout(t) if isinstance(t, torch.Tensor) else None for t in bounds)
        if bounds is not None
        else None,
    )


@lru_cache(maxsize=64)
@disk_cached_compile("sparse_score", call=SparseScore.__call__)
def _compile_score(
    device, sms, stage, pdl, math_mode, weight_bytes, args, pointers, request_kv, bounds
):
    def tensor(layout, align):
        dtype, shape, stride = layout
        if shape[0] is None:
            shape = (cute.sym_int(), *shape[1:])
        return cute.runtime.make_fake_tensor(
            DTYPES[dtype], shape, stride, assumed_align=align
        )

    with torch.cuda.device(device):
        tail = (
            (
                tuple(
                    tensor(t, 4) if t is not None else cutlass.Int32(0) for t in bounds
                ),
                cutlass.Int32(1),
            )
            if bounds
            else ()
        )
        return cute.compile(
            SparseScore(
                sms * (3 if stage == 1 else 1),
                pdl=pdl,
                stage=stage,
                math_mode=math_mode,
                weight_bytes=weight_bytes,
            ),
            *(tensor(t, 16) for t in args),
            cute.runtime.make_fake_stream(),
            *tail,
            kv_base_pointers=tensor(pointers, 8) if pointers else None,
            request_kv=tuple(tensor(t, 4) for t in request_kv) if request_kv else None,
            options="--enable-tvm-ffi",
        )
