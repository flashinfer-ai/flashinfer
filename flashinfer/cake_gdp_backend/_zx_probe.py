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

The probe launch of a routed Cake GDP prefill call on SM100 / SM103 (ZX ROUTE in the registry): one CTA of
``cake_gdp_zx_probe.cu`` decides the call's mode from its gates and writes the call's route words.  The library is
built through FlashInfer's JIT, named by the digest of its source.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path
from typing import Any

import torch

_SOURCE = Path(__file__).with_name("cake_gdp_zx_probe.cu")
_GENCODE = {
    "sm_100a": "-gencode=arch=compute_100a,code=sm_100a",
    "sm_103a": "-gencode=arch=compute_103a,code=sm_103a",
}


@functools.cache
def _module(arch: str) -> Any:
    """The loaded library of ``arch``, or None without FlashInfer's JIT."""

    try:
        from flashinfer.jit.core import gen_jit_spec
    except ImportError:
        return None

    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    spec = gen_jit_spec(
        f"cake_gdp_zx_probe_{arch.replace('_', '')}_{digest}",
        [_SOURCE],
        extra_cuda_cflags=[_GENCODE[arch]],
        use_fast_math=False,
    )
    return spec.build_and_load()


def zx_probe_available(arch: str) -> bool:
    """Whether the probe library builds here (FlashInfer's JIT)."""

    return _module(arch) is not None


def zx_probe(
    gate: torch.Tensor,
    ctab: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    *,
    rs: int,
    re: int,
    heads: int,
    total: int,
    window: int,
    windows: int,
    bound: int,
    mode_at: int,
    flag_at: int,
    flag_bytes: int,
    csr_at: int,
    csr_words: int,
    arch: str,
    device_index: int,
    stream: int,
) -> None:
    """The probe launch on the raw CUDA stream ``stream`` of device ``device_index`` (capturable), from the operands'
    device addresses: ``out`` (int32) receives the C program's item table (words ``0 .. len(ctab)``: ``ctab``, on a
    slow call with the CTA list offsets, words ``csr_at .. csr_at + csr_words``, zero) and the call's mode (word
    ``mode_at``: 1 slow, 0 fast) from ``windows`` windows of ``window`` tokens spread evenly over the tokens
    ``rs .. re`` of the long sequence (the plan's host offsets; ``gate`` f32 [T, heads] dense); on a slow call the ZX
    workspace's flag words (``flag_bytes`` from byte ``flag_at`` of ``workspace``) are zeroed. The launch follows every
    earlier launch of ``stream`` and lets the next launch (the C program, a programmatic dependent) start at once."""

    if flag_at + flag_bytes > workspace.numel() or flag_bytes % 4:
        raise ValueError("the probe's flag words lie outside the ZX workspace")
    _module(arch).run(
        gate.data_ptr(),
        ctab.data_ptr(),
        ctab.numel(),
        out.data_ptr(),
        out.numel(),
        workspace.data_ptr() + flag_at,
        flag_bytes // 4,
        rs,
        re,
        heads,
        total,
        window,
        windows,
        bound,
        mode_at,
        csr_at,
        csr_words,
        device_index,
        stream,
    )
