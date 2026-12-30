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

The probe launch of a routed Cake GDP prefill call on SM100 / SM103 / SM107 (ZX ROUTE in the registry): one cluster of
``cake_gdp_zx_probe.cu`` (one CTA per probe window) decides the call's mode from its gates and writes the call's route
words.  The library is
built through FlashInfer's JIT, named by the digest of its source.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path
from typing import Any


_SOURCE = Path(__file__).with_name("cake_gdp_zx_probe.cu")
_GENCODE = {
    "sm_100a": "-gencode=arch=compute_100a,code=sm_100a",
    "sm_103a": "-gencode=arch=compute_103a,code=sm_103a",
    "sm_107a": "-gencode=arch=compute_107a,code=sm_107a",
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


def zx_probe_entry(arch: str) -> Any:
    """The probe library's entry (``run``, the arguments of ``zx_probe`` in its order), or None without FlashInfer's
    JIT."""

    module = _module(arch)
    return None if module is None else module.run


def zx_probe_available(arch: str) -> bool:
    """Whether the probe library builds here (FlashInfer's JIT)."""

    return _module(arch) is not None


def zx_probe(
    gate: int,
    ctab: int,
    ctab_words: int,
    out: int,
    out_words: int,
    mode: int,
    flags: int,
    flag_words: int,
    *,
    rs: int,
    re: int,
    heads: int,
    total: int,
    window: int,
    windows: int,
    bound: int,
    csr_at: int,
    csr_words: int,
    arch: str,
    device_index: int,
    stream: int,
    record_cuts: bool = False,
    isolate: bool = False,
) -> None:
    """The probe launch on the raw CUDA stream ``stream`` of device ``device_index`` (capturable), from device
    addresses (no tensor per call): ``out`` (int32, ``out_words`` words) receives the C program's item table (words
    ``0 .. ctab_words`` of ``ctab``, on a slow call with the CTA list offsets, words ``csr_at .. csr_at + csr_words``,
    zero). Eligible SM100 and SM103 H40 calls (with ``record_cuts``, or SM100 seven-piece two-wave plans) may use
    three rows per head in this copy.
    With ``isolate``, a checkpoint plan can also select mode 2, removing one head from the regular work
    and assigning it to the two single-head tables packed after the regular table.
    The int32 word at ``mode`` receives the call's mode (1 all-head scan, 0 regular, 2 single-head scan) from ``windows`` windows of ``window`` tokens
    spread evenly over the tokens ``rs .. re`` of the long sequence (the plan's host offsets; ``gate`` f32
    [T, heads] dense); on a slow call the ZX workspace's ``flag_words`` flag words at ``flags`` are zeroed. The launch
    follows every earlier launch of ``stream`` and lets the next launch (the C program, a programmatic dependent)
    start at once on a sequence of at most 2048 tokens, else once the mode is decided (it waits for the probe's
    completion before its first read of a route word)."""

    module = _module(arch)
    entry = module.run_isolated if isolate else module.run
    entry(
        gate,
        ctab,
        ctab_words,
        out,
        out_words,
        flags,
        flag_words,
        rs,
        re,
        heads,
        total,
        window,
        windows,
        bound,
        mode,
        csr_at,
        csr_words,
        int(record_cuts),
        device_index,
        stream,
    )
