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

Host side of ``flashinfer.sampling.softcap_sampling_from_logits``: the persistent compile
cache, the exchange workspace and the three launches. Every cache below is keyed by its
arguments (``functools.cache``); none is filled while the stream is capturing a CUDA graph (see
:func:`_workspace` for the workspace).
"""

import functools
from typing import Any, Tuple, Union

import torch

from ...utils import _get_stream_cache_buf
from .constants import (
    COLD_CTA_ROWS,
    CTAS_PER_ROW,
    HELPER_CTAS,
    HELPER_ROW_COST,
    LOG2E,
    PHILOX_KEY_A,
    PHILOX_KEY_B,
    VOCAB_SIZE,
)

_MASK32 = 0xFFFFFFFF


def _compile(kernel: str, seed_from_tensor: bool):
    """``cute.compile`` one host function on placeholders with a dynamic row count."""
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32

    from . import kernels

    rows, n_temp = cute.sym_int(), cute.sym_int()

    def tensor(dtype, shape, align):
        stride = (VOCAB_SIZE, 1) if len(shape) == 2 else (1,)
        return cute.runtime.make_fake_tensor(
            dtype, shape, stride=stride, assumed_align=align
        )

    logits = tensor(BFloat16, (rows, VOCAB_SIZE), 16)
    temperature = tensor(Float32, (n_temp,), 4)
    argmax = tensor(Int64, (rows,), 8)
    sample = tensor(Int64, (rows,), 8)
    entropy = tensor(Float32, (rows,), 4)
    probs = tensor(BFloat16, (rows, VOCAB_SIZE), 16)
    seed = tensor(Int64, (cute.sym_int(),), 8)
    keys = tuple(Uint32(0) for _ in range(20))
    c2, caple = Float32(0.1), Float32(30.0 * LOG2E)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    args: Tuple[Any, ...]
    if kernel == "rowstats":
        workspace = tensor(Int32, (cute.sym_int(),), 16)
        args = (
            kernels._rowstats_host,
            *(logits, temperature, argmax, sample, entropy, probs, workspace, seed),
            *(Int32(1), Uint32(0), Uint32(1), keys, c2, caple, Int32(1), Int32(1)),
            stream,
            seed_from_tensor,
        )
    elif kernel == "helper":
        args = (
            kernels._helper_host,
            *(logits, temperature, argmax, sample, entropy, probs, seed),
            *(Int32(1), Int32(1), Int32(HELPER_CTAS), Uint32(0), Uint32(1), keys),
            *(c2, caple, stream, seed_from_tensor),
        )
    else:
        args = (
            kernels._cold_entropy_host,
            *(logits, temperature, entropy, Int32(1), Int32(1), Int32(1), c2, caple),
            stream,
        )
    return cute.compile(*args, options="--enable-tvm-ffi")


@functools.cache
def _compiled(kernel: str, device_index: int, seed_from_tensor: bool = False):
    """The compiled kernel for a device, built once per process (and cached on disk)."""
    from ...jit.cute_dsl_core import build_and_load_cute_dsl_kernel
    from . import constants, kernels

    name = f"{kernel}_v{VOCAB_SIZE}"
    if kernel != "cold_entropy":
        name += f"_seedtensor{int(seed_from_tensor)}"
    with torch.cuda.device(device_index):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"softcap_sampling_from_logits: kernel {name} is not compiled yet and the "
                "stream is capturing a CUDA graph; call it once before capturing"
            )
        return build_and_load_cute_dsl_kernel(
            "softcap_sampling",
            name,
            functools.partial(_compile, kernel, seed_from_tensor),
            extra_key_files=(kernels.__file__, constants.__file__),
        )


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.cache
def _device_layout(device_index: int) -> Tuple[int, int]:
    """(row groups, helper CTAs) for this device's SM count."""
    nsm = _sm_count(device_index)
    groups = max(1, nsm // CTAS_PER_ROW)
    helpers = HELPER_CTAS if nsm - CTAS_PER_ROW * groups >= HELPER_CTAS else 0
    return groups, helpers


def _helper_rows(rows: int, groups: int, helpers: int) -> int:
    """Rows given to the helper CTAs: a multiple of `helpers` balancing the helpers' time
    against the cooperative grid's, preferring none on a tie."""
    if helpers == 0:
        return 0
    est = int(rows / (groups * HELPER_ROW_COST + helpers))
    best = (float((rows + groups - 1) // groups), 0)
    for k in range(max(1, est - 3), est + 4):
        if helpers * k >= rows:
            continue
        t = max(float((rows - helpers * k + groups - 1) // groups), k * HELPER_ROW_COST)
        if t < best[0]:
            best = (t, helpers * k)
    return best[1]


def _record_chunks(device_index: int) -> int:
    """16-byte chunks of exchange records: groups x 2 parities x CTAS_PER_ROW ranks x 64 B."""
    groups, _ = _device_layout(device_index)
    return groups * 2 * CTAS_PER_ROW * 4


def _workspace(device: torch.device) -> torch.Tensor:
    """Exchange records, then a 16-byte completion counter, zero when a launch starts.

    Every launch leaves the workspace zeroed (its last CTA clears the records and the
    counter), so a zeroed buffer stays valid for every later launch ordered after it; only
    launches that may overlap need separate buffers. As for the radix top-k row states
    (``flashinfer.topk._get_row_states_buffer``):

    - Outside CUDA graph capture, launches on one stream are ordered, so this returns the
      current stream's cached buffer, zeroed when it was allocated.
    - Under capture the replay stream and order are unknown, and graphs may replay
      concurrently, so each captured call gets its own allocation from the graph's private
      pool. Its captured memset zeroes it again on every replay, and it never enters the
      per-stream cache.
    """
    num_bytes = (_record_chunks(device.index) + 1) * 16
    if torch.cuda.is_current_stream_capturing():
        return torch.zeros(num_bytes // 4, dtype=torch.int32, device=device)
    return _get_stream_cache_buf(
        "softcap_sampling_workspace", num_bytes, device, zero_init=True
    ).view(torch.int32)


@functools.cache
def _placeholder_seed(device_index: int) -> torch.Tensor:
    """Seed tensor argument of the launches with a host seed (never read)."""
    return torch.zeros(1, dtype=torch.int64, device=device_index)


def run(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    seed: Union[int, torch.Tensor],
    softcap: float,
    argmax: torch.Tensor,
    sample: torch.Tensor,
    entropy: torch.Tensor,
    probs: torch.Tensor,
) -> None:
    """Launch on the current stream; the arguments passed
    :func:`.checks.check_softcap_sampling_from_logits` and ``rows > 0``. Every kernel is
    compiled before the first launch, so a cold compile during a capture records nothing."""
    dev = logits.device.index
    seed_from_tensor = isinstance(seed, torch.Tensor)
    groups, helpers = _device_layout(dev)
    main = _compiled("rowstats", dev, seed_from_tensor)
    helper = _compiled("helper", dev, seed_from_tensor) if helpers else None
    cold_entropy = _compiled("cold_entropy", dev)

    rows = logits.shape[0]
    rows_per_temp = rows // temperature.numel()
    n_help = _helper_rows(rows, groups, helpers)
    n_main = rows - n_help
    workspace = _workspace(logits.device)
    keys: Tuple[int, ...]
    if seed_from_tensor:
        seed_t, keys = seed, (0,) * 20  # the kernels derive the round keys from seed[0]
    else:
        seed_t = _placeholder_seed(dev)
        keys = tuple((seed + r * PHILOX_KEY_A) & _MASK32 for r in range(10)) + tuple(
            (r * PHILOX_KEY_B) & _MASK32 for r in range(10)
        )
    c2 = 2.0 * LOG2E / softcap
    caple = softcap * LOG2E
    # row // rows_per_temp as mul.hi + mad with a host-built reciprocal (exact below 2**16)
    clm, clb = (-(-(1 << 32) // rows_per_temp), 0) if rows_per_temp > 1 else (0, 1)

    common = (logits, temperature, argmax, sample, entropy, probs)
    main(
        *common,
        workspace,
        seed_t,
        n_main,
        clm,
        clb,
        keys,
        c2,
        caple,
        max(1, min(n_main, groups)),
        _record_chunks(dev),
    )
    if n_help:
        helper(*common, seed_t, rows, n_main, helpers, clm, clb, keys, c2, caple)
    # one 1024-thread CTA per SM walks the rows (more CTAs if one would get more than
    # COLD_CTA_ROWS); only the rows of requests with t < 0.25 read their logits
    cold_ctas = min(rows, max(_sm_count(dev), -(-rows // COLD_CTA_ROWS)))
    cold_entropy(
        logits, temperature, entropy, rows, rows_per_temp, cold_ctas, c2, caple
    )
