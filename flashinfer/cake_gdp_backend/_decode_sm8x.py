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

Gated DeltaProduct decode / MTP verification on compute capability 8.x.

The exported Cake programs cover SM90 and newer; this module serves SM8x
(SM80 / SM86 / SM89) with one FlashInfer kernel, ``gdp_decode_sm8x.cu``, behind
the same public function.
The kernel takes a float32 state pool, 128-element key heads, 64-element value
heads and one to four Householder sub-steps.  Argument validation is the
caller's (:func:`flashinfer.cake_gdp_backend.cake_gated_delta_product_mtp`).
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import tvm_ffi

if TYPE_CHECKING:
    from flashinfer.jit.core import JitSpec

CAPABILITY_MAJOR = 8
NUM_HOUSEHOLDER = (1, 2, 3, 4)
MAX_NUM_TOKENS = 16


def is_supported_capability(capability: tuple[int, int]) -> bool:
    return capability[0] == CAPABILITY_MAJOR


def gen_gdp_decode_sm8x_module() -> JitSpec:
    # Imported here: the package also imports without flashinfer.
    from flashinfer.jit.core import gen_jit_spec

    source = Path(__file__).resolve().parent / "gdp_decode_sm8x.cu"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    return gen_jit_spec(f"gdp_decode_sm8x_{digest}", [source], use_fast_math=False)


@functools.cache
def _module() -> Any:
    return gen_gdp_decode_sm8x_module().build_and_load()


def launch(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    read_slots: torch.Tensor,
    write_slots: torch.Tensor,
    ssm_slots: torch.Tensor,
    scale: float,
    lower_bound: float,
    disable_state_update: bool,
    use_ssm: bool,
    use_qk_l2norm: bool,
) -> None:
    """Enqueue one decode on the current stream of the tensors' device."""

    module = _module()
    # The current torch stream of the tensors' device: the call keeps the order of
    # the stream its inputs were produced on, inside a CUDA graph capture too.
    with torch.cuda.device(q.device), tvm_ffi.use_torch_stream():
        module.gdp_decode_sm8x(
            q,
            k,
            v,
            state,
            A_log,
            a,
            dt_bias,
            b,
            out,
            read_slots,
            write_slots,
            ssm_slots,
            scale,
            lower_bound,
            int(disable_state_update),
            int(use_ssm),
            int(use_qk_l2norm),
        )
