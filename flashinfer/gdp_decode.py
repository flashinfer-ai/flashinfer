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

Explicit SM12x Gated DeltaProduct decode and speculative verification.
"""

from __future__ import annotations

from typing import Optional

import torch

from .api_logging import flashinfer_experimental_api


@flashinfer_experimental_api
def triton_gated_delta_product_mtp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: Optional[float] = None,
    output: Optional[torch.Tensor] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    disable_state_update: Optional[bool] = None,
    use_qk_l2norm: bool = True,
    output_state_indices: Optional[torch.Tensor] = None,
    rand_seed: Optional[torch.Tensor] = None,
    philox_rounds: int = 10,
    lower_bound: Optional[float] = None,
    *,
    state_checkpoints: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Gated DeltaProduct decode or MTP verification on SM120/SM121.

    This opt-in Triton implementation uses the arguments, gate convention and
    slot semantics of :func:`flashinfer.cake_gated_delta_product_mtp`. Pass
    BF16 or FP16 queries ``[B,T,H,128]``, keys ``[B,T,n,H,128]``, values
    ``[B,T,n,H,64]`` and a K-last FP32 or FP16 state pool ``[S,H,64,128]``.
    A nonempty window has 1–16 tokens and 1–4 Householder updates per token.
    An empty batch or window leaves the pool untouched. The kernel reads FP16
    activations directly and returns the requested output dtype without the
    BF16 round trip used by Cake.

    Returns ``(output, initial_state)``. Each live row writes its final state
    to its write slot, or a snapshot per token to ``ssm_state_indices``.
    With a separate contiguous ``state_checkpoints`` of shape ``[P,H,64,128]`` and
    the same dtype, snapshot indices address that pool. Reads still index
    ``initial_state``, which stays unchanged. The checkpoint buffer must be
    writable and disjoint from all other arguments.
    A negative read skips the entire row. A negative store skips only that
    store. No other row may read or write a slot written by a live row.
    Slot values are read on the device, including during graph replay.
    """
    from .experimental.gdp_decode_sm12x import run

    return run(
        q,
        k,
        v,
        initial_state,
        initial_state_indices,
        A_log,
        a,
        dt_bias,
        b,
        scale,
        output,
        ssm_state_indices,
        disable_state_update,
        use_qk_l2norm,
        output_state_indices,
        rand_seed,
        philox_rounds,
        lower_bound,
        state_checkpoints,
    )
