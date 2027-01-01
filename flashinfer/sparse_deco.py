# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Experimental block-sparse DeCo attention."""

import torch

from .api_logging import flashinfer_experimental_api


@flashinfer_experimental_api
def sparse_deco_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    *,
    q_block_size: int = 128,
    kv_block_size: int = 128,
    pv_mass_skip: bool = False,
    skip_v_mean_compensation: bool = False,
    workspace: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute experimental noncausal DeCo attention on SM100, SM103 or SM120.

    Q, K and V are contiguous BF16 tensors at 256-byte aligned addresses
    with shape [B, S, H, 128] and S divisible by 128. Both block sizes must
    be 128. Each row of contiguous
    int32 block_indices [B, H, S/128, keep] lists the strictly increasing
    KV block IDs for one query block. An invalid list yields NaN for that
    query block without a CPU synchronization.

    pv_mass_skip allows skipping a 32-key PV fragment when each query
    assigns it at most 0.0008 times its previous, rescaled mass. The vote
    spans a 128-row CTA on SM100/103 and a 16-row warp on SM120.
    Normalization and any V mean correction still use all probabilities.
    skip_v_mean_compensation quantizes V directly instead of centering each
    block and restoring its mean. Both approximations are opt-in.

    The optional workspace is a contiguous 1D uint8 tensor on q.device,
    aligned to 256 bytes and sized by deco_attention_workspace_size for
    FP8 PV at rank 32. It must not overlap q, k, v or block_indices.
    Use separate workspace regions for concurrent calls.
    Returns BF16 output [B, S, H, 128] and FP32 natural-log LSE [B, H, S]
    computed from the rounded FP8 probabilities.
    """
    if q_block_size != 128 or kv_block_size != 128:
        raise ValueError("q_block_size and kv_block_size must both be 128")
    from .experimental.deco_bsa import run

    return run(
        q, k, v, block_indices, pv_mass_skip, skip_v_mean_compensation, workspace
    )
