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

"""Import-light support checker for ``ssd_combined_fwd(backend="sm90_cuda")``.

Only dtype / shape / layout / compute-capability logic lives here (no kernel
or JIT imports); the kernels are reached through a deferred import of
:mod:`flashinfer.experimental.sm90_ssd_combined`.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from ...utils import (
    experimental_backend,
    is_sm90a_supported,
    supported_compute_capability,
)

_VALID_DT_DTYPES = (torch.float32, torch.bfloat16)
_VALID_STATE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True if two contiguous tensors on the same device share any bytes."""
    if a.device != b.device:
        return False
    a_start = a.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_start = b.data_ptr()
    b_end = b_start + b.numel() * b.element_size()
    return a_start < b_end and b_start < a_end


@experimental_backend
@supported_compute_capability([90])
def sm90_ssd_combined_requirement(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    dt_softplus: bool = False,
    dt_limit: Tuple[float, float] = (0.0, float("inf")),
    initial_states: Optional[torch.Tensor] = None,
    seq_idx: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    chunk_offsets: Optional[torch.Tensor] = None,
    seq_chunk_cumsum: Optional[torch.Tensor] = None,
    update_seq_chunk_cumsum: bool = False,
    checkpoint_token_indices: Optional[torch.Tensor] = None,
    checkpoint_state_slots: Optional[torch.Tensor] = None,
    checkpoint_states: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    return_final_states: bool = True,
    num_seqs: Optional[int] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    state_dtype: Optional[torch.dtype] = None,
    final_states: Optional[torch.Tensor] = None,
    initial_state_slots: Optional[torch.Tensor] = None,
    final_state_slots: Optional[torch.Tensor] = None,
    initial_state_flags: Optional[torch.Tensor] = None,
    null_slot_id: int = -1,
    backend: str = "auto",
) -> bool:
    """Requirement check for the experimental SM90 CUDA Mamba2 SSD backend.

    When ``backend == "sm90_cuda"`` (explicit selection), unsupported inputs or
    deferred features raise ``ValueError`` with a clear explanation. When
    ``backend == "auto"``, unsupported cases return ``False``.
    """
    explicit = backend == "sm90_cuda"

    def reject(message: str) -> bool:
        if explicit:
            raise ValueError(message)
        return False

    # Deferred Cake-specific features (fail closed)
    if (
        checkpoint_token_indices is not None
        or checkpoint_state_slots is not None
        or checkpoint_states is not None
    ):
        return reject(
            "the sm90_cuda ssd_combined backend does not support state checkpointing "
            "(checkpoint_token_indices / checkpoint_state_slots / checkpoint_states)"
        )
    if (
        initial_state_slots is not None
        or final_state_slots is not None
        or initial_state_flags is not None
        or null_slot_id != -1
    ):
        return reject(
            "the sm90_cuda ssd_combined backend does not support paged state-pool "
            "slots (initial_state_slots / final_state_slots / initial_state_flags / null_slot_id)"
        )
    if (
        chunk_indices is not None
        or chunk_offsets is not None
        or seq_chunk_cumsum is not None
        or update_seq_chunk_cumsum
    ):
        return reject(
            "the sm90_cuda ssd_combined backend derives varlen chunk metadata on-device "
            "and does not accept precomputed chunk_indices / chunk_offsets / seq_chunk_cumsum; "
            "pass cu_seqlens or seq_idx directly"
        )

    # Device & architecture check
    if not x.is_cuda:
        return reject(
            f"the sm90_cuda ssd_combined backend requires CUDA tensors, got {x.device}"
        )
    if not is_sm90a_supported(x.device):
        return reject(
            "the sm90_cuda ssd_combined backend requires an SM90a (Hopper) GPU "
            "with CUDA >= 12.3"
        )

    dev = x.device
    if x.ndim != 4:
        return reject(
            f"x must be 4D [batch, seq_len, nheads, headdim], got shape {x.shape}"
        )
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        return reject(
            "the sm90_cuda ssd_combined backend requires contiguous bfloat16 x, "
            f"got dtype={x.dtype}, contiguous={x.is_contiguous()}"
        )
    batch, seq_len, nheads, headdim = x.shape
    if batch <= 0 or seq_len <= 0 or nheads <= 0 or headdim <= 0:
        return reject(f"x dimensions must be positive, got shape {x.shape}")
    if headdim % 8 != 0:
        return reject(f"headdim must be divisible by 8, got {headdim}")
    if x.data_ptr() % 16 != 0:
        return reject(
            f"x data pointer must be 16-byte aligned, got {hex(x.data_ptr())}"
        )

    if not dt.is_cuda or dt.device != dev or dt.shape != (batch, seq_len, nheads):
        return reject(
            f"dt must be on {dev} with shape {(batch, seq_len, nheads)}, "
            f"got {dt.shape} on {dt.device}"
        )
    if dt.dtype not in _VALID_DT_DTYPES or not dt.is_contiguous():
        return reject(
            "dt must be contiguous float32 or bfloat16, "
            f"got dtype={dt.dtype}, contiguous={dt.is_contiguous()}"
        )

    if not A.is_cuda or A.device != dev or A.shape != (nheads,):
        return reject(
            f"A must be on {dev} with shape ({nheads},), got {A.shape} on {A.device}"
        )
    if A.dtype != torch.float32 or not A.is_contiguous():
        return reject(
            f"A must be contiguous float32, got dtype={A.dtype}, contiguous={A.is_contiguous()}"
        )

    if B.ndim != 4 or not B.is_cuda or B.device != dev:
        return reject(
            f"B must be a 4D CUDA tensor on {dev}, got shape {B.shape} on {B.device}"
        )
    if B.dtype != torch.bfloat16 or not B.is_contiguous():
        return reject(
            f"B must be contiguous bfloat16, got dtype={B.dtype}, contiguous={B.is_contiguous()}"
        )
    if B.shape[0] != batch or B.shape[1] != seq_len:
        return reject(f"B batch/seq_len {B.shape[:2]} must match x {(batch, seq_len)}")
    ngroups, dstate = B.shape[2], B.shape[3]
    if ngroups <= 0 or dstate <= 0:
        return reject(f"B ngroups/dstate must be positive, got shape {B.shape}")
    if nheads % ngroups != 0:
        return reject(f"nheads ({nheads}) must be divisible by ngroups ({ngroups})")
    if dstate % 8 != 0:
        return reject(f"dstate must be divisible by 8, got {dstate}")
    if B.data_ptr() % 16 != 0:
        return reject(
            f"B data pointer must be 16-byte aligned, got {hex(B.data_ptr())}"
        )

    if not C.is_cuda or C.device != dev or C.shape != B.shape:
        return reject(
            f"C must be on {dev} with shape {B.shape}, got {C.shape} on {C.device}"
        )
    if C.dtype != torch.bfloat16 or not C.is_contiguous():
        return reject(
            f"C must be contiguous bfloat16, got dtype={C.dtype}, contiguous={C.is_contiguous()}"
        )
    if C.data_ptr() % 16 != 0:
        return reject(
            f"C data pointer must be 16-byte aligned, got {hex(C.data_ptr())}"
        )

    if D is not None:
        if not D.is_cuda or D.device != dev:
            return reject(f"D must be on {dev}, got {D.device}")
        if D.shape not in ((nheads,), (nheads, headdim)):
            return reject(
                f"D must have shape ({nheads},) or ({nheads}, {headdim}), got {D.shape}"
            )
        if D.dtype != torch.bfloat16 or not D.is_contiguous():
            return reject("D must be contiguous bfloat16")

    if z is not None:
        if not z.is_cuda or z.device != dev or z.shape != x.shape:
            return reject(
                f"z must be on {dev} with shape {x.shape}, got {z.shape} on {z.device}"
            )
        if z.dtype != torch.bfloat16 or not z.is_contiguous():
            return reject("z must be contiguous bfloat16")
        if z.data_ptr() % 4 != 0:
            return reject(
                f"z data pointer must be 4-byte aligned, got {hex(z.data_ptr())}"
            )

    if dt_bias is not None:
        if not dt_bias.is_cuda or dt_bias.device != dev or dt_bias.shape != (nheads,):
            return reject(
                f"dt_bias must be on {dev} with shape ({nheads},), "
                f"got {dt_bias.shape} on {dt_bias.device}"
            )
        if dt_bias.dtype not in _VALID_DT_DTYPES or not dt_bias.is_contiguous():
            return reject("dt_bias must be contiguous float32 or bfloat16")

    if len(dt_limit) != 2:
        return reject(f"dt_limit must be a 2-tuple (dt_min, dt_max), got {dt_limit}")
    dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])
    if math.isnan(dt_min) or math.isnan(dt_max) or dt_min > dt_max:
        return reject(f"Invalid dt_limit=({dt_min}, {dt_max})")
    if dt_softplus and dt_max <= 0.0:
        return reject(
            f"dt_limit upper bound dt_max ({dt_max}) must be > 0 when dt_softplus=True"
        )

    if state_dtype is None:
        if initial_states is not None:
            resolved_state_dtype = initial_states.dtype
        elif final_states is not None:
            resolved_state_dtype = final_states.dtype
        else:
            resolved_state_dtype = torch.bfloat16
    else:
        resolved_state_dtype = state_dtype
    if resolved_state_dtype not in _VALID_STATE_DTYPES:
        return reject(
            "state_dtype must be float32, bfloat16, or float16, "
            f"got {resolved_state_dtype}"
        )

    is_varlen = cu_seqlens is not None or seq_idx is not None
    if not is_varlen:
        if num_seqs is not None:
            return reject(
                "num_seqs is only valid in packed varlen mode (with cu_seqlens or seq_idx)"
            )
        state_batch = batch
    else:
        if batch != 1:
            return reject(f"packed varlen mode requires batch == 1, got {batch}")
        if cu_seqlens is not None:
            if not cu_seqlens.is_cuda or cu_seqlens.device != dev:
                return reject(f"cu_seqlens must be on {dev}, got {cu_seqlens.device}")
            if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
                return reject(
                    f"cu_seqlens must be 1D with length >= 2, got shape {cu_seqlens.shape}"
                )
            if cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous():
                return reject("cu_seqlens must be contiguous int32")
            derived_num_seqs = int(cu_seqlens.numel() - 1)
            if num_seqs is not None and num_seqs != derived_num_seqs:
                return reject(
                    f"num_seqs ({num_seqs}) must match cu_seqlens.numel() - 1 ({derived_num_seqs})"
                )
            if seq_idx is not None:
                if not seq_idx.is_cuda or seq_idx.device != dev:
                    return reject(f"seq_idx must be on {dev}, got {seq_idx.device}")
                if seq_idx.shape != (1, seq_len):
                    return reject(
                        f"seq_idx must have shape {(1, seq_len)}, got {seq_idx.shape}"
                    )
                if seq_idx.dtype not in (torch.int32, torch.int64):
                    return reject(
                        f"seq_idx must be int32 or int64, got {seq_idx.dtype}"
                    )
            state_batch = derived_num_seqs
        else:
            assert seq_idx is not None
            if not seq_idx.is_cuda or seq_idx.device != dev:
                return reject(f"seq_idx must be on {dev}, got {seq_idx.device}")
            if seq_idx.shape != (1, seq_len):
                return reject(
                    f"seq_idx must have shape {(1, seq_len)}, got {seq_idx.shape}"
                )
            if seq_idx.dtype not in (torch.int32, torch.int64):
                return reject(f"seq_idx must be int32 or int64, got {seq_idx.dtype}")
            if not seq_idx.is_contiguous():
                return reject("seq_idx must be contiguous")

            candidates = []
            if num_seqs is not None:
                if num_seqs <= 0:
                    return reject(f"num_seqs must be positive, got {num_seqs}")
                candidates.append(int(num_seqs))
            if initial_states is not None:
                if initial_states.ndim != 4:
                    return reject(
                        f"initial_states must be 4D, got shape {initial_states.shape}"
                    )
                candidates.append(int(initial_states.shape[0]))
            if final_states is not None:
                if final_states.ndim != 4:
                    return reject(
                        f"final_states must be 4D, got shape {final_states.shape}"
                    )
                candidates.append(int(final_states.shape[0]))
            if not candidates:
                return reject(
                    "packed varlen mode with seq_idx requires num_seqs, "
                    "initial_states, or final_states to determine sequence count"
                )
            if len(set(candidates)) != 1 or candidates[0] <= 0:
                return reject(
                    f"inconsistent or non-positive packed sequence counts: {candidates}"
                )
            state_batch = candidates[0]

    state_shape = (state_batch, nheads, headdim, dstate)
    if initial_states is not None:
        if (
            not initial_states.is_cuda
            or initial_states.device != dev
            or initial_states.shape != state_shape
        ):
            return reject(
                f"initial_states must be on {dev} with shape {state_shape}, "
                f"got {initial_states.shape} on {initial_states.device}"
            )
        if initial_states.dtype != resolved_state_dtype:
            return reject(
                f"initial_states dtype {initial_states.dtype} doesn't match "
                f"state_dtype {resolved_state_dtype}"
            )
        if not initial_states.is_contiguous():
            return reject("initial_states must be contiguous")

    input_tensors = [
        t
        for t in (x, dt, A, B, C, D, z, dt_bias, initial_states, cu_seqlens, seq_idx)
        if t is not None
    ]

    if out is not None:
        if not out.is_cuda or out.device != dev or out.shape != x.shape:
            return reject(
                f"out must be on {dev} with shape {x.shape}, got {out.shape} on {out.device}"
            )
        if out.dtype != torch.bfloat16 or not out.is_contiguous():
            return reject("out must be contiguous bfloat16")
        if out.data_ptr() % 4 != 0:
            return reject(
                f"out data pointer must be 4-byte aligned, got {hex(out.data_ptr())}"
            )
        if any(_tensors_overlap(out, inp) for inp in input_tensors):
            return reject("out must not overlap input tensors")

    if final_states is not None:
        if not return_final_states:
            return reject("final_states buffer provided with return_final_states=False")
        if (
            not final_states.is_cuda
            or final_states.device != dev
            or final_states.shape != state_shape
        ):
            return reject(
                f"final_states must be on {dev} with shape {state_shape}, "
                f"got {final_states.shape} on {final_states.device}"
            )
        if final_states.dtype != resolved_state_dtype:
            return reject(
                f"final_states dtype {final_states.dtype} doesn't match "
                f"state_dtype {resolved_state_dtype}"
            )
        if not final_states.is_contiguous():
            return reject("final_states must be contiguous")
        if (out is not None and _tensors_overlap(final_states, out)) or any(
            _tensors_overlap(final_states, inp) for inp in input_tensors
        ):
            return reject("final_states must not overlap out or input tensors")

    return True
