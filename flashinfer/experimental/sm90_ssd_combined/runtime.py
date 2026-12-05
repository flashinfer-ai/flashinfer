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

import math
from typing import Dict, Optional, Tuple

import torch

from .jit import get_sm90_ssd_module

_SM_COUNT_CACHE: Dict[int, int] = {}
_VALID_DT_DTYPES = (torch.float32, torch.bfloat16)
_VALID_STATE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    count = _SM_COUNT_CACHE.get(idx)
    if count is None:
        count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = count
    return count


def _check_alignment(tensor: torch.Tensor, name: str, align_bytes: int) -> None:
    if tensor.data_ptr() % align_bytes != 0:
        raise ValueError(
            f"{name} data pointer must be {align_bytes}-byte aligned, "
            f"got address {hex(tensor.data_ptr())}"
        )


def chunk_cumsum(
    dt: torch.Tensor,  # shape [batch, seq_len, nheads]
    A: torch.Tensor,  # shape [nheads]
    chunk_size: int = 128,
    dt_bias: Optional[torch.Tensor] = None,  # shape [nheads] or None
    dt_softplus: bool = False,
    dt_limit: Tuple[float, float] = (0.0, float("inf")),
) -> Tuple[torch.Tensor, torch.Tensor]:
    if chunk_size != 128:
        raise ValueError(f"chunk_size must be 128, got {chunk_size}")
    if dt.ndim != 3:
        raise ValueError(
            f"dt must be 3D [batch, seq_len, nheads], got shape {dt.shape}"
        )
    if not dt.is_cuda:
        raise ValueError(f"dt must be a CUDA tensor, got device {dt.device}")
    if dt.dtype not in _VALID_DT_DTYPES:
        raise ValueError(f"dt must be float32 or bfloat16, got {dt.dtype}")
    if not dt.is_contiguous():
        raise ValueError("dt must be contiguous")

    batch, seq_len, nheads = dt.shape
    if batch <= 0 or seq_len <= 0 or nheads <= 0:
        raise ValueError(
            f"dt dimensions must be positive, got (batch={batch}, seq_len={seq_len}, nheads={nheads})"
        )

    if not A.is_cuda or A.device != dt.device:
        raise ValueError(
            f"A must be on the same CUDA device as dt ({dt.device}), got {A.device}"
        )
    if A.shape != (nheads,):
        raise ValueError(f"A must have shape ({nheads},), got {A.shape}")
    if A.dtype != torch.float32:
        raise ValueError(f"A must be float32, got {A.dtype}")
    if not A.is_contiguous():
        raise ValueError("A must be contiguous")

    if dt_bias is not None:
        if not dt_bias.is_cuda or dt_bias.device != dt.device:
            raise ValueError(
                f"dt_bias must be on the same CUDA device as dt ({dt.device}), got {dt_bias.device}"
            )
        if dt_bias.shape != (nheads,):
            raise ValueError(
                f"dt_bias must have shape ({nheads},), got {dt_bias.shape}"
            )
        if dt_bias.dtype not in _VALID_DT_DTYPES:
            raise ValueError(
                f"dt_bias must be float32 or bfloat16, got {dt_bias.dtype}"
            )
        if not dt_bias.is_contiguous():
            raise ValueError("dt_bias must be contiguous")

    if len(dt_limit) != 2:
        raise ValueError(f"dt_limit must be a 2-tuple (dt_min, dt_max), got {dt_limit}")
    dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])
    if math.isnan(dt_min) or math.isnan(dt_max) or dt_min > dt_max:
        raise ValueError(f"Invalid dt_limit=({dt_min}, {dt_max})")
    if not dt_softplus and dt_min < 0.0:
        raise ValueError(
            f"dt_limit[0] must be >= 0 when dt_softplus=False (non-negative step sizes "
            f"required for causal decay), got dt_limit=({dt_min}, {dt_max})"
        )

    nchunks = (seq_len + chunk_size - 1) // chunk_size

    dt_proc = torch.empty(
        (batch, nheads, nchunks, chunk_size),
        dtype=torch.float32,
        device=dt.device,
    )
    dA_cs = torch.empty(
        (batch, nheads, nchunks, chunk_size),
        dtype=torch.float32,
        device=dt.device,
    )

    get_sm90_ssd_module().chunk_cumsum(
        dt, A, dt_bias, dt_proc, dA_cs, dt_softplus, dt_min, dt_max
    )
    return dt_proc, dA_cs


def chunk_state(
    x: torch.Tensor,  # shape [batch, seq_len, nheads, dDim]
    B: torch.Tensor,  # shape [batch, seq_len, ngroups, nDim]
    dt_proc: torch.Tensor,  # shape [batch, nheads, nchunks, 128]
    dA_cs: torch.Tensor,  # shape [batch, nheads, nchunks, 128]
) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(
            f"x must be 4D [batch, seq_len, nheads, headdim], got shape {x.shape}"
        )
    if not x.is_cuda:
        raise ValueError(f"x must be a CUDA tensor, got device {x.device}")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"x must be bfloat16, got {x.dtype}")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")

    batch, seq_len, nheads, dDim = x.shape
    if batch <= 0 or seq_len <= 0 or nheads <= 0 or dDim <= 0:
        raise ValueError(f"x dimensions must be positive, got shape {x.shape}")
    if dDim % 8 != 0:
        raise ValueError(f"headdim must be divisible by 8, got {dDim}")

    if B.ndim != 4:
        raise ValueError(
            f"B must be 4D [batch, seq_len, ngroups, dstate], got shape {B.shape}"
        )
    if not B.is_cuda or B.device != x.device:
        raise ValueError(
            f"B must be on the same CUDA device as x ({x.device}), got {B.device}"
        )
    if B.dtype != torch.bfloat16:
        raise ValueError(f"B must be bfloat16, got {B.dtype}")
    if not B.is_contiguous():
        raise ValueError("B must be contiguous")
    if B.shape[0] != batch or B.shape[1] != seq_len:
        raise ValueError(
            f"B batch/seq_len {B.shape[:2]} must match x {(batch, seq_len)}"
        )

    ngroups, nDim = B.shape[2], B.shape[3]
    if ngroups <= 0 or nDim <= 0:
        raise ValueError(f"B ngroups/dstate must be positive, got shape {B.shape}")
    if nheads % ngroups != 0:
        raise ValueError(f"nheads ({nheads}) must be divisible by ngroups ({ngroups})")
    if nDim % 8 != 0:
        raise ValueError(f"dstate must be divisible by 8, got {nDim}")
    _check_alignment(x, "x", 16)
    _check_alignment(B, "B", 16)

    nchunks = (seq_len + 127) // 128
    expected_dt_shape = (batch, nheads, nchunks, 128)
    for name, tensor in (("dt_proc", dt_proc), ("dA_cs", dA_cs)):
        if not tensor.is_cuda or tensor.device != x.device:
            raise ValueError(
                f"{name} must be on the same CUDA device as x ({x.device}), got {tensor.device}"
            )
        if tensor.shape != expected_dt_shape:
            raise ValueError(
                f"{name} must have shape {expected_dt_shape}, got {tensor.shape}"
            )
        if tensor.dtype != torch.float32:
            raise ValueError(f"{name} must be float32, got {tensor.dtype}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    S_local = torch.empty(
        (batch, nchunks, nheads, dDim, nDim),
        dtype=torch.float32,
        device=x.device,
    )

    get_sm90_ssd_module().chunk_state(x, B, dt_proc, dA_cs, S_local)

    return S_local


def pass_state(
    S_local: torch.Tensor,  # shape [batch, nchunks, nheads, dDim, nDim]
    dA_cs: torch.Tensor,  # shape [batch, nheads, nchunks, 128]
    # shape [batch, nheads, dDim, nDim] or None
    init_state: Optional[torch.Tensor] = None,
    state_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if S_local.ndim != 5:
        raise ValueError(
            f"S_local must be 5D [batch, nchunks, nheads, headdim, dstate], got shape {S_local.shape}"
        )
    if not S_local.is_cuda:
        raise ValueError(f"S_local must be a CUDA tensor, got device {S_local.device}")
    if S_local.dtype != torch.float32:
        raise ValueError(f"S_local must be float32, got {S_local.dtype}")
    if not S_local.is_contiguous():
        raise ValueError("S_local must be contiguous")

    batch, nchunks, nheads, dDim, nDim = S_local.shape
    if batch <= 0 or nchunks <= 0 or nheads <= 0 or dDim <= 0 or nDim <= 0:
        raise ValueError(
            f"S_local dimensions must be positive, got shape {S_local.shape}"
        )

    expected_da_shape = (batch, nheads, nchunks, 128)
    if not dA_cs.is_cuda or dA_cs.device != S_local.device:
        raise ValueError(
            f"dA_cs must be on the same CUDA device as S_local ({S_local.device}), got {dA_cs.device}"
        )
    if dA_cs.shape != expected_da_shape:
        raise ValueError(
            f"dA_cs must have shape {expected_da_shape}, got {dA_cs.shape}"
        )
    if dA_cs.dtype != torch.float32:
        raise ValueError(f"dA_cs must be float32, got {dA_cs.dtype}")
    if not dA_cs.is_contiguous():
        raise ValueError("dA_cs must be contiguous")

    if state_dtype is None:
        resolved_state_dtype = (
            init_state.dtype if init_state is not None else torch.float32
        )
    else:
        resolved_state_dtype = state_dtype
    if resolved_state_dtype not in _VALID_STATE_DTYPES:
        raise ValueError(
            "state_dtype must be float32, bfloat16, or float16, "
            f"got {resolved_state_dtype}"
        )

    if init_state is not None:
        expected_init_shape = (batch, nheads, dDim, nDim)
        if not init_state.is_cuda or init_state.device != S_local.device:
            raise ValueError(
                f"init_state must be on the same CUDA device as S_local ({S_local.device}), got {init_state.device}"
            )
        if init_state.shape != expected_init_shape:
            raise ValueError(
                f"init_state must have shape {expected_init_shape}, got {init_state.shape}"
            )
        if init_state.dtype != resolved_state_dtype:
            raise ValueError(
                f"init_state dtype {init_state.dtype} doesn't match "
                f"state_dtype {resolved_state_dtype}"
            )
        if not init_state.is_contiguous():
            raise ValueError("init_state must be contiguous")

    S_in = torch.empty_like(S_local)
    final_state = torch.empty(
        (batch, nheads, dDim, nDim),
        dtype=resolved_state_dtype,
        device=S_local.device,
    )

    get_sm90_ssd_module().pass_state(S_local, dA_cs, init_state, S_in, final_state)

    return S_in, final_state


def bmm_cb(
    B: torch.Tensor,  # shape [batch, seq_len, ngroups, nDim]
    C: torch.Tensor,  # shape [batch, seq_len, ngroups, nDim]
    chunk_size: int = 128,
) -> torch.Tensor:
    """Compute per-chunk causal ``CB = C @ B^T`` of shape ``[batch, nchunks, ngroups, 128, 128]``.

    Only the causal lower-triangular entries (``row >= col``) are defined; the
    strictly upper-triangular 64x64 block (``row < 64, col >= 64``) is left
    unwritten because ``chunk_scan`` never reads ``row < col``.
    """
    if chunk_size != 128:
        raise ValueError(f"chunk_size must be 128, got {chunk_size}")
    if B.ndim != 4:
        raise ValueError(
            f"B must be 4D [batch, seq_len, ngroups, dstate], got shape {B.shape}"
        )
    if not B.is_cuda:
        raise ValueError(f"B must be a CUDA tensor, got device {B.device}")
    if B.dtype != torch.bfloat16:
        raise ValueError(f"B must be bfloat16, got {B.dtype}")
    if not B.is_contiguous():
        raise ValueError("B must be contiguous")

    batch, seq_len, ngroups, nDim = B.shape
    if batch <= 0 or seq_len <= 0 or ngroups <= 0 or nDim <= 0:
        raise ValueError(f"B dimensions must be positive, got shape {B.shape}")
    if nDim % 8 != 0:
        raise ValueError(f"dstate must be divisible by 8, got {nDim}")

    if not C.is_cuda or C.device != B.device:
        raise ValueError(
            f"C must be on the same CUDA device as B ({B.device}), got {C.device}"
        )
    if C.shape != B.shape:
        raise ValueError(f"C shape {C.shape} must match B shape {B.shape}")
    if C.dtype != torch.bfloat16:
        raise ValueError(f"C must be bfloat16, got {C.dtype}")
    if not C.is_contiguous():
        raise ValueError("C must be contiguous")
    _check_alignment(B, "B", 16)
    _check_alignment(C, "C", 16)

    nchunks = (seq_len + chunk_size - 1) // chunk_size

    CB = torch.empty(
        (batch, nchunks, ngroups, chunk_size, chunk_size),
        dtype=torch.float32,
        device=B.device,
    )

    get_sm90_ssd_module().bmm_cb(B, C, CB)

    return CB


def chunk_scan(
    x: torch.Tensor,  # shape [batch, seq_len, nheads, dDim]
    C: torch.Tensor,  # shape [batch, seq_len, ngroups, nDim]
    # shape [batch, nchunks, ngroups, 128, 128]
    CB: torch.Tensor,
    dt_proc: torch.Tensor,  # shape [batch, nheads, nchunks, 128]
    dA_cs: torch.Tensor,  # shape [batch, nheads, nchunks, 128]
    S_in: torch.Tensor,  # shape [batch, nchunks, nheads, dDim, nDim]
    # shape [nheads] or [nheads, dDim] or None
    D: Optional[torch.Tensor] = None,
    # shape [batch, seq_len, nheads, dDim] or None
    z: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(
            f"x must be 4D [batch, seq_len, nheads, headdim], got shape {x.shape}"
        )
    if not x.is_cuda:
        raise ValueError(f"x must be a CUDA tensor, got device {x.device}")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"x must be bfloat16, got {x.dtype}")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")

    batch, seq_len, nheads, dDim = x.shape
    if batch <= 0 or seq_len <= 0 or nheads <= 0 or dDim <= 0:
        raise ValueError(f"x dimensions must be positive, got shape {x.shape}")
    if dDim % 8 != 0:
        raise ValueError(f"headdim must be divisible by 8, got {dDim}")

    if C.ndim != 4:
        raise ValueError(
            f"C must be 4D [batch, seq_len, ngroups, dstate], got shape {C.shape}"
        )
    if not C.is_cuda or C.device != x.device:
        raise ValueError(
            f"C must be on the same CUDA device as x ({x.device}), got {C.device}"
        )
    if C.dtype != torch.bfloat16:
        raise ValueError(f"C must be bfloat16, got {C.dtype}")
    if not C.is_contiguous():
        raise ValueError("C must be contiguous")
    if C.shape[0] != batch or C.shape[1] != seq_len:
        raise ValueError(
            f"C batch/seq_len {C.shape[:2]} must match x {(batch, seq_len)}"
        )

    ngroups, nDim = C.shape[2], C.shape[3]
    if ngroups <= 0 or nDim <= 0:
        raise ValueError(f"C ngroups/dstate must be positive, got shape {C.shape}")
    if nheads % ngroups != 0:
        raise ValueError(f"nheads ({nheads}) must be divisible by ngroups ({ngroups})")
    if nDim % 8 != 0:
        raise ValueError(f"dstate must be divisible by 8, got {nDim}")

    nchunks = (seq_len + 127) // 128

    expected_cb_shape = (batch, nchunks, ngroups, 128, 128)
    if not CB.is_cuda or CB.device != x.device:
        raise ValueError(
            f"CB must be on the same CUDA device as x ({x.device}), got {CB.device}"
        )
    if CB.shape != expected_cb_shape:
        raise ValueError(f"CB must have shape {expected_cb_shape}, got {CB.shape}")
    if CB.dtype != torch.float32:
        raise ValueError(f"CB must be float32, got {CB.dtype}")
    if not CB.is_contiguous():
        raise ValueError("CB must be contiguous")

    expected_dt_shape = (batch, nheads, nchunks, 128)
    for name, tensor in (("dt_proc", dt_proc), ("dA_cs", dA_cs)):
        if not tensor.is_cuda or tensor.device != x.device:
            raise ValueError(
                f"{name} must be on the same CUDA device as x ({x.device}), got {tensor.device}"
            )
        if tensor.shape != expected_dt_shape:
            raise ValueError(
                f"{name} must have shape {expected_dt_shape}, got {tensor.shape}"
            )
        if tensor.dtype != torch.float32:
            raise ValueError(f"{name} must be float32, got {tensor.dtype}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    expected_sin_shape = (batch, nchunks, nheads, dDim, nDim)
    if not S_in.is_cuda or S_in.device != x.device:
        raise ValueError(
            f"S_in must be on the same CUDA device as x ({x.device}), got {S_in.device}"
        )
    if S_in.shape != expected_sin_shape:
        raise ValueError(f"S_in must have shape {expected_sin_shape}, got {S_in.shape}")
    if S_in.dtype != torch.float32:
        raise ValueError(f"S_in must be float32, got {S_in.dtype}")
    if not S_in.is_contiguous():
        raise ValueError("S_in must be contiguous")

    if D is not None:
        if not D.is_cuda or D.device != x.device:
            raise ValueError(
                f"D must be on the same CUDA device as x ({x.device}), got {D.device}"
            )
        if D.shape not in ((nheads,), (nheads, dDim)):
            raise ValueError(
                f"D must have shape ({nheads},) or ({nheads}, {dDim}), got {D.shape}"
            )
        if D.dtype != torch.bfloat16:
            raise ValueError(f"D must be bfloat16, got {D.dtype}")
        if not D.is_contiguous():
            raise ValueError("D must be contiguous")

    if z is not None:
        if not z.is_cuda or z.device != x.device:
            raise ValueError(
                f"z must be on the same CUDA device as x ({x.device}), got {z.device}"
            )
        if z.shape != x.shape:
            raise ValueError(f"z shape {z.shape} must match x shape {x.shape}")
        if z.dtype != torch.bfloat16:
            raise ValueError(f"z must be bfloat16, got {z.dtype}")
        if not z.is_contiguous():
            raise ValueError("z must be contiguous")

    _check_alignment(x, "x", 16)
    _check_alignment(C, "C", 16)
    _check_alignment(S_in, "S_in", 16)
    _check_alignment(CB, "CB", 8)
    if z is not None:
        _check_alignment(z, "z", 4)

    out = torch.empty_like(x)

    d_has_dDim = D is not None and D.ndim == 2

    get_sm90_ssd_module().chunk_scan(
        x, C, CB, dt_proc, dA_cs, S_in, D, d_has_dDim, z, out
    )

    return out


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True if two contiguous tensors on the same device share any bytes."""
    if a.device != b.device:
        return False
    a_start = a.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_start = b.data_ptr()
    b_end = b_start + b.numel() * b.element_size()
    return a_start < b_end and b_start < a_end


def sm90_ssd_combined_fwd(
    x: torch.Tensor,  # [batch, seq_len, nheads, dDim] (bf16)
    dt: torch.Tensor,  # [batch, seq_len, nheads] (fp32 or bf16)
    A: torch.Tensor,  # [nheads] (fp32)
    B: torch.Tensor,  # [batch, seq_len, ngroups, nDim] (bf16)
    C: torch.Tensor,  # [batch, seq_len, ngroups, nDim] (bf16)
    chunk_size: int = 128,
    D: Optional[torch.Tensor] = None,  # [nheads] or [nheads, dDim] (bf16)
    z: Optional[torch.Tensor] = None,  # [batch, seq_len, nheads, dDim] (bf16)
    dt_bias: Optional[torch.Tensor] = None,  # [nheads] (fp32 or bf16)
    dt_softplus: bool = False,
    dt_limit: Tuple[float, float] = (0.0, float("inf")),
    initial_states: Optional[
        torch.Tensor
    ] = None,  # [batch, nheads, dDim, nDim] (fp32/bf16/fp16)
    out: Optional[torch.Tensor] = None,  # [batch, seq_len, nheads, dDim] (bf16)
    final_states: Optional[
        torch.Tensor
    ] = None,  # [batch, nheads, dDim, nDim] (fp32/bf16/fp16)
    return_final_states: bool = True,
    state_dtype: Optional[torch.dtype] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    seq_idx: Optional[torch.Tensor] = None,
    num_seqs: Optional[int] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run all 5 SM90 Mamba2 SSD prefill stages in a single C++ TVM-FFI call.

    Allocates stream-owned per-call scratch workspaces via ``torch.empty`` so
    concurrent CUDA streams and retained CUDA graphs never race on shared buffers.
    """
    if chunk_size != 128:
        raise ValueError(f"chunk_size must be 128, got {chunk_size}")
    if x.ndim != 4:
        raise ValueError(
            f"x must be 4D [batch, seq_len, nheads, headdim], got shape {x.shape}"
        )
    if not x.is_cuda:
        raise ValueError(f"x must be a CUDA tensor, got device {x.device}")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"x must be bfloat16, got {x.dtype}")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")

    batch, seq_len, nheads, dDim = x.shape
    if batch <= 0 or seq_len <= 0 or nheads <= 0 or dDim <= 0:
        raise ValueError(f"x dimensions must be positive, got shape {x.shape}")
    if dDim % 8 != 0:
        raise ValueError(f"headdim must be divisible by 8, got {dDim}")

    dev = x.device

    if not dt.is_cuda or dt.device != dev:
        raise ValueError(
            f"dt must be on the same CUDA device as x ({dev}), got {dt.device}"
        )
    if dt.shape != (batch, seq_len, nheads):
        raise ValueError(
            f"dt must have shape {(batch, seq_len, nheads)}, got {dt.shape}"
        )
    if dt.dtype not in _VALID_DT_DTYPES:
        raise ValueError(f"dt must be float32 or bfloat16, got {dt.dtype}")
    if not dt.is_contiguous():
        raise ValueError("dt must be contiguous")

    if not A.is_cuda or A.device != dev:
        raise ValueError(
            f"A must be on the same CUDA device as x ({dev}), got {A.device}"
        )
    if A.shape != (nheads,):
        raise ValueError(f"A must have shape ({nheads},), got {A.shape}")
    if A.dtype != torch.float32:
        raise ValueError(f"A must be float32, got {A.dtype}")
    if not A.is_contiguous():
        raise ValueError("A must be contiguous")

    if B.ndim != 4 or not B.is_cuda or B.device != dev:
        raise ValueError(
            f"B must be a 4D CUDA tensor on {dev}, got shape {B.shape} on {B.device}"
        )
    if B.dtype != torch.bfloat16 or not B.is_contiguous():
        raise ValueError(
            f"B must be contiguous bfloat16, got dtype={B.dtype}, contiguous={B.is_contiguous()}"
        )
    if B.shape[0] != batch or B.shape[1] != seq_len:
        raise ValueError(
            f"B batch/seq_len {B.shape[:2]} must match x {(batch, seq_len)}"
        )
    ngroups, nDim = B.shape[2], B.shape[3]
    if ngroups <= 0 or nDim <= 0:
        raise ValueError(f"B ngroups/dstate must be positive, got shape {B.shape}")
    if nheads % ngroups != 0:
        raise ValueError(f"nheads ({nheads}) must be divisible by ngroups ({ngroups})")
    if nDim % 8 != 0:
        raise ValueError(f"dstate must be divisible by 8, got {nDim}")

    if not C.is_cuda or C.device != dev or C.shape != B.shape:
        raise ValueError(
            f"C must be on {dev} with shape {B.shape}, got {C.shape} on {C.device}"
        )
    if C.dtype != torch.bfloat16 or not C.is_contiguous():
        raise ValueError(
            f"C must be contiguous bfloat16, got dtype={C.dtype}, contiguous={C.is_contiguous()}"
        )

    if D is not None:
        if not D.is_cuda or D.device != dev:
            raise ValueError(f"D must be on {dev}, got {D.device}")
        if D.shape not in ((nheads,), (nheads, dDim)):
            raise ValueError(
                f"D must have shape ({nheads},) or ({nheads}, {dDim}), got {D.shape}"
            )
        if D.dtype != torch.bfloat16 or not D.is_contiguous():
            raise ValueError("D must be contiguous bfloat16")

    if z is not None:
        if not z.is_cuda or z.device != dev or z.shape != x.shape:
            raise ValueError(
                f"z must be on {dev} with shape {x.shape}, got {z.shape} on {z.device}"
            )
        if z.dtype != torch.bfloat16 or not z.is_contiguous():
            raise ValueError("z must be contiguous bfloat16")

    if dt_bias is not None:
        if not dt_bias.is_cuda or dt_bias.device != dev or dt_bias.shape != (nheads,):
            raise ValueError(
                f"dt_bias must be on {dev} with shape ({nheads},), got {dt_bias.shape} on {dt_bias.device}"
            )
        if dt_bias.dtype not in _VALID_DT_DTYPES or not dt_bias.is_contiguous():
            raise ValueError("dt_bias must be contiguous float32 or bfloat16")

    if len(dt_limit) != 2:
        raise ValueError(f"dt_limit must be a 2-tuple (dt_min, dt_max), got {dt_limit}")
    dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])
    if math.isnan(dt_min) or math.isnan(dt_max) or dt_min > dt_max:
        raise ValueError(f"Invalid dt_limit=({dt_min}, {dt_max})")
    if not dt_softplus and dt_min < 0.0:
        raise ValueError(
            f"dt_limit[0] must be >= 0 when dt_softplus=False (non-negative step sizes "
            f"required for causal decay), got dt_limit=({dt_min}, {dt_max})"
        )

    if state_dtype is None:
        if initial_states is not None:
            resolved_state_dtype = initial_states.dtype
        elif final_states is not None:
            resolved_state_dtype = final_states.dtype
        else:
            resolved_state_dtype = torch.float32
    else:
        resolved_state_dtype = state_dtype
    if resolved_state_dtype not in _VALID_STATE_DTYPES:
        raise ValueError(
            "state_dtype must be float32, bfloat16, or float16, "
            f"got {resolved_state_dtype}"
        )

    is_varlen = cu_seqlens is not None or seq_idx is not None
    if not is_varlen:
        if num_seqs is not None:
            raise ValueError(
                "num_seqs is only valid in packed varlen mode (with cu_seqlens or seq_idx)"
            )
        resolved_num_seqs = 0
        state_batch = batch
    else:
        if batch != 1:
            raise ValueError(f"packed varlen mode requires batch == 1, got {batch}")
        if cu_seqlens is not None:
            if not cu_seqlens.is_cuda or cu_seqlens.device != dev:
                raise ValueError(
                    f"cu_seqlens must be on {dev}, got {cu_seqlens.device}"
                )
            if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
                raise ValueError(
                    f"cu_seqlens must be 1D with length >= 2, got shape {cu_seqlens.shape}"
                )
            if cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous():
                raise ValueError("cu_seqlens must be contiguous int32")
            derived_num_seqs = int(cu_seqlens.numel() - 1)
            if num_seqs is not None and num_seqs != derived_num_seqs:
                raise ValueError(
                    f"num_seqs ({num_seqs}) must match cu_seqlens.numel() - 1 ({derived_num_seqs})"
                )
            if seq_idx is not None:
                if not seq_idx.is_cuda or seq_idx.device != dev:
                    raise ValueError(f"seq_idx must be on {dev}, got {seq_idx.device}")
                if seq_idx.shape != (1, seq_len):
                    raise ValueError(
                        f"seq_idx must have shape {(1, seq_len)}, got {seq_idx.shape}"
                    )
                if seq_idx.dtype not in (torch.int32, torch.int64):
                    raise ValueError(
                        f"seq_idx must be int32 or int64, got {seq_idx.dtype}"
                    )
            resolved_num_seqs = derived_num_seqs
        else:
            assert seq_idx is not None
            if not seq_idx.is_cuda or seq_idx.device != dev:
                raise ValueError(f"seq_idx must be on {dev}, got {seq_idx.device}")
            if seq_idx.shape != (1, seq_len):
                raise ValueError(
                    f"seq_idx must have shape {(1, seq_len)}, got {seq_idx.shape}"
                )
            if seq_idx.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"seq_idx must be int32 or int64, got {seq_idx.dtype}")
            if not seq_idx.is_contiguous():
                raise ValueError("seq_idx must be contiguous")

            candidates = []
            if num_seqs is not None:
                if num_seqs <= 0:
                    raise ValueError(f"num_seqs must be positive, got {num_seqs}")
                candidates.append(int(num_seqs))
            if initial_states is not None:
                if initial_states.ndim != 4:
                    raise ValueError(
                        f"initial_states must be 4D, got shape {initial_states.shape}"
                    )
                candidates.append(int(initial_states.shape[0]))
            if final_states is not None:
                if final_states.ndim != 4:
                    raise ValueError(
                        f"final_states must be 4D, got shape {final_states.shape}"
                    )
                candidates.append(int(final_states.shape[0]))
            if not candidates:
                raise ValueError(
                    "packed varlen mode with seq_idx requires num_seqs, "
                    "initial_states, or final_states to determine sequence count"
                )
            if len(set(candidates)) != 1 or candidates[0] <= 0:
                raise ValueError(
                    f"inconsistent or non-positive packed sequence counts: {candidates}"
                )
            resolved_num_seqs = candidates[0]
        state_batch = resolved_num_seqs

    state_shape = (state_batch, nheads, dDim, nDim)
    if initial_states is not None:
        if (
            not initial_states.is_cuda
            or initial_states.device != dev
            or initial_states.shape != state_shape
        ):
            raise ValueError(
                f"initial_states must be on {dev} with shape {state_shape}, "
                f"got {initial_states.shape} on {initial_states.device}"
            )
        if initial_states.dtype != resolved_state_dtype:
            raise ValueError(
                f"initial_states dtype {initial_states.dtype} doesn't match "
                f"state_dtype {resolved_state_dtype}"
            )
        if not initial_states.is_contiguous():
            raise ValueError("initial_states must be contiguous")

    input_tensors = [
        t
        for t in (x, dt, A, B, C, D, z, dt_bias, initial_states, cu_seqlens, seq_idx)
        if t is not None
    ]

    if out is not None:
        if not out.is_cuda or out.device != dev or out.shape != x.shape:
            raise ValueError(
                f"out must be on {dev} with shape {x.shape}, got {out.shape} on {out.device}"
            )
        if out.dtype != torch.bfloat16 or not out.is_contiguous():
            raise ValueError("out must be contiguous bfloat16")
        if any(_tensors_overlap(out, inp) for inp in input_tensors):
            raise ValueError("out must not overlap input tensors")
    else:
        out = torch.empty_like(x)

    final_states_buf: Optional[torch.Tensor]
    if final_states is not None:
        if not return_final_states:
            raise ValueError(
                "final_states buffer provided with return_final_states=False"
            )
        if (
            not final_states.is_cuda
            or final_states.device != dev
            or final_states.shape != state_shape
        ):
            raise ValueError(
                f"final_states must be on {dev} with shape {state_shape}, "
                f"got {final_states.shape} on {final_states.device}"
            )
        if final_states.dtype != resolved_state_dtype:
            raise ValueError(
                f"final_states dtype {final_states.dtype} doesn't match "
                f"state_dtype {resolved_state_dtype}"
            )
        if not final_states.is_contiguous():
            raise ValueError("final_states must be contiguous")
        if _tensors_overlap(final_states, out) or any(
            _tensors_overlap(final_states, inp) for inp in input_tensors
        ):
            raise ValueError("final_states must not overlap out or input tensors")
        final_states_buf = final_states
    elif return_final_states:
        final_states_buf = torch.empty(
            state_shape, dtype=resolved_state_dtype, device=dev
        )
    else:
        final_states_buf = None

    _check_alignment(x, "x", 16)
    _check_alignment(B, "B", 16)
    _check_alignment(C, "C", 16)
    _check_alignment(out, "out", 4)
    if z is not None:
        _check_alignment(z, "z", 4)

    nchunks = (seq_len + chunk_size - 1) // chunk_size

    # Stream-owned per-call scratch workspaces (safe across concurrent streams & CUDA graphs).
    dt_proc = torch.empty(
        (batch, nheads, nchunks, chunk_size), dtype=torch.float32, device=dev
    )
    dA_cs = torch.empty(
        (batch, nheads, nchunks, chunk_size), dtype=torch.float32, device=dev
    )
    CB = torch.empty(
        (batch, nchunks, ngroups, chunk_size, chunk_size),
        dtype=torch.float32,
        device=dev,
    )

    nd_tiles = (dDim + 63) // 64
    full_state_bytes = batch * nchunks * nheads * dDim * nDim * 4
    sc_eligible = (
        nDim <= 128
        and out.data_ptr() % 16 == 0
        and (z is None or z.data_ptr() % 16 == 0)
        and full_state_bytes > 16 * 1024 * 1024
    )
    num_sc = nchunks
    if sc_eligible:
        target_ctas = 3 * _get_sm_count(dev)
        num_sc = min(nchunks, max(1, target_ctas // (batch * nheads * nd_tiles)))

    if sc_eligible and num_sc < nchunks:
        states = torch.empty(
            (batch, num_sc, nheads, dDim, nDim), dtype=torch.float32, device=dev
        )
        dA_sc_end: Optional[torch.Tensor] = torch.empty(
            (batch, nheads, num_sc), dtype=torch.float32, device=dev
        )
    else:
        states = torch.empty(
            (batch, nchunks, nheads, dDim, nDim), dtype=torch.float32, device=dev
        )
        dA_sc_end = None

    if is_varlen:
        seq_idx_buf: Optional[torch.Tensor] = torch.empty(
            (seq_len,), dtype=torch.int32, device=dev
        )
        seq_bounds_buf: Optional[torch.Tensor] = torch.empty(
            (resolved_num_seqs * 2,), dtype=torch.int32, device=dev
        )
    else:
        seq_idx_buf = None
        seq_bounds_buf = None

    d_has_dDim = D is not None and D.ndim == 2

    get_sm90_ssd_module().ssd_combined_fwd(
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        dt_bias,
        initial_states,
        d_has_dDim,
        dt_softplus,
        dt_min,
        dt_max,
        dt_proc,
        dA_cs,
        states,
        dA_sc_end,
        CB,
        out,
        final_states_buf,
        cu_seqlens,
        None if cu_seqlens is not None else seq_idx,
        seq_idx_buf,
        seq_bounds_buf,
        resolved_num_seqs,
    )

    return out, final_states_buf
