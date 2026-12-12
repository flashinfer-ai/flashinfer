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

"""SM103 CUDA ReplaySSM exact state-fold kernel for KDA (Kimi Delta Attention)."""

from __future__ import annotations

import functools
from typing import Optional

import torch

from ..jit.kda_replayssm_spec_fold import gen_kda_replayssm_spec_fold_sm103_module
from ..utils import get_compute_capability

_DIM_K = 128
_DIM_V = 128
_MAX_CACHE_LEN = 16
_VALID_VARIANTS = range(7)
DEFAULT_KDA_FOLD_SM103_VARIANT = 4
_SUPPORTED_KV_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_INDEX_DTYPES = (torch.int32, torch.int64)


@functools.cache
def _get_module():
    return gen_kda_replayssm_spec_fold_sm103_module().build_and_load()


def _is_stream_capturing_for_device(device: torch.device) -> bool:
    capturing = torch.cuda.is_current_stream_capturing()
    if (
        not capturing
        and device.index is not None
        and device.index != torch.cuda.current_device()
    ):
        with torch.cuda.device(device):
            capturing = torch.cuda.is_current_stream_capturing()
    return capturing


def _check_not_cold_capturing(device: torch.device) -> None:
    if _get_module.cache_info().currsize == 0 and _is_stream_capturing_for_device(
        device
    ):
        raise RuntimeError(
            "kda_replayssm_spec_fold_sm103: compile module outside CUDA-graph "
            "capture by calling prepare_kda_replayssm_fold_sm103(device) during init"
        )


def prepare_kda_replayssm_fold_sm103(
    device: Optional[torch.device] = None,
) -> None:
    """Eagerly compile and load the SM103 KDA ReplaySSM fold JIT module."""
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.type != "cuda":
        raise ValueError(
            f"prepare_kda_replayssm_fold_sm103 requires a CUDA device, got {dev}"
        )
    cc = get_compute_capability(dev)
    if cc != (10, 3):
        raise ValueError(
            f"prepare_kda_replayssm_fold_sm103 requires SM103 (10, 3), got {cc}"
        )
    _check_not_cold_capturing(dev)
    with torch.cuda.device(dev):
        _get_module()


def _validate_fold_tensors(
    checkpoint_state: torch.Tensor,
    rawv_cache: torch.Tensor,
    rawk_cache: torch.Tensor,
    gk_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    max_cache_len: int,
    *,
    num_k_heads: Optional[int] = None,
    check_arch: bool = True,
) -> Optional[str]:
    if checkpoint_state.ndim != 5:
        return "checkpoint_state must be 5D [num_layers, num_slots, HV, V, K]"
    if rawv_cache.ndim != 5:
        return "rawv_cache must be 5D [num_layers, num_slots_r, HV, L, V]"
    if rawk_cache.ndim != 5:
        return "rawk_cache must be 5D [num_layers, num_slots_r, H, L, K]"

    for name, tensor in (
        ("checkpoint_state", checkpoint_state),
        ("gk_cache", gk_cache),
        ("beta_cache", beta_cache),
    ):
        if tensor.dtype != torch.float32:
            return f"{name} must be float32, got {tensor.dtype}"
    if rawv_cache.dtype != rawk_cache.dtype:
        return (
            f"rawv_cache ({rawv_cache.dtype}) and rawk_cache ({rawk_cache.dtype}) "
            "must have matching dtypes"
        )
    if rawv_cache.dtype not in _SUPPORTED_KV_DTYPES:
        return (
            "rawv_cache and rawk_cache must be bfloat16, float16, or float32, "
            f"got {rawv_cache.dtype}"
        )

    num_layers, _num_slots, hv, v_dim, k_dim = checkpoint_state.shape
    if k_dim != _DIM_K or v_dim != _DIM_V:
        return f"KDA ReplaySSM fold requires K=V=128, got K={k_dim}, V={v_dim}"
    if not (1 <= max_cache_len <= _MAX_CACHE_LEN):
        return f"max_cache_len must be in [1, {_MAX_CACHE_LEN}], got {max_cache_len}"

    h_dim = rawk_cache.shape[2]
    if num_k_heads is not None and h_dim != int(num_k_heads):
        return (
            f"rawk_cache num_k_heads={h_dim} does not match num_k_heads={num_k_heads}"
        )
    if h_dim <= 0 or hv <= 0 or hv % h_dim != 0:
        return f"HV={hv} must be a positive multiple of H={h_dim}"

    ring_slots = rawv_cache.shape[1]
    for name, tensor, expected in (
        ("rawv_cache", rawv_cache, (num_layers, ring_slots, hv, max_cache_len, _DIM_V)),
        (
            "rawk_cache",
            rawk_cache,
            (num_layers, ring_slots, h_dim, max_cache_len, _DIM_K),
        ),
        ("gk_cache", gk_cache, (num_layers, ring_slots, hv, max_cache_len, _DIM_K)),
        ("beta_cache", beta_cache, (num_layers, ring_slots, hv, max_cache_len)),
    ):
        if tuple(tensor.shape) != expected:
            return f"{name} must have shape {expected}, got {tuple(tensor.shape)}"

    if (
        checkpoint_state.stride(-1) != 1
        or checkpoint_state.stride(-2) != _DIM_K
        or checkpoint_state.stride(-3) != _DIM_V * _DIM_K
        or checkpoint_state.stride(1) % 4 != 0
        or checkpoint_state.stride(0) % 4 != 0
    ):
        return (
            "checkpoint_state inner [HV, V, K] dims must be contiguous with "
            "4-element-aligned slot/layer strides"
        )
    ring_head_stride = max_cache_len * _DIM_K
    for name, cache in (
        ("rawv_cache", rawv_cache),
        ("rawk_cache", rawk_cache),
        ("gk_cache", gk_cache),
    ):
        if (
            cache.stride(-1) != 1
            or cache.stride(-2) != _DIM_K
            or cache.stride(-3) != ring_head_stride
            or cache.stride(1) % 4 != 0
            or cache.stride(0) % 4 != 0
        ):
            return (
                f"{name} inner [H/HV, L, D] dims must be contiguous with "
                "4-element-aligned slot/layer strides"
            )
    if beta_cache.stride(-1) != 1 or beta_cache.stride(-2) != max_cache_len:
        return "beta_cache inner [HV, L] dims must be contiguous"

    tensors = (checkpoint_state, rawv_cache, rawk_cache, gk_cache, beta_cache)
    if not all(t.is_cuda for t in tensors):
        return "all checkpoint and ring cache tensors must be CUDA tensors"
    if not all(t.device == checkpoint_state.device for t in tensors):
        return "all checkpoint and ring cache tensors must be on the same CUDA device"

    kv_align = 16 if rawv_cache.dtype == torch.float32 else 8
    for name, tensor, align in (
        ("checkpoint_state", checkpoint_state, 16),
        ("gk_cache", gk_cache, 16),
        ("rawv_cache", rawv_cache, kv_align),
        ("rawk_cache", rawk_cache, kv_align),
    ):
        if tensor.data_ptr() % align != 0:
            return f"{name} must have a {align}-byte aligned base address"

    if check_arch:
        cc = get_compute_capability(checkpoint_state.device)
        if cc != (10, 3):
            return f"KDA ReplaySSM fold SM103 kernel requires SM103 (10, 3), got {cc}"

    return None


def kda_replayssm_fold_sm103_supported(
    checkpoint_state: torch.Tensor,
    rawv_cache: torch.Tensor,
    rawk_cache: torch.Tensor,
    gk_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    max_cache_len: int,
    *,
    num_k_heads: Optional[int] = None,
    check_arch: bool = True,
) -> bool:
    """Return True when the SM103 CUDA KDA ReplaySSM fold kernel can serve the call."""
    return (
        _validate_fold_tensors(
            checkpoint_state=checkpoint_state,
            rawv_cache=rawv_cache,
            rawk_cache=rawk_cache,
            gk_cache=gk_cache,
            beta_cache=beta_cache,
            max_cache_len=max_cache_len,
            num_k_heads=num_k_heads,
            check_arch=check_arch,
        )
        is None
    )


def _validate_index_tensor(
    tensor: torch.Tensor,
    name: str,
    batch_size: int,
    device: torch.device,
) -> None:
    if tensor.ndim != 1 or tensor.shape[0] != batch_size:
        raise ValueError(
            f"{name} must be 1D with shape [{batch_size}], got {tuple(tensor.shape)}"
        )
    if tensor.dtype not in _SUPPORTED_INDEX_DTYPES:
        raise TypeError(f"{name} must be int32 or int64, got {tensor.dtype}")
    if not tensor.is_cuda or tensor.device != device:
        raise ValueError(f"{name} must be on the same CUDA device as checkpoint_state")


def _match_dtype(
    tensor: Optional[torch.Tensor], dtype: torch.dtype
) -> Optional[torch.Tensor]:
    if tensor is None or tensor.dtype == dtype:
        return tensor
    return tensor.to(dtype)


def commit_kda_replayssm_fold_sm103(
    checkpoint_state: torch.Tensor,
    rawv_cache: torch.Tensor,
    rawk_cache: torch.Tensor,
    gk_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    max_cache_len: int,
    num_k_heads: int,
    track_state_indices: Optional[torch.Tensor] = None,
    track_steps: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = -1,
    ring_indices: Optional[torch.Tensor] = None,
    *,
    variant: int = DEFAULT_KDA_FOLD_SM103_VARIANT,
) -> None:
    """Replay each request's accepted KDA prefix into every layer's FP32 checkpoint in place.

    Args:
        checkpoint_state: FP32 state pool ``[num_layers, num_slots, HV, 128, 128]``.
        rawv_cache: Raw V ring ``[num_layers, num_slots_r, HV, L, 128]`` (bf16/fp16/fp32).
        rawk_cache: Raw pre-norm K ring ``[num_layers, num_slots_r, H, L, 128]``
            (matching ``rawv_cache.dtype``).
        gk_cache: Per-K FP32 log-decay gate ring ``[num_layers, num_slots_r, HV, L, 128]``.
        beta_cache: FP32 beta ring ``[num_layers, num_slots_r, HV, L]``.
        ssm_state_indices: 1D CUDA int32/int64 checkpoint slot per request ``[B]``.
            Slots ``<= null_block_id`` are skipped.
        accept_lens: 1D CUDA int32/int64 accepted prefix lengths ``[B]`` in ``[0, L]``.
        max_cache_len: Ring depth ``L`` in ``[1, 16]``.
        num_k_heads: Number of K heads ``H`` (must divide ``HV``).
        track_state_indices: Optional 1D CUDA int32/int64 snapshot slot ``[B]``
            paired with ``track_steps``.
        track_steps: Optional 1D CUDA int32/int64 zero-based crossing step ``[B]``
            paired with ``track_state_indices``.
        use_qk_l2norm_in_kernel: Apply K L2 normalization (``eps = 1e-6``) when True.
        null_block_id: Largest reserved/invalid slot sentinel (default ``-1``).
        ring_indices: Optional 1D CUDA int32/int64 ring slot per request ``[B]``
            when ring storage uses a separate slot space; negative entries are skipped.
        variant: Kernel geometry variant in ``0..6`` (default ``4``).
    """
    variant_i = int(variant)
    if variant_i not in _VALID_VARIANTS:
        raise ValueError(f"variant must be in 0..6, got {variant}")
    if (track_state_indices is None) != (track_steps is None):
        raise ValueError(
            "track_state_indices and track_steps must be provided together"
        )

    reason = _validate_fold_tensors(
        checkpoint_state=checkpoint_state,
        rawv_cache=rawv_cache,
        rawk_cache=rawk_cache,
        gk_cache=gk_cache,
        beta_cache=beta_cache,
        max_cache_len=int(max_cache_len),
        num_k_heads=int(num_k_heads),
        check_arch=True,
    )
    if reason is not None:
        raise ValueError(reason)

    if ssm_state_indices.ndim != 1:
        raise ValueError(
            f"ssm_state_indices must be 1D, got shape {tuple(ssm_state_indices.shape)}"
        )
    batch_size = ssm_state_indices.shape[0]
    device = checkpoint_state.device
    _validate_index_tensor(ssm_state_indices, "ssm_state_indices", batch_size, device)
    _validate_index_tensor(accept_lens, "accept_lens", batch_size, device)
    if track_state_indices is not None and track_steps is not None:
        _validate_index_tensor(
            track_state_indices, "track_state_indices", batch_size, device
        )
        _validate_index_tensor(track_steps, "track_steps", batch_size, device)
    if ring_indices is not None:
        _validate_index_tensor(ring_indices, "ring_indices", batch_size, device)

    if batch_size == 0 or checkpoint_state.shape[0] == 0:
        return

    _check_not_cold_capturing(device)

    idx_dtype = ssm_state_indices.dtype
    _get_module().kda_replayssm_fold_sm103_run(
        checkpoint_state,
        rawv_cache,
        rawk_cache,
        gk_cache,
        beta_cache,
        ssm_state_indices,
        _match_dtype(accept_lens, idx_dtype),
        _match_dtype(track_state_indices, idx_dtype),
        _match_dtype(track_steps, idx_dtype),
        _match_dtype(ring_indices, idx_dtype),
        int(max_cache_len),
        int(num_k_heads),
        int(null_block_id),
        bool(use_qk_l2norm_in_kernel),
        variant_i,
    )


__all__ = [
    "DEFAULT_KDA_FOLD_SM103_VARIANT",
    "commit_kda_replayssm_fold_sm103",
    "kda_replayssm_fold_sm103_supported",
    "prepare_kda_replayssm_fold_sm103",
]
