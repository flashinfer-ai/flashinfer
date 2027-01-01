"""
Copyright (c) 2024 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import functools
import math
from numbers import Real
from threading import Lock
from types import SimpleNamespace
from typing import Optional, Tuple, Union
import torch

from .api_logging import flashinfer_api
from .jit.cake_blackwell_softmax import gen_blackwell_softmax_module
from .jit.sampling import gen_sampling_module
from .topk import _get_row_states_buffer
from ._top_p_renorm_specialized import (
    top_p_renorm_probs_specialized as _top_p_renorm_probs_specialized,
)
from .trace.templates.sampling import (
    chain_speculative_sampling_trace,
    log_probs_trace,
    log_softmax_trace,
    min_p_sampling_trace,
    sampling_from_logits_trace,
    sampling_from_probs_trace,
    softcap_sampling_from_logits_trace,
    softmax_trace_dispatch,
    top_k_mask_logits_trace,
    top_k_renorm_probs_trace,
    top_k_sampling_trace,
    top_k_top_p_sampling_from_logits_trace,
    top_k_top_p_sampling_trace,
    top_p_renorm_probs_trace,
    top_p_sampling_trace,
)
from .utils import (
    _get_cache_buf,
    backend_requirement,
    device_support_pdl,
    get_default_generators,
    register_custom_op,
    register_fake_op,
    supported_compute_capability,
)


_rng_state_lock = Lock()


def get_seed_and_offset(
    increment: int,
    generator: Optional[torch.Generator] = None,
    device: Optional[torch.device] = None,
) -> Tuple[int, int]:
    """Reserve a four-aligned RNG range and return its seed and starting offset.

    Reservations through this helper are serialized across host threads. The
    lock does not coordinate with PyTorch RNG operations or other mutations of
    the same generator; callers must serialize such mixed use, including when
    using the default generator.
    """
    if generator is None:
        generator = get_default_generators(device)
    # Serialize FlashInfer reservations: the generator accessors alone do not
    # make the read-modify-write atomic. A shared lock avoids retaining
    # caller-owned generators in a per-generator lock cache.
    with _rng_state_lock:
        # Scalar access avoids allocating and unpacking CPU state tensors, but
        # PyTorch disallows get_offset/set_offset during CUDA graph capture.
        if not torch.cuda.is_current_stream_capturing():
            offset = generator.get_offset()
            next_offset = offset + (increment + 3) // 4 * 4
            # Keep the state-tensor path's signed-offset/overflow behavior at
            # the int64 boundaries, including leaving state intact on overflow.
            if offset < 1 << 63 and 0 <= next_offset < 1 << 63:
                seed = generator.initial_seed()
                # Match the state tensor's signed int64 representation.
                if seed >= 1 << 63:
                    seed -= 1 << 64
                generator.set_offset(next_offset)
                return seed, offset
        state = generator.get_state()
        seed, offset = map(int, state.view(torch.int64))
        # Reserve this call's range, leaving the generator at the next unused offset.
        next_offset = offset + (increment + 3) // 4 * 4
        generator.set_state(
            torch.tensor(
                [seed, next_offset], dtype=torch.int64, device=torch.device("cpu")
            ).view(torch.uint8)
        )
    return seed, offset


@functools.cache
def get_blackwell_softmax_module():
    """Build and retain the raw module used by the API and evidence hooks."""
    return gen_blackwell_softmax_module().build_and_load()


@functools.cache
def get_blackwell_softmax_op():
    module = get_blackwell_softmax_module()

    @register_custom_op(
        "flashinfer::blackwell_softmax", mutates_args=("workspace_buffer",)
    )
    def blackwell_softmax(
        workspace_buffer: torch.Tensor,
        logits: torch.Tensor,
        maybe_temperature_arr: Optional[torch.Tensor],
        temperature_val: float,
        enable_pdl: bool,
        temperature_is_none: bool,
        pdl_device: bool,
    ) -> torch.Tensor:
        logits = logits.float()
        probs = torch.empty_like(logits, device=logits.device)
        maybe_temperature_arr = (
            maybe_temperature_arr.float() if maybe_temperature_arr is not None else None
        )
        module.softmax(
            workspace_buffer,
            logits,
            probs,
            maybe_temperature_arr,
            temperature_val,
            enable_pdl,
            temperature_is_none,
            pdl_device,
        )
        return probs

    @register_fake_op("flashinfer::blackwell_softmax")
    def _fake_blackwell_softmax(
        workspace_buffer: torch.Tensor,
        logits: torch.Tensor,
        maybe_temperature_arr: Optional[torch.Tensor],
        temperature_val: float,
        enable_pdl: bool,
        temperature_is_none: bool,
        pdl_device: bool,
    ) -> torch.Tensor:
        return torch.empty_like(logits, device=logits.device, dtype=torch.float32)

    return blackwell_softmax


_BLACKWELL_SOFTMAX_ROUTE_FALLBACK = 0
_BLACKWELL_SOFTMAX_ROUTE_CACHED_CLUSTER = 5
_BLACKWELL_SOFTMAX_ROUTE_CACHED_CLUSTER_PERSISTENT = 6
_BLACKWELL_SOFTMAX_ROUTE_CACHED_CLUSTER_SHARED_TILES = 7


def _blackwell_softmax_route_for_testing(
    logits: torch.Tensor,
    temperature: Optional[Union[torch.Tensor, float]] = None,
    enable_pdl: bool = False,
) -> int:
    """Return the C++ dispatcher route ID without launching a kernel."""
    if not logits.is_cuda:
        raise ValueError(f"logits must be a CUDA tensor, got device={logits.device}")
    device_index = logits.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    if not _supports_blackwell_softmax(device_index):
        return _BLACKWELL_SOFTMAX_ROUTE_FALLBACK
    maybe_temperature_arr, temperature_val, temperature_is_none = (
        _validate_softmax_temperature(logits, temperature)
    )
    logits_fp32 = logits.float()
    temperature_fp32 = (
        maybe_temperature_arr.float() if maybe_temperature_arr is not None else None
    )
    return int(
        get_blackwell_softmax_module().softmax_route(
            logits_fp32,
            temperature_fp32,
            temperature_val,
            enable_pdl,
            temperature_is_none,
        )
    )


def _blackwell_softmax_cached_kernel_for_testing(
    logits: torch.Tensor,
    temperature: Optional[Union[torch.Tensor, float]] = None,
    enable_pdl: bool = False,
) -> Tuple[int, ...]:
    """Return the cached-cluster kernel the C++ dispatcher would launch, without
    launching it: (cluster CTAs, max tiles, 1 if it is a PDL twin, its resident
    clusters on this device, the resident clusters of the 4-tile kernel twice its
    size or 0 past 16 CTAs, the per-CTA chunk in elements), or () for the other
    routes."""
    if not logits.is_cuda:
        raise ValueError(f"logits must be a CUDA tensor, got device={logits.device}")
    device_index = logits.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    if not _supports_blackwell_softmax(device_index):
        return ()
    maybe_temperature_arr, temperature_val, temperature_is_none = (
        _validate_softmax_temperature(logits, temperature)
    )
    temperature_fp32 = (
        maybe_temperature_arr.float() if maybe_temperature_arr is not None else None
    )
    return tuple(
        int(x)
        for x in get_blackwell_softmax_module().softmax_cached_kernel(
            logits.float(),
            temperature_fp32,
            temperature_val,
            enable_pdl,
            temperature_is_none,
        )
    )


@functools.cache
def _blackwell_softmax_capability(device_index: int) -> Tuple[int, int]:
    return torch.cuda.get_device_capability(device_index)


@functools.cache
def _supports_blackwell_softmax(device_index: int) -> bool:
    major, minor = _blackwell_softmax_capability(device_index)
    return major == 10 and minor in (0, 3, 7)


@functools.cache
def _blackwell_softmax_launches_with_pdl(device_index: int) -> bool:
    return _blackwell_softmax_capability(device_index) in ((10, 3), (10, 7))


@functools.cache
def get_sampling_module():
    module = gen_sampling_module().build_and_load()

    @register_custom_op("flashinfer::softmax", mutates_args=("workspace_buffer",))
    def softmax(
        workspace_buffer: torch.Tensor,
        logits: torch.Tensor,
        maybe_temperature_arr: Optional[torch.Tensor],
        temperature_val: float,
        enable_pdl: bool,
    ) -> torch.Tensor:
        logits = logits.float()
        probs = torch.empty_like(logits, device=logits.device)
        maybe_temperature_arr = (
            maybe_temperature_arr.float() if maybe_temperature_arr is not None else None
        )
        module.softmax(
            workspace_buffer,
            logits,
            probs,
            maybe_temperature_arr,
            temperature_val,
            enable_pdl,
        )
        return probs

    @register_fake_op("flashinfer::softmax")
    def _fake_softmax(
        workspace_buffer: torch.Tensor,
        logits: torch.Tensor,
        maybe_temperature_arr: Optional[torch.Tensor],
        temperature_val: float,
        enable_pdl: bool,
    ) -> torch.Tensor:
        return torch.empty_like(logits, device=logits.device, dtype=torch.float32)

    # torch library for sampling_from_logits
    @register_custom_op("flashinfer::sampling_from_logits", mutates_args=())
    def sampling_from_logits(
        logits: torch.Tensor,
        indices: Optional[torch.Tensor],
        deterministic: bool,
        generator: Optional[torch.Generator],
        seed: Optional[Union[int, torch.Tensor]] = None,
        offset: Optional[Union[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        device = logits.device
        # TODO: support more data types in logits to avoid conversion
        # to float32
        logits = logits.float()
        batch_size = indices.size(0) if indices is not None else logits.size(0)
        out_dtype = indices.dtype if indices is not None else torch.int32
        samples = torch.empty(batch_size, dtype=out_dtype, device=device)
        if seed is None or offset is None:
            seed, offset = get_seed_and_offset(
                batch_size * logits.size(1), generator, device
            )

        maybe_seed_arr, seed_val, maybe_offset_arr, offset_val = (
            _validate_and_convert_seed_offset(seed, offset, device, batch_size)
        )

        module.sampling_from_logits(
            logits,
            samples,
            indices,
            deterministic,
            maybe_seed_arr,
            seed_val,
            maybe_offset_arr,
            offset_val,
        )
        return samples

    @register_fake_op("flashinfer::sampling_from_logits")
    def _fake_sampling_from_logits(
        logits: torch.Tensor,
        indices: Optional[torch.Tensor],
        deterministic: bool,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        batch_size = indices.size(0) if indices is not None else logits.size(0)
        out_dtype = indices.dtype if indices is not None else torch.int32
        return torch.empty(batch_size, dtype=out_dtype, device=logits.device)

    # torch library for sampling_from_probs

    @register_custom_op("flashinfer::sampling_from_probs", mutates_args=())
    def sampling_from_probs(
        probs: torch.Tensor,
        indices: Optional[torch.Tensor],
        deterministic: bool,
        generator: Optional[torch.Generator],
        seed: Optional[Union[int, torch.Tensor]] = None,
        offset: Optional[Union[int, torch.Tensor]] = None,
        return_valid: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        device = probs.device
        probs = probs.float()
        batch_size = indices.size(0) if indices is not None else probs.size(0)
        out_dtype = indices.dtype if indices is not None else torch.int32
        samples = torch.empty(batch_size, dtype=out_dtype, device=device)
        valid = torch.empty(batch_size, dtype=torch.bool, device=device)
        if seed is None or offset is None:
            seed, offset = get_seed_and_offset(batch_size, generator, device)

        maybe_seed_arr, seed_val, maybe_offset_arr, offset_val = (
            _validate_and_convert_seed_offset(seed, offset, device, batch_size)
        )

        module.sampling_from_probs(
            probs,
            samples,
            valid,
            indices,
            deterministic,
            maybe_seed_arr,
            seed_val,
            maybe_offset_arr,
            offset_val,
        )
        if return_valid:
            return samples, valid
        return samples

    # torch library for sampling_from_probs

    @register_fake_op("flashinfer::sampling_from_probs")
    def _fake_sampling_from_probs(
        probs: torch.Tensor,
        indices: Optional[torch.Tensor],
        deterministic: bool,
        generator: Optional[torch.Generator],
        return_valid: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size = indices.size(0) if indices is not None else probs.size(0)
        out_dtype = indices.dtype if indices is not None else torch.int32
        if return_valid:
            return (
                torch.empty(batch_size, dtype=out_dtype, device=probs.device),
                torch.empty(batch_size, dtype=torch.bool, device=probs.device),
            )
        return torch.empty(batch_size, dtype=out_dtype, device=probs.device)

    # torch library for top_p_sampling_from_probs

    @register_custom_op("flashinfer::top_p_sampling_from_probs", mutates_args=())
    def top_p_sampling_from_probs(
        probs: torch.Tensor,
        indices: Optional[torch.Tensor],
        maybe_top_p_arr: Optional[torch.Tensor],
        top_p_val: float,
        deterministic: bool,
        generator: Optional[torch.Generator],
        seed: Optional[Union[int, torch.Tensor]] = None,
        offset: Optional[Union[int, torch.Tensor]] = None,
        return_valid: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        device = probs.device
        probs = probs.float()
        maybe_top_p_arr = (
            maybe_top_p_arr.float() if maybe_top_p_arr is not None else None
        )
        batch_size = indices.size(0) if indices is not None else probs.size(0)
        out_dtype = indices.dtype if indices is not None else torch.int32
        samples = torch.empty(batch_size, dtype=out_dtype, device=device)
        valid = torch.empty(batch_size, dtype=torch.bool, device=device)
        if seed is None or offset is None:
            seed, offset = get_seed_and_offset(batch_size * 32, generator, device)

        maybe_seed_arr, seed_val, maybe_offset_arr, offset_val = (
            _validate_and_convert_seed_offset(seed, offset, device, batch_size)
        )

        module.top_p_sampling_from_probs(
            probs,
            samples,
            valid,
            indices,
            maybe_top_p_arr,
            top_p_val,
            deterministic,
            maybe_seed_arr,
            seed_val,
            maybe_offset_arr,
            offset_val,
        )
        if return_valid:
            return samples, valid
        return samples

    @register_fake_op("flashinfer::top_p_sampling_from_probs")
    def _fake_top_p_sampling_from_probs(
        probs: torch.Tensor,
        indices: Optional[torch.Tensor],
        maybe_top_p_arr: Optional[torch.Tensor],
        top_p_val: float,
        deterministic: bool,
        generator: Optional[torch.Generator],
        return_valid: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size = indices.size(0) if indices is not None else probs.size(0)
        out_dtype = indices.dtype if indices is not None else torch.int32
        if return_valid:
            return (
                torch.empty(batch_size, dtype=out_dtype, device=probs.device),
                torch.empty(batch_size, dtype=torch.bool, device=probs.device),
            )
        return torch.empty(batch_size, dtype=out_dtype, device=probs.device)

    # torch library for top_k_sampling_from_probs

    @register_custom_op("flashinfer::top_k_sampling_from_probs", mutates_args=())
    def top_k_sampling_from_probs(
        probs: torch.Tensor,
        indices: Optional[torch.Tensor],
        maybe_top_k_arr: Optional[torch.Tensor],
        top_k_val: int,
        deterministic: bool,
        generator: Optional[torch.Generator],
        seed: Optional[Union[int, torch.Tensor]] = None,
        offset: Optional[Union[int, torch.Tensor]] = None,
        return_valid: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        device = probs.device
        probs = probs.float()
        batch_size = indices.size(0) if indices is not None else probs.size(0)
        out_dtype = indices.dtype if indices is not None else torch.int32
        # The kernel reads top_k_arr with the element type it uses for indices and
        # output (IdType), so the threshold tensor has to carry that dtype. Casting
        # unconditionally to int32 makes an int64 indices path reinterpret two int32
        # entries as one int64 and read past the end of the array.
        maybe_top_k_arr = (
            maybe_top_k_arr.to(out_dtype) if maybe_top_k_arr is not None else None
        )
        samples = torch.empty(batch_size, dtype=out_dtype, device=device)
        valid = torch.empty(batch_size, dtype=torch.bool, device=device)
        if seed is None or offset is None:
            seed, offset = get_seed_and_offset(batch_size * 32, generator, device)

        maybe_seed_arr, seed_val, maybe_offset_arr, offset_val = (
            _validate_and_convert_seed_offset(seed, offset, device, batch_size)
        )

        module.top_k_sampling_from_probs(
            probs,
            samples,
            valid,
            indices,
            maybe_top_k_arr,
            top_k_val,
            deterministic,
            maybe_seed_arr,
            seed_val,
            maybe_offset_arr,
            offset_val,
        )
        if return_valid:
            return samples, valid
        return samples

    @register_fake_op("flashinfer::top_k_sampling_from_probs")
    def _fake_top_k_sampling_from_probs(
        probs: torch.Tensor,
        indices: Optional[torch.Tensor],
        maybe_top_k_arr: Optional[torch.Tensor],
        top_k_val: int,
        deterministic: bool,
        generator: Optional[torch.Generator],
        return_valid: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size = indices.size(0) if indices is not None else probs.size(0)
        out_dtype = indices.dtype if indices is not None else torch.int32
        if return_valid:
            return (
                torch.empty(batch_size, dtype=out_dtype, device=probs.device),
                torch.empty(batch_size, dtype=torch.bool, device=probs.device),
            )
        return torch.empty(batch_size, dtype=out_dtype, device=probs.device)

    # torch library for min_p_sampling_from_probs

    @register_custom_op("flashinfer::min_p_sampling_from_probs", mutates_args=())
    def min_p_sampling_from_probs(
        probs: torch.Tensor,
        indices: Optional[torch.Tensor],
        maybe_min_p_arr: Optional[torch.Tensor],
        min_p_val: float,
        deterministic: bool,
        generator: Optional[torch.Generator],
        seed: Optional[Union[int, torch.Tensor]] = None,
        offset: Optional[Union[int, torch.Tensor]] = None,
        return_valid: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        device = probs.device
        probs = probs.float()
        maybe_min_p_arr = (
            maybe_min_p_arr.float() if maybe_min_p_arr is not None else None
        )
        batch_size = indices.size(0) if indices is not None else probs.size(0)
        out_dtype = indices.dtype if indices is not None else torch.int32
        samples = torch.empty(batch_size, dtype=out_dtype, device=device)
        valid = torch.empty(batch_size, dtype=torch.bool, device=device)
        if seed is None or offset is None:
            seed, offset = get_seed_and_offset(batch_size, generator, device)

        maybe_seed_arr, seed_val, maybe_offset_arr, offset_val = (
            _validate_and_convert_seed_offset(seed, offset, device, batch_size)
        )

        module.min_p_sampling_from_probs(
            probs,
            samples,
            valid,
            indices,
            maybe_min_p_arr,
            min_p_val,
            deterministic,
            maybe_seed_arr,
            seed_val,
            maybe_offset_arr,
            offset_val,
        )
        if return_valid:
            return samples, valid
        return samples

    @register_fake_op("flashinfer::min_p_sampling_from_probs")
    def _fake_min_p_sampling_from_probs(
        probs: torch.Tensor,
        indices: Optional[torch.Tensor],
        maybe_min_p_arr: Optional[torch.Tensor],
        min_p_val: float,
        deterministic: bool,
        generator: Optional[torch.Generator],
        return_valid: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size = indices.size(0) if indices is not None else probs.size(0)
        out_dtype = indices.dtype if indices is not None else torch.int32
        if return_valid:
            return (
                torch.empty(batch_size, dtype=out_dtype, device=probs.device),
                torch.empty(batch_size, dtype=torch.bool, device=probs.device),
            )
        return torch.empty(batch_size, dtype=out_dtype, device=probs.device)

    # torch library for top_k_top_p_sampling_from_probs
    @register_custom_op("flashinfer::top_k_top_p_sampling_from_probs", mutates_args=())
    def top_k_top_p_sampling_from_probs(
        probs: torch.Tensor,
        indices: Optional[torch.Tensor],
        maybe_top_k_arr: Optional[torch.Tensor],
        top_k_val: int,
        maybe_top_p_arr: Optional[torch.Tensor],
        top_p_val: float,
        deterministic: bool,
        generator: Optional[torch.Generator],
        seed: Optional[Union[int, torch.Tensor]] = None,
        offset: Optional[Union[int, torch.Tensor]] = None,
        return_valid: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        device = probs.device
        probs = probs.float()
        maybe_top_p_arr = (
            maybe_top_p_arr.float() if maybe_top_p_arr is not None else None
        )
        batch_size = indices.size(0) if indices is not None else probs.size(0)
        out_dtype = indices.dtype if indices is not None else torch.int32
        # See top_k_sampling_from_probs: top_k_arr is read as IdType by the kernel.
        maybe_top_k_arr = (
            maybe_top_k_arr.to(out_dtype) if maybe_top_k_arr is not None else None
        )
        samples = torch.empty(batch_size, dtype=out_dtype, device=device)
        valid = torch.empty(batch_size, dtype=torch.bool, device=device)
        if seed is None or offset is None:
            seed, offset = get_seed_and_offset(batch_size * 32, generator, device)

        maybe_seed_arr, seed_val, maybe_offset_arr, offset_val = (
            _validate_and_convert_seed_offset(seed, offset, device, batch_size)
        )

        module.top_k_top_p_sampling_from_probs(
            probs,
            samples,
            valid,
            indices,
            maybe_top_k_arr,
            top_k_val,
            maybe_top_p_arr,
            top_p_val,
            deterministic,
            maybe_seed_arr,
            seed_val,
            maybe_offset_arr,
            offset_val,
        )
        if return_valid:
            return samples, valid
        return samples

    @register_fake_op("flashinfer::top_k_top_p_sampling_from_probs")
    def _fake_top_k_top_p_sampling_from_probs(
        probs: torch.Tensor,
        indices: Optional[torch.Tensor],
        maybe_top_k_arr: Optional[torch.Tensor],
        top_k_val: int,
        maybe_top_p_arr: Optional[torch.Tensor],
        top_p_val: float,
        deterministic: bool,
        generator: Optional[torch.Generator],
        return_valid: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size = indices.size(0) if indices is not None else probs.size(0)
        out_dtype = indices.dtype if indices is not None else torch.int32
        if return_valid:
            return (
                torch.empty(batch_size, dtype=out_dtype, device=probs.device),
                torch.empty(batch_size, dtype=torch.bool, device=probs.device),
            )
        return torch.empty(batch_size, dtype=out_dtype, device=probs.device)

    # torch library for top_p_renorm_probs

    @register_custom_op("flashinfer::top_p_renorm_probs", mutates_args=("workspace",))
    def top_p_renorm_probs(
        probs: torch.Tensor,
        maybe_top_p_arr: Optional[torch.Tensor],
        top_p_val: float,
        is_deterministic: bool,
        workspace: torch.Tensor,
    ) -> torch.Tensor:
        probs = probs.float()
        maybe_top_p_arr = (
            maybe_top_p_arr.float() if maybe_top_p_arr is not None else None
        )
        renorm_probs = torch.empty_like(probs)
        module.top_p_renorm_probs(
            probs,
            renorm_probs,
            maybe_top_p_arr,
            top_p_val,
            is_deterministic,
            workspace,
        )
        return renorm_probs

    @register_fake_op("flashinfer::top_p_renorm_probs")
    def _fake_top_p_renorm_probs(
        probs: torch.Tensor,
        maybe_top_p_arr: Optional[torch.Tensor],
        top_p_val: float,
        is_deterministic: bool,
        workspace: torch.Tensor,
    ) -> torch.Tensor:
        return torch.empty_like(probs)

    # torch library for top_k_renorm_probs

    @register_custom_op(
        "flashinfer::top_k_renorm_probs", mutates_args=("row_states_buffer",)
    )
    def top_k_renorm_probs(
        probs: torch.Tensor,
        maybe_top_k_arr: Optional[torch.Tensor],
        top_k_val: int,
        row_states_buffer: torch.Tensor,
        is_deterministic: bool = False,
    ) -> torch.Tensor:
        # Support FP32, FP16, BF16
        assert probs.dtype in [torch.float32, torch.float16, torch.bfloat16], (
            f"Unsupported dtype {probs.dtype}, expected float32, float16, or bfloat16"
        )
        maybe_top_k_arr = maybe_top_k_arr.int() if maybe_top_k_arr is not None else None
        renorm_probs = torch.empty_like(probs)
        module.top_k_renorm_probs(
            probs,
            renorm_probs,
            maybe_top_k_arr,
            top_k_val,
            is_deterministic,
            row_states_buffer,
        )
        return renorm_probs

    @register_fake_op("flashinfer::top_k_renorm_probs")
    def _fake_top_k_renorm_probs(
        probs: torch.Tensor,
        maybe_top_k_arr: Optional[torch.Tensor],
        top_k_val: int,
        row_states_buffer: torch.Tensor,
        is_deterministic: bool = False,
    ) -> torch.Tensor:
        return torch.empty_like(probs)

    # torch library for top_k_mask_logits

    @register_custom_op(
        "flashinfer::top_k_mask_logits", mutates_args=("row_states_buffer",)
    )
    def top_k_mask_logits(
        logits: torch.Tensor,
        maybe_top_k_arr: Optional[torch.Tensor],
        top_k_val: int,
        row_states_buffer: torch.Tensor,
    ) -> torch.Tensor:
        # Support FP32, FP16, BF16
        assert logits.dtype in [torch.float32, torch.float16, torch.bfloat16], (
            f"Unsupported dtype {logits.dtype}, expected float32, float16, or bfloat16"
        )
        maybe_top_k_arr = maybe_top_k_arr.int() if maybe_top_k_arr is not None else None
        mask_logits = torch.empty_like(logits)

        module.top_k_mask_logits(
            logits,
            mask_logits,
            maybe_top_k_arr,
            top_k_val,
            row_states_buffer,
        )
        return mask_logits

    @register_fake_op("flashinfer::top_k_mask_logits")
    def _fake_top_k_mask_logits(
        logits: torch.Tensor,
        maybe_top_k_arr: Optional[torch.Tensor],
        top_k_val: int,
        row_states_buffer: torch.Tensor,
    ) -> torch.Tensor:
        return torch.empty_like(logits)

    # torch library for chain_speculative_sampling

    @register_custom_op(
        "flashinfer::chain_speculative_sampling",
        mutates_args=(
            "output_accepted_token_num",
            "output_emitted_draft_token_num",
        ),
    )
    def chain_speculative_sampling(
        draft_probs: torch.Tensor,
        draft_token_ids: torch.Tensor,
        target_probs: torch.Tensor,
        output_accepted_token_num: torch.Tensor,
        output_emitted_draft_token_num: torch.Tensor,
        deterministic: bool,
        generator: Optional[torch.Generator],
        seed: Optional[Union[int, torch.Tensor]] = None,
        offset: Optional[Union[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        device = draft_probs.device
        draft_probs = draft_probs.float()
        draft_token_ids = draft_token_ids.int()
        target_probs = target_probs.float()
        output_accepted_token_num = output_accepted_token_num.int()
        output_emitted_draft_token_num = output_emitted_draft_token_num.int()
        b, n = draft_token_ids.shape
        output_token_ids = torch.empty((b, n + 1), dtype=torch.int32, device=device)
        batch_size = b
        if seed is None or offset is None:
            seed, offset = get_seed_and_offset(
                draft_probs.size(0) * (draft_probs.size(1) + 2), generator, device
            )

        maybe_seed_arr, seed_val, maybe_offset_arr, offset_val = (
            _validate_and_convert_seed_offset(seed, offset, device, batch_size)
        )

        module.chain_speculative_sampling(
            draft_probs,
            draft_token_ids,
            target_probs,
            output_token_ids,
            output_accepted_token_num,
            output_emitted_draft_token_num,
            deterministic,
            maybe_seed_arr,
            seed_val,
            maybe_offset_arr,
            offset_val,
        )
        return output_token_ids

    @register_fake_op("flashinfer::chain_speculative_sampling")
    def _fake_chain_speculative_sampling(
        draft_probs: torch.Tensor,
        draft_token_ids: torch.Tensor,
        target_probs: torch.Tensor,
        output_accepted_token_num: torch.Tensor,
        output_emitted_draft_token_num: torch.Tensor,
        deterministic: bool,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        b, n = draft_token_ids.shape
        device = draft_token_ids.device
        return torch.empty((b, n + 1), dtype=torch.int32, device=device)

    # Register the module
    return SimpleNamespace(
        softmax=softmax,
        sampling_from_probs=sampling_from_probs,
        sampling_from_logits=sampling_from_logits,
        top_p_sampling_from_probs=top_p_sampling_from_probs,
        top_k_sampling_from_probs=top_k_sampling_from_probs,
        min_p_sampling_from_probs=min_p_sampling_from_probs,
        top_k_top_p_sampling_from_probs=top_k_top_p_sampling_from_probs,
        top_p_renorm_probs=top_p_renorm_probs,
        top_k_renorm_probs=top_k_renorm_probs,
        top_k_mask_logits=top_k_mask_logits,
        chain_speculative_sampling=chain_speculative_sampling,
    )


def _to_tensor_scalar_tuple(x):
    if isinstance(x, torch.Tensor):
        return (x, 0)
    else:
        return (None, x)


_SOFTMAX_TEMPERATURE_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def _validate_softmax_temperature(
    logits: torch.Tensor,
    temperature: Optional[Union[torch.Tensor, float]],
) -> Tuple[Optional[torch.Tensor], float, bool]:
    """Validate and normalize the public Softmax temperature argument."""
    if temperature is None:
        return None, 1.0, True

    if isinstance(temperature, torch.Tensor):
        if temperature.ndim != 1:
            raise ValueError(
                "temperature tensor must be 1D with one value per logits row, "
                f"got shape {tuple(temperature.shape)}"
            )
        expected_rows = logits.size(0)
        if temperature.size(0) != expected_rows:
            raise ValueError(
                "temperature tensor length must equal logits.size(0) "
                f"({expected_rows}), got {temperature.size(0)}"
            )
        if temperature.device != logits.device:
            raise ValueError(
                "temperature tensor must be on the same device as logits "
                f"({logits.device}), got {temperature.device}"
            )
        if temperature.dtype not in _SOFTMAX_TEMPERATURE_DTYPES:
            raise ValueError(
                "temperature tensor must have dtype float16, bfloat16, float32, "
                f"or float64, got {temperature.dtype}"
            )
        return temperature, 0.0, False

    if isinstance(temperature, bool) or not isinstance(temperature, Real):
        raise TypeError(
            "temperature must be None, a real scalar, or a 1D floating-point "
            "tensor with one value per logits row"
        )
    return None, float(temperature), False


def _validate_and_convert_seed_offset(
    seed: Union[int, torch.Tensor],
    offset: Union[int, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> Tuple[Optional[torch.Tensor], int, Optional[torch.Tensor], int]:
    """Validate and convert seed/offset to tensor/scalar tuples for sampling kernels.

    Parameters
    ----------
    seed : Union[int, torch.Tensor]
        Seed value or tensor.
    offset : Union[int, torch.Tensor]
        Offset value or tensor.
    device : torch.device
        Expected device for tensor inputs.
    batch_size : int
        Expected batch size for tensor length validation.

    Returns
    -------
    Tuple[Optional[torch.Tensor], int, Optional[torch.Tensor], int]
        (maybe_seed_arr, seed_val, maybe_offset_arr, offset_val)

    Raises
    ------
    ValueError
        If seed and offset are not both tensors or both scalars, or if tensor
        properties (device, dtype, ndim, size) are invalid.
    """
    # Validate tensor/scalar consistency
    if isinstance(seed, torch.Tensor) != isinstance(offset, torch.Tensor):
        raise ValueError("seed and offset must both be tensors or both be scalars")

    # Convert to tensor/scalar tuple
    maybe_seed_arr, seed_val = _to_tensor_scalar_tuple(seed)
    maybe_offset_arr, offset_val = _to_tensor_scalar_tuple(offset)

    # Validate tensor properties
    if maybe_seed_arr is not None:
        if maybe_seed_arr.device != device:
            raise ValueError(f"seed tensor must be on {device}")
        if maybe_seed_arr.dtype not in [torch.int64, torch.uint64]:
            raise ValueError("seed tensor must be int64/uint64")
        if maybe_seed_arr.ndim != 1:
            raise ValueError("seed tensor must be 1D")
        if maybe_seed_arr.size(0) not in [1, batch_size]:
            raise ValueError(f"seed tensor length must be 1 or {batch_size}")
    if maybe_offset_arr is not None:
        if maybe_offset_arr.device != device:
            raise ValueError(f"offset tensor must be on {device}")
        if maybe_offset_arr.dtype not in [torch.int64, torch.uint64]:
            raise ValueError("offset tensor must be int64/uint64")
        if maybe_offset_arr.ndim != 1:
            raise ValueError("offset tensor must be 1D")
        if maybe_offset_arr.size(0) not in [1, batch_size]:
            raise ValueError(f"offset tensor length must be 1 or {batch_size}")

    return maybe_seed_arr, seed_val, maybe_offset_arr, offset_val


@flashinfer_api(trace=softmax_trace_dispatch)
def softmax(
    logits: torch.Tensor,
    temperature: Optional[Union[torch.Tensor, float]] = None,
    enable_pdl: Optional[bool] = None,
    *,
    batch_invariant: bool = False,
    out_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Fused GPU kernel for `online safe softmax <https://arxiv.org/abs/1805.02867>`_ with temperature scaling.


    Parameters
    ----------
    logits : torch.Tensor
        Two-dimensional CUDA tensor of logits. With ``batch_invariant=True``,
        leading batch dimensions are also supported, e.g. three-dimensional logits.
    temperature: Optional[Union[torch.Tensor, float]]
        Either a scalar or a tensor of shape ``(batch_size,)`` for two-dimensional logits.
        With ``batch_invariant=True`` and additional leading dimensions, a per-row
        temperature tensor has shape ``(M,)`` with
        ``M = logits.numel() // logits.shape[-1]``, or ``logits.shape[:-1]``;
        a length-one tensor applies to all rows.
        If a scalar, the same temperature is used for all requests.
        A per-row tensor gives each row its own temperature. The tensor must be on
        the same CUDA device as ``logits`` and have dtype float16, bfloat16,
        float32, or float64.
    enable_pdl : Optional[bool]
        Whether to enable Programmatic Dependent Launch (PDL) for improved performance on supported hardware.
        If None (default), PDL will be automatically enabled on devices with compute capability >= 9.0.
        The custom Blackwell softmax routes apply PDL on SM103 and SM107; the
        SM100 fast path remains non-PDL, while fallback routes preserve their
        existing PDL behavior. On SM100/SM103/SM107, 32-byte aligned rows whose
        vocabulary is a multiple of 8 and at most 262144 take the row-caching
        cluster route, which reads and writes each row exactly once.
    batch_invariant : bool
        ``True`` runs the batch-invariant class ``lse.row`` in place of the kernels above: a row's bits
        depend on its values, the vocabulary size and the temperature alone, not on the batch it is
        computed in, its position, the configuration chosen or the SM count, and the result is
        deterministic (CUDA-graph replay included). The dataflow is a fixed pair of row trees (the
        maximum and the sum of ``ex2.approx`` weights), fingerprinted as
        ``flashinfer.batch_invariant.fingerprint("softmax", N=, dtype=, temperature=)``; the same trees
        serve :func:`log_probs`, so a token's log-probability and the softmax of its row agree by
        construction. Supported: bf16 / f16 / fp32 logits of any vocabulary up to 2^21 (and beyond it where
        the row's alignment admits a configuration), every temperature form
        above (a per-row tensor may also take the shape of the leading dimensions of 3-D logits; its values
        are not validated on the device, so a ``0`` yields a NaN row: substitute ``1.0`` for greedy rows),
        SM100 / SM103 / SM107. Cost: with 16-bit logits the class is faster than the operator's default
        route (which casts to fp32 and writes fp32); with fp32 logits it is slower, about 0.4-0.7x of the
        default route on SM100 / SM107 (three passes over the row against the fused route's one), while
        faster than torch's softmax. Unsupported inputs raise
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` instead of falling back.
        See ``flashinfer/batch_invariant/README.md``.
    out_dtype : Optional[torch.dtype]
        Only with ``batch_invariant=True``: ``None`` (default) returns the input dtype; ``torch.float32``
        returns the probabilities before the class's output conversion, which for a 16-bit input are the
        fp32 input's class bit for bit (the samplers' ``softmax(dtype=torch.float32)`` without the copy).
    out : Optional[torch.Tensor]
        Only with ``batch_invariant=True``: a caller-owned output buffer of the output dtype and ``logits.shape``
        (contiguous, 16-byte aligned), written in place and returned, so nothing is allocated (CUDA graphs on
        caller-owned buffers, a framework's persistent structures). A buffer that does not fit is refused with
        ``ValueError``, never copied.

    Returns
    -------
    probs : torch.Tensor
        Tensor of the same shape as input containing the softmax probabilities.

    Examples
    --------
    >>> import torch
    >>> import flashinfer
    >>> torch.manual_seed(42)
    >>> batch_size = 4
    >>> vocab_size = 5
    >>> logits = torch.rand(batch_size, vocab_size).to(0)
    >>> logits
    tensor([[0.8823, 0.9150, 0.3829, 0.9593, 0.3904],
            [0.6009, 0.2566, 0.7936, 0.9408, 0.1332],
            [0.9346, 0.5936, 0.8694, 0.5677, 0.7411],
            [0.4294, 0.8854, 0.5739, 0.2666, 0.6274]], device='cuda:0')
    >>> probs = flashinfer.sampling.softmax(logits, temperature=1.0)
    >>> probs
    tensor([[0.2309, 0.2385, 0.1401, 0.2493, 0.1412],
            [0.2019, 0.1431, 0.2448, 0.2837, 0.1265],
            [0.2401, 0.1707, 0.2249, 0.1664, 0.1979],
            [0.1724, 0.2719, 0.1991, 0.1465, 0.2101]], device='cuda:0')
    """
    if not logits.is_cuda:
        raise ValueError(f"logits must be a CUDA tensor, got device={logits.device}")

    if batch_invariant:
        # the class validates its own arguments (a per-row temperature may take the shape of the leading dimensions
        # of 3-D logits, which the operator's 1-D rule below rejects)
        from .batch_invariant.sampling.api import softmax_batch_invariant

        return softmax_batch_invariant(
            logits, temperature, enable_pdl, out_dtype=out_dtype, out=out
        )

    maybe_temperature_arr, temperature_val, temperature_is_none = (
        _validate_softmax_temperature(logits, temperature)
    )
    if out_dtype is not None:
        raise ValueError(
            "out_dtype is a parameter of the batch-invariant class (batch_invariant=True)"
        )
    if out is not None:
        raise ValueError(
            "out is available under batch_invariant=True only (the operator's kernel allocates its output)"
        )
    workspace_buffer = _get_cache_buf("softmax_workspace", 1024 * 1024, logits.device)

    # Auto-detect PDL support if not specified
    if enable_pdl is None:
        enable_pdl = device_support_pdl(logits.device)

    device_index = logits.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    if _supports_blackwell_softmax(device_index):
        return get_blackwell_softmax_op()(
            workspace_buffer,
            logits,
            maybe_temperature_arr,
            temperature_val,
            enable_pdl,
            temperature_is_none,
            _blackwell_softmax_launches_with_pdl(device_index),
        )

    return get_sampling_module().softmax(
        workspace_buffer,
        logits,
        maybe_temperature_arr,
        temperature_val,
        enable_pdl,
    )


_REGULAR_LOGITS_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_REGULAR_TEMP_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


@functools.cache
def _get_lse_row_entries():
    from .batch_invariant.sampling.api import (
        LSE_ROW_ARCHS,
        log_probs_batch_invariant,
        log_softmax_batch_invariant,
    )
    from .batch_invariant.support import (
        BatchInvariantUnsupportedError,
        check_no_overlap,
        is_supported_device,
        out_buffer,
    )

    return (
        LSE_ROW_ARCHS,
        is_supported_device,
        log_probs_batch_invariant,
        log_softmax_batch_invariant,
        BatchInvariantUnsupportedError,
        check_no_overlap,
        out_buffer,
    )


def _validate_regular_logits_and_temp(
    logits: torch.Tensor,
    temperature: Optional[Union[torch.Tensor, float]],
) -> Tuple[int, Tuple[int, ...], int, Optional[torch.Tensor], Optional[float]]:
    if logits.dtype not in _REGULAR_LOGITS_DTYPES:
        raise ValueError(
            f"logits must have dtype bfloat16, float16, or float32, got {logits.dtype}"
        )
    if logits.dim() < 1:
        raise ValueError(
            f"logits must have shape (..., vocab_size), got {logits.dim()}-D input"
        )
    vocab_size = int(logits.shape[-1])
    if not (0 < vocab_size < (1 << 31)):
        raise ValueError(
            f"vocab_size must satisfy 0 < vocab_size < 2^31, got {vocab_size}"
        )

    lead = tuple(logits.shape[:-1])
    num_rows = logits.numel() // vocab_size
    temp_t: Optional[torch.Tensor] = None
    temp_scalar: Optional[float] = None
    if isinstance(temperature, torch.Tensor):
        if temperature.dtype not in _REGULAR_TEMP_DTYPES:
            raise ValueError(
                f"temperature tensor must have dtype float16, bfloat16, float32, or float64, got {temperature.dtype}"
            )
        t = temperature.to(device=logits.device, dtype=torch.float32)
        if t.dim() == 0 or t.numel() == 1:
            t = t.reshape(1).expand(num_rows)
        elif tuple(t.shape) == lead:
            t = t.reshape(num_rows)
        if t.shape != (num_rows,):
            raise ValueError(
                f"temperature must have one value per row: shape ({num_rows},) or {lead}; got shape {tuple(temperature.shape)}"
            )
        temp_t = t
    elif temperature is not None:
        temp_scalar = float(temperature)
        if not (temp_scalar > 0.0) or not math.isfinite(temp_scalar):
            raise ValueError(
                f"temperature must be a positive finite number; got {temperature!r}"
            )
    return vocab_size, lead, num_rows, temp_t, temp_scalar


def _stage_fp32_scaled(
    logits: torch.Tensor,
    num_rows: int,
    vocab_size: int,
    temp_t: Optional[torch.Tensor],
    temp_scalar: Optional[float],
) -> torch.Tensor:
    """Copy ``logits`` into a contiguous FP32 staging buffer and apply ``temperature`` in place."""
    x = (
        logits.clone(memory_format=torch.contiguous_format)
        if logits.dtype == torch.float32
        else logits.to(torch.float32, memory_format=torch.contiguous_format)
    )
    if temp_t is not None:
        x.view(num_rows, vocab_size).div_(temp_t.unsqueeze(-1))
    elif temp_scalar is not None:
        x.div_(temp_scalar)
    return x


@torch.no_grad()
def _log_probs_regular(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    temperature: Optional[Union[torch.Tensor, float]] = None,
    *,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    lse_out: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Fallback FP32 log-probs path when ``batch_invariant=False`` and ``lse.row`` cannot serve the call."""
    _, _, _, _, _, check_no_overlap, out_buffer = _get_lse_row_entries()

    vocab_size, lead, num_rows, temp_t, temp_scalar = _validate_regular_logits_and_temp(
        logits, temperature
    )
    if return_lse:
        lb = out_buffer(lse_out, "lse_out", lead, torch.float32, logits, 4)
    else:
        if lse_out is not None:
            raise ValueError("lse_out needs return_lse=True")
        lb = None

    if token_ids is None:
        raise ValueError("token_ids are required for the log-probability output")
    if token_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"token_ids must have dtype int32 or int64, got {token_ids.dtype}"
        )
    if tuple(token_ids.shape) == lead:
        multi, K = False, 1
    elif (
        token_ids.dim() == len(lead) + 1
        and tuple(token_ids.shape[:-1]) == lead
        and token_ids.shape[-1] > 0
    ):
        multi, K = True, int(token_ids.shape[-1])
    else:
        raise ValueError(
            f"token_ids must have one id per row (shape {lead}) or K >= 1 ids per row (shape {lead + ('K',)}); "
            f"got {tuple(token_ids.shape)}"
        )

    out_shape = lead + ((K,) if multi else ())
    pb = out_buffer(out, "out", out_shape, torch.float32, logits, 4)
    check_no_overlap(
        [("out", pb), ("lse_out", lb)],
        [
            ("logits", logits),
            (
                "temperature",
                temperature if isinstance(temperature, torch.Tensor) else None,
            ),
            ("token_ids", token_ids),
        ],
        in_place=(),
    )
    logp_res = (
        pb
        if pb is not None
        else torch.empty(out_shape, dtype=torch.float32, device=logits.device)
    )
    if num_rows == 0:
        if return_lse:
            lse_empty = (
                lb
                if lb is not None
                else torch.empty(lead, dtype=torch.float32, device=logits.device)
            )
            return logp_res, lse_empty
        return logp_res

    has_temp = temp_t is not None or temp_scalar is not None
    if not has_temp and not return_lse:
        row = torch.log_softmax(logits, dim=-1, dtype=torch.float32).reshape(
            num_rows, vocab_size
        )
        lse_res: Optional[torch.Tensor] = None
    else:
        owns_x2 = logits.dtype != torch.float32 or has_temp
        x2 = (
            _stage_fp32_scaled(logits, num_rows, vocab_size, temp_t, temp_scalar).view(
                num_rows, vocab_size
            )
            if owns_x2
            else logits.reshape(num_rows, vocab_size)
        )
        if return_lse:
            if lb is not None:
                torch.logsumexp(x2, dim=-1, out=lb.view(num_rows))
                lse_res = lb
            else:
                lse_res = torch.logsumexp(x2, dim=-1).view(lead)
        else:
            lse_res = None
        row = (
            torch._log_softmax(x2, -1, False, out=x2)
            if owns_x2
            else torch.log_softmax(x2, dim=-1, dtype=torch.float32)
        )

    tok = token_ids.to(device=logits.device, dtype=torch.int64).reshape(num_rows, K)
    logp_2d = logp_res.view(num_rows, K)
    torch.gather(row, -1, tok.clamp(0, vocab_size - 1), out=logp_2d)
    logp_2d.masked_fill_((tok < 0) | (tok >= vocab_size), float("nan"))
    if return_lse:
        assert lse_res is not None
        return logp_res, lse_res
    return logp_res


@flashinfer_api(trace=log_probs_trace)
def log_probs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    temperature: Optional[Union[torch.Tensor, float]] = None,
    *,
    return_lse: bool = False,
    enable_pdl: Optional[bool] = None,
    batch_invariant: bool = False,
    out: Optional[torch.Tensor] = None,
    lse_out: Optional[torch.Tensor] = None,
    top_k: Optional[Union[int, torch.Tensor]] = None,
    top_p: Optional[Union[float, torch.Tensor]] = None,
    min_p: Optional[Union[float, torch.Tensor]] = None,
    filter_apply_order: str = "top_k_first",
):
    r"""The log-probability of one or ``K`` tokens per row under ``softmax(logits / temperature)``.

    With ``batch_invariant=True`` (and by default when ``lse.row`` can serve the call on SM100 / SM103 / SM107
    with a targeting CuTe DSL), the dataflow is batch-invariant: the teacher-forced score of a sampled
    token (a trainer re-scoring a rollout) and the returned
    log-probability of a decode step (an inference engine) are the same bits whatever the batch, its padding,
    the row's position or the SM count, and run-to-run deterministic.

    The dataflow is the class ``lse.row`` (``flashinfer/batch_invariant/README.md``): the row maximum ``m`` and the sum
    ``s`` of the ``ex2.approx`` weights as fixed trees over the vocabulary, then
    ``logp = ((x_t - m) * c - lg2(s)) * ln2`` with ``c = log2(e) / temperature``; :func:`softmax` under
    ``batch_invariant=True`` computes its probabilities from the same ``m`` and ``s``. The fingerprint is
    ``flashinfer.batch_invariant.fingerprint("log_probs", N=, dtype=, temperature=)``.

    Parameters
    ----------
    logits : torch.Tensor
        CUDA tensor of logits of shape ``(..., vocab_size)``, dtype bfloat16, float16 or float32 (the 16-bit
        inputs are widened exactly).
    token_ids : torch.Tensor
        Integer tensor of shape ``logits.shape[:-1]`` (one token id scored per row) or ``logits.shape[:-1] + (K,)``
        (``K`` ids per row: a sampled token with its top-k or requested alternatives, in one launch). An id outside
        ``[0, vocab_size)`` gives NaN.
    temperature : Optional[Union[torch.Tensor, float]]
        ``None`` (no scaling), a positive scalar, or a tensor with one positive value per row (float16,
        bfloat16, float32 or float64; a float64 temperature is rounded to float32), of shape ``logits.shape[:-1]``
        or ``(rows,)``. A scalar is validated on the host; a tensor's values are not validated on the device (a
        check would need a synchronisation and would break CUDA-graph capture): every value must be positive and
        finite, a ``0`` yields a NaN row, a negative or non-finite value an undefined row. Callers whose
        temperature tensors carry ``0`` for greedy rows (vLLM, SGLang) must substitute ``1.0`` there: the greedy
        log-probabilities are read from the unscaled row.
    return_lse : bool
        Also return the natural log-sum-exp of each scaled row (the normaliser).
    enable_pdl : Optional[bool]
        Whether to launch ``lse.row`` with Programmatic Dependent Launch; ``None`` (default) follows the device.
        Applies only when ``lse.row`` runs (ignored on the regular PyTorch fallback).
    batch_invariant : bool
        ``True`` runs the batch-invariant class ``lse.row`` (the pinned contract: the fingerprint and the
        guarantees above). ``False`` (the default) runs ``lse.row`` on SM100 / SM103 / SM107 when the installed
        CuTe DSL targets the device and the input fits ``lse.row``, falling back to a regular FP32 PyTorch
        path otherwise, so callers that require the invariance contract pass ``True`` explicitly.
    out : Optional[torch.Tensor]
        A caller-owned buffer for ``logp`` (float32, the token ids' shape, contiguous), written in place and
        returned; no output buffer is allocated for it (the regular fallback allocates a temporary FP32 row).
    lse_out : Optional[torch.Tensor]
        With ``return_lse=True``: a caller-owned buffer for ``lse`` (float32, ``logits.shape[:-1]``, contiguous).
    top_k : Optional[Union[torch.Tensor, int]]
        With ``batch_invariant=True`` only (the default path refuses it). The sampler's top-k, a scalar or one value
        per row as ``top_k_top_p_sampling_from_logits`` takes it. With any of ``top_k`` / ``top_p`` / ``min_p`` the
        returned value is the token's log-probability under the sampler's kept-set distribution -- bit for bit the
        ``kept_logp`` the truncated samplers return for the token they drew -- ``-inf`` for a token outside the kept
        set, NaN for an id outside ``[0, vocab_size)`` or a row with nothing kept; one id per row, ``return_lse``
        refused.
    top_p : Optional[Union[torch.Tensor, float]]
        The sampler's top-p, a scalar or one value per row; see ``top_k``.
    min_p : Optional[Union[torch.Tensor, float]]
        The sampler's min-p, a scalar or one value per row; see ``top_k``.
    filter_apply_order : str
        ``"top_k_first"`` (default) or ``"joint"``, as for ``top_k_top_p_sampling_from_logits``; read only with a filter.

    Returns
    -------
    logp : torch.Tensor
        float32 tensor of the token ids' shape with the natural log-probabilities.
    lse : torch.Tensor
        Only with ``return_lse=True``: float32 tensor of shape ``logits.shape[:-1]`` with the natural
        log-sum-exp of each scaled row.

    Notes
    -----
    For two callers to agree bit for bit under ``lse.row`` (a sampler and the trainer re-scoring its tokens) they must
    call with the same arguments: raw logits with the temperature (the class scales inside its chain) or identically
    pre-scaled logits with ``temperature=None``. A row view into a wider tensor whose row stride is a multiple of the
    vector alignment (16 bytes) is read in place; other views are copied first.

    Raises
    ------
    flashinfer.batch_invariant.BatchInvariantUnsupportedError
        When ``batch_invariant=True`` for inputs outside ``lse.row`` (dtype, device, architecture); the batch-invariant
        mode never falls back.

    Examples
    --------
    >>> import torch
    >>> import flashinfer
    >>> logits = torch.randn(4, 32000, device="cuda", dtype=torch.bfloat16)
    >>> token_ids = torch.randint(0, 32000, (4,), device="cuda")
    >>> logp = flashinfer.sampling.log_probs(logits, token_ids, temperature=0.7)
    >>> logp.shape, logp.dtype
    (torch.Size([4]), torch.float32)
    """
    if not logits.is_cuda:
        raise ValueError(f"logits must be a CUDA tensor, got device={logits.device}")
    filtered = top_k is not None or top_p is not None or min_p is not None
    if filtered and not batch_invariant:
        raise ValueError(
            "top_k / top_p / min_p on log_probs give the log-probability under the sampler's kept set, a batch-invariant "
            "mode entry: pass batch_invariant=True"
        )
    archs, is_supported, log_probs_bi, _, bi_err, _, _ = _get_lse_row_entries()
    if batch_invariant or is_supported(logits.device, archs):
        try:
            return log_probs_bi(
                logits,
                token_ids,
                temperature,
                enable_pdl,
                return_lse=return_lse,
                out=out,
                lse_out=lse_out,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                filter_apply_order=filter_apply_order,
            )
        except bi_err:
            if batch_invariant:
                raise
    return _log_probs_regular(
        logits,
        token_ids,
        temperature,
        return_lse=return_lse,
        out=out,
        lse_out=lse_out,
    )


@torch.no_grad()
def _log_softmax_regular(
    logits: torch.Tensor,
    temperature: Optional[Union[torch.Tensor, float]] = None,
    *,
    out_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fallback FP32 log-softmax path when ``batch_invariant=False`` and ``lse.row`` cannot serve the call."""
    _, _, _, _, _, check_no_overlap, out_buffer = _get_lse_row_entries()

    vocab_size, _, num_rows, temp_t, temp_scalar = _validate_regular_logits_and_temp(
        logits, temperature
    )
    if out_dtype is None or out_dtype == torch.float32:
        row_dtype = torch.float32
    elif out_dtype == logits.dtype:
        row_dtype = logits.dtype
    else:
        raise ValueError(
            f"out_dtype {out_dtype} is unsupported for {logits.dtype} logits; expected None, torch.float32, or {logits.dtype}"
        )

    yb = out_buffer(out, "out", tuple(logits.shape), row_dtype, logits, 16)
    check_no_overlap(
        [("out", yb)],
        [
            ("logits", logits),
            (
                "temperature",
                temperature if isinstance(temperature, torch.Tensor) else None,
            ),
        ],
        in_place=(("out", "logits"),),
    )
    if num_rows == 0:
        return (
            yb
            if yb is not None
            else torch.empty(logits.shape, dtype=row_dtype, device=logits.device)
        )

    if row_dtype == torch.float32 and yb is not None:
        if yb.data_ptr() != logits.data_ptr() or yb.stride() != logits.stride():
            yb.copy_(logits)
        if temp_t is not None:
            yb.view(num_rows, vocab_size).div_(temp_t.unsqueeze(-1))
        elif temp_scalar is not None:
            yb.div_(temp_scalar)
        return torch._log_softmax(yb, -1, False, out=yb)

    if temp_t is None and temp_scalar is None:
        fp32_row = torch.log_softmax(logits, -1, dtype=torch.float32)
    else:
        fp32_row = _stage_fp32_scaled(
            logits, num_rows, vocab_size, temp_t, temp_scalar
        )
        torch._log_softmax(fp32_row, -1, False, out=fp32_row)
    if row_dtype == torch.float32:
        return fp32_row
    if yb is not None:
        yb.copy_(fp32_row)
        return yb
    return fp32_row.to(row_dtype)


@flashinfer_api(trace=log_softmax_trace)
def log_softmax(
    logits: torch.Tensor,
    temperature: Optional[Union[torch.Tensor, float]] = None,
    *,
    enable_pdl: Optional[bool] = None,
    batch_invariant: bool = False,
    out_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
):
    r"""The log-softmax row of ``logits / temperature`` in fp32 (or in the input's 16-bit dtype with ``out_dtype``).

    With ``batch_invariant=True`` (and by default when ``lse.row`` can serve the call on SM100 / SM103 / SM107 with a
    targeting CuTe DSL), the dataflow is batch-invariant: the row every
    deterministic sampling path forms before gathering a token's log-probability (the top-k log-probabilities, the
    ranks, the full-row consumers), the same bits whatever the batch, its padding, the row's position or the SM count,
    and run-to-run deterministic.

    The dataflow under ``lse.row`` (``flashinfer/batch_invariant/README.md``) computes the row maximum ``m`` and the sum
    ``s`` of the ``ex2.approx`` weights as fixed trees over the vocabulary, then ``logp_j = ((x_j - m) * c - lg2(s)) *
    ln2`` with ``c = log2(e) / temperature``; :func:`log_probs` is this row gathered at the token ids, and
    :func:`softmax` under ``batch_invariant=True`` forms its probabilities from the same ``m`` and ``s`` (``p_j = e_j /
    s``), so the three share the row's statistics bit for bit. The
    fingerprint is ``flashinfer.batch_invariant.fingerprint("log_softmax", N=, dtype=, temperature=)``.

    Parameters
    ----------
    logits : torch.Tensor
        CUDA tensor of logits of shape ``(..., vocab_size)``, dtype bfloat16, float16 or float32 (the 16-bit
        inputs are widened exactly).
    temperature : Optional[Union[torch.Tensor, float]]
        ``None`` (no scaling), a positive scalar, or a tensor with one positive value per row (float16,
        bfloat16, float32 or float64; a float64 temperature is rounded to float32), of shape ``logits.shape[:-1]``
        or ``(rows,)``. A scalar is validated on the host; a tensor's values are not validated on the device (a
        check would need a synchronisation and would break CUDA-graph capture): every value must be positive and
        finite, a ``0`` yields a NaN row, a negative or non-finite value an undefined row. Callers whose
        temperature tensors carry ``0`` for greedy rows (vLLM, SGLang) must substitute ``1.0`` there: the greedy
        log-probabilities are read from the unscaled row.
    enable_pdl : Optional[bool]
        Whether to launch ``lse.row`` with Programmatic Dependent Launch; ``None`` (default) follows the device.
        Applies only when ``lse.row`` runs (ignored on the regular PyTorch fallback).
    batch_invariant : bool
        ``True`` runs the batch-invariant class ``lse.row`` (the pinned contract: the fingerprint and the
        guarantees above). ``False`` (the default) runs ``lse.row`` on SM100 / SM103 / SM107 when the installed
        CuTe DSL targets the device and the input fits ``lse.row``, falling back to a regular FP32
        ``torch.log_softmax`` path otherwise (other CUDA architectures, environments without a targeting CuTe DSL,
        or inputs outside ``lse.row`` such as odd vocabularies above ``2^21``), so callers that require the
        invariance contract pass ``True`` explicitly.
    out_dtype : Optional[torch.dtype]
        ``None`` (default) or ``torch.float32``: the fp32 row. The input's own 16-bit dtype (``torch.bfloat16`` for
        bfloat16 logits, ``torch.float16`` for float16 logits): the same fp32 row converted once (round to nearest
        even) to it -- bit for bit ``log_softmax(logits, temperature).to(logits.dtype)`` without the fp32 round trip
        under ``lse.row``,
        the shape of ``aten::_log_softmax`` on 16-bit inputs that the trainers' batch-invariant modes override. A
        different member of the class with its own receipt: ``fingerprint("log_softmax", N=, dtype=, temperature=,
        out_dtype=)``. Any other dtype raises :class:`ValueError` (or
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` when ``batch_invariant=True``).
    out : Optional[torch.Tensor]
        A caller-owned output buffer of the output dtype and ``logits.shape`` (contiguous, 16-byte aligned), written
        in place and returned, so no output is allocated (on the regular fallback path, fp32 ``out`` is computed
        directly in ``out``, while a 16-bit ``out_dtype`` stages through one fp32 row): a trainer re-scoring rows in
        chunks reuses one buffer instead of allocating batch x vocabulary floats per chunk. A buffer that does not fit
        is refused, never copied.

    Returns
    -------
    logprobs : torch.Tensor
        float32 tensor of shape ``logits.shape`` with the natural log-probabilities of every element (the input dtype
        with ``out_dtype`` set to it).

    Raises
    ------
    flashinfer.batch_invariant.BatchInvariantUnsupportedError
        When ``batch_invariant=True`` for inputs outside ``lse.row`` (dtype, device, architecture); the batch-invariant
        mode never falls back.
    """
    if not logits.is_cuda:
        raise ValueError(f"logits must be a CUDA tensor, got device={logits.device}")
    archs, is_supported, _, log_softmax_bi, bi_err, _, _ = _get_lse_row_entries()
    if batch_invariant or is_supported(logits.device, archs):
        try:
            return log_softmax_bi(
                logits, temperature, enable_pdl, out_dtype=out_dtype, out=out
            )
        except bi_err:
            if batch_invariant:
                raise
    return _log_softmax_regular(logits, temperature, out_dtype=out_dtype, out=out)


@flashinfer_api(trace=sampling_from_logits_trace)
def sampling_from_logits(
    logits: torch.Tensor,
    indices: Optional[torch.Tensor] = None,
    deterministic: bool = True,
    generator: Optional[torch.Generator] = None,
    check_nan: bool = False,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    *,
    batch_invariant: bool = False,
    temperature: Optional[Union[torch.Tensor, float]] = None,
    return_logprob: bool = False,
    out: Optional[torch.Tensor] = None,
    logprob_out: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    r"""Fused GPU kernel for category sampling from logits. It's equivalent to sampling
    from the probabilities obtained by applying softmax to :attr:`logits`.

    With ``batch_invariant=True`` the draw is the batch-invariant class ``sample.icdf.v1``
    (``flashinfer/batch_invariant/README.md``): the inverse CDF over the canonical sum tree of the
    row's weights ``e_j = ex2.approx.ftz((x_j - m) log2(e))`` (the class ``lse.row`` behind
    :func:`log_probs`, so the drawn token's log-probability under :func:`log_probs` is the
    log of the probability it was drawn with), read at the fp32 uniform of a request-keyed stream: the row's
    key is ``(seed, offset)`` and the token is a function of the row's values, its seed and its
    offset alone -- never of its slot in the batch, the batch size or the configuration. The
    fingerprint is ``flashinfer.batch_invariant.fingerprint("sampling_from_logits", N=, dtype=)``.

    Parameters
    ----------
    logits: torch.Tensor
        Logits for sampling. When indices is not provided, shape should be ``(batch_size, num_classes)``
        and the i-th output will be sampled from the i-th row of logits. When indices is provided,
        shape should be ``(unique_batch_size, num_classes)`` where unique_batch_size is the number of unique
        probability distributions.
    indices: Optional[torch.Tensor]
        Optional indices tensor of shape ``(batch_size,)``, dtype ``torch.int32`` or ``torch.int64``
        that maps each output to a row in logits. The output tensor will have the same dtype as indices.
        For example, if indices[i] = j, then the i-th output will be sampled from logits[j].
        This allows reusing the same probability distribution for multiple outputs.
        If indices is not provided, the i-th output will be sampled from the i-th row of logits
        and output dtype defaults to ``torch.int32``.
    deterministic: bool
        Since the sampling doesn't use cub's BlockScan, it is deterministic. We keep this
        argument for compatibility with other sampling functions.
    generator: Optional[torch.Generator]
        A random number generator for the operation.
    check_nan: bool
        Whether to check for NaNs in :attr:`logits`; the default is ``False``.
    seed: Optional[Union[int, torch.Tensor]]
        Random seed value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        The output row index also feeds the Philox subsequence: moving the same seed
        and offset to a different batch slot changes the RNG stream, so per-row seeds
        do not make sampling invariant to batch position (the default path; under
        ``batch_invariant=True`` the key alone decides the stream, see below).

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. Common approaches include:
        - Incrementing offset by the number of random values consumed
        - Updating seed based on the number of calls to the operation
    offset: Optional[Union[int, torch.Tensor]]
        Random offset value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. The offset should be
        incremented based on the number of random values consumed by the operation.
    batch_invariant : bool
        ``False`` (default): the operator's kernel above, unchanged. ``True``: the batch-invariant
        class ``sample.icdf.v1`` over the ``lse.row`` weights of the logits (bf16 / f16 / fp32 logits of
        shape ``(..., vocabulary)``, any vocabulary up to 2^21, beyond it only where the row's alignment
        admits a configuration within the class's share bound; SM100 / SM103 / SM107). The RNG is the
        class's slot-free stream: the per-row ``seed`` / ``offset`` tensors as given, one key per output
        row (a request's own pair); a scalar, a length-one tensor or the pair reserved from ``generator``
        exactly as the default path reserves it serves a single row, and with more rows raises
        ``ValueError`` (a shared key would draw every row at the same uniform). The uniform is
        Philox4x32-10 on the key ``mix64(seed ^ mix64(offset))`` at counter 0, so the same row with the
        same key draws the same token at any batch position, in any batch -- and the uniforms are not
        those of the default path for any slot. ``deterministic`` is ignored (the class is deterministic
        by construction); ``check_nan`` is the same host check; ``indices`` is the gather (an index
        outside the source rows makes its output row invalid: token ``-1``). Anything the class does
        not cover raises
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` instead of falling back.
    temperature : Optional[Union[torch.Tensor, float]]
        Only with ``batch_invariant=True`` (``ValueError`` otherwise: the operator's kernel takes none). ``None`` (no
        scaling), a positive scalar, or a tensor with one positive value per output row (float16 / bfloat16 / float32 /
        float64, the last rounded to float32) of shape ``(batch_size,)``, applied inside the class's chain
        (``c = log2(e) / temperature``) exactly as :func:`softmax` and :func:`log_probs` apply it, so the draw is from
        ``softmax(logits / temperature)`` and the returned log-probability is that distribution's. A scalar is
        validated on the host; a tensor's values are not (a ``0`` yields an invalid row). ``temperature=1.0`` forms the
        same scale bits as ``None`` (``div.rn(log2(e), 1)``), so the tokens agree, but the receipt differs: whether a
        temperature enters the scale is a dimension of the fingerprint, as for :func:`softmax`.
    return_logprob : bool
        Only with ``batch_invariant=True``. Also return the drawn token's natural log-probability under the full
        distribution at the given temperature (fp32, shape ``(batch_size,)``, NaN for an invalid row): bit for bit
        :func:`log_probs` ``(logits, samples, temperature)`` -- the value a trainer re-scoring the token computes, so
        the rollout's and the trainer's log-probabilities are the same bits with no second pass over the row.
    out : Optional[torch.Tensor]
        Only with ``batch_invariant=True``: a caller-owned buffer for ``samples`` -- int32 of shape ``(batch_size,)``
        (the kernel's own output), or int64 with int64 ``indices`` (filled by a cast from the kernel's int32 tokens,
        the dtype contract above) -- written in place and returned, so no output is allocated. Refused, never copied, when
        it does not fit.
    logprob_out : Optional[torch.Tensor]
        Only with ``batch_invariant=True``: a caller-owned float32 buffer of shape ``(batch_size,)`` for the
        log-probability (it implies ``return_logprob=True``), written in place and returned.

    Returns
    -------
    samples : Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        Sampled categories, shape (batch_size,). It's equivalent to sampling from
        :attr:`logits` after applying softmax. Under ``batch_invariant=True`` a row whose weights do
        not sum to a positive finite number (a row of ``-inf`` logits, or with a NaN) draws ``-1``, and with
        ``return_logprob`` the pair ``(samples, logp)`` is returned. On the default path, a row that
        contains NaN returns its largest NaN index.

    Examples
    --------
    >>> import torch
    >>> import flashinfer
    >>> torch.manual_seed(42)
    >>> batch_size = 4
    >>> vocab_size = 5
    >>> logits = torch.rand(batch_size, vocab_size).to(0)
    >>> logits
    tensor([[0.8823, 0.9150, 0.3829, 0.9593, 0.3904],
            [0.6009, 0.2566, 0.7936, 0.9408, 0.1332],
            [0.9346, 0.5936, 0.8694, 0.5677, 0.7411],
            [0.4294, 0.8854, 0.5739, 0.2666, 0.6274]], device='cuda:0')
    >>> samples = flashinfer.sampling.sampling_from_logits(logits)
    >>> samples
    tensor([0, 1, 1, 1], device='cuda:0', dtype=torch.int32)
    """
    if check_nan:
        if torch.any(torch.isnan(logits)):
            raise ValueError("Input logits contains NaN.")
    if batch_invariant:
        from .batch_invariant.sampling.draw_api import (
            sampling_from_logits_batch_invariant,
        )

        return sampling_from_logits_batch_invariant(
            logits,
            indices,
            generator,
            seed,
            offset,
            temperature=temperature,
            return_logprob=return_logprob,
            out=out,
            logprob_out=logprob_out,
        )
    if (
        temperature is not None
        or return_logprob
        or out is not None
        or logprob_out is not None
    ):
        raise ValueError(
            "temperature, return_logprob, out and logprob_out are available under batch_invariant=True only (the "
            "operator's kernel takes none of them and allocates its output)"
        )
    return get_sampling_module().sampling_from_logits(
        logits, indices, deterministic, generator, seed, offset
    )


@flashinfer_api(trace=sampling_from_probs_trace)
def sampling_from_probs(
    probs: torch.Tensor,
    indices: Optional[torch.Tensor] = None,
    deterministic: bool = True,
    generator: Optional[torch.Generator] = None,
    check_nan: bool = False,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    return_valid: bool = False,
    *,
    batch_invariant: bool = False,
    out: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    r"""Fused GPU kernel for category sampling from probabilities.

    With ``batch_invariant=True`` the draw is the batch-invariant class ``sample.icdf.v1``
    (``flashinfer/batch_invariant/README.md``): the inverse CDF over the canonical sum tree of the
    row's weights (the row class's fixed ``add.rn`` tree over the vocabulary), read at the fp32
    uniform of a request-keyed stream: the row's key is ``(seed, offset)`` and the token is a function
    of the row's values, its seed and its offset alone -- never of its slot in the batch, the batch
    size or the configuration. The fingerprint is
    ``flashinfer.batch_invariant.fingerprint("sampling_from_probs", N=, dtype=)``.

    Parameters
    ----------
    probs: torch.Tensor
        Probabilities for sampling. When indices is not provided, shape should be ``(batch_size, num_classes)``
        and the i-th output will be sampled from the i-th row of probabilities. When indices is provided,
        shape should be ``(unique_batch_size, num_classes)`` where unique_batch_size is the number of unique
        probability distributions.
    indices: Optional[torch.Tensor]
        Optional indices tensor of shape ``(batch_size,)``, dtype ``torch.int32`` or ``torch.int64``
        that maps each output to a row in probs. The output tensor will have the same dtype as indices.
        For example, if indices[i] = j, then the i-th output will be sampled from probs[j].
        This allows reusing the same probability distribution for multiple outputs.
        If indices is not provided, the i-th output will be sampled from the i-th row of probs
        and output dtype defaults to ``torch.int32``.
    deterministic: bool
        Whether to use deterministic kernel implementation, default is ``True``.
    generator: Optional[torch.Generator]
        A random number generator for the operation.
    check_nan: bool
        Whether to check for NaNs in :attr:`probs`; the default is ``False``.
    seed: Optional[Union[int, torch.Tensor]]
        Random seed value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        The output row index also feeds the Philox subsequence: moving the same seed
        and offset to a different batch slot changes the RNG stream, so per-row seeds
        do not make sampling invariant to batch position (the default path; under
        ``batch_invariant=True`` the key alone decides the stream, see below).

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. Common approaches include:
        - Incrementing offset by the number of random values consumed
        - Updating seed based on the number of calls to the operation
    offset: Optional[Union[int, torch.Tensor]]
        Random offset value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. The offset should be
        incremented based on the number of random values consumed by the operation.
    return_valid : bool
        When ``True``, the kernel returns an additional boolean mask
        indicating which rows had a valid (non-degenerate) distribution.
        Defaults to ``False``.
    batch_invariant : bool
        ``False`` (default): the operator's kernel above, unchanged. ``True``: the batch-invariant
        class ``sample.icdf.v1`` over the given weights (bf16 / f16 / fp32 probabilities or
        unnormalised weights ``>= 0`` of shape ``(..., vocabulary)``, any vocabulary up to 2^21, beyond
        it only where the row's alignment admits a configuration within the class's share bound;
        SM100 / SM103 / SM107). The RNG is the class's slot-free stream: the per-row ``seed`` /
        ``offset`` tensors as given, one key per output row (a request's own pair); a scalar, a
        length-one tensor or the pair reserved from ``generator`` exactly as the default path reserves
        it serves a single row, and with more rows raises ``ValueError`` (a shared key would draw every
        row at the same uniform). The uniform is Philox4x32-10 on the key ``mix64(seed ^ mix64(offset))``
        at counter 0, so the same row with the same key draws the same token at any batch position, in
        any batch -- and the uniforms are not those of the default path for any slot. ``deterministic``
        is ignored (the class is deterministic by construction); ``check_nan`` is the same host check;
        ``indices`` is the gather (an index outside the source rows makes its output row invalid);
        ``return_valid`` returns the class's validity (``False``, and the token ``-1``, where the
        row's weights do not sum to a positive finite number). Anything the class does not cover
        raises :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` instead of
        falling back.
    out : Optional[torch.Tensor]
        Only with ``batch_invariant=True``: a caller-owned buffer for ``samples`` -- int32 of shape ``(batch_size,)``,
        or int64 with int64 ``indices`` (filled by a cast from the kernel's int32 tokens) -- written in place and
        returned, so no output is allocated. Refused, never copied, when it does not fit.

    Returns
    -------
    Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        If ``return_valid`` is ``False`` (default), a 1-D ``samples``
        tensor of shape ``(batch_size,)``.  If ``return_valid`` is
        ``True``, ``(samples, valid)`` where ``valid`` is a boolean
        tensor of shape ``(batch_size,)`` indicating which rows had a
        valid distribution.

    Examples
    --------

    >>> import torch
    >>> import flashinfer
    >>> torch.manual_seed(42)
    >>> batch_size = 4
    >>> vocab_size = 5
    >>> pre_norm_prob = torch.rand(batch_size, vocab_size).to(0)
    >>> norm_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    >>> norm_prob
    tensor([[0.2499, 0.2592, 0.1085, 0.2718, 0.1106],
            [0.2205, 0.0942, 0.2912, 0.3452, 0.0489],
            [0.2522, 0.1602, 0.2346, 0.1532, 0.2000],
            [0.1543, 0.3182, 0.2062, 0.0958, 0.2255]], device='cuda:0')
    >>> samples = flashinfer.sampling.sampling_from_probs(norm_prob)
    >>> samples
    tensor([1, 2, 1, 4], device='cuda:0', dtype=torch.int32)

    Note
    ----
    The default path expects float32 inputs. With ``batch_invariant=True``, inputs may
    be bfloat16, float16, or float32 probabilities or unnormalised weights.
    The output is int32 unless ``indices`` is provided, in which case the output has the same dtype as ``indices``
    when ``out`` is not supplied. With ``batch_invariant=True`` and ``out`` supplied, the output has ``out.dtype``.
    """
    if check_nan:
        if torch.any(torch.isnan(probs)):
            raise ValueError("Input probs contains NaN.")
    if batch_invariant:
        from .batch_invariant.sampling.draw_api import (
            sampling_from_probs_batch_invariant,
        )

        return sampling_from_probs_batch_invariant(
            probs, indices, generator, seed, offset, return_valid, out=out
        )
    if out is not None:
        raise ValueError(
            "out is available under batch_invariant=True only (the operator's kernel allocates its output)"
        )
    return get_sampling_module().sampling_from_probs(
        probs,
        indices,
        deterministic,
        generator,
        seed,
        offset,
        return_valid,
    )


@flashinfer_api(trace=top_p_sampling_trace)
def top_p_sampling_from_probs(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float],
    indices: Optional[torch.Tensor] = None,
    deterministic: bool = True,
    generator: Optional[torch.Generator] = None,
    check_nan: bool = False,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    return_valid: bool = False,
    *,
    batch_invariant: bool = False,
    out: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    r"""Fused GPU kernel for top-p (nucleus) sampling from probabilities.
    This operator implements GPU-based rejection sampling without explicit sorting.
    Check the `blog post <https://flashinfer.ai/2025/03/10/sampling.html>`_ for more details.

    With ``batch_invariant=True`` the kept set is the batch-invariant class ``support.row.v1`` and the draw over
    it the class ``sample.icdf.v1`` (``flashinfer/batch_invariant/README.md``): the kept set is the smallest
    upward-closed set of weights whose declared fixed-point mass reaches ``top_p`` of the row's canonical sum (ties
    at the cut kept), the token the inverse CDF over the canonical sum tree of the kept weights at the fp32 uniform
    of a request-keyed stream -- the row's key is ``(seed, offset)`` and the token is a function of the row's
    values, ``top_p``, its seed and its offset alone, never of its slot in the batch, the batch size or the
    configuration. The receipt is ``flashinfer.batch_invariant.fingerprint("top_p_sampling_from_probs", N=, dtype=)``.

    The multiple rounds of rejection sampling are implemented in a single CUDA kernel,
    which is more efficient than the naive implementation that launches a series of kernels.

    Parameters
    ----------
    probs: torch.Tensor
        Probabilities for sampling. When indices is not provided, shape should be ``(batch_size, num_classes)``
        and the i-th output will be sampled from the i-th row of probabilities. When indices is provided,
        shape should be ``(unique_batch_size, num_classes)`` where unique_batch_size is the number of unique
        probability distributions.
    top_p: Union[torch.Tensor, float]
        Either a float or a tensor of shape ``(batch_size,)``, or ``(unique_batch_size,)`` when indices is
        provided, representing the threshold for top-p sampling.
        If a float, the same threshold is used for all requests.
        If a tensor, each row of probs has its own threshold, and outputs that indices maps to the same row share it.
    indices: Optional[torch.Tensor]
        Optional indices tensor of shape ``(batch_size,)``, dtype ``torch.int32`` or ``torch.int64``
        that maps each output to a row in probs. The output tensor will have the same dtype as indices.
        For example, if indices[i] = j, then the i-th output will be sampled from probs[j].
        This allows reusing the same probability distribution for multiple outputs.
        If indices is not provided, the i-th output will be sampled from the i-th row of probs
        and output dtype defaults to ``torch.int32``.
    deterministic: bool
        Whether to use deterministic kernel implementation, default is ``True``.
    generator: Optional[torch.Generator]
        A random number generator for the operation.
    check_nan: bool
        Whether to check for NaNs in :attr:`probs`; the default is ``False``.
    seed: Optional[Union[int, torch.Tensor]]
        Random seed value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        The output row index also feeds the Philox subsequence: moving the same seed
        and offset to a different batch slot changes the RNG stream, so per-row seeds
        do not make sampling invariant to batch position.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. Common approaches include:
        - Incrementing offset by the number of random values consumed
        - Updating seed based on the number of calls to the operation
    offset: Optional[Union[int, torch.Tensor]]
        Random offset value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. The offset should be
        incremented based on the number of random values consumed by the operation.
    return_valid : bool
        When ``True``, the kernel returns an additional boolean mask
        indicating which rows had a valid (non-degenerate) distribution
        after the renormalization step.  Defaults to ``False``.
    batch_invariant : bool
        ``False`` (default): the operator's kernel above, unchanged. ``True``: the batch-invariant classes (bf16 / f16 / fp32 probabilities or unnormalised weights ``>= 0``
        of shape ``(..., vocabulary)``; ``top_p`` a float or an fp32 tensor of one value or one per row; ``seed`` / ``offset`` one key per output row -- int64 / uint64
        tensors of length ``batch_size``, or a scalar, a length-one tensor or the pair reserved from ``generator``
        for a single row (a key shared by several rows raises ``ValueError``); SM100 / SM103 / SM107): the token is
        drawn from the kept set's renormalised distribution at the row's key, ``-1`` (and ``valid`` False) for a row whose kept
        weights do not sum to a positive finite number (nothing kept, no positive weight, a non-finite row; ``top_k <= 0``
        keeps nothing under the flag where the operator's kernel treats it as no filter -- the engines map their disabled
        sentinels to the vocabulary size (vLLM, Megatron-LM) or ``1 << 30`` (SGLang) before the call) or whose
        index lies outside the source rows. ``deterministic`` is ignored (the classes are deterministic by
        construction). Anything the classes do not cover raises
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` instead of falling back.
    out : Optional[torch.Tensor]
        Only with ``batch_invariant=True``: a caller-owned buffer for ``samples`` -- int32 of shape ``(batch_size,)``
        (the kernel's own output), or int64 with int64 ``indices`` (filled by a cast from the kernel's int32 tokens,
        the dtype contract) -- written in place and returned, so no output is allocated (a Python-scalar filter is broadcast into a per-row tensor each call; per-row int32 / float32 tensors avoid it) (CUDA graphs on caller-owned
        buffers, a framework's persistent structures). Refused with ``ValueError``, never copied, when it does not fit.

    Returns
    -------
    Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        If ``return_valid`` is ``False`` (default), a 1-D ``samples``
        tensor of shape ``(batch_size,)``.  If ``return_valid`` is
        ``True``, ``(samples, valid)`` where ``valid`` is a boolean
        tensor of shape ``(batch_size,)`` indicating which rows had a
        valid distribution after renormalization.

    Examples
    --------

    >>> import torch
    >>> import flashinfer
    >>> torch.manual_seed(42)
    >>> batch_size = 4
    >>> vocab_size = 5
    >>> top_p = 0.5
    >>> pre_norm_prob = torch.rand(batch_size, vocab_size).to(0)
    >>> norm_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    >>> norm_prob
    tensor([[0.2499, 0.2592, 0.1085, 0.2718, 0.1106],
            [0.2205, 0.0942, 0.2912, 0.3452, 0.0489],
            [0.2522, 0.1602, 0.2346, 0.1532, 0.2000],
            [0.1543, 0.3182, 0.2062, 0.0958, 0.2255]], device='cuda:0')
    >>> samples = flashinfer.sampling.top_p_sampling_from_probs(norm_prob, top_p)
    >>> samples
    tensor([1, 2, 0, 4], device='cuda:0', dtype=torch.int32)


    Note
    ----
    This function expects float32 inputs. The output is int32 when ``indices``
    is omitted; otherwise it has the same dtype as ``indices`` (int32 or int64).

    See Also
    --------
    top_k_top_p_sampling_from_probs
    top_k_sampling_from_probs
    top_p_renorm_probs
    """
    if check_nan:
        if torch.any(torch.isnan(probs)):
            raise ValueError("Input probs contains NaN.")
    if batch_invariant:
        from .batch_invariant.sampling.draw_support_api import (
            top_p_sampling_from_probs_batch_invariant,
        )

        return top_p_sampling_from_probs_batch_invariant(
            probs, top_p, indices, generator, seed, offset, return_valid, out=out
        )
    if out is not None:
        raise ValueError(
            "out is available under batch_invariant=True only (the operator's kernel allocates its output)"
        )
    return get_sampling_module().top_p_sampling_from_probs(
        probs,
        indices,
        *_to_tensor_scalar_tuple(top_p),
        deterministic,
        generator,
        seed,
        offset,
        return_valid,
    )


@flashinfer_api(trace=top_k_sampling_trace)
def top_k_sampling_from_probs(
    probs: torch.Tensor,
    top_k: Union[torch.Tensor, int],
    indices: Optional[torch.Tensor] = None,
    deterministic: bool = True,
    generator: Optional[torch.Generator] = None,
    check_nan: bool = False,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    return_valid: bool = False,
    *,
    batch_invariant: bool = False,
    out: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    r"""Fused GPU kernel for top-k sampling from probabilities.
    This operator implements GPU-based rejection sampling without explicit sorting.
    Check the `blog post <https://flashinfer.ai/2025/03/10/sampling.html>`_ for more details.

    With ``batch_invariant=True`` the kept set is the batch-invariant class ``support.row.v1`` and the draw over
    it the class ``sample.icdf.v1`` (``flashinfer/batch_invariant/README.md``): the threshold is the k-th largest
    weight (an exact radix selection over the weights' bit patterns, ties at the cut kept), the token the inverse
    CDF over the canonical sum tree of the kept weights at the fp32 uniform of a request-keyed stream -- the row's
    key is ``(seed, offset)`` and the token is a function of the row's values, ``top_k``, its seed and its offset
    alone, never of its slot in the batch, the batch size or the configuration. The receipt is
    ``flashinfer.batch_invariant.fingerprint("top_k_sampling_from_probs", N=, dtype=)``.

    The multiple rounds of rejection sampling are implemented in a single CUDA kernel,
    which is more efficient than the naive implementation that launches a series of kernels.

    Parameters
    ----------
    probs: torch.Tensor
        Probabilities for sampling. When indices is not provided, shape should be ``(batch_size, num_classes)``
        and the i-th output will be sampled from the i-th row of probabilities. When indices is provided,
        shape should be ``(unique_batch_size, num_classes)`` where unique_batch_size is the number of unique
        probability distributions.
    top_k: Union[torch.Tensor, int]
        Either a scalar or a tensor of shape ``(batch_size,)``, or ``(unique_batch_size,)`` when indices is
        provided, representing the threshold for top-k sampling.
        If a scalar, the same threshold is used for all requests.
        If a tensor, each row of probs has its own threshold, and outputs that indices maps to the same row share it.
    indices: Optional[torch.Tensor]
        Optional indices tensor of shape ``(batch_size,)``, dtype ``torch.int32`` or ``torch.int64``
        that maps each output to a row in probs. The output tensor will have the same dtype as indices.
        For example, if indices[i] = j, then the i-th output will be sampled from probs[j].
        This allows reusing the same probability distribution for multiple outputs.
        If indices is not provided, the i-th output will be sampled from the i-th row of probs
        and output dtype defaults to ``torch.int32``.
    deterministic: bool
        Whether to use deterministic kernel implementation, default is ``True``.
    generator: Optional[torch.Generator]
        A random number generator for the operation.
    check_nan: bool
        Whether to check for NaNs in :attr:`probs`; the default is ``False``.
    seed: Optional[Union[int, torch.Tensor]]
        Random seed value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        The output row index also feeds the Philox subsequence: moving the same seed
        and offset to a different batch slot changes the RNG stream, so per-row seeds
        do not make sampling invariant to batch position.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. Common approaches include:
        - Incrementing offset by the number of random values consumed
        - Updating seed based on the number of calls to the operation
    offset: Optional[Union[int, torch.Tensor]]
        Random offset value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. The offset should be
        incremented based on the number of random values consumed by the operation.
    return_valid : bool
        When ``True``, the kernel returns an additional boolean mask
        indicating which rows had a valid (non-degenerate) distribution
        after the renormalization step.  Defaults to ``False``.
    batch_invariant : bool
        ``False`` (default): the operator's kernel above, unchanged. ``True``: the batch-invariant classes (bf16 / f16 / fp32 probabilities or unnormalised weights ``>= 0``
        of shape ``(..., vocabulary)``; ``top_k`` an int or an int32 / int64 tensor of one value or one per row; ``seed`` / ``offset`` one key per output row -- int64 / uint64
        tensors of length ``batch_size``, or a scalar, a length-one tensor or the pair reserved from ``generator``
        for a single row (a key shared by several rows raises ``ValueError``); SM100 / SM103 / SM107): the token is
        drawn from the kept set's renormalised distribution at the row's key, ``-1`` (and ``valid`` False) for a row whose kept
        weights do not sum to a positive finite number (nothing kept, no positive weight, a non-finite row) or whose
        index lies outside the source rows. ``deterministic`` is ignored (the classes are deterministic by
        construction). Anything the classes do not cover raises
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` instead of falling back.
    out : Optional[torch.Tensor]
        Only with ``batch_invariant=True``: a caller-owned buffer for ``samples`` -- int32 of shape ``(batch_size,)``
        (the kernel's own output), or int64 with int64 ``indices`` (filled by a cast from the kernel's int32 tokens,
        the dtype contract) -- written in place and returned, so nothing is allocated (CUDA graphs on caller-owned
        buffers, a framework's persistent structures). Refused with ``ValueError``, never copied, when it does not fit.

    Returns
    -------
    Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        If ``return_valid`` is ``False`` (default), a 1-D ``samples``
        tensor of shape ``(batch_size,)``.  If ``return_valid`` is
        ``True``, ``(samples, valid)`` where ``valid`` is a boolean
        tensor of shape ``(batch_size,)`` indicating which rows had a
        valid distribution after renormalization.

    Examples
    --------

    >>> import torch
    >>> import flashinfer
    >>> torch.manual_seed(42)
    >>> batch_size = 4
    >>> vocab_size = 5
    >>> top_k = 1
    >>> pre_norm_prob = torch.rand(batch_size, vocab_size).to(0)
    >>> norm_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    >>> norm_prob
    tensor([[0.2499, 0.2592, 0.1085, 0.2718, 0.1106],
            [0.2205, 0.0942, 0.2912, 0.3452, 0.0489],
            [0.2522, 0.1602, 0.2346, 0.1532, 0.2000],
            [0.1543, 0.3182, 0.2062, 0.0958, 0.2255]], device='cuda:0')
    >>> samples = flashinfer.sampling.top_k_sampling_from_probs(norm_prob, top_k)
    >>> samples
    tensor([3, 3, 0, 1], device='cuda:0', dtype=torch.int32)


    Note
    ----
    This function expects float32 inputs, and the output is int32.

    See Also
    --------
    top_k_top_p_sampling_from_probs
    top_p_sampling_from_probs
    top_k_renorm_probs
    """
    if check_nan:
        if torch.any(torch.isnan(probs)):
            raise ValueError("Input probs contains NaN.")
    if batch_invariant:
        from .batch_invariant.sampling.draw_support_api import (
            top_k_sampling_from_probs_batch_invariant,
        )

        return top_k_sampling_from_probs_batch_invariant(
            probs, top_k, indices, generator, seed, offset, return_valid, out=out
        )
    if out is not None:
        raise ValueError(
            "out is available under batch_invariant=True only (the operator's kernel allocates its output)"
        )
    return get_sampling_module().top_k_sampling_from_probs(
        probs,
        indices,
        *_to_tensor_scalar_tuple(top_k),
        deterministic,
        generator,
        seed,
        offset,
        return_valid,
    )


@flashinfer_api(trace=min_p_sampling_trace)
def min_p_sampling_from_probs(
    probs: torch.Tensor,
    min_p: Union[torch.Tensor, float],
    indices: Optional[torch.Tensor] = None,
    deterministic: bool = True,
    generator: Optional[torch.Generator] = None,
    check_nan: bool = False,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    return_valid: bool = False,
    *,
    batch_invariant: bool = False,
    out: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    r"""Fused GPU kernel for `min_p sampling <https://arxiv.org/abs/2407.01082>`_ from probabilities.

    With ``batch_invariant=True`` the kept set is the batch-invariant class ``support.row.v1`` and the draw over
    it the class ``sample.icdf.v1`` (``flashinfer/batch_invariant/README.md``): the kept set is
    ``{j : p_j >= mul(p_max, min_p)}`` with ``p_max`` the row's ``max`` tree, the token the inverse CDF over the
    canonical sum tree of the kept weights at the fp32 uniform of a request-keyed stream -- the row's key is
    ``(seed, offset)`` and the token is a function of the row's values, ``min_p``, its seed and its offset alone,
    never of its slot in the batch, the batch size or the configuration. The receipt is
    ``flashinfer.batch_invariant.fingerprint("min_p_sampling_from_probs", N=, dtype=)``.

    this operator implements GPU-based rejection sampling without explicit sorting.
    Check the `blog post <https://flashinfer.ai/2025/03/10/sampling.html>`_ for more details.

    The multiple rounds of rejection sampling are implemented in a single CUDA kernel,
    which is more efficient than the naive implementation that launches a series of kernels.

    Parameters
    ----------
    probs: torch.Tensor
        Probabilities for sampling. When indices is not provided, shape should be ``(batch_size, num_classes)``
        and the i-th output will be sampled from the i-th row of probabilities. When indices is provided,
        shape should be ``(unique_batch_size, num_classes)`` where unique_batch_size is the number of unique
        probability distributions.
    min_p: Union[torch.Tensor, float]
        Either a scalar or a tensor of shape ``(batch_size,)``, or ``(unique_batch_size,)`` when indices is
        provided, representing the threshold for min-p sampling.
        If a scalar, the same threshold is used for all requests.
        If a tensor, each row of probs has its own threshold, and outputs that indices maps to the same row share it.
    indices: Optional[torch.Tensor]
        Optional indices tensor of shape ``(batch_size,)``, dtype ``torch.int32`` or ``torch.int64``
        that maps each output to a row in probs. The output tensor will have the same dtype as indices.
        For example, if indices[i] = j, then the i-th output will be sampled from probs[j].
        This allows reusing the same probability distribution for multiple outputs.
        If indices is not provided, the i-th output will be sampled from the i-th row of probs
        and output dtype defaults to ``torch.int32``.
    deterministic: bool
        Whether to use deterministic kernel implementation, default is ``True``.
    generator: Optional[torch.Generator]
        A random number generator for the operation.
    check_nan: bool
        Whether to check for NaNs in :attr:`probs`; the default is ``False``.
    seed: Optional[Union[int, torch.Tensor]]
        Random seed value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        The output row index also feeds the Philox subsequence: moving the same seed
        and offset to a different batch slot changes the RNG stream, so per-row seeds
        do not make sampling invariant to batch position.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. Common approaches include:
        - Incrementing offset by the number of random values consumed
        - Updating seed based on the number of calls to the operation
    offset: Optional[Union[int, torch.Tensor]]
        Random offset value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. The offset should be
        incremented based on the number of random values consumed by the operation.
    return_valid : bool
        When ``True``, the kernel returns an additional boolean mask
        indicating which rows had a valid (non-degenerate) distribution
        after the renormalization step.  Defaults to ``False``.
    batch_invariant : bool
        ``False`` (default): the operator's kernel above, unchanged. ``True``: the batch-invariant classes (bf16 / f16 / fp32 probabilities or unnormalised weights ``>= 0``
        of shape ``(..., vocabulary)``; ``min_p`` a float or an fp32 tensor of one value or one per row; ``seed`` / ``offset`` one key per output row -- int64 / uint64
        tensors of length ``batch_size``, or a scalar, a length-one tensor or the pair reserved from ``generator``
        for a single row (a key shared by several rows raises ``ValueError``); SM100 / SM103 / SM107): the token is
        drawn from the kept set's renormalised distribution at the row's key, ``-1`` (and ``valid`` False) for a row whose kept
        weights do not sum to a positive finite number (nothing kept, no positive weight, a non-finite row) or whose
        index lies outside the source rows. ``deterministic`` is ignored (the classes are deterministic by
        construction). Anything the classes do not cover raises
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` instead of falling back.
    out : Optional[torch.Tensor]
        Only with ``batch_invariant=True``: a caller-owned buffer for ``samples`` -- int32 of shape ``(batch_size,)``
        (the kernel's own output), or int64 with int64 ``indices`` (filled by a cast from the kernel's int32 tokens,
        the dtype contract) -- written in place and returned, so nothing is allocated (CUDA graphs on caller-owned
        buffers, a framework's persistent structures). Refused with ``ValueError``, never copied, when it does not fit.

    Returns
    -------
    Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        If ``return_valid`` is ``False`` (default), a 1-D ``samples``
        tensor of shape ``(batch_size,)``.  If ``return_valid`` is
        ``True``, ``(samples, valid)`` where ``valid`` is a boolean
        tensor of shape ``(batch_size,)`` indicating which rows had a
        valid distribution after renormalization.

    Examples
    --------

    >>> import torch
    >>> import flashinfer
    >>> torch.manual_seed(42)
    <torch._C.Generator object at 0x7f8b3db06df0>
    >>> batch_size = 4
    >>> vocab_size = 5
    >>> min_p = torch.full((batch_size,), 0.05).to(0)
    >>> pre_norm_prob = torch.rand(batch_size, vocab_size).to(0)
    >>> norm_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    >>> norm_prob
    tensor([[0.2499, 0.2592, 0.1085, 0.2718, 0.1106],
            [0.2205, 0.0942, 0.2912, 0.3452, 0.0489],
            [0.2522, 0.1602, 0.2346, 0.1532, 0.2000],
            [0.1543, 0.3182, 0.2062, 0.0958, 0.2255]], device='cuda:0')
    >>> samples = flashinfer.sampling.min_p_sampling_from_probs(norm_prob, min_p)
    >>> samples
    tensor([1, 2, 1, 4], device='cuda:0', dtype=torch.int32)

    Note
    ----
    This function expects float32 inputs, and the output is int32.
    """

    if check_nan:
        if torch.any(torch.isnan(probs)):
            raise ValueError("Input probs contains NaN.")
    if batch_invariant:
        from .batch_invariant.sampling.draw_support_api import (
            min_p_sampling_from_probs_batch_invariant,
        )

        return min_p_sampling_from_probs_batch_invariant(
            probs, min_p, indices, generator, seed, offset, return_valid, out=out
        )
    if out is not None:
        raise ValueError(
            "out is available under batch_invariant=True only (the operator's kernel allocates its output)"
        )
    return get_sampling_module().min_p_sampling_from_probs(
        probs,
        indices,
        *_to_tensor_scalar_tuple(min_p),
        deterministic,
        generator,
        seed,
        offset,
        return_valid,
    )


# Gating thresholds for the "top_k_first" fast path (parallel top-k, then top-p over only
# the k survivors). For a modest scalar top_k this is far cheaper than masking/renorming the
# full vocab and running rejection sampling across it: the old path's expensive steps (a
# full-vocab softmax for the logits entry point, and a single-CTA full-vocab top-p rejection
# for both) shrink to k-element work, while top-k selection costs about the same.
#
# The win only holds when (a) the vocab is large enough that the avoided full-vocab work
# outweighs the top-k selection cost, AND (b) k is small enough that the survivors stay
# cheap. Outside these thresholds we fall back to the original kernels.
# Thresholds were empirically determined.
_TOP_K_FIRST_FAST_PATH_MAX_K = 256
_TOP_K_FIRST_FAST_PATH_MIN_VOCAB = 65536


def _top_k_first_fast_path_applicable(
    x: torch.Tensor,
    top_k: Union[torch.Tensor, int],
    indices: Optional[torch.Tensor],
    top_k_max: Optional[int] = None,
) -> bool:
    # A per-row top_k tensor qualifies only through the caller's top_k_max bound:
    # deriving the bound from top_k.max() would add a host sync on every call.
    # Other tensor shapes fall back, which raises ValueError.
    select_k = top_k if isinstance(top_k, int) else top_k_max
    valid_indices = indices is None or (
        isinstance(indices, torch.Tensor)
        and indices.ndim == 1
        and indices.device == x.device
        and indices.dtype in (torch.int32, torch.int64)
    )
    return (
        valid_indices
        and (isinstance(top_k, int) or top_k.shape == (x.size(0),))
        and select_k is not None
        and 0 < select_k <= _TOP_K_FIRST_FAST_PATH_MAX_K
        and x.size(-1) >= _TOP_K_FIRST_FAST_PATH_MIN_VOCAB
        and select_k < x.size(-1)
    )


def _top_k_first_fast_path(
    x: torch.Tensor,
    top_k: Union[torch.Tensor, int],
    top_p: Union[torch.Tensor, float],
    indices: Optional[torch.Tensor],
    *,
    top_k_max: Optional[int] = None,
    from_logits: bool,
    deterministic: bool,
    generator: Optional[torch.Generator],
    check_nan: bool,
    seed: Optional[Union[int, torch.Tensor]],
    offset: Optional[Union[int, torch.Tensor]],
    return_valid: bool = False,
):
    """Shared "top_k_first" fast path for both the logits and probs entry points.

    Selects the top-k entries with the parallel radix/cluster top-k kernel, then runs
    top-p sampling over only those k entries. ``sorted=True`` gives an identical,
    deterministic ordering for both logits and probs inputs, so the two entry points
    reduce to the same ``probs_k`` and stay sample-aligned. Passing ``indices`` through
    the compact sampling step also keeps the exact-k boundary-tie behavior independent
    of whether ``indices`` is provided, without expanding the compact rows.

    A ``top_k`` tensor selects ``top_k_max`` sorted entries, so masking each row past
    its own k leaves exactly its top-k.
    """
    # Local import avoids a module-level cycle between sampling and topk.
    from .topk import top_k as _radix_top_k

    # deterministic=True makes top-k reproducible (its radix deterministic-collect path is
    # stable even at ties). We do not enforce a tie break that requires 128KB smem/block.
    select_k = top_k if isinstance(top_k, int) else top_k_max
    values, gathered_indices = _radix_top_k(
        x, select_k, sorted=True, deterministic=deterministic
    )
    values = values.float()
    if not isinstance(top_k, int):
        # As in the fallback: k < 0 means no top-k, k == 0 is greedy.
        k = top_k.int()
        row_k = torch.where(k < 0, select_k, k.clamp(min=1)).unsqueeze(-1)
        cols = torch.arange(select_k, device=x.device)
        values = values.masked_fill(
            cols >= row_k, float("-inf") if from_logits else 0.0
        )
    if from_logits:
        # softmax over the k retained logits == top-k-masked softmax over the full vocab.
        probs_k = torch.softmax(values, dim=-1)
    else:
        # renormalizing the k retained probabilities == top_k_renorm over the full vocab.
        probs_k = values / values.sum(dim=-1, keepdim=True)

    result = top_p_sampling_from_probs(
        probs_k,
        top_p,
        indices,
        deterministic,
        check_nan=check_nan,
        generator=generator,
        seed=seed,
        offset=offset,
        return_valid=return_valid,
    )

    def _map(local):
        if indices is None:
            # Avoid advanced-indexing setup on the common non-indexed fast path.
            return (
                gathered_indices.gather(1, local.view(-1, 1).long())
                .squeeze(1)
                .to(torch.int32)
            )
        return gathered_indices[indices.long(), local.long()].to(indices.dtype)

    if return_valid:
        local, valid = result
        return _map(local), valid
    return _map(result)


@flashinfer_api(trace=top_k_top_p_sampling_from_logits_trace)
def top_k_top_p_sampling_from_logits(
    logits: torch.Tensor,
    top_k: Union[torch.Tensor, int],
    top_p: Union[torch.Tensor, float],
    indices: Optional[torch.Tensor] = None,
    filter_apply_order: str = "top_k_first",
    deterministic: bool = True,
    generator: Optional[torch.Generator] = None,
    check_nan: bool = False,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    top_k_max: Optional[int] = None,
    *,
    batch_invariant: bool = False,
    temperature: Optional[Union[torch.Tensor, float]] = None,
    return_logprob: bool = False,
    return_kept_logprob: bool = False,
    out: Optional[torch.Tensor] = None,
    logprob_out: Optional[torch.Tensor] = None,
    kept_logprob_out: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
    r"""Fused GPU kernel for top-k and top-p sampling from pre-softmax logits.

    With ``batch_invariant=True`` the kept set is the batch-invariant class ``support.row.v1`` over the ``lse.row``
    weights ``e_j = ex2((x_j - m) log2(e))`` of the row and the draw over it the class ``sample.icdf.v1``
    (``flashinfer/batch_invariant/README.md``), without materialising the probabilities: the top-k cut then the
    top-p cut on the kept mass (``filter_apply_order="top_k_first"``) or both cuts on the whole row (``"joint"``),
    ties kept, one kernel either way; the token the inverse CDF over the canonical sum tree of the kept weights at
    the fp32 uniform of a request-keyed stream -- the row's key is ``(seed, offset)`` and the token is a function
    of the row's values, the two parameters, its seed and its offset alone, never of its slot in the batch, the
    batch size or the configuration. The receipt is
    ``flashinfer.batch_invariant.fingerprint("top_k_top_p_sampling_from_logits", N=, dtype=[, filter_apply_order=])``.

    this operator implements GPU-based rejection sampling without explicit sorting.
    Check the `blog post <https://flashinfer.ai/2025/03/10/sampling.html>`_ for more details.

    The multiple rounds of rejection sampling are implemented in a single CUDA kernel,
    which is more efficient than the naive implementation that launches a series of kernels.

    Parameters
    ----------
    logits: torch.Tensor
        Pre-softmax logits for sampling. When indices is not provided, shape should be ``(batch_size, num_classes)``
        and the i-th output will be sampled from the i-th row of logits. When indices is provided,
        shape should be ``(unique_batch_size, num_classes)`` where unique_batch_size is the number of unique
        probability distributions.
    top_k: Union[torch.Tensor, int]
        Either a scalar or a tensor of shape ``(batch_size,)``, or ``(unique_batch_size,)`` when indices is
        provided, representing the threshold for top-k sampling.
        If a scalar, the same threshold is used for all requests.
        If a tensor, each row of logits has its own threshold, and outputs that indices maps to the same row share it.
    top_p: Union[torch.Tensor, float]
        Either a scalar or a tensor of shape ``(batch_size,)``, or ``(unique_batch_size,)`` when indices is
        provided, representing the threshold for top-p sampling.
        If a scalar, the same threshold is used for all requests.
        If a tensor, each row of logits has its own threshold, and outputs that indices maps to the same row share it.
    indices: Optional[torch.Tensor]
        Optional indices tensor of shape ``(batch_size,)``, dtype ``torch.int32`` or ``torch.int64``
        that maps each output to a row in logits. The output tensor will have the same dtype as indices.
        For example, if indices[i] = j, then the i-th output will be sampled from logits[j].
        This allows reusing the same probability distribution for multiple outputs.
        If indices is not provided, the i-th output will be sampled from the i-th row of logits
        and output dtype defaults to ``torch.int32``.
    filter_apply_order: str
        The order of applying top-k and top-p sampling, should be either ``"top_k_first"`` or ``"joint"``.
        If ``"top_k_first"``, we first apply top-k filter, then apply top-p sampling on the top-k results.
        If ``"joint"``, we apply top-k and top-p filter simultaneously in each round. Default is ``"top_k_first"``.
    deterministic: bool
        Whether to use deterministic kernel implementation, default is ``True``.
    generator: Optional[torch.Generator]
        A random number generator for the operation.
    check_nan: bool
        Whether to check the probabilities derived from ``logits`` for NaNs; the default is ``False``.
    seed: Optional[Union[int, torch.Tensor]]
        Random seed value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        The output row index also feeds the Philox subsequence: moving the same seed
        and offset to a different batch slot changes the RNG stream, so per-row seeds
        do not make sampling invariant to batch position.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. Common approaches include:
        - Incrementing offset by the number of random values consumed
        - Updating seed based on the number of calls to the operation
    offset: Optional[Union[int, torch.Tensor]]
        Random offset value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. The offset should be
        incremented based on the number of random values consumed by the operation.
    top_k_max: Optional[int]
        Unchecked upper bound on a ``top_k`` tensor; keep it tight. Used only with
        ``"top_k_first"``, ``top_k_max <= 256`` and ``num_classes >= 65536``,
        where rows above it (including "no top-k" rows) sample with ``top_k = top_k_max``.
        Otherwise ignored. Default is ``None``.
    batch_invariant : bool
        ``False`` (default): the operator's kernel above, unchanged. ``True``: the batch-invariant classes (bf16 / f16 / fp32 logits
        of shape ``(..., vocabulary)``; ``top_k`` / ``top_p`` scalars or tensors of one value or one per row, both orders; ``seed`` / ``offset`` one key per output row -- int64 / uint64
        tensors of length ``batch_size``, or a scalar, a length-one tensor or the pair reserved from ``generator``
        for a single row (a key shared by several rows raises ``ValueError``); SM100 / SM103 / SM107): the token is
        drawn from the kept set's renormalised distribution at the row's key, ``-1`` (the row invalid) for a row whose kept
        weights do not sum to a positive finite number (nothing kept, no positive weight, a non-finite row; ``top_k <= 0``
        keeps nothing under the flag where the operator's kernel treats it as no filter -- the engines map their disabled
        sentinels to the vocabulary size (vLLM, Megatron-LM) or ``1 << 30`` (SGLang) before the call) or whose
        index lies outside the source rows. ``deterministic`` is ignored (the classes are deterministic by
        construction), and so is ``top_k_max`` (one kernel, no fast path). Anything the classes do not cover raises
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` instead of falling back.
    temperature : Optional[Union[torch.Tensor, float]]
        Only with ``batch_invariant=True`` (``ValueError`` otherwise: the operator's kernel takes none). ``None`` (no
        scaling), a positive scalar, or a tensor with one positive value per row (float16 / bfloat16 / float32 / float64,
        the last rounded to float32) of shape ``logits.shape[:-1]`` or ``(rows,)`` -- one value per OUTPUT row, so
        ``indices.shape`` when ``indices`` is given (the filters, by contrast, are one per source row there) -- applied
        inside the class's chain
        (``c = log2(e) / temperature``) exactly as :func:`softmax` and :func:`log_probs` apply it: the kept set, the draw
        and the returned log-probability are those of ``softmax(logits / temperature)``. A scalar is validated on the
        host; a tensor's values are not (a ``0`` yields an invalid row).
    return_logprob : bool
        Only with ``batch_invariant=True``. Also return the drawn token's natural log-probability under the **full**
        distribution at the given temperature (fp32, the samples' shape, NaN for an invalid row): bit for bit
        :func:`log_probs` ``(logits, samples, temperature)``, never renormalised over the kept set -- the value a trainer
        re-scoring the token computes, so the rollout's and the trainer's log-probabilities are the same bits.
    return_kept_logprob : bool
        Only with ``batch_invariant=True``. Also return the drawn token's natural log-probability renormalised over the
        kept set, ``ln(e_t / mass)`` (fp32, the samples' shape, NaN for an invalid row): the probability the token was
        actually drawn with (the processed log-probability of the engines' filtered modes).
    out : Optional[torch.Tensor]
        Only with ``batch_invariant=True``: a caller-owned buffer for ``samples`` -- int32 of shape ``(batch_size,)``
        (the kernel's own output), or int64 with int64 ``indices`` (filled by a cast from the kernel's int32 tokens,
        the dtype contract) -- written in place and returned, so no output is allocated (a Python-scalar filter is broadcast into a per-row tensor each call; per-row int32 / float32 tensors avoid it) (CUDA graphs on caller-owned
        buffers, a framework's persistent structures). Refused with ``ValueError``, never copied, when it does not fit.
    logprob_out : Optional[torch.Tensor]
        Only with ``batch_invariant=True``: a caller-owned float32 buffer of shape ``(batch_size,)`` for the
        full-distribution log-probability (it implies ``return_logprob=True``), written in place and returned.
    kept_logprob_out : Optional[torch.Tensor]
        Only with ``batch_invariant=True``: the same for the kept set's log-probability (it implies
        ``return_kept_logprob=True``).

    Returns
    -------
    samples: torch.Tensor
        Sampled categories, shape ``(batch_size,)``. Under ``batch_invariant=True`` with ``return_logprob`` and / or
        ``return_kept_logprob`` the tuple ``(samples[, logp][, kept_logp])``.

    Examples
    --------

    >>> import torch
    >>> import flashinfer
    >>> torch.manual_seed(42)
    >>> batch_size = 4
    >>> vocab_size = 5
    >>> top_p = 0.5
    >>> top_k = 3
    >>> logits = torch.rand(batch_size, vocab_size).to(0)
    >>> logits
    tensor([[ 1.9269,  1.4873,  0.9007, -2.1055, -0.7581],
            [ 1.0783,  0.8008,  1.6806,  0.3559, -0.6866],
            [-0.4934,  0.2415, -0.2316,  0.0418, -0.2516],
            [ 0.8599, -0.3097, -0.3957,  0.8034, -0.6216]], device='cuda:0')
    >>> samples = flashinfer.sampling.top_k_top_p_sampling_from_logits(logits, top_k, top_p)
    >>> samples
    tensor([0, 2, 1, 3], device='cuda:0', dtype=torch.int32
    >>> probs = torch.softmax(logits, dim=-1)
    >>> probs
    tensor([[0.4788, 0.3085, 0.1716, 0.0085, 0.0327],
        [0.2358, 0.1787, 0.4307, 0.1145, 0.0404],
        [0.1358, 0.2831, 0.1764, 0.2318, 0.1729],
        [0.3613, 0.1122, 0.1029, 0.3415, 0.0821]], device='cuda:0')
    >>> samples
    tensor([0, 2, 1, 3], device='cuda:0', dtype=torch.int32)

    Note
    ----
    This function expects float32 inputs, and the output is int32.

    See Also
    --------
    top_k_top_p_sampling_from_probs
    top_k_mask_logits
    top_p_sampling_from_probs
    """
    if batch_invariant:
        if check_nan:
            if torch.any(torch.isnan(logits)):
                raise ValueError("Input logits contains NaN.")
        from .batch_invariant.sampling.draw_support_api import (
            top_k_top_p_sampling_from_logits_batch_invariant,
        )

        return top_k_top_p_sampling_from_logits_batch_invariant(
            logits,
            top_k,
            top_p,
            indices,
            filter_apply_order,
            generator,
            seed,
            offset,
            temperature=temperature,
            return_logprob=return_logprob,
            return_kept_logprob=return_kept_logprob,
            out=out,
            logprob_out=logprob_out,
            kept_logprob_out=kept_logprob_out,
        )
    if (
        temperature is not None
        or return_logprob
        or return_kept_logprob
        or out is not None
        or logprob_out is not None
        or kept_logprob_out is not None
    ):
        raise ValueError(
            "temperature, return_logprob, return_kept_logprob and the out buffers are available under "
            "batch_invariant=True only (the operator's kernel takes none of them and allocates its output)"
        )
    if filter_apply_order == "top_k_first":
        if _top_k_first_fast_path_applicable(logits, top_k, indices, top_k_max):
            return _top_k_first_fast_path(
                logits,
                top_k,
                top_p,
                indices,
                top_k_max=top_k_max,
                from_logits=True,
                deterministic=deterministic,
                generator=generator,
                check_nan=check_nan,
                seed=seed,
                offset=offset,
            )
        masked_logits = top_k_mask_logits(logits, top_k)
        probs = torch.softmax(masked_logits, dim=-1)
        return top_p_sampling_from_probs(
            probs,
            top_p,
            indices,
            deterministic,
            check_nan=check_nan,
            generator=generator,
            seed=seed,
            offset=offset,
        )
    elif filter_apply_order == "joint":
        probs = torch.softmax(logits, dim=-1)
        if check_nan:
            if torch.any(torch.isnan(probs)):
                raise ValueError("Input probs contains NaN.")
        return get_sampling_module().top_k_top_p_sampling_from_probs(
            probs,
            indices,
            *_to_tensor_scalar_tuple(top_k),
            *_to_tensor_scalar_tuple(top_p),
            deterministic,
            generator,
            seed,
            offset,
        )
    else:
        raise ValueError(f"Invalid filter_apply_order: {filter_apply_order}")


@flashinfer_api(trace=top_k_top_p_sampling_trace)
def top_k_top_p_sampling_from_probs(
    probs: torch.Tensor,
    top_k: Union[torch.Tensor, int],
    top_p: Union[torch.Tensor, float],
    indices: Optional[torch.Tensor] = None,
    filter_apply_order: str = "top_k_first",
    deterministic: bool = True,
    generator: Optional[torch.Generator] = None,
    check_nan: bool = False,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    return_valid: bool = False,
    top_k_max: Optional[int] = None,
    *,
    batch_invariant: bool = False,
    out: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    r"""Fused GPU kernel for top-k and top-p sampling from probabilities.

    With ``batch_invariant=True`` the kept set is the batch-invariant class ``support.row.v1`` and the draw over
    it the class ``sample.icdf.v1`` (``flashinfer/batch_invariant/README.md``): the top-k cut then the top-p cut
    on the kept mass (``filter_apply_order="top_k_first"``) or both cuts on the whole row (``"joint"``), ties
    kept, one kernel either way; the token the inverse CDF over the canonical sum tree of the kept weights at the
    fp32 uniform of a request-keyed stream -- the row's key is ``(seed, offset)`` and the token is a function of
    the row's values, the two parameters, its seed and its offset alone, never of its slot in the batch, the batch
    size or the configuration. The receipt is
    ``flashinfer.batch_invariant.fingerprint("top_k_top_p_sampling_from_probs", N=, dtype=[, filter_apply_order=])``.

    this operator implements GPU-based rejection sampling without explicit sorting.
    Check the `blog post <https://flashinfer.ai/2025/03/10/sampling.html>`_ for more details.

    The multiple rounds of rejection sampling are implemented in a single CUDA kernel,
    which is more efficient than the naive implementation that launches a series of kernels.

    Parameters
    ----------
    probs: torch.Tensor
        Probabilities for sampling. When indices is not provided, shape should be ``(batch_size, num_classes)``
        and the i-th output will be sampled from the i-th row of probabilities. When indices is provided,
        shape should be ``(unique_batch_size, num_classes)`` where unique_batch_size is the number of unique
        probability distributions.
    top_k: Union[torch.Tensor, int]
        Either a scalar or a tensor of shape ``(batch_size,)``, or ``(unique_batch_size,)`` when indices is
        provided, representing the threshold for top-k sampling.
        If a scalar, the same threshold is used for all requests.
        If a tensor, each row of probs has its own threshold, and outputs that indices maps to the same row share it.
    top_p: Union[torch.Tensor, float]
        Either a scalar or a tensor of shape ``(batch_size,)``, or ``(unique_batch_size,)`` when indices is
        provided, representing the threshold for top-p sampling.
        If a scalar, the same threshold is used for all requests.
        If a tensor, each row of probs has its own threshold, and outputs that indices maps to the same row share it.
    indices: Optional[torch.Tensor]
        Optional indices tensor of shape ``(batch_size,)``, dtype ``torch.int32`` or ``torch.int64``
        that maps each output to a row in probs. The output tensor will have the same dtype as indices.
        For example, if indices[i] = j, then the i-th output will be sampled from probs[j].
        This allows reusing the same probability distribution for multiple outputs.
        If indices is not provided, the i-th output will be sampled from the i-th row of probs
        and output dtype defaults to ``torch.int32``.
    filter_apply_order: str
        The order of applying top-k and top-p sampling, should be either ``"top_k_first"`` or ``"joint"``.
        If ``"top_k_first"``, we first apply top-k filter, then apply top-p sampling on the top-k results.
        If ``"joint"``, we apply top-k and top-p filter simultaneously in each round. Default is ``"top_k_first"``.
    deterministic: bool
        Whether to use deterministic kernel implementation, default is ``True``.
    generator: Optional[torch.Generator]
        A random number generator for the operation.
    check_nan: bool
        Whether to check for NaNs in :attr:`probs`; the default is ``False``.
    seed: Optional[Union[int, torch.Tensor]]
        Random seed value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        The output row index also feeds the Philox subsequence: moving the same seed
        and offset to a different batch slot changes the RNG stream, so per-row seeds
        do not make sampling invariant to batch position.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. Common approaches include:
        - Incrementing offset by the number of random values consumed
        - Updating seed based on the number of calls to the operation
    offset: Optional[Union[int, torch.Tensor]]
        Random offset value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. The offset should be
        incremented based on the number of random values consumed by the operation.
    return_valid : bool
        When ``True``, the kernel returns an additional boolean mask
        indicating which rows had a valid (non-degenerate) distribution
        after the renormalization step.  Defaults to ``False``.
    top_k_max: Optional[int]
        Unchecked upper bound on a ``top_k`` tensor; keep it tight. Used only with
        ``"top_k_first"``, ``top_k_max <= 256`` and ``num_classes >= 65536``,
        where rows above it (including "no top-k" rows) sample with ``top_k = top_k_max``.
        Otherwise ignored. Default is ``None``.
    batch_invariant : bool
        ``False`` (default): the operator's kernel above, unchanged. ``True``: the batch-invariant classes (bf16 / f16 / fp32 probabilities or unnormalised weights ``>= 0``
        of shape ``(..., vocabulary)``; ``top_k`` / ``top_p`` scalars or tensors of one value or one per row, both orders; ``seed`` / ``offset`` one key per output row -- int64 / uint64
        tensors of length ``batch_size``, or a scalar, a length-one tensor or the pair reserved from ``generator``
        for a single row (a key shared by several rows raises ``ValueError``); SM100 / SM103 / SM107): the token is
        drawn from the kept set's renormalised distribution at the row's key, ``-1`` (and ``valid`` False) for a row whose kept
        weights do not sum to a positive finite number (nothing kept, no positive weight, a non-finite row; ``top_k <= 0``
        keeps nothing under the flag where the operator's kernel treats it as no filter -- the engines map their disabled
        sentinels to the vocabulary size (vLLM, Megatron-LM) or ``1 << 30`` (SGLang) before the call) or whose
        index lies outside the source rows. ``deterministic`` is ignored (the classes are deterministic by
        construction), and so is ``top_k_max`` (one kernel, no fast path). Anything the classes do not cover raises
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` instead of falling back.
    out : Optional[torch.Tensor]
        Only with ``batch_invariant=True``: a caller-owned buffer for ``samples`` -- int32 of shape ``(batch_size,)``
        (the kernel's own output), or int64 with int64 ``indices`` (filled by a cast from the kernel's int32 tokens,
        the dtype contract) -- written in place and returned, so no output is allocated (a Python-scalar filter is broadcast into a per-row tensor each call; per-row int32 / float32 tensors avoid it) (CUDA graphs on caller-owned
        buffers, a framework's persistent structures). Refused with ``ValueError``, never copied, when it does not fit.

    Returns
    -------
    Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        If ``return_valid`` is ``False`` (default), a 1-D ``samples``
        tensor of shape ``(batch_size,)``.  If ``return_valid`` is
        ``True``, ``(samples, valid)`` where ``valid`` is a boolean
        tensor of shape ``(batch_size,)`` indicating which rows had a
        valid distribution after renormalization.

    Examples
    --------

    >>> import torch
    >>> import flashinfer
    >>> torch.manual_seed(42)
    >>> batch_size = 4
    >>> vocab_size = 5
    >>> top_p = torch.full((batch_size,), 0.2).to(0)
    >>> top_k = torch.full((batch_size,), 2).to(0)
    >>> pre_norm_prob = torch.rand(batch_size, vocab_size).to(0)
    >>> norm_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    >>> norm_prob
    tensor([[0.2499, 0.2592, 0.1085, 0.2718, 0.1106],
            [0.2205, 0.0942, 0.2912, 0.3452, 0.0489],
            [0.2522, 0.1602, 0.2346, 0.1532, 0.2000],
            [0.1543, 0.3182, 0.2062, 0.0958, 0.2255]], device='cuda:0')
    >>> samples = flashinfer.sampling.top_k_top_p_sampling_from_probs(norm_prob, top_k, top_p)
    >>> samples
    tensor([3, 3, 0, 1], device='cuda:0', dtype=torch.int32)

    Note
    ----
    This function expects float32 inputs, and the output is int32.

    See Also
    --------
    top_k_sampling_from_probs
    top_p_sampling_from_probs
    top_k_renorm_probs
    top_p_renorm_probs
    top_k_mask_logits
    """
    if batch_invariant:
        if check_nan:
            if torch.any(torch.isnan(probs)):
                raise ValueError("Input probs contains NaN.")
        from .batch_invariant.sampling.draw_support_api import (
            top_k_top_p_sampling_from_probs_batch_invariant,
        )

        return top_k_top_p_sampling_from_probs_batch_invariant(
            probs,
            top_k,
            top_p,
            indices,
            filter_apply_order,
            generator,
            seed,
            offset,
            return_valid,
            out=out,
        )
    if out is not None:
        raise ValueError(
            "out is available under batch_invariant=True only (the operator's kernel allocates its output)"
        )
    if filter_apply_order == "top_k_first":
        if _top_k_first_fast_path_applicable(probs, top_k, indices, top_k_max):
            return _top_k_first_fast_path(
                probs,
                top_k,
                top_p,
                indices,
                top_k_max=top_k_max,
                from_logits=False,
                deterministic=deterministic,
                generator=generator,
                check_nan=check_nan,
                seed=seed,
                offset=offset,
                return_valid=return_valid,
            )
        renorm_probs = top_k_renorm_probs(probs, top_k)
        return top_p_sampling_from_probs(
            renorm_probs,
            top_p,
            indices,
            deterministic,
            check_nan=check_nan,
            generator=generator,
            seed=seed,
            offset=offset,
            return_valid=return_valid,
        )
    elif filter_apply_order == "joint":
        if check_nan:
            if torch.any(torch.isnan(probs)):
                raise ValueError("Input probs contains NaN.")
        return get_sampling_module().top_k_top_p_sampling_from_probs(
            probs,
            indices,
            *_to_tensor_scalar_tuple(top_k),
            *_to_tensor_scalar_tuple(top_p),
            deterministic,
            generator,
            seed,
            offset,
            return_valid,
        )
    else:
        raise ValueError(f"Invalid filter_apply_order: {filter_apply_order}")


@flashinfer_api(trace=top_p_renorm_probs_trace)
def top_p_renorm_probs(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float],
    is_deterministic: bool = False,
) -> torch.Tensor:
    r"""Fused GPU kernel for renormalizing probabilities by top-p thresholding.

    Uses AIR Top-P algorithm (radix-based) for efficient threshold finding.

    Parameters
    ----------
    probs: torch.Tensor
        Probabilities, shape ``(batch_size, num_classes)``.
    top_p: Union[torch.Tensor, float]
        Either a scalar or a tensor of shape ``(batch_size,)``, representing the top-p threshold for
        re-normalizing probabilities, should be in ``(0, 1)``.
        If a scalar, the same threshold is used for all requests.
        If a tensor, each request has its own threshold.
        We mask out the probabilities less than `threshold` where the cumulative sum
        of ``probs[probs >= threshold]`` is `top_p`, and renormalize the probabilities.
    is_deterministic: bool
        If True, use deterministic integer accumulation for reproducible results. This will affect performance.
        Default is False.

    Returns
    -------
    renorm_probs: torch.Tensor
        Renormalized probabilities, shape ``(batch_size, num_classes)``.

    Examples
    --------

    >>> import torch
    >>> import flashinfer
    >>> torch.manual_seed(42)
    >>> batch_size = 4
    >>> vocab_size = 5
    >>> top_p = 0.3
    >>> pre_norm_prob = torch.rand(batch_size, vocab_size).to(0)
    >>> prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    >>> prob
    tensor([[0.2499, 0.2592, 0.1085, 0.2718, 0.1106],
            [0.2205, 0.0942, 0.2912, 0.3452, 0.0489],
            [0.2522, 0.1602, 0.2346, 0.1532, 0.2000],
            [0.1543, 0.3182, 0.2062, 0.0958, 0.2255]], device='cuda:0')
    >>> renormed_probs = flashinfer.sampling.top_p_renorm_probs(prob, top_p)
    >>> renormed_probs
    tensor([[0.0000, 0.4882, 0.0000, 0.5118, 0.0000],
            [0.0000, 0.0000, 0.0000, 1.0000, 0.0000],
            [0.5181, 0.0000, 0.4819, 0.0000, 0.0000],
            [0.0000, 1.0000, 0.0000, 0.0000, 0.0000]], device='cuda:0')

    Note
    ----
    This combination of ``top_p_renorm_probs`` and ``sampling_from_probs`` should be equivalent to
    ``top_p_sampling_from_probs``.

    On compute capability 10.3 (B300 / GB300), float32 ``probs`` with a per-row float32 ``top_p``
    tensor and ``is_deterministic=False`` are served by a single-launch thread-block-cluster
    kernel for the ``(batch_size, vocab_size)`` rows listed in
    ``top_p_renorm_probs_specialized_workloads.json``. It applies the same rule with 64-bit
    fixed-point masses: each entry is a whole number of units of ``2**-q`` of the row's scale,
    exact for entries of at least ``2**-35`` of the row's mass and rounded to the nearest unit
    below that, so the masses lie within ``V / 2`` units of the exact ones (``V`` is
    ``vocab_size``; below ``2**-41`` of the row's mass for ``V <= 2**18``). The kept set is what
    exact arithmetic keeps unless a prefix mass lies within that bound of the target; AIR's
    float32 sums may keep different entries where a prefix mass lies within float32 rounding of
    the target. A NaN entry is never kept. Every other call takes the AIR top-p kernels;
    ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` (read on every call) forces them.

    See Also
    --------
    top_p_sampling_from_probs
    sampling_from_probs
    top_k_renorm_probs
    """
    specialized = _top_p_renorm_probs_specialized(probs, top_p, is_deterministic)
    if specialized is not None:
        return specialized
    batch_size = probs.size(0)
    vocab_size = probs.size(1)
    # Workspace size for AIR Top-P radix algorithm.
    # Must match GetAirTopPRenormWorkspaceSize in air_top_p.cuh.
    align256 = lambda x: ((x + 255) // 256) * 256
    counter_size = 384  # sizeof(Counter<float>) with alignas(128) members
    # buf_len = alignTo(vocab_size / (ratio * 8), 256), ratio = 4 for float32
    buf_len = max(align256(vocab_size // 32), 256)
    hist_entry_size = 8 if is_deterministic else 4  # uint64 vs float
    ws_size = (
        align256(counter_size * batch_size)  # counters
        + align256(hist_entry_size * 2048 * batch_size)  # histogram
        + align256(4 * 2048 * batch_size)  # countHistogram
        + align256(4 * buf_len * batch_size)  # buf1
        + align256(4 * buf_len * batch_size)  # buf2
    )
    workspace = torch.empty(ws_size, dtype=torch.uint8, device=probs.device)
    return get_sampling_module().top_p_renorm_probs(
        probs, *_to_tensor_scalar_tuple(top_p), is_deterministic, workspace
    )


top_p_renorm_prob = top_p_renorm_probs


@flashinfer_api(trace=top_k_renorm_probs_trace)
def top_k_renorm_probs(
    probs: torch.Tensor,
    top_k: Union[torch.Tensor, int],
    is_deterministic: bool = False,
) -> torch.Tensor:
    r"""Fused GPU kernel for renormalizing probabilities by top-k thresholding.

    Parameters
    ----------
    probs: torch.Tensor
        Probabilities, shape ``(batch_size, num_classes)``.
        Supported dtypes: ``float32``, ``float16``, ``bfloat16``.
    top_k: Union[torch.Tensor, int]
        Either a scalar or a tensor of shape ``(batch_size,)``, representing the top-k threshold for
        re-normalizing probabilities, should be in ``(0, num_classes)``.
        If a scalar, the same threshold is used for all requests.
        If a tensor, each request has its own threshold.
        We keep the top-k probabilities, set the rest to zero, and renormalize the probabilities.
    is_deterministic: bool
        If True, accumulate the renormalization sum with order-independent
        fixed-point integer atomics so results are bitwise reproducible across
        invocations (the default float accumulation depends on CTA arrival
        order). Useful when replicas (e.g. tensor-parallel ranks) must compute
        identical outputs from identical inputs. Slightly affects performance.
        Default is False.

    Returns
    -------
    renorm_probs: torch.Tensor
        Renormalized probabilities, shape ``(batch_size, num_classes)``.
        Same dtype as input ``probs``.

    Examples
    --------

    >>> import torch
    >>> import flashinfer
    >>> torch.manual_seed(42)
    >>> batch_size = 4
    >>> vocab_size = 5
    >>> top_k = 3
    >>> pre_norm_prob = torch.rand(batch_size, vocab_size).to(0)
    >>> prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    >>> prob
    tensor([[0.2499, 0.2592, 0.1085, 0.2718, 0.1106],
            [0.2205, 0.0942, 0.2912, 0.3452, 0.0489],
            [0.2522, 0.1602, 0.2346, 0.1532, 0.2000],
            [0.1543, 0.3182, 0.2062, 0.0958, 0.2255]], device='cuda:0')
    >>> renormed_probs = flashinfer.sampling.top_k_renorm_probs(prob, top_k)
    >>> renormed_probs
    tensor([[0.3201, 0.3319, 0.0000, 0.3480, 0.0000],
            [0.2573, 0.0000, 0.3398, 0.4028, 0.0000],
            [0.3672, 0.0000, 0.3416, 0.0000, 0.2912],
            [0.0000, 0.4243, 0.2750, 0.0000, 0.3007]], device='cuda:0')

    Note
    ----
    This combination of ``top_k_renorm_probs`` and ``sampling_from_probs`` should be equivalent to
    ``top_k_sampling_from_probs``.

    See Also
    --------
    top_k_sampling_from_probs
    sampling_from_probs
    top_p_renorm_probs
    top_k : General-purpose top-k selection (returns indices and values)
    """
    row_states_buffer = _get_row_states_buffer(
        "top_k_renorm_probs_row_states", probs.device
    )

    return get_sampling_module().top_k_renorm_probs(
        probs,
        *_to_tensor_scalar_tuple(top_k),
        row_states_buffer,
        is_deterministic=is_deterministic,
    )


top_k_renorm_prob = top_k_renorm_probs


@flashinfer_api(trace=top_k_mask_logits_trace)
def top_k_mask_logits(
    logits: torch.Tensor, top_k: Union[torch.Tensor, int]
) -> torch.Tensor:
    r"""Fused GPU kernel for masking logits by top-k thresholding.

    Parameters
    ----------
    logits: torch.Tensor
        Logits before softmax, shape ``(batch_size, num_classes)``.
        Supported dtypes: ``float32``, ``float16``, ``bfloat16``.
    top_k: Union[torch.Tensor, int]
        Either a scalar or a tensor of shape ``(batch_size,)``, representing the top-k threshold for
        masking logits, should be in ``(0, num_classes)``.
        If a scalar, the same threshold is used for all requests.
        If a tensor, each request has its own threshold.
        We keep the top-k logits, set the rest to negative infinity.

    Returns
    -------
    masked_logits: torch.Tensor
        Masked logits, shape ``(batch_size, num_classes)``.
        Same dtype as input ``logits``.

    Examples
    --------

    >>> import torch
    >>> import flashinfer
    >>> torch.manual_seed(42)
    >>> batch_size = 4
    >>> vocab_size = 5
    >>> top_k = 3
    >>> logits = torch.randn(batch_size, vocab_size).to(0)
    >>> logits
    tensor([[ 1.9269,  1.4873,  0.9007, -2.1055, -0.7581],
            [ 1.0783,  0.8008,  1.6806,  0.3559, -0.6866],
            [-0.4934,  0.2415, -0.2316,  0.0418, -0.2516],
            [ 0.8599, -0.3097, -0.3957,  0.8034, -0.6216]], device='cuda:0')
    >>> masked_logits = flashinfer.sampling.top_k_mask_logits(logits, top_k)
    >>> masked_logits
    tensor([[ 1.9269,  1.4873,  0.9007,    -inf,    -inf],
            [ 1.0783,  0.8008,  1.6806,    -inf,    -inf],
            [   -inf,  0.2415, -0.2316,  0.0418,    -inf],
            [ 0.8599, -0.3097,    -inf,  0.8034,    -inf]], device='cuda:0')

    Note
    ----
    The combination of ``top_k_mask_logits`` and ``softmax`` should be equivalent to ``top_k_renorm_probs``.

    See Also
    --------
    top_k_renorm_probs
    top_k : General-purpose top-k selection (returns indices and values)
    """
    row_states_buffer = _get_row_states_buffer(
        "top_k_mask_logits_row_states", logits.device
    )

    return get_sampling_module().top_k_mask_logits(
        logits, *_to_tensor_scalar_tuple(top_k), row_states_buffer
    )


@flashinfer_api(trace=chain_speculative_sampling_trace)
def chain_speculative_sampling(
    draft_probs,
    draft_token_ids,
    target_probs,
    maybe_output_accepted_token_num: Optional[torch.Tensor] = None,
    maybe_output_emitted_draft_token_num: Optional[torch.Tensor] = None,
    deterministic: bool = True,
    generator: Optional[torch.Generator] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Fused-GPU kernel for speculative sampling for sequence generation (proposed in
    paper `Accelerating Large Language Model Decoding with Speculative Sampling <https://arxiv.org/pdf/2302.01318>`_),
    where the draft model generates a sequence (chain) of tokens for each request.

    Parameters
    ----------
    draft_probs: torch.Tensor
        The probability over vocabulary generated by draft model.
        Shape: ``(batch_size, num_speculate_tokens, vocab_size)``
    draft_token_ids: torch.Tensor
        The draft model's generated token indices.
        Shape: ``(batch_size, num_speculate_tokens)``
    target_probs: torch.Tensor
        The probability over vocabulary generated by target model.
        Compared to input :attr:`draft_probs`, the target model's probability has an additional
        slot at the end because the target model will generate one more token than the draft model.
        Shape: ``(batch_size, num_speculate_tokens + 1, vocab_size)``
    maybe_output_accepted_token_num: Optional[torch.Tensor]
        The number of tokens that can be accepted if each token is considered independently for each request.
        This metric does not consider the fact that rejection sampling will stop at the first token that does not
        satisfy the probability requirement r < p/q.
        It only evaluates the alignment of draft model and target model.
        Shape: ``(batch_size)``
        If specified, the number of accepted token number will be added to this tensor inplace. Default is ``None``.
    maybe_output_emitted_draft_token_num: Optional[torch.Tensor]
        The number of draft tokens that are finally emitted for each request. Does not include
        the bonus token. (Thus the total number of tokens sampled for a given request is
        output_emitted_draft_token_num + 1).
        Shape: ``(batch_size)``
        If specified, the number of emitted token number will be added to this tensor inplace. Default is ``None``.
    deterministic: bool
        Whether to use deterministic kernel implementation, default is ``True``.
    generator: Optional[torch.Generator]
        A random number generator for the operation.
    seed: Optional[Union[int, torch.Tensor]]
        Random seed value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        The output row index also feeds the Philox subsequence: moving the same seed
        and offset to a different batch slot changes the RNG stream, so per-row seeds
        do not make sampling invariant to batch position.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. Common approaches include:
        - Incrementing offset by the number of random values consumed
        - Updating seed based on the number of calls to the operation
    offset: Optional[Union[int, torch.Tensor]]
        Random offset value for the sampling operation. Can be either an integer or a torch.Tensor.
        When provided as a torch.Tensor, it must be int64 or uint64 dtype and 1D.
        A length-one tensor broadcasts to all output rows; otherwise, its length
        must equal the number of output rows, with one value per output row rather
        than per input distribution row.
        Using torch.Tensor is required for CUDA graph compatibility.

        Warning: If you provide seed and offset explicitly, you are responsible for updating
        their values between calls to ensure different random samples. The offset should be
        incremented based on the number of random values consumed by the operation.

    Returns
    -------
    output_token_ids: torch.Tensor
        The output token indices verified by the target model, rejected samples are
        padded with ``-1``.
        Compared to input :attr:`draft_token_ids`, the output tensor has an additional
        token index at the end for the final token, if all previous tokens are accepted,
        another "bonus" token will be sampled from the target model's probability.
        Shape: (batch_size, num_speculate_tokens + 1)
    output_accepted_token_num: torch.Tensor
        The number of tokens that can be accepted if each token is considered independently for each request.
        This metric does not consider the fact that rejection sampling will stop at the first token that does not
        satisfy the probability requirement r < p/q.
        It only evaluates the alignment of draft model and target model.
        Shape: ``(batch_size)``
    output_emitted_draft_token_num: torch.Tensor
        The number of draft tokens that are finally emitted for each request. Does not include
        the bonus token. (Thus the total number of tokens sampled for a given request is
        output_emitted_draft_token_num + 1).
        Shape: ``(batch_size)``

    Examples
    --------

    >>> import torch
    >>> import flashinfer
    >>> torch.manual_seed(42)
    >>> batch_size = 1
    >>> num_speculate_tokens = 2
    >>> vocab_size = 4
    >>> draft_probs = torch.tensor([[[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.1]]]).to(0)
    >>> # token 2 was sampled from draft model for the first token, and
    >>> # token 1 was sampled from draft model for the second token
    >>> draft_token_ids = torch.tensor([[2, 1]], dtype=torch.int32).to(0)
    >>> target_probs = torch.tensor([[[0.0, 0.1, 0.6, 0.3], [1.0, 0.0, 0.0, 0.0], [0.7, 0.1, 0.1, 0.1]]]).to(0)
    >>> output_token_ids, output_accepted_token_num, output_emitted_draft_token_num =\
    ...     flashinfer.sampling.chain_speculative_sampling(
    ...         draft_probs, draft_token_ids, target_probs)
    >>> # the first token is accepted, the second token is rejected and sampled from the difference
    >>> # between the target model and the draft model, the third token is padded with -1
    >>> output_token_ids
    tensor([[ 2,  0, -1]], device='cuda:0', dtype=torch.int32)
    >>> output_accepted_token_num
    tensor([1], device='cuda:0')
    >>> output_emitted_draft_token_num
    tensor([1], device='cuda:0')
    """
    b = draft_probs.size(0)
    dev = draft_probs.device
    if maybe_output_accepted_token_num is None:
        output_accepted_token_num = torch.zeros(b, dtype=torch.int32, device=dev)
    else:
        output_accepted_token_num = maybe_output_accepted_token_num
    if maybe_output_emitted_draft_token_num is None:
        output_emitted_draft_token_num = torch.zeros(b, dtype=torch.int32, device=dev)
    else:
        output_emitted_draft_token_num = maybe_output_emitted_draft_token_num
    output_token_ids = get_sampling_module().chain_speculative_sampling(
        draft_probs,
        draft_token_ids,
        target_probs,
        output_accepted_token_num,
        output_emitted_draft_token_num,
        deterministic,
        generator,
        seed,
        offset,
    )
    return output_token_ids, output_accepted_token_num, output_emitted_draft_token_num


@supported_compute_capability([90, 100, 103])
def _check_softcap_sampling_from_logits(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    seed: Union[int, torch.Tensor],
    softcap: float,
    out: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> bool:
    """Common check of :func:`softcap_sampling_from_logits`: the compute capability gate
    (this decorator) and the argument checks of the kernels, imported on first use."""
    from .cute_dsl.softcap_sampling.checks import check_softcap_sampling_from_logits

    return check_softcap_sampling_from_logits(logits, temperature, seed, softcap, out)


@backend_requirement({}, common_check=_check_softcap_sampling_from_logits)
@flashinfer_api(trace=softcap_sampling_from_logits_trace)
def softcap_sampling_from_logits(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    seed: Union[int, torch.Tensor],
    softcap: float,
    *,
    out: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Fused final-logit softcap, softmax statistics and Gumbel-max sampling of every row.

    Built for diffusion-LM decoding (e.g. DiffusionGemma), which samples every canvas position
    of every request each step and feeds the probabilities into a self-conditioning matmul.
    For each row ``r`` of ``logits`` (``R`` rows, ``V`` columns), with
    ``t = temperature[r // (R // temperature.numel())]``, ``inv = 1 / max(t, 1e-10)`` and all
    math in FP32:

    1. ``x = tanh(logits[r] / softcap) * softcap``.
    2. ``argmax[r]``: the argmax of ``x``; ties go to the lowest index.
    3. ``probs[r] = bf16(softmax(x * inv))``, rounded to BF16 once.
    4. ``entropy[r]``: the entropy (in nats) of ``softmax(x * inv)``.
    5. ``sample[r] = argmax(x * inv + g)``: a Gumbel-max draw from ``softmax(x * inv)``; ties
       go to the lowest index, and for ``t == 0`` the noise is off, so
       ``sample[r] == argmax[r]``.

    ``inv`` is ``1 / t`` for every ``t >= 1e-10``; below that (including ``t == 0``, greedy)
    all three outputs use ``t = 1e-10``, i.e. the limit distribution over the maxima of ``x``.

    The Gumbel noise is ``g = -log(-log(max(u, 1e-20)))``, where ``u`` comes from
    Philox4x32-10 with key ``(seed, 0)``. One Philox call serves four consecutive columns:
    column ``c`` of row ``r`` uses output word ``(r * V + c) & 3`` of the call at counter
    ``((r * V + c) >> 2, 0, 0, 0)`` (low word first). Each word is turned into a uniform the
    way Triton's ``tl.uint_to_uniform_float`` does it. The stream is
    ``tl.philox(seed, (r * V + c) >> 2, 0, 0, 0)``, so a Triton kernel draws the same samples.

    There is no top-k / top-p filtering and no fallback: the API runs CuTe-DSL kernels for
    compute capability 9.0, 10.0 and 10.3 and raises on any call they cannot serve. Callers
    keep their own sampler for those.

    Parameters
    ----------
    logits : torch.Tensor
        BF16 ``[R, 262144]`` (the Gemma vocabulary), contiguous and 16-byte aligned, on a
        compute capability 9.0, 10.0 or 10.3 device (H100 / H200, B200, B300), with
        ``R <= 65535``.
    temperature : torch.Tensor
        Contiguous FP32 ``[N]`` with ``N`` dividing ``R``: rows ``[i * R / N, (i + 1) * R / N)``
        use ``temperature[i]`` (``N = R`` gives one temperature per row). Values must be finite
        and non-negative.
    seed : Union[int, torch.Tensor]
        Philox key: an ``int`` in ``[0, 2**32)``, or a contiguous 1-D int64 tensor on the
        logits' device whose element 0 is read on the device (its low 32 bits are the key),
        which makes a CUDA-graph replay draw fresh noise after the tensor is updated in place.
    softcap : float
        The softcap, in ``[2**-16, 64]`` (Gemma uses 30).
    out : Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
        Preallocated contiguous ``(argmax int64 [R], sample int64 [R], entropy float32 [R],
        probs bfloat16 [R, V])`` on the logits' device, ``probs`` 16-byte aligned, overlapping
        neither each other nor the inputs. Allocated when ``None``.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ``(argmax, sample, entropy, probs)``.

    Raises
    ------
    BackendSupportedError
        On a device other than compute capability 9.0, 10.0 or 10.3.
    ValueError
        On arguments outside the ones above.
    RuntimeError
        Without the ``nvidia-cutlass-dsl`` package, or when the kernels are not compiled yet
        and the stream is capturing a CUDA graph. An int seed and a tensor seed use different
        kernels, so before capturing, make one eager call with at least one row on each device,
        with the seed form the capture will use (an int64 tensor seed if the graph takes one).

    Notes
    -----
    The kernels use fast-math (``tanh.approx``, ``ex2.approx``, ``lg2.approx``) and
    fixed-order reductions: their results are bitwise reproducible for the same inputs, row
    count and device. Against an FP32 evaluation they agree to within two BF16 ulps per
    probability (probabilities below ``2**-126`` flush to zero), about 5e-4 in entropy, and on
    ``argmax`` / ``sample`` except at FP32 near-ties.

    Results are not batch invariant: whether a row is reduced by a cooperative row group or
    by a helper CTA depends on ``R`` and the SM count, so the same row can round differently
    in batches of different sizes.

    Launches run on the current CUDA stream without host synchronization and may be captured
    in a CUDA graph. The main kernel is a cooperative launch of one 1024-thread CTA per SM (up
    to ``8 * floor(#SMs / 8)`` CTAs) and exchanges row partials through a small workspace that
    every launch leaves zeroed. Eager calls on one stream are ordered and share that stream's
    workspace. Each call captured in a CUDA graph gets its own workspace from the graph's
    memory pool, zeroed by a captured memset on every replay, so graphs captured on one stream
    may be replayed in any order, or concurrently on different streams.

    ``skip_check=True`` skips both the argument checks and the compute capability gate. The
    caller must then guarantee a supported device and arguments the checks would accept. See
    ``flashinfer/cute_dsl/softcap_sampling/README.md``.
    """
    from .cute_dsl.softcap_sampling import launch

    rows, vocab = logits.shape
    if out is None:
        dev = logits.device
        out = (
            torch.empty(rows, dtype=torch.int64, device=dev),
            torch.empty(rows, dtype=torch.int64, device=dev),
            torch.empty(rows, dtype=torch.float32, device=dev),
            torch.empty(rows, vocab, dtype=torch.bfloat16, device=dev),
        )
    if rows:
        launch.run(logits, temperature, seed, float(softcap), *out)
    return tuple(out)
