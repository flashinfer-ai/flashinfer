"""CUDA attention on tensors owned by an external PyTorch device backend."""

from dataclasses import dataclass
from functools import wraps
from typing import Callable

import torch
import tvm_ffi


@dataclass(frozen=True)
class _DeviceRuntime:
    get_device_properties: Callable
    get_raw_stream: Callable
    to_dlpack: Callable


_runtimes: dict[str, _DeviceRuntime] = {}


def register_external_cuda_device(
    device_type: str,
    *,
    get_device_properties: Callable,
    get_raw_stream: Callable,
    to_dlpack: Callable,
) -> None:
    """Register a PrivateUse1 backend that owns real NVIDIA CUDA allocations.

    Register before creating an attention wrapper. The callbacks take a
    `torch.device` for properties and the current stream, or a tensor for
    DLPack export. The capsule must describe a CUDA view of the same storage
    and keep the storage live while the view exists. The caller orders
    asynchronous work and keeps the backing tensors live through graph replay.

    The standard FA2 ragged and paged attention wrappers and custom FA2
    ragged prefill variants use this registration.
    """
    if (
        device_type in ("cpu", "cuda", "meta")
        or device_type != torch._C._get_privateuse1_backend_name()
    ):
        raise ValueError(
            "An external CUDA device must be a registered PrivateUse1 backend"
        )
    runtime = _DeviceRuntime(get_device_properties, get_raw_stream, to_dlpack)
    if _runtimes.setdefault(device_type, runtime) != runtime:
        raise ValueError(f"An external CUDA runtime already exists for {device_type!r}")


def get_external_cuda_runtime(device: torch.device):
    if isinstance(device, torch.device):
        return _runtimes.get(device.type)
    return None


def resolve_attention_backend(
    device: torch.device,
    backend: str,
    *,
    custom_jit: bool,
    batch_invariant: bool,
    allow_custom_jit: bool = False,
) -> tuple[str, str | None]:
    if get_external_cuda_runtime(device) is None:
        return backend, None
    if backend not in ("auto", "fa2") or batch_invariant:
        raise ValueError("An external CUDA device requires the FA2 attention backend")
    if custom_jit and not allow_custom_jit:
        raise ValueError(
            "Custom JIT on an external CUDA device is supported only for ragged FA2 prefill"
        )
    return "fa2", device.type


def bind_external_cuda_ffi(function, device_type):
    """Bind an FFI function to an opt-in runtime at module construction."""
    if function is None or device_type is None:
        return function
    runtime = _runtimes[device_type]

    @wraps(function)
    def call(*args):
        device = None
        converted = []
        for arg in args:
            if isinstance(arg, torch.Tensor) and arg.device.type != "cpu":
                if arg.device.type != device_type or (
                    device is not None and device != arg.device
                ):
                    raise ValueError(
                        "External CUDA attention tensors must be on the same device"
                    )
                device = arg.device
                arg = tvm_ffi.from_dlpack(runtime.to_dlpack(arg))
            converted.append(arg)
        if device is None:
            return function(*args)
        ffi_device = tvm_ffi.device(f"cuda:{device.index}")
        with tvm_ffi.use_raw_stream(ffi_device, runtime.get_raw_stream(device)):
            return function(*converted)

    return call
