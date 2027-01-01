"""
Copyright (c) 2023 by FlashInfer team.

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

import contextlib
import contextvars
import os
import logging
import functools
import math
from ctypes import byref
from enum import Enum
from functools import lru_cache
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.version
import pynvml
from torch.torch_version import TorchVersion
from torch.torch_version import __version__ as torch_version
import inspect

from .api_logging import (
    experimental_auto_backends_allowed,
    warn_experimental_backend_once,
)
from .jit.spdlog import gen_spdlog_module

logger = logging.getLogger(__name__)
_get_current_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)


class PosEncodingMode(Enum):
    NONE = 0
    ROPE_LLAMA = 1
    ALIBI = 2


class MaskMode(Enum):
    NON_CAUSAL = 0
    CAUSAL = 1
    CUSTOM = 2
    MULTIITEMSCORING = 3


class TensorLayout(Enum):
    NHD = 0
    HND = 1


log2e = 1.44269504088896340736
ln2 = 0.6931471805599453094

# Bases the attention wrappers can return the LSE in. FlashInfer's kernels fold
# log2(e) into the softmax scale and emit base-2 LSE ("log2"); "ln" is the
# natural-log form (torch.logsumexp), what merge kernels written with expf take.
LSE_BASES = ("log2", "ln")


def check_lse_base(lse_base: str) -> None:
    if lse_base not in LSE_BASES:
        raise ValueError(f"lse_base must be one of {LSE_BASES}, got {lse_base!r}")


# Layouts the LSE can be returned in: "NH" = [total_tokens, num_qo_heads] (default,
# what the kernels write), "HN" = [num_qo_heads, total_tokens], contiguous.
LSE_LAYOUTS = ("NH", "HN")


def check_lse_layout(lse_layout: str) -> None:
    if lse_layout not in LSE_LAYOUTS:
        raise ValueError(f"lse_layout must be one of {LSE_LAYOUTS}, got {lse_layout!r}")


def check_has_sinks_undeclared(has_sinks: Optional[bool]) -> None:
    """``plan(has_sinks=)`` is a declaration of the batch-invariant attention; the other backends that support sinks take
    them per ``run()``."""
    if has_sinks is not None:
        raise ValueError(
            f"has_sinks={has_sinks} is only supported with batch_invariant=True; "
            "without it, leave has_sinks unset; sinks are passed at run(), on the backends that support them."
        )


class GPUArchitectureError(Exception):
    """Custom exception for GPU architecture-related errors."""

    pass


class LibraryError(Exception):
    """Custom exception for library-related errors."""

    pass


class BackendSupportedError(Exception):
    """Custom exception for backend-related errors."""

    pass


def _expand_5d(x: torch.Tensor, kv_layout: str) -> torch.Tensor:
    if x.ndim not in [4, 5]:
        raise ValueError("x must be 4D or 5D")
    if x.ndim == 4:
        # page_size == 1
        if kv_layout == "NHD":
            # (num_pages, 2, num_heads, head_dim) -> (num_pages, 2, page_size=1, num_heads, head_dim)
            # expand to 5D on the 3nd last dimension
            return x.unsqueeze(-3)
        elif kv_layout == "HND":
            # (num_pages, 2, num_heads, head_dim) -> (num_pages, 2, num_heads, page_size=1, head_dim)
            # expand to 5D on the 2nd last dimension
            return x.unsqueeze(-2)
        else:
            raise KeyError("Invalid kv_layout {}".format(kv_layout))
    return x


def _expand_4d(x: torch.Tensor, kv_layout: str) -> torch.Tensor:
    if x.ndim not in [3, 4]:
        raise ValueError("x must be 3D or 4D")
    if x.ndim == 3:
        # page_size == 1
        if kv_layout == "NHD":
            # (num_pages, num_heads, head_dim) -> (num_pages, page_size=1, num_heads, head_dim)
            # expand to 4D on the 3nd last dimension
            return x.unsqueeze(-3)
        elif kv_layout == "HND":
            # (num_pages, num_heads, head_dim) -> (num_pages, num_heads, page_size=1, head_dim)
            # expand to 5D on the 2nd last dimension
            return x.unsqueeze(-2)
        else:
            raise KeyError("Invalid kv_layout {}".format(kv_layout))
    return x


def next_positive_power_of_2(x: int) -> int:
    if x < 1:
        return 1

    # Following code is equivalent to 1 << (x - 1).bit_length()
    # But this impl does not contain bit_length() so can be used by torch compile.
    # It can correctly handle 64bit number which should be enough for now.
    n = x - 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n |= n >> 32
    return n + 1


def last_positive_power_of_2(x: int) -> int:
    """Return the largest power of 2 that is ``<= x``.

    If *x* is itself a power of 2, returns *x*.
    """
    n = next_positive_power_of_2(x)
    if n == x:
        return n

    return n // 2


def calculate_tile_tokens_dim(
    num_tokens: int, num_experts: int, top_k: int, max_tile_tokens_dim: int = 128
) -> int:
    # Factor to account for the imbalance of the experts.
    # factor equals to the
    # max_real_num_tokens_per_expert / perfect_num_tokens_per_expert
    # - 1.0 means perfect expert distribution.
    # - > 1.0 means some experts have more
    #     tokens than the perfect distribution.
    # - < 1.0 does not make sense.
    imbalance_factor = 1.3
    # Calculate the number of tokens per expert
    # assuming perfect distribution.
    num_tokens_per_expert = (num_tokens * top_k) // num_experts
    # Apply the imbalance factor.
    num_tokens_per_expert = int(num_tokens_per_expert * imbalance_factor)
    # And pad the number to the next power of 2.
    tile_tokens_dim = next_positive_power_of_2(num_tokens_per_expert)
    # Cap to 8-max_tile_tokens_dim tokens per CTA tile
    # as it's the range supported by the kernel.
    tile_tokens_dim = min(max(tile_tokens_dim, 8), max_tile_tokens_dim)
    return tile_tokens_dim


def _check_pos_encoding_mode(pos_encoding_mode: str) -> None:
    if not hasattr(PosEncodingMode, pos_encoding_mode):
        raise KeyError("Invalid pos_encoding_mode {}".format(pos_encoding_mode))


def _check_kv_layout(kv_layout: str) -> None:
    if not hasattr(TensorLayout, kv_layout):
        raise KeyError("Invalid kv_layout {}".format(kv_layout))


def _check_head_dim(head_dim_qk: int, head_dim_vo: int, backend: str) -> None:
    """Validate the FA2 prefill head-dimension safety requirements."""
    if head_dim_qk <= 0 or head_dim_vo <= 0:
        raise ValueError(
            "head_dim_qk and head_dim_vo must be positive, got "
            "head_dim_qk={}, head_dim_vo={}.".format(head_dim_qk, head_dim_vo)
        )
    if backend != "fa2":  # only FA2 silently corrupts for non-64-multiple head dims
        return
    if head_dim_qk % 64 != 0 or head_dim_vo % 64 != 0:
        raise ValueError(
            "head_dim_qk and head_dim_vo must be positive multiples of 64, got "
            "head_dim_qk={}, head_dim_vo={}. The FA2 prefill kernels only "
            "safely handle head dims divisible by 64; other dims lead to "
            "out-of-bounds accesses or silently wrong results.".format(
                head_dim_qk, head_dim_vo
            )
        )
    # KernelTraits tiles the output in chunks of at most 256 dims, and a chunk
    # must divide head_dim_vo; other sizes fail to compile.
    if head_dim_vo > 256 and head_dim_vo % 256 != 0:
        raise ValueError(
            "head_dim_vo above 256 must be a multiple of 256, got "
            "head_dim_vo={}. The FA2 prefill kernels split the output into "
            "tiles of at most 256 dims, which must divide head_dim_vo.".format(
                head_dim_vo
            )
        )


def is_float8(x: torch.Tensor) -> bool:
    return x.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]


def get_indptr(x: torch.Tensor) -> torch.Tensor:
    x = x.to(torch.int64)
    ret = torch.zeros(x.shape[0] + 1, dtype=x.dtype, device=x.device)
    ret[1:] = x.cumsum(0)
    return ret


def _unpack_paged_kv_cache(
    paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    kv_layout: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(paged_kv_cache, tuple):
        paged_k_cache, paged_v_cache = paged_kv_cache
        return (
            _expand_4d(paged_k_cache, kv_layout),
            _expand_4d(paged_v_cache, kv_layout),
        )
    elif torch.is_tensor(paged_kv_cache):
        # NOTE(Zihao): split on the second dimension
        paged_kv_cache = _expand_5d(paged_kv_cache, kv_layout)
        paged_k_cache, paged_v_cache = paged_kv_cache.unbind(dim=1)
        return paged_k_cache, paged_v_cache
    else:
        raise KeyError(
            "Unrecognized paged_kv_cache type {}, expect a single tensor or a tuple of tensor.".format(
                type(paged_kv_cache)
            )
        )


def get_alibi_slopes(
    n_heads: int, device: Optional[torch.device] = None
) -> torch.Tensor:
    n = 2 ** math.floor(math.log2(n_heads))
    m_0 = 2.0 ** (-8.0 / n)
    m = torch.pow(m_0, torch.arange(1, 1 + n, device=device))
    if n < n_heads:
        m_hat_0 = 2.0 ** (-4.0 / n)
        m_hat = torch.pow(
            m_hat_0, torch.arange(1, 1 + 2 * (n_heads - n), 2, device=device)
        )
        m = torch.cat([m, m_hat])
    return m.float()


SINGLE_KERNEL_TMP_SIZE = 32 * 1024 * 1024

_cache_buf: Dict[Tuple[str, torch.device], torch.Tensor] = {}
_cache_buf_retired: List[torch.Tensor] = []
_cache_buf_views: Dict[Tuple[str, torch.device], tuple] = {}


def _get_cache_buf(
    name: str, num_bytes: int, device: torch.device, zero_init: bool = False
) -> torch.Tensor:
    """Return the process-wide ``name`` scratch buffer, grown to ``num_bytes``."""
    key = (name, device)
    buf = _cache_buf.get(key)
    if buf is None or buf.size(0) < num_bytes:
        if buf is not None:
            _cache_buf_retired.append(buf)
        if zero_init:
            buf = torch.zeros(num_bytes, dtype=torch.uint8, device=device)
        else:
            buf = torch.empty(num_bytes, dtype=torch.uint8, device=device)
        _cache_buf[key] = buf
    return buf


def _get_cache_buf_view(
    name: str, shape: Sequence[int], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Return the ``name`` scratch buffer viewed as a ``dtype`` tensor of ``shape``.

    The view is reused while the buffer and the request are unchanged: building
    it takes several microseconds of host time, which adds up on per-layer paths.
    """
    key = (name, device)
    buf, request, view = _cache_buf_views.get(key, (None, None, None))
    if buf is None or buf is not _cache_buf.get(key) or request != (shape, dtype):
        num_bytes = math.prod(shape) * dtype.itemsize
        buf = _get_cache_buf(name, num_bytes, device)
        view = buf[:num_bytes].view(dtype).view(shape)
        _cache_buf_views[key] = (buf, (shape, dtype), view)
    return view


def make_l2_flush(num_bytes: int, device) -> Callable[[], None]:
    """Return a callable that evicts L2 by reading a ``num_bytes`` scratch buffer.

    The buffer is only read, so L2 is left holding clean lines. A write-based
    flush (``zero_()``) leaves L2 full of dirty lines, and the next kernel pays
    for writing them back to DRAM (about 8 us for a memory-bound GEMM on B200).
    """
    buffer = torch.empty(num_bytes // 8, dtype=torch.int64, device=device)
    out = torch.empty((), dtype=torch.int64, device=device)

    def flush() -> None:
        torch.sum(buffer, dim=0, out=out)

    return flush


_stream_cache_buf: Dict[Tuple[str, torch.device, int], torch.Tensor] = {}
# Per-device private pools keep these long-lived buffers out of CUDA graph pools.
_stream_cache_mem_pools: Dict[int, torch.cuda.MemPool] = {}


def _get_stream_cache_buf(
    name: str, num_bytes: int, device: torch.device, zero_init: bool = False
) -> torch.Tensor:
    """Return the ``name`` scratch buffer owned by ``device``'s current CUDA stream.

    Same contract as :func:`_get_cache_buf`, keyed additionally by the raw
    ``cudaStream_t`` handle of the current stream. Launches on one stream are
    ordered, so a kernel that leaves the buffer in a known state at exit can
    reuse it on the next launch without re-initialising it; launches on
    different streams are not ordered, so each stream gets its own buffer
    (flashinfer-ai/flashinfer#3618). PyTorch draws stream handles from a fixed
    per-device pool, which bounds the number of buffers.

    Under CUDA graph capture the key is the capture stream, so graphs captured
    on one stream share the buffer. That is safe only for stateless scratch and
    only if those graphs never replay concurrently.
    """
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    if torch.compiler.is_dynamo_compiling():
        # Under torch.compile(dynamic=True) Dynamo can pass a symbolic index, which
        # the raw binding rejects; the Stream object is traceable and has the same handle.
        stream = torch.cuda.current_stream(device).cuda_stream
    else:
        stream = torch._C._cuda_getCurrentRawStream(index)
    key = (name, device, stream)
    buf = _stream_cache_buf.get(key)
    if buf is None or buf.size(0) < num_bytes:
        if buf is not None:
            _cache_buf_retired.append(buf)
        pool = _stream_cache_mem_pools.get(index)
        if pool is None:
            with torch.cuda.device(index):
                pool = _stream_cache_mem_pools[index] = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool, device=index):
            if zero_init:
                buf = torch.zeros(num_bytes, dtype=torch.uint8, device=device)
            else:
                buf = torch.empty(num_bytes, dtype=torch.uint8, device=device)
        _stream_cache_buf[key] = buf
    return buf


# find the least power of 2 that is greater than or equal to x
def _ceil_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _get_range_buf(seq_len: int, device: torch.device) -> torch.Tensor:
    seq_len_pow2 = _ceil_pow2(seq_len)
    key = (f"range_{seq_len_pow2}", device)
    buf = _cache_buf.get(key)
    if buf is None:
        buf = torch.arange(seq_len_pow2, device=device, dtype=torch.int32)
        _cache_buf[key] = buf
    return buf[:seq_len]


def _get_cache_alibi_slopes_buf(
    num_qo_heads: int, device: torch.device
) -> torch.Tensor:
    key = (f"alibi_slopes_{num_qo_heads}", device)
    buf = _cache_buf.get(key)
    if buf is None:
        buf = get_alibi_slopes(num_qo_heads, device=device)
        _cache_buf[key] = buf
    return buf


def canonicalize_torch_dtype(dtype: Union[torch.dtype, str]) -> torch.dtype:
    if isinstance(dtype, str):
        return getattr(torch, dtype)
    elif isinstance(dtype, torch.dtype):
        return dtype
    else:
        raise TypeError(
            "dtype must be a string or torch.dtype, got {}".format(type(dtype))
        )


@functools.cache
def get_device_properties(device: torch.device):
    return torch.cuda.get_device_properties(device)


@functools.cache
def get_compute_capability(device: torch.device) -> Tuple[int, int]:
    if device.type != "cuda":
        raise ValueError("device must be a cuda device")
    properties = get_device_properties(device)
    return properties.major, properties.minor


def _check_block_scale_quantization_support(device: torch.device, op_name: str) -> None:
    # The CUDA quantization kernels run on SM8x and SM100 or newer.
    if device.type == "cuda":
        major, minor = get_compute_capability(device)
        if major < 8 or major == 9:
            raise RuntimeError(
                f"{op_name} requires SM8x or SM100 or newer; got SM{major}{minor}"
            )


# trtllm-gen ships the Fp16Softmax and Spcomp cubin variants for SM107 (Rubin) only - the
# public FMHA packs contain zero of either for sm100a/sm100f/sm103a. Requesting one on another
# architecture cannot be served, and without this check it surfaces late as a "Missing
# TRTLLM-GEN kernel" from the launcher rather than as a clear error at the call site.
def check_trtllm_gen_sm107_only_feature(
    enabled: Optional[bool], feature_name: str, device: torch.device
) -> None:
    if not enabled:
        return
    major, minor = get_compute_capability(device)
    if (major, minor) != (10, 7):
        raise ValueError(
            f"{feature_name} is only supported on SM107 (Rubin); the current device is "
            f"sm{major}{minor}. trtllm-gen exports those cubin variants for SM107 only."
        )


@functools.cache
def get_gpu_memory_bandwidth(device: torch.device) -> float:
    """
    Get GPU memory bandwidth in GB/s for the specified CUDA device.

    Args:
        device: torch.device object, e.g., torch.device('cuda:0')

    Returns:
        float: GPU memory bandwidth (GB/s)

    Raises:
        ValueError: If device is not a CUDA device
    """
    # Convert to torch.device object if string is passed
    if isinstance(device, str):
        device = torch.device(device)

    # Check if it's a CUDA device
    if device.type != "cuda":
        raise ValueError(f"Device must be a CUDA device, got {device}")

    # Get device index
    device_index = device.index if device.index is not None else 0

    # Use pynvml to get bandwidth
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        bus_width = pynvml.nvmlDeviceGetMemoryBusWidth(handle)
        mem_clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)

        # Calculate theoretical peak bandwidth (GB/s)
        bandwidth = (mem_clock * bus_width * 2) / 8 / 1000

        return bandwidth
    finally:
        pynvml.nvmlShutdown()


@functools.cache
def get_shared_bytes_per_block_optin(device: torch.device) -> int:
    cap = get_device_properties(device)
    return cap.shared_memory_per_block_optin


def _check_cached_qkv_data_type(
    q: torch.Tensor, k: torch.Tensor, dtype_q: torch.dtype, dtype_kv: torch.dtype
) -> None:
    if q.dtype != dtype_q:
        raise ValueError(
            f"The dtype of q {q.dtype} does not match the q_data_type {dtype_q} specified in plan function."
        )
    if k.dtype != dtype_kv:
        raise ValueError(
            f"The dtype of k {k.dtype} does not match the kv_data_type {dtype_kv} specified in plan function."
        )


if TorchVersion(torch_version) < TorchVersion("2.4"):

    def register_custom_op(
        name: str,
        fn: Optional[Callable] = None,
        /,
        *,
        mutates_args: Union[str, Iterable[str]],
        device_types: Optional[Union[str, Sequence[str]]] = None,
        schema: Optional[str] = None,
    ) -> Callable:
        return lambda x: x

    def register_fake_op(
        name: str,
        fn: Optional[Callable] = None,
    ) -> Callable:
        return lambda x: x

else:

    def register_custom_op(
        name: str,
        fn: Optional[Callable] = None,
        /,
        *,
        mutates_args: Union[str, Iterable[str]],
        device_types: Optional[Union[str, Sequence[str]]] = None,
        schema: Optional[str] = None,
    ) -> Callable:
        # NOTE(Zihao): torch.library.custom_op has significant overhead as mentioned in the following link
        # https://github.com/vllm-project/vllm/blob/36e76700453924c8d421db99af70a88a1df835cd/vllm/utils.py#L1660-L1674

        # return torch.library.custom_op(
        #     name,
        #     fn,
        #     mutates_args=mutates_args,
        #     device_types=device_types,
        #     schema=schema,
        # )
        return lambda x: x

    def register_fake_op(
        name: str,
        fn: Optional[Callable] = None,
    ) -> Callable:
        # return torch.library.register_fake(name, fn)
        return lambda x: x


def determine_gemm_backend(device: torch.device) -> str:
    major, _ = get_compute_capability(device)
    if major == 9 and torch.version.cuda >= "12.3":
        return "sm90"
    else:
        return "sm80"


def is_fa3_backend_supported(
    pos_encoding_mode: int,
    use_fp16_qk_reductions: bool,
    use_custom_mask: bool,
    dtype_q: torch.dtype,
    dtype_kv: torch.dtype,
) -> bool:
    """
    Check if the FA3 backend is supported based on the given parameters.
    NOTE(Zihao): this function is a workaround for the lack of support for certain features in
    our FA3 backend, and will be removed once the backend is fully supported.

    Parameters
    ----------
    pos_encoding_mode : int
        The positional encoding mode.
    use_fp16_qk_reductions : bool
        Whether FP16 QK reductions are allowed.
    use_custom_mask : bool
        Whether a custom mask is used.
    dtype_q : torch.dtype
        The data type of the query tensor.
    dtype_kv : torch.dtype
        The data type of the key-value tensor.

    Returns
    -------
    bool
        True if the FA3 backend is supported, False otherwise.
    """
    if use_custom_mask:
        return False
    if pos_encoding_mode != PosEncodingMode.NONE.value:
        return False
    if use_fp16_qk_reductions:
        return False
    # FA3 FP8 KV cache currently requires FP8 query.
    if dtype_kv in {torch.float8_e4m3fn, torch.float8_e5m2} and dtype_q not in {
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    }:
        return False
    # FA3 does not support NVFP4 KV cache (uint8 packed FP4).
    if dtype_kv == torch.uint8:
        return False
    return True


def is_fa3_prefill_head_dim_supported(head_dim_qk: int, head_dim_vo: int) -> bool:
    """Return whether FA3 prefill supports the QK/VO head-dim pair."""
    if head_dim_qk == head_dim_vo:
        return head_dim_qk in {64, 128, 256}
    return (head_dim_qk, head_dim_vo) == (192, 128)


def is_cutlass_backend_supported(
    pos_encoding_mode: int,
    use_fp16_qk_reductions: bool,
    use_custom_mask: bool,
    dtype_q: torch.dtype,
    dtype_kv: torch.dtype,
) -> bool:
    """
    Check if the cutlass backend is supported based on the given parameters.

    Parameters
    ----------
    pos_encoding_mode : int
        The positional encoding mode.
    use_fp16_qk_reductions : bool
        Whether FP16 QK reductions are allowed.
    use_custom_mask : bool
        Whether a custom mask is used.
    dtype_q : torch.dtype
        The data type of the query tensor.
    dtype_kv : torch.dtype
        The data type of the key-value tensor.

    Returns
    -------
    bool
        True if the cutlass backend is supported, False otherwise.
    """
    if use_custom_mask:
        return False
    if pos_encoding_mode != PosEncodingMode.NONE.value:
        return False
    if use_fp16_qk_reductions:
        return False
    if dtype_q in [torch.float8_e4m3fn, torch.float8_e5m2]:
        return False
    if dtype_kv in [torch.float8_e4m3fn, torch.float8_e5m2]:
        return False
    return True


def _should_use_fmha_v2_sm120(
    device: torch.device,
    pos_encoding_mode: int,
    use_custom_mask: bool,
    dtype_q: torch.dtype,
    dtype_kv: torch.dtype,
) -> bool:
    """Check if fmha_v2 HMMA kernels should be used for SM12x attention.

    SM12x supports Ampere-compatible HMMA tensor core instructions (sm_mma=80).
    The fmha_v2 library has SM120 kernel variants that use these instructions
    and outperform generic FA2 on SM12x.
    """
    return (
        (is_sm120a_supported(device) or is_sm121a_supported(device))
        and not use_custom_mask
        and pos_encoding_mode == PosEncodingMode.NONE.value
        and dtype_q in {torch.float16, torch.bfloat16}
        and dtype_kv in {torch.float16, torch.bfloat16}
    )


def determine_attention_backend(
    device: torch.device,
    pos_encoding_mode: int,
    use_fp16_qk_reductions: bool,
    use_custom_mask: bool,
    dtype_q: torch.dtype,
    dtype_kv: torch.dtype,
    *,
    head_dim_qk: Optional[int] = None,
    head_dim_vo: Optional[int] = None,
) -> str:
    """
    Determine the appropriate attention backend based on the device and parameters.

    Parameters
    ----------
    device : torch.device
        The device to be used.
    mask_mode : int
        The mask mode.
    pos_encoding_mode : int
        The positional encoding mode.
    use_fp16_qk_reductions : bool
        Whether FP16 QK reductions are allowed.
    use_custom_mask : bool
        Whether a custom mask is used.
    dtype_q : torch.dtype
        The data type of the query tensor.
    dtype_kv : torch.dtype
        The data type of the key-value tensor.
    head_dim_qk : int, optional
        The QK head dimension. When provided with ``head_dim_vo``, this is used
        to avoid selecting FA3 for prefill dimensions that its Hopper kernels do
        not instantiate.
    head_dim_vo : int, optional
        The VO head dimension.

    Returns
    -------
    str
        The name of the attention backend to be used.
    """
    if is_sm90a_supported(device) and is_fa3_backend_supported(
        pos_encoding_mode,
        use_fp16_qk_reductions,
        use_custom_mask,
        dtype_q,
        dtype_kv,
    ):
        if head_dim_qk is None or head_dim_vo is None:
            return "fa3"
        if is_fa3_prefill_head_dim_supported(head_dim_qk, head_dim_vo):
            return "fa3"
    else:
        return "fa2"
    return "fa2"


@functools.lru_cache(maxsize=32)
def version_at_least(version: str, base_version: str) -> bool:
    from packaging import version as pkg_version

    return pkg_version.parse(version) >= pkg_version.parse(base_version)


def has_cuda_cudart() -> bool:
    """
    Check if cuda.cudart module is available (cuda-python <= 12.9).

    Returns:
        True if cuda.cudart exists, False otherwise
    """
    import importlib.util

    return importlib.util.find_spec("cuda.cudart") is not None


# Re-export from jit.env to avoid circular dependency
from .jit.env import (
    has_flashinfer_jit_cache as has_flashinfer_jit_cache,
    has_flashinfer_cubin as has_flashinfer_cubin,
)


@functools.cache
def _configure_cudnn_compiled_cache() -> Optional[str]:
    """Once per process, before the first cuDNN handle: keep cuDNN-FE's persistent
    cache of compiled kernels under ``FLASHINFER_CACHE_DIR``, unless the application
    already chose a location (``CUDNN_FRONTEND_COMPILED_CACHE`` or cuDNN-FE's
    ``compiled_cache.set_cache_dir()``).

    Returns the directory FlashInfer chose, or None when the caller's setting stands or
    the installed frontend has no such cache.
    """
    if os.environ.get("CUDNN_FRONTEND_COMPILED_CACHE"):
        return None
    try:
        from cudnn.frost import compiled_cache
    except ImportError:
        return None
    # cuDNN-FE has no public query for a set_cache_dir() choice; this is its storage.
    if getattr(compiled_cache, "_dir_override", None) is not None:
        return None
    from .jit.env import FLASHINFER_CACHE_DIR

    path = FLASHINFER_CACHE_DIR / "cudnn_frontend" / "compiled_plans"
    compiled_cache.set_cache_dir(path)
    return str(path)


def get_cuda_python_version() -> str:
    import cuda

    return cuda.__version__


@functools.cache
def is_sm90a_supported(device: torch.device) -> bool:
    major, _ = get_compute_capability(device)
    return major == 9 and version_at_least(torch.version.cuda, "12.3")


@functools.cache
def is_sm100a_supported(device: torch.device) -> bool:
    major, _ = get_compute_capability(device)
    return major == 10 and version_at_least(torch.version.cuda, "12.8")


@functools.cache
def is_sm100f_supported(device: torch.device) -> bool:
    major, _ = get_compute_capability(device)
    return major == 10 and version_at_least(torch.version.cuda, "12.9")


@functools.cache
def is_sm110a_supported(device: torch.device) -> bool:
    major, _ = get_compute_capability(device)
    return major == 11 and version_at_least(torch.version.cuda, "13.0")


@functools.cache
def is_sm120a_supported(device: torch.device) -> bool:
    major, minor = get_compute_capability(device)
    return major == 12 and minor == 0 and version_at_least(torch.version.cuda, "12.8")


@functools.cache
def is_sm120f_supported(device: torch.device) -> bool:
    major, _ = get_compute_capability(device)
    return major == 12 and version_at_least(torch.version.cuda, "12.9")


@functools.cache
def is_sm121a_supported(device: torch.device) -> bool:
    major, minor = get_compute_capability(device)
    return major == 12 and minor == 1 and version_at_least(torch.version.cuda, "12.9")


@functools.cache
def is_sm12x_supported(device: torch.device) -> bool:
    """Check if the device is any SM12x GPU (SM120a, SM121a, or future variants).

    Uses a major-version check (``major == 12``) so that future SM12x minor
    variants are automatically covered without code changes, matching the
    pattern used by ``is_sm100a_supported`` (``major == 10``).

    The minimum CUDA version depends on the minor variant:
    SM120a requires CUDA 12.8, SM121a requires CUDA 12.9.
    """
    major, minor = get_compute_capability(device)
    if major != 12:
        return False
    min_cuda = "12.9" if minor >= 1 else "12.8"
    return version_at_least(torch.version.cuda, min_cuda)


# Keep this table in sync with FLASHINFER_MAMBA_HAS_CVT_RS in
# include/flashinfer/mamba/conversion.cuh.
CVT_RS_SUPPORTED_ARCHES = {
    (10, 0): "sm_100a",
    (10, 3): "sm_103a",
    (10, 7): "sm_107a",
}


def cvt_rs_supported_arches_text() -> str:
    """Return the supported stochastic-rounding targets in a stable order."""
    return ", ".join(CVT_RS_SUPPORTED_ARCHES.values())


def is_cvt_rs_supported(device: torch.device = None) -> bool:
    """Check if the GPU supports the PTX cvt.rs.f16x2.f32 instruction.

    Datacenter Blackwell and Rubin only: SM100 (B200, cc 10.0), SM103 (B300,
    cc 10.3) and SM107 (Rubin, cc 10.7 — `.rs` verified with CUDA 13.4 ptxas).
    ptxas REJECTS `.rs` on SM110a (cc 11.0) and it is absent on SM120 (consumer
    Blackwell) — both must return False, else the kernels silently compile the
    ~12-instruction software-emulation fallback and stochastic rounding runs
    ~4x slower (measured on B300 when the CUDA-side guard omitted SM103a).
    Keep this in lockstep with the FLASHINFER_MAMBA_HAS_CVT_RS guard in
    include/flashinfer/mamba/conversion.cuh.
    """
    if device is None:
        device = torch.device("cuda")
    # Match the CUDA guard exactly: only the arches where cvt.rs actually
    # assembles (verified via ptxas).  NOT a `major == 10/11` check — SM110a
    # (major 11) has no `.rs` feature.
    return get_compute_capability(device) in ((10, 0), (10, 3), (10, 7))


def _check_block_tables_shape(
    block_tables: torch.Tensor,
    uses_shared_paged_kv_idx: bool,
    block_sparse: bool = False,
    num_kv_heads: Optional[int] = None,
    batch_size: Optional[int] = None,
) -> None:
    """Validate ``block_tables`` rank against the paged KV index layout.

    Shared layout (``uses_shared_paged_kv_idx=True``) expects a 2-D tensor
    ``[batch_size, max_num_pages_per_seq]``.  Separate layout expects a 3-D
    tensor ``[batch_size, 2, max_num_pages_per_seq]`` where dim1 distinguishes
    K (0) and V (1) page indices.

    Block-sparse attention (``block_sparse=True``) uses per-KV-head page
    tables and expects a 3-D tensor ``[num_kv_heads, batch_size,
    max_num_pages_per_seq]`` with the shared layout; the selected sparse
    pages must be packed densely at the front of each row.
    """
    if block_sparse:
        if not uses_shared_paged_kv_idx:
            raise ValueError(
                "block-sparse attention currently requires the shared paged-KV "
                "index layout (uses_shared_paged_kv_idx=True)"
            )
        if block_tables.ndim != 3:
            raise ValueError(
                f"block_tables must be 3D [num_kv_heads, batch_size, "
                f"max_num_pages_per_seq] for block-sparse attention, "
                f"got ndim={block_tables.ndim}"
            )
        if num_kv_heads is not None and block_tables.shape[0] != num_kv_heads:
            raise ValueError(
                f"block_tables must have shape[0]==num_kv_heads ({num_kv_heads}) "
                f"for block-sparse attention, got shape={block_tables.shape}"
            )
        if batch_size is not None and block_tables.shape[1] != batch_size:
            raise ValueError(
                f"block_tables must have shape[1]==batch_size ({batch_size}) "
                f"for block-sparse attention, got shape={block_tables.shape}"
            )
        return
    expected_ndim = 2 if uses_shared_paged_kv_idx else 3
    if block_tables.ndim != expected_ndim:
        layout = "shared" if uses_shared_paged_kv_idx else "separate"
        raise ValueError(
            f"block_tables must be {expected_ndim}D for {layout} paged KV layout, "
            f"got ndim={block_tables.ndim}"
        )
    if not uses_shared_paged_kv_idx and block_tables.shape[1] != 2:
        raise ValueError(
            f"block_tables must have shape[1]==2 for separate KV indices, "
            f"got shape={block_tables.shape}"
        )


def check_shape_dtype_device(
    x: torch.Tensor,
    expected_shape: Optional[Sequence[int]],
    expected_dtype: Optional[torch.dtype],
    expected_device: Optional[torch.device],
    name: str,
) -> None:
    if expected_shape and x.shape != torch.Size(expected_shape):
        raise ValueError(
            f"Invalid shape of {name}: expected {expected_shape}, got {x.shape}"
        )
    if expected_dtype and x.dtype != expected_dtype:
        raise ValueError(
            f"Invalid dtype of {name}: expected {expected_dtype}, got {x.dtype}"
        )
    if expected_device and x.device != expected_device:
        raise ValueError(
            f"Invalid device of {name}: expected {expected_device}, got {x.device}"
        )


def _check_workspace_buffer_alignment(
    x: torch.Tensor, name: str, alignment: int = 16
) -> None:
    if x.numel() == 0:
        return
    data_ptr = x.data_ptr()
    if data_ptr % alignment != 0:
        raise ValueError(
            f"{name} must be {alignment}-byte aligned, got data_ptr % "
            f"{alignment} = {data_ptr % alignment}"
        )


@functools.cache
def get_logging_module():
    return gen_spdlog_module().build_and_load()


class LogLevel(Enum):
    TRACE = 0
    DEBUG = 1
    INFO = 2
    WARN = 3
    ERROR = 4
    CRITICAL = 5


log_level_map = {
    "trace": LogLevel.TRACE,
    "debug": LogLevel.DEBUG,
    "info": LogLevel.INFO,
    "warn": LogLevel.WARN,
    "error": LogLevel.ERROR,
    "critical": LogLevel.CRITICAL,
}


def set_log_level(lvl_str: str) -> None:
    get_logging_module().set_log_level(log_level_map[lvl_str].value)


@functools.cache
def device_support_pdl(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    major, _ = get_compute_capability(device)
    return major >= 9


def resolve_enable_pdl(enable_pdl: Optional[bool], device: torch.device) -> bool:
    """Resolve an ``enable_pdl`` argument for ``device``.

    ``None`` enables programmatic dependent launch (PDL) where the device
    supports it; ``True`` and ``False`` are returned unchanged; any other value
    raises ``TypeError``.
    """
    if enable_pdl is None:
        return device_support_pdl(device)
    if not isinstance(enable_pdl, bool):
        raise TypeError("enable_pdl must be a bool or None")
    return enable_pdl


def ceil_div(x: int, y: int) -> int:
    """
    Perform ceiling division of two integers.

    Args:
        x: the dividend.
        y: the divisor.

    Returns:
        The result of the ceiling division.
    """
    return (x + y - 1) // y


def round_up(x: int, y: int) -> int:
    """Round up x to the nearest multiple of y"""
    return ceil_div(x, y) * y


@functools.cache
def get_device_sm_count(device: torch.device) -> int:
    return get_device_properties(device).multi_processor_count


# Two layers, so a budget reaches every thread that launches kernels:
# - the process default (set_sm_budget) is seen by all threads, including
#   threads started later, such as vLLM's dual-batch-overlap workers;
# - the scoped budget (sm_budget) is per thread / per asyncio task, so one
#   thread's block never leaks into another thread's launches.
# The effective budget is the smaller of the two.
_default_sm_budget: Optional[int] = None
_scoped_sm_budget: "contextvars.ContextVar[Optional[int]]" = contextvars.ContextVar(
    "flashinfer_sm_budget", default=None
)


def _check_sm_budget(num_sms: int) -> None:
    if num_sms < 1:
        raise ValueError(f"SM budget must be positive, got {num_sms}")


def set_sm_budget(num_sms: Optional[int]) -> None:
    """Set the process-wide SM budget for persistent kernels; None clears it.

    Applies to every thread, including threads started later. Use it when the
    SMs held back are reserved for the life of the process, for example for a
    communication kernel that runs beside every GEMM. See :func:`sm_budget`.
    """
    global _default_sm_budget
    if num_sms is not None:
        _check_sm_budget(num_sms)
    _default_sm_budget = num_sms


@contextlib.contextmanager
def sm_budget(num_sms: int):
    """Cap the SMs that persistent kernels launched inside the block may use.

    A static persistent kernel fixes each cluster's work at launch, so a kernel
    on another stream that holds a few SMs delays it until those SMs free up.
    Under a budget, kernels that honor it size their grid to ``num_sms`` SMs and
    leave the rest free. Nested budgets keep the smaller value. The budget is
    part of the compile and autotune cache keys, so each budget gets its own
    kernels and tactics, and a CUDA graph keeps the budget it was captured with.

    The block applies to the current thread (and asyncio task) only. Threads
    started inside it do not inherit it; for a budget every thread should see,
    use :func:`set_sm_budget`. The effective budget is the smaller of the two.

    Honored by the CuTe-DSL ``mm_mxfp8`` and ``mm_fp4`` backends.
    """
    _check_sm_budget(num_sms)
    previous = _scoped_sm_budget.get()
    token = _scoped_sm_budget.set(
        num_sms if previous is None else min(previous, num_sms)
    )
    try:
        yield
    finally:
        _scoped_sm_budget.reset(token)


def get_sm_budget() -> Optional[int]:
    """The effective SM budget for the calling thread, or None when unset."""
    budgets = [
        b for b in (_default_sm_budget, _scoped_sm_budget.get()) if b is not None
    ]
    return min(budgets) if budgets else None


def sm_budget_cache_key() -> tuple:
    """Autotune cache-key extras for runners that honor :func:`sm_budget`."""
    budget = get_sm_budget()
    return () if budget is None else (("num_sms", budget),)


@functools.cache
def get_device_name(device: torch.device) -> str:
    return get_device_properties(device).name


def get_device_index(device: torch.device) -> int:
    """Concrete CUDA device index for *device* (bare "cuda" -> current device)."""
    return device.index if device.index is not None else torch.cuda.current_device()


def get_trtllm_gen_multi_ctas_kv_counter_bytes(
    batch_size: int, num_qo_heads: int, sm_count: int
) -> int:
    """Return bytes needed by trtllm-gen multi-CTA KV counter semaphores."""
    num_semaphores = round_up(max(batch_size * num_qo_heads, sm_count), 8)
    return num_semaphores * 4


def _get_trtllm_gen_multi_ctas_kv_counter_buffer(
    batch_size: int,
    num_qo_heads: int,
    sm_count: int,
    device: torch.device,
) -> torch.Tensor:
    """Allocate a fresh, zero-initialized multi-CTA KV counter buffer.

    The trtllm-gen kernel resets these semaphores back to zero at the end of
    every launch, so the buffer only needs to be zeroed once at allocation and
    can then be reused across launches without re-zeroing. Callers that reuse a
    buffer should hold it on their own instance (e.g. a wrapper/runner) rather
    than a module-global cache, so its lifetime is tied to the owner.
    """
    counter_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        batch_size, num_qo_heads, sm_count
    )
    return torch.zeros(counter_bytes, dtype=torch.uint8, device=device)


def _get_trtllm_gen_workspace_counter_buffer(
    workspace_buffer: torch.Tensor,
    batch_size: int,
    num_qo_heads: int,
    sm_count: int,
    device: torch.device,
) -> torch.Tensor:
    """Reuse zero-once counters owned by the caller's workspace tensor.

    Workspace users must serialize their launches, including graph replay, as
    they already do for the native scratch storage. Retain replaced counters
    because older captured graphs can still reference them.
    """
    state_attr = "_flashinfer_trtllm_gen_multi_ctas_kv_counter_buffers"
    owner_attr = "_flashinfer_trtllm_gen_counter_workspace_id"
    allocation_stream_attr = "_flashinfer_trtllm_gen_counter_allocation_stream"
    workspace_id = id(workspace_buffer)
    counters = None
    # A deep copy can carry the cached buffers and stream tags into new
    # storage. Only the original workspace can use those tags.
    if getattr(workspace_buffer, owner_attr, None) == workspace_id:
        counters = getattr(workspace_buffer, state_attr, None)
    required_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        batch_size, num_qo_heads, sm_count
    )
    eager_bytes = required_bytes
    if counters:
        counter = counters[-1]
        if counter.device == device:
            if counter.numel() >= required_bytes:
                stream = None
                if (
                    _get_current_raw_stream is not None
                    and isinstance(device, torch.device)
                    and device.type == "cuda"
                    and device.index is not None
                    and torch.cuda.is_initialized()
                ):
                    # Read the thread-current stream without constructing a
                    # Stream object on the usual allocation-stream path.
                    stream_ptr = _get_current_raw_stream(device.index)
                else:
                    stream = torch.cuda.current_stream(device)
                    stream_ptr = stream.cuda_stream
                if stream_ptr != getattr(counter, allocation_stream_attr, None):
                    # Other streams can outlive the workspace owner. Preserve
                    # their registration, including capture bookkeeping.
                    if stream is None:
                        stream = torch.cuda.current_stream(device)
                    counter.record_stream(stream)
                return counter
            # Retain old graph pointers without accumulating an allocation for
            # every small batch increase. All retained capacities sum to less
            # than twice the newest capacity on this workspace's device.
            eager_bytes = max(required_bytes, 2 * counter.numel())

    with torch.cuda.device(device):
        capturing = torch.cuda.is_current_stream_capturing()
    # A capture miss is private to the graph, so spare capacity cannot be reused.
    counter = torch.zeros(
        required_bytes if capturing else eager_bytes, dtype=torch.uint8, device=device
    )
    if not capturing:
        setattr(
            counter,
            allocation_stream_attr,
            torch.cuda.current_stream(device).cuda_stream,
        )
        if counters is None:
            counters = []
            setattr(workspace_buffer, state_attr, counters)
            setattr(workspace_buffer, owner_attr, workspace_id)
        counters.append(counter)
    # During capture, zeros() records initialization without executing it. Do
    # not publish that buffer for an eager call or another graph to reuse before
    # initialization. A warmup outside capture enables the zero-free path.
    return counter


def _resolve_trtllm_gen_multi_ctas_kv_counter_buffer(
    counter_buffer: Optional[torch.Tensor],
    batch_size: int,
    num_qo_heads: int,
    sm_count: int,
    device: torch.device,
) -> torch.Tensor:
    """Allocate or validate a trtllm-gen multi-CTA KV counter buffer."""
    required_counter_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        batch_size, num_qo_heads, sm_count
    )
    if counter_buffer is None:
        return _get_trtllm_gen_multi_ctas_kv_counter_buffer(
            batch_size, num_qo_heads, sm_count, device
        )
    if counter_buffer.device != device:
        raise ValueError(
            "multi_ctas_kv_counter_buffer must be on the same device as query"
        )
    if not counter_buffer.is_contiguous():
        raise ValueError("multi_ctas_kv_counter_buffer must be contiguous")
    _check_workspace_buffer_alignment(counter_buffer, "multi_ctas_kv_counter_buffer")
    counter_buffer_bytes = counter_buffer.numel() * counter_buffer.element_size()
    if counter_buffer_bytes < required_counter_bytes:
        raise ValueError(
            "multi_ctas_kv_counter_buffer is too small: got "
            f"{counter_buffer_bytes} bytes, need {required_counter_bytes} bytes"
        )
    return counter_buffer


def _check_trtllm_gen_fmha_io(
    device: torch.device,
    compact: Sequence[Tuple[str, Optional[torch.Tensor]]],
    scales: Sequence[Tuple[str, Union[float, torch.Tensor]]],
) -> None:
    """Validate caller tensors that the trtllm-gen FMHA launcher passes as bare pointers.

    The kernels read or write each ``compact`` tensor as a dense row-major block from
    its data pointer, whatever its strides, and read each tensor in ``scales`` through
    a device pointer.
    """
    for name, tensor in compact:
        if isinstance(tensor, torch.Tensor) and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    for name, scale in scales:
        if isinstance(scale, torch.Tensor) and scale.device != device:
            raise ValueError(f"{name} must be on the same device as query")


class FP4Tensor:
    """Wrapper class for FP4 tensors.

    Since PyTorch doesn't natively support FP4, this wrapper contains:
    - data: uint8 tensor storing the compressed FP4 data, the size of innermost dimension is ceil(original_dim / 2) since each uint8 stores 2 FP4 values
    - scale: float8_e4m3fn tensor storing the scale factors
    """

    def __init__(
        self,
        data: torch.Tensor,
        scale: torch.Tensor,
        scale_start_index: int = 0,
        original_shape: Optional[Tuple[int, ...]] = None,
    ):
        """Initialize FP4Tensor.

        Parameters
        ----------
        data : torch.Tensor
            uint8 tensor storing the compressed FP4 data
        scale : torch.Tensor
            float8_e4m3fn tensor storing the scale factors
        scale_start_index : int
            The start token index of the scale factors. This is needed when two kernels (like prefill and decode kernels) are reusing the same scale factor tensor with different offsets.
        original_shape : Optional[Tuple[int, ...]]
            The original shape before compression.
        """
        if data.dtype != torch.uint8:
            raise ValueError(f"data must be uint8 tensor, got {data.dtype}")

        # Validate scale factor tensor and scale start index
        if scale.dtype != torch.float8_e4m3fn:
            raise ValueError(f"scale must be float8_e4m3fn tensor, got {scale.dtype}")
        if scale.shape[0] % 128 != 0:
            raise ValueError(
                f"scale.shape[0] must be a multiple of 128, got {scale.shape[0]}"
            )
        if scale_start_index < 0 or scale_start_index >= scale.shape[0]:
            raise ValueError(
                f"scale start index must be in the range [0, scale.shape[0]). "
                f"scale_start_index={scale_start_index}, scale.shape[0]={scale.shape[0]}"
            )
        if scale_start_index + data.shape[0] > scale.shape[0]:
            raise ValueError(
                f"scale start index + data.shape[0] must not exceed scale.shape[0]. "
                f"scale_start_index={scale_start_index}, data.shape[0]={data.shape[0]}, scale.shape[0]={scale.shape[0]}"
            )

        # Validate shape relationship if original_shape is provided
        if original_shape is not None:
            if data.shape[:-1] != original_shape[:-1]:
                raise ValueError(
                    f"data and original_shape must have the same dimensions except the last one. "
                    f"data.shape={data.shape}, original_shape={original_shape}"
                )

            # Check the last dimension relationship: data_dim = ceil(original_dim / 2)
            expected_data_dim = math.ceil(original_shape[-1] / 2)
            if data.shape[-1] != expected_data_dim:
                raise ValueError(
                    f"data last dimension must be ceil(original_shape[-1] / 2). "
                    f"data.shape[-1]={data.shape[-1]}, original_shape[-1]={original_shape[-1]}, "
                    f"expected={expected_data_dim}"
                )

        self.data = data
        self.scale = scale
        self.scale_start_index = scale_start_index
        self.original_shape = original_shape
        self.dtype = "nvfp4"


# yapf: disable
srcToDstBlk16RowMap = [
    0,  8,
    1,  9,
    2, 10,
    3, 11,
    4, 12,
    5, 13,
    6, 14,
    7, 15
]

srcToDstBlk32RowMap = [
    0,  8, 16, 24,
    1,  9, 17, 25,
    2, 10, 18, 26,
    3, 11, 19, 27,
    4, 12, 20, 28,
    5, 13, 21, 29,
    6, 14, 22, 30,
    7, 15, 23, 31
]
# yapf: enable


def get_shuffle_block_size(epilogue_tile_m: int) -> int:
    shuffle_block_size = 16
    if epilogue_tile_m % 128 == 0:
        shuffle_block_size = 32
    return shuffle_block_size


def _unaligned_rows_message(M: int, alignment: int) -> str:
    return (
        f"input_tensor.shape[0]={M} must be a multiple of {alignment}. For the trtllm "
        "block-scale MoE ops (FP8, FP4, MXINT4), zero-pad the unaligned dimension "
        "(intermediate_size for FC1, hidden_size for FC2) to a multiple of 128 and "
        "pass valid_intermediate_size / valid_hidden_size."
    )


def get_shuffle_matrix_a_row_indices(
    input_tensor: torch.Tensor, epilogue_tile_m: int
) -> torch.Tensor:
    """
    Higher-level PyTorch approach to reorder the rows in blocks of size 16 or 32.
    - We do NOT try to handle custom e2m1 memory usage (i.e. no 'K/2' bytes).
    - Instead, we purely reorder rows in a standard PyTorch shape [M, K].
    """
    assert input_tensor.dim() == 2, (
        f"input_tensor should be a 2D tensor, not {input_tensor.dim()}"
    )

    # M, K from the input
    M, K = input_tensor.shape

    # Choose block size 16 or 32
    shuffle_block_size = get_shuffle_block_size(epilogue_tile_m)
    row_map = srcToDstBlk16RowMap if shuffle_block_size == 16 else srcToDstBlk32RowMap

    assert M % shuffle_block_size == 0, _unaligned_rows_message(M, shuffle_block_size)

    # row_indices[new_row] = old_row
    # so row_indices is an array of size M telling us from which old_row
    # the new_row should be taken.
    # Vectorized: avoids a slow Python for-loop over M rows (CPU contention
    # when many ranks call this simultaneously on large weight matrices).
    old_rows = torch.arange(M, dtype=torch.long)
    row_map_tensor = torch.tensor(row_map, dtype=torch.long)
    mapped_rows = row_map_tensor[old_rows % shuffle_block_size]
    new_rows = (old_rows // shuffle_block_size) * shuffle_block_size + mapped_rows
    row_indices = torch.empty(M, dtype=torch.long)
    row_indices[new_rows] = old_rows

    return row_indices


def get_shuffle_matrix_sf_a_row_indices(
    input_tensor: torch.Tensor, epilogue_tile_m: int, num_elts_per_sf: int = 16
) -> torch.Tensor:
    assert input_tensor.dtype == torch.uint8 or input_tensor.dtype == torch.bfloat16
    assert num_elts_per_sf == 16 or num_elts_per_sf == 32

    assert input_tensor.dim() == 2, (
        f"input_tensor should be a 2D tensor, not {input_tensor.dim()}"
    )

    # M, K from the input
    M, K = input_tensor.shape
    assert M % 128 == 0, _unaligned_rows_message(M, 128)
    # K % 4 alignment is not required here, downstream block_scale_interleave kernel pads K to a multiple of 4 internally
    row_indices = get_shuffle_matrix_a_row_indices(input_tensor, epilogue_tile_m)

    return row_indices


def get_native_fp4_dtype():
    """get native fp4 datatype if supported in Torch, otherwise return uint8."""
    if hasattr(torch, "float4_e2m1fn_x2"):
        return torch.float4_e2m1fn_x2
    else:
        return torch.uint8


def supported_compute_capability(supported_ccs: Iterable[int]) -> Callable:
    """
    Decorator to mark functions with their supported CUDA compute capabilities.

    This decorator annotates a function with metadata about which CUDA compute
    capabilities (CC) it supports. It adds a `_supported_ccs` attribute containing
    the set of supported compute capabilities and an `is_compute_capability_supported`
    method to check if a specific compute capability is supported.

    Parameters
    ----------
    supported_ccs : list or iterable of int
        A list of supported CUDA compute capability versions as integers
        (e.g., [75, 80, 86, 89, 90, 100, 103, 110, 120]).
        These are computed as major * 10 + minor (e.g., SM 8.0 = 80, SM 9.0 = 90).

    Returns
    -------
    decorator : callable
        A decorator function that adds compute capability metadata to the decorated function.

    Attributes Added to Decorated Function
    ---------------------------------------
    _supported_ccs : set of int
        A set of integers representing the supported compute capabilities.
    is_compute_capability_supported : callable
        A method that takes a compute capability (int) and returns True if it's
        supported, False otherwise.

    Examples
    --------
    >>> @supported_compute_capability([80, 86, 89, 90])
    ... def my_kernel_function():
    ...     pass
    ...
    >>> my_kernel_function._supported_ccs
    {80, 86, 89, 90}
    >>> my_kernel_function.is_compute_capability_supported(80)
    True
    >>> my_kernel_function.is_compute_capability_supported(75)
    False

    Notes
    -----
    This decorator is useful in conjunction with the backend_requirement decorator to mark functions with their supported CUDA compute capabilities.

    Raises
    ------
    TypeError
        If supported_ccs is not iterable or contains non-integer values.
    """
    # Validate that supported_ccs is iterable
    try:
        ccs_list = list(supported_ccs)
    except TypeError:
        raise TypeError(
            f"supported_ccs must be an iterable, got {type(supported_ccs).__name__}"
        ) from None

    # Validate and convert all elements to integers
    validated_ccs = []
    for i, cc in enumerate(ccs_list):
        if isinstance(cc, bool):
            # Reject booleans (which are technically ints in Python)
            raise TypeError(f"supported_ccs[{i}] must be an integer, got bool: {cc}")
        if not isinstance(cc, int):
            raise TypeError(
                f"supported_ccs[{i}] must be an integer, got {type(cc).__name__}: {cc}"
            )
        validated_ccs.append(cc)

    def decorator(func):
        func._supported_ccs = set(validated_ccs)

        def is_cc_supported(cc):
            return cc in func._supported_ccs

        func.is_compute_capability_supported = is_cc_supported
        return func

    return decorator


def experimental_backend(checker: Callable) -> Callable:
    """Mark a ``@backend_requirement`` checker as belonging to an experimental backend.

    Stacks with :func:`supported_compute_capability`. Inside
    :func:`backend_requirement` the marker has three effects:

    - ``backend="auto"`` skips the backend unless
      ``FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1``. Autotuning is covered
      by the same filter, because it tunes over the candidate list this
      produces (``<api>.suitable_auto_backends``).
    - Explicit ``backend="<name>"`` always works -- naming the backend *is* the
      opt-in -- and emits an ``ExperimentalWarning`` once per (API, backend).
    - The backend is listed in ``<api>.experimental_backends``.

    A checker whose module lives under ``flashinfer.experimental`` must carry
    this marker: ``backend_requirement`` raises ``ValueError`` at decoration
    time otherwise, so a forgotten marker fails at import rather than by
    silently entering automatic selection.

    See ``flashinfer/experimental/README.md`` for the policy and a full
    worked example.

    Examples
    --------
    >>> @experimental_backend
    ... @supported_compute_capability([120, 121])
    ... def check_sm12x_cute(a, b, out=None, backend="auto"):
    ...     return a.dtype == torch.bfloat16 and a.shape[-1] % 64 == 0
    """
    checker.is_experimental = True  # type: ignore[attr-defined]
    return checker


def _make_bind_with_defaults(sig: inspect.Signature) -> Callable:
    """``dict(sig.bind(*args, **kwargs).apply_defaults().arguments)``, faster.

    Covers the common call shape of a signature without ``*args`` /
    ``**kwargs``; anything else (including every malformed call) goes through
    ``sig.bind`` so its result and its ``TypeError`` are unchanged.
    """
    params = list(sig.parameters.values())
    fast = all(p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) for p in params)
    positional = tuple(p.name for p in params if p.kind == p.POSITIONAL_OR_KEYWORD)
    ordered = tuple((p.name, p.default) for p in params)
    empty = inspect.Parameter.empty

    def slow(args, kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)

    def bind(args, kwargs):
        if not fast or len(args) > len(positional):
            return slow(args, kwargs)
        given = dict(zip(positional, args, strict=False))
        for name, value in kwargs.items():
            if name in given or name not in sig.parameters:
                return slow(args, kwargs)
            given[name] = value
        out = {}
        for name, default in ordered:
            if name in given:
                out[name] = given[name]
            elif default is empty:
                return slow(args, kwargs)
            else:
                out[name] = default
        return out

    return bind


_REJECTED_CC = object()
_REJECTED_FALSE = object()
_REJECTED_EXPERIMENTAL = object()
_REJECTED_HEURISTIC = object()


def backend_requirement(
    backend_checks: Dict[str, Callable],
    common_check: Optional[Callable] = None,
    heuristic_func: Optional[Callable] = None,
    bypass: Optional[Callable[..., bool]] = None,
) -> Callable:
    """
    Decorator to enforce backend and problem size requirements for kernel functions.

    This decorator validates that a function is called with a supported backend and
    compute capability, and optionally validates problem size constraints. It performs
    runtime checks before executing the function and raises appropriate errors if
    requirements are not met. If checking overheads are a concern, you can pass a
    `skip_check` keyword argument to the function to bypass the validation (a
    ``backend="auto"`` call still runs the backend selection).

    Parameters
    ----------
    backend_checks : dict
        A dictionary mapping backend names (str) to requirement checker functions.
        Each checker function should accept the same arguments as the decorated function
        and return True if the problem size is supported, False otherwise.
        Checkers can be decorated with @supported_compute_capability to specify
        which compute capabilities they support.
    common_check : callable, optional
        An optional function that performs additional validation checks common to all
        backends. Should accept the same arguments as the decorated function and return
        True if requirements are met, False otherwise.
        In the case where the kernel function does not have any specific backends, this can be decorated with @supported_compute_capability to specify the function's supported compute capabilities.
    heuristic_func : callable, optional
        A function that performs heuristic backend selection when backend is "auto".
        Must be provided if backend is "auto". Does not do anything if backend is not "auto".
        Should accept the same arguments as the decorated function.
        Should return an ordered list of runnable backends with the most preferred backend first.
        When decorated function is not autotuned, the first backend in the heuristic list will be run.
        When decorated function is autotuned, the backends in the heuristic list will be autotuned over to find the best backend.
    bypass : callable, optional
        A predicate over the call's arguments (``bypass(*args, **kwargs) -> bool``). When it returns True the
        wrapper performs no backend selection or validation and calls the function directly, which then owns
        the validation of that call. For a mode that replaces the backends altogether, e.g.
        ``mm_bf16(..., batch_invariant=True)``, which never runs a backend and raises its own typed errors:
        evaluating every backend's requirement checks and the auto heuristic for it is pure host overhead.
        The predicate runs on every call, so keep it a cheap keyword lookup. It gets the call's arguments as passed
        (no defaults applied, positional arguments not bound to names), so key it on a keyword-only parameter: a
        positional-or-keyword flag passed by position would silently never bypass.

    Returns
    -------
    decorator : callable
        A decorator function that wraps the target function with validation logic, and inserts
        the "skip_check" keyword argument to the function.

    Experimental backends
    ---------------------
    Checkers marked with :func:`experimental_backend` are excluded from
    ``backend="auto"`` selection (and therefore from autotuning) unless
    ``FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1``. Selecting one explicitly
    with ``backend="<name>"`` always works and emits an ``ExperimentalWarning``
    once per (API, backend). Their names are exposed as
    ``<api>.experimental_backends``.

    Attributes Added to Decorated Function
    ---------------------------------------
    is_backend_supported : callable
        Method with signature `is_backend_supported(backend, cc=None)` that returns
        True if the specified backend is supported, optionally for a specific compute
        capability (cc).
    is_compute_capability_supported : callable
        Method with signature `is_compute_capability_supported(cc)` that returns True
        if any backend supports the given compute capability.

    Keyword Arguments Added to Decorated Function
    ---------------------------------------------
    skip_check : bool
        (Defaults to False)
        If True, the function will not be validated. For performance-critical code
        paths, name an explicit backend: only then is the selection cost skipped.
        For a function with a ``heuristic_func``, a ``backend="auto"`` call that ``bypass``
        does not claim still selects its backends, whether ``backend`` is passed by keyword,
        by position or left at its default. The
        selection runs the requirement checks and the heuristic on the call's arguments and
        raises ``BackendSupportedError`` when no backend is suitable, as with
        ``skip_check=False``. As on the checked path, the selection is one attribute per
        function, so concurrent calls of the same function can read each other's selection.

    Raises
    ------
    BackendSupportedError
        If the function is called with an unsupported backend or compute capability, or
        if ``backend="auto"`` finds no suitable backend (listing each candidate backend's
        rejection reason).
    ValueError
        If the problem size is not supported for the given backend.

    Examples
    --------
    >>> @supported_compute_capability([80, 86, 89, 90])
    ... def _cutlass_check(q, k, v, backend):
    ...     # Validate problem size constraints for CUTLASS backend
    ...     return q.shape[-1] <= 256
    ...
    >>> @supported_compute_capability([75, 80, 86, 89, 90])
    ... def _cudnn_check(q, k, v, backend):
    ...     # Validate problem size constraints for cuDNN backend
    ...     return True
    ...
    >>> @backend_requirement({
    ...     "cutlass": _cutlass_check,
    ...     "cudnn": _cudnn_check
    ... })
    ... def my_attention_kernel(q, k, v, backend="cutlass"):
    ...     # Backend invocation
    ...     pass
    ...
    >>> # Example with kernel function with no backend requirements
    >>> @supported_compute_capability([80, 86, 89, 90])
    ... def _common_size_check(q, k, v):
    ...     return True
    ...
    >>> @backend_requirement(
    ...     backend_checks={}, # Empty backend_checks
    ...     common_check=_common_size_check
    ... )
    ... def backend_agnostic_kernel(q, k, v):
    ...     pass

    Notes
    -----
    - The decorator automatically extracts compute capability from tensor arguments
      by finding the first torch.Tensor in args or kwargs.
    - A `skip_check=True` keyword argument can be passed to bypass validation for
      performance-critical code paths; ``backend="auto"`` still runs the selection.
    - All validation is performed before the wrapped function executes.
    - Works in conjunction with the @supported_compute_capability decorator to
      provide fine-grained control over backend and architecture support.
    """

    def decorator(func):
        # Get the function signature once for reuse
        sig = inspect.signature(func)
        bind_with_defaults = _make_bind_with_defaults(sig)

        # Where a call passes ``backend``, read without binding the arguments:
        # by keyword, by position, or not at all (the signature default).
        backend_param = sig.parameters.get("backend")
        backend_index = None
        backend_default = None
        if backend_param is not None:
            if backend_param.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                backend_index = list(sig.parameters).index("backend")
            if backend_param.default is not inspect.Parameter.empty:
                backend_default = backend_param.default

        def passed_backend(args, kwargs):
            if "backend" in kwargs:
                return kwargs["backend"]
            if backend_index is not None and len(args) > backend_index:
                return args[backend_index]
            return backend_default

        # Backends whose checker carries @experimental_backend. Placement is the
        # backstop: a checker defined under flashinfer.experimental without the
        # marker is a policy violation, caught here at import time rather than
        # by silently entering automatic selection.
        experimental_backends = frozenset(
            name
            for name, checker in backend_checks.items()
            if getattr(checker, "is_experimental", False)
        )
        for name, checker in backend_checks.items():
            module = getattr(checker, "__module__", "") or ""
            if (
                module.startswith("flashinfer.experimental")
                and name not in experimental_backends
            ):
                raise ValueError(
                    f"@backend_requirement on {func.__name__}: checker for backend "
                    f"'{name}' is defined under flashinfer.experimental but is not "
                    f"marked @experimental_backend"
                )

        def is_backend_supported(backend, cc=None):
            # No backend-specific checks
            if not has_backend_choices():
                raise ValueError(
                    f"Invalid is_backend_supported call: no backend choices for {func.__name__}"
                )
            else:
                # Is this backend present?
                if backend not in backend_checks:
                    return False
                req_checker = backend_checks[backend]
                # If user just wants to check if the backend is supported (regardless of compute capability), return True
                if cc is None:
                    return True
                # Check compute capability support via attribute on requirement function
                elif hasattr(req_checker, "is_compute_capability_supported"):
                    return req_checker.is_compute_capability_supported(cc)
                return False

        def is_compute_capability_supported(cc):
            # In case there is only 1 implicit backend, the compute capability support needs to be added to the common check
            if not has_backend_choices():
                # No backend-specific checks, only check common_check
                if not hasattr(common_check, "is_compute_capability_supported"):
                    raise ValueError(
                        f"Invalid is_compute_capability_supported call: {common_check.__name__} does not have is_compute_capability_supported decorator"
                    )
                return common_check.is_compute_capability_supported(cc)
            else:
                # True if any backend requirement supports this cc
                return any(
                    hasattr(checker, "is_compute_capability_supported")
                    and checker.is_compute_capability_supported(cc)
                    for checker in backend_checks.values()
                )

        # @note: this function does not automatically apply defaults to the arguments.
        def _is_problem_size_supported(*args, **kwargs):
            # At this point, kwargs should have defaults applied, so backend should be present
            backend = kwargs.get("backend")

            # Handle empty backend_checks case
            if not has_backend_choices():
                return common_check(*args, **kwargs)

            if backend not in backend_checks:
                raise BackendSupportedError(
                    f"Backend '{backend}' is not supported for {func.__name__}"
                )
            req_checker = backend_checks[backend]
            if common_check is not None:
                return common_check(*args, **kwargs) and req_checker(*args, **kwargs)
            else:
                return req_checker(*args, **kwargs)

        def has_backend_choices() -> bool:
            # Whether there are any backend choices to make
            return bool(backend_checks)

        def has_backend(backend: str) -> bool:
            # Whether the given backend exists in the API
            return backend in backend_checks

        def _format_rejection_reason(
            backend: str, reason: object, cc: Optional[int]
        ) -> str:
            if reason is _REJECTED_CC:
                ccs = getattr(backend_checks[backend], "_supported_ccs", None)
                if ccs and cc not in ccs:
                    return (
                        f"unsupported compute capability {cc} "
                        f"(supported: {sorted(ccs)})"
                    )
                return f"unsupported compute capability {cc}"
            if reason is _REJECTED_FALSE:
                return "returned False"
            if reason is _REJECTED_EXPERIMENTAL:
                return (
                    "excluded experimental backend "
                    "(set FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1 to include)"
                )
            if reason is _REJECTED_HEURISTIC:
                return "excluded by heuristic"
            if isinstance(reason, ValueError):
                msg = str(reason).strip()
                if not msg:
                    return "raised ValueError"
                return "\n    ".join(msg.splitlines())
            return str(reason)

        def _no_suitable_auto_backends_message(
            cc: Optional[int],
            dropped: Sequence[str],
            rejected: Dict[str, object],
            common_failed: bool = False,
        ) -> str:
            cc_info = f" (compute capability {cc})" if cc is not None else ""
            hint = (
                f" (experimental backend(s) {sorted(dropped)} were "
                f"excluded from automatic selection; set "
                f"FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1 to "
                f"include them, or pass backend= explicitly)"
                if dropped
                else ""
            )
            header = (
                f"No suitable auto backends found for {func.__name__}{cc_info}{hint}"
            )
            if common_failed:
                lines = ["  common_check: returned False"]
            else:
                lines = [
                    f"  {b}: {_format_rejection_reason(b, rejected[b], cc)}"
                    for b in backend_checks
                    if b in rejected
                ]
            if not lines:
                return header
            return f"{header}:\n" + "\n".join(lines)

        def suitable_auto_backends(cc, *args, **kwargs):
            # Cleared up front rather than only on the path that computes it: the
            # last-call attribute must reflect common_check early returns too.
            wrapper.dropped_experimental_backends = []
            if common_check is not None and not common_check(*args, **kwargs):
                return _no_suitable_auto_backends_message(
                    cc, (), {}, common_failed=True
                )
            suitable_backends = []
            # Record lightweight rejection tokens only; strings are formatted solely
            # on the cold error path when no backend remains suitable. Drop tracebacks
            # and clear ``rejected`` on exit so caught exceptions cannot pin this frame
            # (and its tensor arguments) in a reference cycle until cyclic GC.
            rejected: Dict[str, object] = {}
            try:
                for backend, req_checker in backend_checks.items():
                    try:
                        ok = req_checker(*args, **kwargs)
                    except ValueError as exc:
                        exc.__traceback__ = None
                        rejected[backend] = exc
                        continue
                    if not ok:
                        rejected[backend] = _REJECTED_FALSE
                        continue
                    if not req_checker.is_compute_capability_supported(cc):
                        rejected[backend] = _REJECTED_CC
                        continue
                    suitable_backends.append(backend)
                # Experimental backends enter automatic selection only with the
                # explicit opt-in. Autotuning tunes over this same list, so the
                # filter covers it too. Remember what was dropped for the error hint.
                dropped = [b for b in suitable_backends if b in experimental_backends]
                if dropped and not experimental_auto_backends_allowed():
                    for b in dropped:
                        rejected[b] = _REJECTED_EXPERIMENTAL
                    suitable_backends = [
                        b for b in suitable_backends if b not in experimental_backends
                    ]
                else:
                    dropped = []
                wrapper.dropped_experimental_backends = dropped
                # If a heuristic function is provided, filter the suitable backends based on the heuristic function
                assert heuristic_func is not None, "Heuristic function must be provided"
                suitable_backends = heuristic_func(suitable_backends, *args, **kwargs)
                if not suitable_backends:
                    for backend in backend_checks:
                        if backend not in rejected:
                            rejected[backend] = _REJECTED_HEURISTIC
                    return _no_suitable_auto_backends_message(cc, dropped, rejected)
                for b in suitable_backends:
                    if b in experimental_backends:
                        warn_experimental_backend_once(func.__name__, b, automatic=True)
                wrapper.suitable_auto_backends = suitable_backends
                return None
            finally:
                rejected.clear()

        def select_auto_backends(capability, kwargs_with_defaults):
            auto_err_msg = suitable_auto_backends(capability, **kwargs_with_defaults)
            if auto_err_msg is not None:
                raise BackendSupportedError(auto_err_msg)

        def _get_capability(*args, **kwargs):
            capability = None
            # Find the first tensor argument.
            # Assume all tensors are on the same device/capability.
            # We could consider check all tensors at a performance cost.
            tensor_arg = None
            all_args = args + tuple(kwargs.values())
            for value in all_args:
                if isinstance(value, torch.Tensor):
                    tensor_arg = value
                    break

            if tensor_arg is not None:
                # Get compute capability from the first tensor
                # Assume all tensors are on the same device/capability
                major, minor = get_compute_capability(tensor_arg.device)
                capability = major * 10 + minor
            return capability

        # @brief: Wrapper function that calls the orignal, decorated function, after applying a number of checks.
        # @note that here we manually apply defaults to the arguments in the wrapper function when doing validation.
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # skip_check is an optional argument that the decorator adds to any API function.
            # It prevents the performance overhead of checking.
            skip_check = kwargs.pop("skip_check", False)

            if bypass is not None and bypass(*args, **kwargs):
                # A mode the function validates and dispatches itself: no backend selection here.
                return func(*args, **kwargs)

            if not skip_check:
                # Apply defaults from the function signature for validation
                # This ensures that all parameters (including backend) have their default values
                # if not explicitly provided by the caller
                kwargs_with_defaults = bind_with_defaults(args, kwargs)
                backend = kwargs_with_defaults.get("backend")
                capability = _get_capability(*args, **kwargs)
                if not has_backend_choices() and common_check is None:
                    raise ValueError(
                        f"Invalid @backend_requirement decorator usage: no backend choices and no common_check for {func.__name__}"
                    )

                if has_backend_choices():
                    if backend == "auto":
                        select_auto_backends(capability, kwargs_with_defaults)
                    else:
                        if not is_backend_supported(backend, capability):
                            extra = (
                                f" with capability {capability}" if capability else ""
                            )
                            raise BackendSupportedError(
                                f"{func.__name__} does not support backend '{backend}'{extra}"
                            )
                        if not _is_problem_size_supported(**kwargs_with_defaults):
                            raise ValueError(
                                f"Problem size is not supported for {func.__name__}"
                            )
                        if backend in experimental_backends:
                            # Explicit selection is the opt-in; just make it visible.
                            warn_experimental_backend_once(func.__name__, backend)
                else:
                    # If the function doesnt have backends (i.e., there is only 1, implicit backend), run the following checks.
                    if not is_compute_capability_supported(capability):
                        _ccs = getattr(common_check, "_supported_ccs", None)
                        _supported = (
                            f"; supported compute capabilities: {sorted(_ccs)}"
                            if _ccs
                            else ""
                        )
                        raise BackendSupportedError(
                            f"{func.__name__} does not support compute capability "
                            f"{capability}{_supported}"
                        )
                    if not _is_problem_size_supported(**kwargs_with_defaults):
                        raise ValueError(
                            f"Problem size is not supported for {func.__name__}"
                        )
            elif has_backend_choices():
                # For an explicit backend this branch runs no checker (an
                # experimental one only warns). An "auto" call with a heuristic
                # still selects its backends for this call, as a checked call
                # does, and raises when none is suitable. The decorated function
                # then reads the selection from its suitable_auto_backends
                # attribute.
                backend = passed_backend(args, kwargs)
                if backend == "auto" and heuristic_func is not None:
                    capability = _get_capability(*args, **kwargs)
                    select_auto_backends(capability, bind_with_defaults(args, kwargs))
                elif backend in experimental_backends:
                    warn_experimental_backend_once(func.__name__, backend)

            return func(*args, **kwargs)

        wrapper.is_backend_supported = is_backend_supported
        wrapper.is_compute_capability_supported = is_compute_capability_supported
        wrapper.has_backend = has_backend
        wrapper.has_backend_choices = has_backend_choices
        wrapper.experimental_backends = experimental_backends
        wrapper.dropped_experimental_backends = []
        return wrapper

    return decorator


@functools.cache
def get_default_generators(device: torch.device):
    torch.cuda.init()
    return torch.cuda.default_generators[device.index]


def prepare_jit_additional_args(
    jit_additional_tensor_names: list,
    known_bufs: dict,
    user_args: tuple,
) -> list:
    """Map well-known JIT additional tensor names to internal buffers.

    For each name in jit_additional_tensor_names:
      - If the name is in known_bufs, use the corresponding value.
        Values may be callables (evaluated lazily only when needed).
      - Otherwise, consume the next value from user_args.
      - If user_args is exhausted, use None.
    Any remaining user_args are appended at the end.
    """
    result = []
    user_args_list = list(user_args)
    for name in jit_additional_tensor_names:
        if name in known_bufs:
            val = known_bufs[name]
            result.append(val() if callable(val) else val)
        elif user_args_list:
            result.append(user_args_list.pop(0))
        else:
            result.append(None)
    result.extend(user_args_list)
    return result


@lru_cache(maxsize=1)
def is_confidential_compute() -> bool:
    """Whether the GPU is running in NVIDIA Confidential Computing (CC) mode.

    Detected once via NVML and cached.
    Overridable with ``FLASHINFER_CONFIDENTIAL_COMPUTE=1/0``.
    """
    forced = os.environ.get("FLASHINFER_CONFIDENTIAL_COMPUTE")
    if forced is not None:
        if forced not in ("0", "1"):
            raise ValueError(
                f"FLASHINFER_CONFIDENTIAL_COMPUTE must be '0' or '1', got {forced!r}"
            )
        return forced == "1"
    if not torch.cuda.is_available():
        return False

    try:
        import pynvml
    except ImportError:
        logger.warning(
            "[Flashinfer]: pynvml not available; assuming Confidential Computing is off"
        )
        return False

    cc_enabled = False
    try:
        pynvml.nvmlInit()

        # Hopper and newer supports a more nuanced query of confidential
        # compute settings
        cc_settings = pynvml.c_nvmlSystemConfComputeSettings_v1_t()
        ret = pynvml.nvmlSystemGetConfComputeSettings(byref(cc_settings))
        pynvml._nvmlCheckReturn(ret)
        # PPCIE implies CC
        cc_enabled = (
            cc_settings.ccFeature == pynvml.NVML_CC_SYSTEM_FEATURE_ENABLED
            or cc_settings.multiGpuMode == pynvml.NVML_CC_SYSTEM_MULTIGPU_PROTECTED_PCIE
        )
    except pynvml.NVMLError_NotSupported:
        # Simple query for older GPUs
        try:
            cc_state = pynvml.nvmlSystemGetConfComputeState()
            cc_enabled = cc_state.ccFeature == pynvml.NVML_CC_SYSTEM_FEATURE_ENABLED
        except pynvml.NVMLError as error:
            logger.warning(f"[Flashinfer]: Error querying CC state: {error!s}")
    except pynvml.NVMLError as error:
        logger.warning(f"[Flashinfer]: Error querying CC state: {error!s}")
    finally:
        # Shutdown
        with contextlib.suppress(pynvml.NVMLError):
            pynvml.nvmlShutdown()

    return cc_enabled


@lru_cache(maxsize=1)
def get_globaltimer_kernel():
    """Lazily JIT-build the %globaltimer kernel."""

    _GLOBALTIMER_KERNEL_CU = r"""
    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    __global__ void _get_globaltimer_timestamp(uint64_t* timestamp) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(*timestamp));
    }
    void get_globaltimer_timestamp(torch::Tensor timestamp) {
        _get_globaltimer_timestamp<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<uint64_t*>(timestamp.data_ptr<int64_t>()));
    }
    """

    try:
        from torch.utils.cpp_extension import load_inline

        mod = load_inline(
            name="flashinfer_globaltimer",
            cpp_sources="void get_globaltimer_timestamp(torch::Tensor);",
            cuda_sources=_GLOBALTIMER_KERNEL_CU,
            functions=["get_globaltimer_timestamp"],
            verbose=False,
        )
        return mod.get_globaltimer_timestamp
    except Exception as e:
        logger.warning(
            f"[Flashinfer]: %globaltimer stamp kernel build failed ({e}); "
            f"falling back to cudaEvent timing."
        )
    return None
