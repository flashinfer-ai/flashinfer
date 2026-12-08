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
"""

from __future__ import annotations

import functools
import math
from typing import Any, Optional, Tuple, Union

import torch

from ..jit.tiered_sparse_mla import gen_tiered_sparse_mla_module
from ..utils import supported_compute_capability
from ._sparse_mla_sm120._api import SparseMLASm120Wrapper

_LN2 = math.log(2.0)


@functools.cache
def get_tiered_sparse_mla_module() -> Any:
    return gen_tiered_sparse_mla_module().build_and_load()


def _next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _resolve_inline_row_layout(
    cache: torch.Tensor,
    *,
    name: str,
    expected_row_bytes: Optional[int] = None,
) -> Tuple[int, int, int, torch.Tensor]:
    """Validate single-token row-record KV cache and normalize to 3-D view."""
    if cache.dtype != torch.uint8:
        raise ValueError(f"{name} must have dtype torch.uint8, got {cache.dtype}")
    if cache.stride(-1) != 1:
        raise ValueError(
            f"{name} last dimension must be contiguous (stride(-1) == 1), "
            f"got stride {cache.stride()}"
        )

    if cache.ndim == 2:
        num_rows, row_bytes = int(cache.shape[0]), int(cache.shape[1])
        row_stride_bytes = int(cache.stride(0))
    elif cache.ndim == 3:
        if cache.shape[1] != 1:
            raise ValueError(
                f"{name} 3-D layout requires page_block_size == 1 "
                f"(shape [num_rows, 1, row_bytes]), got {tuple(cache.shape)}"
            )
        num_rows, row_bytes = int(cache.shape[0]), int(cache.shape[2])
        row_stride_bytes = int(cache.stride(0))
    elif cache.ndim == 4:
        if cache.shape[1] != 1 or cache.shape[2] != 1:
            raise ValueError(
                f"{name} 4-D layout requires page_block_size == 1 and "
                f"num_kv_heads == 1 (shape [num_rows, 1, 1, row_bytes]), "
                f"got {tuple(cache.shape)}"
            )
        num_rows, row_bytes = int(cache.shape[0]), int(cache.shape[3])
        row_stride_bytes = int(cache.stride(0))
    else:
        raise ValueError(
            f"{name} must be 2-D, 3-D, or 4-D single-token row records, "
            f"got ndim={cache.ndim}"
        )

    if expected_row_bytes is not None and row_bytes != expected_row_bytes:
        raise ValueError(
            f"{name} row width {row_bytes} does not match expected "
            f"{expected_row_bytes} bytes"
        )
    if row_stride_bytes < row_bytes:
        raise ValueError(
            f"{name} row stride ({row_stride_bytes}B) must be >= "
            f"row width ({row_bytes}B)"
        )
    if cache.ndim == 3:
        cache_3d = cache
    else:
        cache_3d = torch.as_strided(
            cache,
            size=(num_rows, 1, row_bytes),
            stride=(row_stride_bytes, row_stride_bytes, 1),
        )
    return num_rows, row_bytes, row_stride_bytes, cache_3d


def _expected_inline_row_bytes(d_qk: int, kv_scale_format: str) -> int:
    fmt = str(kv_scale_format).lower().replace("-", "_")
    if d_qk == 576 and fmt in ("auto", "pow2_fp32", "arbitrary_fp32"):
        return 656
    if d_qk == 512 and fmt in ("ue8m0_g32_inline", "arbitrary_fp32"):
        return 528
    raise ValueError(
        "TieredSparseMLASm120Wrapper requires an inline single-token row format "
        "(DSV3_2 with d_qk=576 and kv_scale_format='auto'/'pow2_fp32', "
        "GLM_NSA/GLM53_NOPE with 'arbitrary_fp32', or DSV4_1_INLINE with "
        f"d_qk=512 and kv_scale_format='ue8m0_g32_inline'); got d_qk={d_qk}, "
        f"kv_scale_format={kv_scale_format!r}."
    )


@supported_compute_capability([120, 121])
class TieredSparseMLASm120Wrapper:
    r"""Tiered (HBM + Host Pinned DRAM) Sparse MLA execution wrapper on SM120.

    Eliminates CPU control-plane synchronization and hides PCIe host-cache fetch
    latency behind HBM sparse-MLA Tensor Core compute via a dual-stream
    CUDA-Graph-compatible fork-join pipeline:

    1. **Device-side hit/miss partition & cross-token deduplication**: splits
       ``indices [T, K]`` into compacted HBM ``hit_indices`` and deduplicated
       unique host rows using an epoch-versioned lock-free hash table (no
       ``cudaMemset`` or host round-trip).
    2. **Parallel compute & GPU-initiated UVA gather**: ``main_stream`` launches
       SM120 Sparse MLA on HBM hits while a high-priority ``io_stream``
       concurrently streams only the unique cold rows from page-locked
       ``host_kv_cache`` into an HBM staging buffer using a bounded CTA budget.
    3. **Micro-MLA & sink-aware base-2 LSE combine**: ``main_stream`` joins
       ``io_stream``, computes attention over the staged cold rows, and merges
       ``(O_hit, LSE_hit)`` with ``(O_miss, LSE_miss)`` and ``attn_sink``
       without double-counting the sink denominator.

    Parameters
    ----------
    max_num_tokens : int
        Maximum query token batch size ``T`` supported by pre-allocated buffers.
    max_num_heads : int
        Maximum query head count ``H`` supported by pre-allocated buffers.
    max_topk : int
        Maximum sparse top-k index width ``K`` per query token.
    max_miss_topk : Optional[int]
        Maximum cold host misses retained per query token. Defaults to ``max_topk``.
    max_unique_misses : Optional[int]
        Maximum unique deduplicated cold rows staged per step across the batch.
        Defaults to ``max_num_tokens * max_miss_topk``.
    d_v : int
        Value head dimension (``512`` for DeepSeek / GLM MLA families).
    kv_scale_format : str
        Inline KV scale format forwarded to :class:`SparseMLASm120Wrapper`
        (``"auto"``, ``"pow2_fp32"``, ``"arbitrary_fp32"``, or
        ``"ue8m0_g32_inline"``).
    compute_precision : str
        Compute precision forwarded to :class:`SparseMLASm120Wrapper`.
    num_io_ctas : int
        Number of CTAs launched on ``io_stream`` for streaming UVA PCIe gather.
    max_row_bytes : int
        Maximum packed inline row width in bytes for staging allocation.
    device : Optional[Union[str, torch.device]]
        Target CUDA device. Defaults to ``torch.cuda.current_device()``.
    """

    def __init__(
        self,
        max_num_tokens: int,
        max_num_heads: int,
        max_topk: int,
        *,
        max_miss_topk: Optional[int] = None,
        max_unique_misses: Optional[int] = None,
        d_v: int = 512,
        kv_scale_format: str = "auto",
        compute_precision: str = "default",
        num_io_ctas: int = 24,
        max_row_bytes: int = 656,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        if max_num_tokens <= 0 or max_num_heads <= 0 or max_topk <= 0:
            raise ValueError(
                "max_num_tokens, max_num_heads, and max_topk must be positive"
            )
        if d_v <= 0 or max_row_bytes <= 0:
            raise ValueError("d_v and max_row_bytes must be positive")
        if max_miss_topk is None:
            resolved_miss_topk = max_topk
        else:
            if max_miss_topk <= 0 or max_miss_topk > max_topk:
                raise ValueError(
                    f"max_miss_topk must be in [1, {max_topk}], got {max_miss_topk}"
                )
            resolved_miss_topk = max_miss_topk

        if max_unique_misses is None:
            resolved_unique_misses = max_num_tokens * resolved_miss_topk
        else:
            if max_unique_misses <= 0:
                raise ValueError("max_unique_misses must be positive")
            resolved_unique_misses = max_unique_misses

        if num_io_ctas <= 0:
            raise ValueError("num_io_ctas must be positive")

        if device is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self._device = torch.device(device)
        if self._device.type != "cuda":
            raise ValueError(
                f"TieredSparseMLASm120Wrapper requires a CUDA device, got {self._device}"
            )
        if self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())

        self._max_num_tokens = max_num_tokens
        self._max_num_heads = max_num_heads
        self._max_topk = max_topk
        self._max_miss_topk = resolved_miss_topk
        self._max_unique_misses = resolved_unique_misses
        self._d_v = d_v
        self._kv_scale_format = kv_scale_format
        self._num_io_ctas = num_io_ctas
        self._max_row_bytes = max_row_bytes

        self._mla_runner = SparseMLASm120Wrapper(
            max_num_tokens=max_num_tokens,
            max_num_heads=max_num_heads,
            d_v=d_v,
            kv_scale_format=kv_scale_format,
            compute_precision=compute_precision,
            device=self._device,
        )
        self._module = get_tiered_sparse_mla_module()

        with torch.cuda.device(self._device):
            # High-priority stream (-1) ensures lightweight PCIe UVA gather CTAs
            # co-schedule immediately alongside HBM MLA inside CUDAGraph replay.
            self._io_stream = torch.cuda.Stream(device=self._device, priority=-1)
            self._partition_done_event = torch.cuda.Event(enable_timing=False)
            self._gather_done_event = torch.cuda.Event(enable_timing=False)

        hash_cap = max(2048, _next_power_of_two(resolved_unique_misses * 4))
        self._hash_keys = torch.zeros(
            (hash_cap,), dtype=torch.int64, device=self._device
        )
        self._hash_vals = torch.zeros(
            (hash_cap,), dtype=torch.int64, device=self._device
        )
        self._state_buf = torch.zeros((4,), dtype=torch.int32, device=self._device)

        # Flat 1-D workspace arenas guarantee contiguous dynamic sub-capacity views.
        self._hit_indices_flat = torch.empty(
            (max_num_tokens * max_topk,), dtype=torch.int32, device=self._device
        )
        self._hit_topk_length = torch.empty(
            (max_num_tokens,), dtype=torch.int32, device=self._device
        )
        self._miss_staging_indices_flat = torch.empty(
            (max_num_tokens * resolved_miss_topk,),
            dtype=torch.int32,
            device=self._device,
        )
        self._miss_topk_length = torch.empty(
            (max_num_tokens,), dtype=torch.int32, device=self._device
        )
        self._unique_host_rows = torch.empty(
            (resolved_unique_misses,), dtype=torch.int32, device=self._device
        )
        self._staging_bytes = torch.empty(
            (resolved_unique_misses * max_row_bytes,),
            dtype=torch.uint8,
            device=self._device,
        )

        self._out_hit_flat = torch.empty(
            (max_num_tokens * max_num_heads * d_v,),
            dtype=torch.bfloat16,
            device=self._device,
        )
        self._lse_hit_flat = torch.empty(
            (max_num_tokens * max_num_heads,),
            dtype=torch.float32,
            device=self._device,
        )
        self._out_miss_flat = torch.empty(
            (max_num_tokens * max_num_heads * d_v,),
            dtype=torch.bfloat16,
            device=self._device,
        )
        self._lse_miss_flat = torch.empty(
            (max_num_tokens * max_num_heads,),
            dtype=torch.float32,
            device=self._device,
        )

    def last_partition_stats(self) -> Tuple[int, int]:
        """Return ``(num_unique_misses, overflow_flag)`` from the last run.

        Synchronizes with the device to copy 8 bytes of diagnostic state. Do not
        call inside ``torch.cuda.CUDAGraph`` capture.

        ``overflow_flag`` bitmask bits:
        - ``1``: unique cold misses exceeded ``max_unique_misses`` (excess truncated)
        - ``2``: out-of-range logical or physical KV index encountered (skipped)
        - ``4``: per-token cold misses exceeded ``max_miss_topk`` / ``miss_topk_window``
        """
        vals = self._state_buf[:2].cpu().tolist()
        return int(vals[0]), int(vals[1])

    def run(
        self,
        q: torch.Tensor,
        hbm_kv_cache: torch.Tensor,
        host_kv_cache: torch.Tensor,
        indices: torch.Tensor,
        output: torch.Tensor,
        sm_scale: float,
        *,
        slot_map: Optional[torch.Tensor] = None,
        topk_length: Optional[torch.Tensor] = None,
        attn_sink: Optional[torch.Tensor] = None,
        out_lse: Optional[torch.Tensor] = None,
        return_lse: bool = False,
        return_lse_base: Optional[str] = None,
        miss_topk_window: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        r"""Execute tiered (HBM + pinned host DRAM) Sparse MLA attention.

        Parameters
        ----------
        q : torch.Tensor
            Query tensor on CUDA, shape ``[T, H, d_qk]``, dtype ``torch.bfloat16``.
        hbm_kv_cache : torch.Tensor
            Hot HBM inline-row KV cache on CUDA, shape ``[N_hbm, 1, row_bytes]``
            (or ``[N_hbm, row_bytes]`` / ``[N_hbm, 1, 1, row_bytes]``),
            dtype ``torch.uint8``, 16-byte aligned.
        host_kv_cache : torch.Tensor
            Cold host DRAM inline-row KV cache on CPU with ``pin_memory=True``,
            shape ``[N_host, 1, row_bytes]`` (or 2-D / 4-D single-token layout),
            dtype ``torch.uint8``.
        indices : torch.Tensor
            Sparse top-k KV indices on CUDA, shape ``[T, K]`` or ``[T, 1, K]``,
            dtype ``torch.int32``. Indices in ``[0, N_hbm)`` address
            ``hbm_kv_cache``; indices in ``[N_hbm, N_hbm + N_host)`` address
            row ``idx - N_hbm`` of ``host_kv_cache``; negative indices are masked.
        output : torch.Tensor
            Pre-allocated output tensor on CUDA, shape ``[T, H, d_v]``,
            dtype ``torch.bfloat16``.
        sm_scale : float
            Softmax temperature scale (typically ``1.0 / sqrt(d_qk)``).
        slot_map : Optional[torch.Tensor]
            Optional 1-D ``torch.int32`` CUDA table mapping virtual token IDs
            in ``indices`` to unified physical tier slots ``[0, N_hbm + N_host)``.
        topk_length : Optional[torch.Tensor]
            Optional 1-D ``torch.int32`` CUDA tensor ``[T]`` giving effective
            valid prefix length per query token.
        attn_sink : Optional[torch.Tensor]
            Optional 1-D ``torch.float32`` CUDA tensor ``[H]`` of natural-log
            attention sink biases, applied once during final LSE combine.
        out_lse : Optional[torch.Tensor]
            Optional ``torch.float32`` CUDA tensor ``[T, H]`` written in-place
            with combined log-sum-exp values.
        return_lse : bool
            If ``True``, returns ``out_lse`` (allocating one when ``out_lse`` is
            ``None``).
        return_lse_base : Optional[str]
            ``None`` or ``"base2"`` (default, matching ``SparseMLASm120Wrapper``
            base-2 LSE) or ``"basee"`` (natural logarithm).
        miss_topk_window : Optional[int]
            Optional per-call cap ``<= max_miss_topk`` on cold misses per token.
            To remain CUDA-Graph-safe without host synchronization, any cold
            misses exceeding ``miss_topk_window`` or ``max_unique_misses`` are
            truncated on device and flagged in :meth:`last_partition_stats`.
        """
        if q.device != self._device:
            raise ValueError(f"q must be on {self._device}, got {q.device}")
        if q.dtype != torch.bfloat16:
            raise ValueError(f"q must have dtype torch.bfloat16, got {q.dtype}")
        if q.ndim != 3:
            raise ValueError(f"q must be 3-D [T, H, d_qk], got {tuple(q.shape)}")
        num_tokens, num_heads, d_qk = (
            int(q.shape[0]),
            int(q.shape[1]),
            int(q.shape[2]),
        )
        if num_tokens > self._max_num_tokens:
            raise ValueError(
                f"num_tokens={num_tokens} exceeds max_num_tokens={self._max_num_tokens}"
            )
        if num_heads <= 0 or num_heads > self._max_num_heads:
            raise ValueError(
                f"num_heads={num_heads} must be in [1, {self._max_num_heads}]"
            )

        if indices.device != self._device:
            raise ValueError(f"indices must be on {self._device}, got {indices.device}")
        if indices.dtype != torch.int32:
            raise ValueError(
                f"indices must have dtype torch.int32, got {indices.dtype}"
            )
        if indices.ndim == 3 and indices.shape[1] == 1:
            indices_2d = indices.squeeze(1)
        elif indices.ndim == 2:
            indices_2d = indices
        else:
            raise ValueError(
                f"indices must have shape [T, K] or [T, 1, K], "
                f"got {tuple(indices.shape)}"
            )
        if indices_2d.stride(-1) != 1:
            raise ValueError(
                f"indices last dimension must be contiguous (stride(-1) == 1), "
                f"got stride {indices_2d.stride()}"
            )
        topk = int(indices_2d.shape[1])
        if indices_2d.shape[0] != num_tokens:
            raise ValueError(
                f"indices first dim ({indices_2d.shape[0]}) must match q ({num_tokens})"
            )
        if topk > self._max_topk or (num_tokens > 0 and topk <= 0):
            raise ValueError(
                f"topk={topk} must be in [1, {self._max_topk}] when num_tokens > 0"
            )

        if output.device != self._device:
            raise ValueError(f"output must be on {self._device}, got {output.device}")
        if output.dtype != torch.bfloat16:
            raise ValueError(
                f"output must have dtype torch.bfloat16, got {output.dtype}"
            )
        if output.ndim != 3 or tuple(output.shape) != (
            num_tokens,
            num_heads,
            self._d_v,
        ):
            raise ValueError(
                f"output must have shape ({num_tokens}, {num_heads}, {self._d_v}), "
                f"got {tuple(output.shape)}"
            )
        if output.stride(-1) != 1:
            raise ValueError(
                f"output last dimension must be contiguous (stride(-1) == 1), "
                f"got stride {output.stride()}"
            )

        if slot_map is not None:
            if slot_map.device != self._device:
                raise ValueError(
                    f"slot_map must be on {self._device}, got {slot_map.device}"
                )
            if slot_map.dtype != torch.int32 or slot_map.ndim != 1:
                raise ValueError(
                    f"slot_map must be 1-D torch.int32, "
                    f"got dtype={slot_map.dtype}, shape={tuple(slot_map.shape)}"
                )
            if not slot_map.is_contiguous():
                raise ValueError("slot_map must be contiguous")

        if topk_length is not None:
            if topk_length.device != self._device:
                raise ValueError(
                    f"topk_length must be on {self._device}, got {topk_length.device}"
                )
            if topk_length.dtype != torch.int32 or tuple(topk_length.shape) != (
                num_tokens,
            ):
                raise ValueError(
                    f"topk_length must be torch.int32 of shape ({num_tokens},), "
                    f"got dtype={topk_length.dtype}, shape={tuple(topk_length.shape)}"
                )
            if not topk_length.is_contiguous():
                raise ValueError("topk_length must be contiguous")

        if attn_sink is not None:
            if attn_sink.device != self._device:
                raise ValueError(
                    f"attn_sink must be on {self._device}, got {attn_sink.device}"
                )
            if attn_sink.dtype != torch.float32 or tuple(attn_sink.shape) != (
                num_heads,
            ):
                raise ValueError(
                    f"attn_sink must be torch.float32 of shape ({num_heads},), "
                    f"got dtype={attn_sink.dtype}, shape={tuple(attn_sink.shape)}"
                )
            if not attn_sink.is_contiguous():
                raise ValueError("attn_sink must be contiguous")

        if out_lse is not None:
            if out_lse.device != self._device:
                raise ValueError(
                    f"out_lse must be on {self._device}, got {out_lse.device}"
                )
            if out_lse.dtype != torch.float32 or tuple(out_lse.shape) != (
                num_tokens,
                num_heads,
            ):
                raise ValueError(
                    f"out_lse must be torch.float32 of shape "
                    f"({num_tokens}, {num_heads}), got dtype={out_lse.dtype}, "
                    f"shape={tuple(out_lse.shape)}"
                )
            if out_lse.stride(-1) != 1:
                raise ValueError(
                    f"out_lse last dimension must be contiguous (stride(-1) == 1), "
                    f"got stride {out_lse.stride()}"
                )

        if miss_topk_window is None:
            eff_miss_topk = min(max(topk, 1), self._max_miss_topk)
        else:
            if miss_topk_window <= 0 or miss_topk_window > self._max_miss_topk:
                raise ValueError(
                    f"miss_topk_window must be in [1, {self._max_miss_topk}], "
                    f"got {miss_topk_window}"
                )
            eff_miss_topk = miss_topk_window

        if return_lse_base not in (None, "base2", "basee"):
            raise ValueError(
                "return_lse_base must be None, 'base2', or 'basee', "
                f"got {return_lse_base!r}"
            )
        lse_scale = _LN2 if return_lse_base == "basee" else 1.0

        expected_row_bytes = _expected_inline_row_bytes(d_qk, self._kv_scale_format)
        if expected_row_bytes > self._max_row_bytes:
            raise ValueError(
                f"row_bytes={expected_row_bytes} exceeds "
                f"max_row_bytes={self._max_row_bytes}"
            )
        if hbm_kv_cache.device != self._device:
            raise ValueError(
                f"hbm_kv_cache must be on {self._device}, got {hbm_kv_cache.device}"
            )
        n_hbm, row_bytes, hbm_row_stride, hbm_kv_3d = _resolve_inline_row_layout(
            hbm_kv_cache,
            name="hbm_kv_cache",
            expected_row_bytes=expected_row_bytes,
        )
        if n_hbm > 0 and (hbm_kv_3d.data_ptr() % 16 != 0 or hbm_row_stride % 16 != 0):
            raise ValueError(
                "hbm_kv_cache base pointer and row stride must be 16-byte aligned"
            )

        n_host, _, host_row_stride, _ = _resolve_inline_row_layout(
            host_kv_cache, name="host_kv_cache", expected_row_bytes=row_bytes
        )
        if host_kv_cache.device.type != "cpu" or (
            n_host > 0 and not host_kv_cache.is_pinned()
        ):
            raise ValueError(
                "host_kv_cache must be a page-locked CPU tensor (pin_memory=True)"
            )

        if return_lse and out_lse is None:
            out_lse = torch.empty(
                (num_tokens, num_heads), dtype=torch.float32, device=self._device
            )
        if num_tokens == 0:
            return out_lse if return_lse else None

        hit_indices_view = self._hit_indices_flat[: num_tokens * topk].view(
            num_tokens, topk
        )
        hit_len_view = self._hit_topk_length[:num_tokens]
        miss_indices_view = self._miss_staging_indices_flat[
            : num_tokens * eff_miss_topk
        ].view(num_tokens, eff_miss_topk)
        miss_len_view = self._miss_topk_length[:num_tokens]
        staging_flat_view = self._staging_bytes[: self._max_unique_misses * row_bytes]
        staging_kv_view = staging_flat_view.view(self._max_unique_misses, 1, row_bytes)

        out_hit_view = self._out_hit_flat[: num_tokens * num_heads * self._d_v].view(
            num_tokens, num_heads, self._d_v
        )
        lse_hit_view = self._lse_hit_flat[: num_tokens * num_heads].view(
            num_tokens, num_heads
        )
        out_miss_view = self._out_miss_flat[: num_tokens * num_heads * self._d_v].view(
            num_tokens, num_heads, self._d_v
        )
        lse_miss_view = self._lse_miss_flat[: num_tokens * num_heads].view(
            num_tokens, num_heads
        )

        with torch.cuda.device(self._device):
            main_stream = torch.cuda.current_stream(self._device)

            # Stage 1: GPU-only hit/miss partition + cross-token deduplication
            self._module.tiered_sparse_mla_partition(
                indices_2d,
                topk_length,
                slot_map,
                n_hbm,
                n_host,
                self._hash_keys,
                self._hash_vals,
                self._state_buf,
                hit_indices_view,
                hit_len_view,
                miss_indices_view,
                miss_len_view,
                self._unique_host_rows,
            )
            if n_host > 0:
                self._partition_done_event.record(main_stream)

                # Stage 2a (io_stream): streaming UVA gather from pinned host DRAM
                with torch.cuda.stream(self._io_stream):
                    self._io_stream.wait_event(self._partition_done_event)
                    self._module.tiered_sparse_mla_uva_gather(
                        host_kv_cache,
                        host_row_stride,
                        staging_kv_view,
                        row_bytes,
                        row_bytes,
                        self._unique_host_rows,
                        self._state_buf,
                        self._num_io_ctas,
                    )
                    self._gather_done_event.record(self._io_stream)

            # Stage 2b (main_stream): concurrent Sparse MLA over HBM hot rows
            if n_hbm > 0:
                self._mla_runner.run(
                    q,
                    hbm_kv_3d,
                    hit_indices_view,
                    out_hit_view,
                    sm_scale,
                    topk_length=hit_len_view,
                    attn_sink=None,
                    out_lse=lse_hit_view,
                )

            # Stage 3 (main_stream): join PCIe gather, run micro-MLA, LSE combine
            if n_host > 0:
                main_stream.wait_event(self._gather_done_event)
                self._mla_runner.run(
                    q,
                    staging_kv_view,
                    miss_indices_view,
                    out_miss_view,
                    sm_scale,
                    topk_length=miss_len_view,
                    attn_sink=None,
                    out_lse=lse_miss_view,
                )

            self._module.tiered_sparse_mla_lse_combine(
                out_hit_view,
                lse_hit_view,
                out_miss_view,
                lse_miss_view,
                hit_len_view,
                miss_len_view,
                attn_sink,
                output,
                out_lse,
                lse_scale,
            )
        return out_lse if return_lse else None
