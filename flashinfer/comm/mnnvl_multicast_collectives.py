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

"""NVSwitch multicast sentinel all-gather and FP32-acc BF16 reduce-scatter."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.distributed import ProcessGroup

from ..api_logging import flashinfer_api
from .mnnvl_cutedsl.symmetric_buffer import SymmetricBuffer

_ALIGN_BYTES = 4096
_PACK_BYTES = 16
_NUM_STAGES = 3
_BARRIER_BYTES = 4096
_SUPPORTED_ARCH_MAJORS = (9, 10)

__all__ = [
    "MNNVLMulticastCollectiveWorkspace",
    "is_mnnvl_multicast_collectives_supported",
]


def _align_up(value: int, alignment: int = _ALIGN_BYTES) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _resolve_cuda_device(
    device: int | str | torch.device | None,
) -> Optional[torch.device]:
    if not torch.cuda.is_available():
        return None
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    if isinstance(device, int):
        return torch.device("cuda", device)
    resolved = torch.device(device)
    if resolved.type != "cuda":
        return None
    index = torch.cuda.current_device() if resolved.index is None else resolved.index
    return torch.device("cuda", index)


def _is_multicast_supported(device_index: int) -> bool:
    from .mnnvl import is_multicast_supported

    return is_multicast_supported(device_index)


def is_mnnvl_multicast_collectives_supported(
    device: int | str | torch.device | None = None,
    *,
    require_multicast: bool = False,
) -> bool:
    """Return True if ``device`` supports ``MNNVLMulticastCollectiveWorkspace``."""
    resolved = _resolve_cuda_device(device)
    if resolved is None:
        return False
    major, _ = torch.cuda.get_device_capability(resolved.index)
    if major not in _SUPPORTED_ARCH_MAJORS:
        return False
    if symm_mem.get_backend(resolved) is None:
        return False
    if require_multicast and not _is_multicast_supported(resolved.index):
        return False
    return True


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    a_begin, b_begin = a.data_ptr(), b.data_ptr()
    return not (a_begin + a.nbytes <= b_begin or b_begin + b.nbytes <= a_begin)


@functools.cache
def _get_mnnvl_multicast_collectives_module():
    from ..jit.comm import gen_mnnvl_multicast_collectives_module
    from ..utils import register_custom_op

    module = gen_mnnvl_multicast_collectives_module().build_and_load()

    @register_custom_op(
        "flashinfer::mnnvl_multicast_all_gather", mutates_args=["out", "state"]
    )
    def all_gather(
        inp: torch.Tensor,
        out: torch.Tensor,
        mc_base: int,
        local_base: int,
        state: torch.Tensor,
        stage_bytes: int,
        rank: int,
        world_size: int,
        nbytes: int,
        peers: torch.Tensor,
        use_mc: bool,
        launch_with_pdl: bool,
    ) -> None:
        module.mnnvl_multicast_all_gather(
            inp,
            out,
            mc_base,
            local_base,
            state,
            stage_bytes,
            rank,
            world_size,
            nbytes,
            peers,
            use_mc,
            launch_with_pdl,
        )

    @register_custom_op(
        "flashinfer::mnnvl_multicast_reduce_scatter_bf16", mutates_args=["out", "state"]
    )
    def reduce_scatter_bf16(
        inp: torch.Tensor,
        out: torch.Tensor,
        mc_base: int,
        local_base: int,
        mc_barrier: int,
        loc_barrier: int,
        state: torch.Tensor,
        stage_bytes: int,
        rank: int,
        world_size: int,
        slice_bytes: int,
        ctas: int,
        launch_with_pdl: bool,
    ) -> None:
        module.mnnvl_multicast_reduce_scatter_bf16(
            inp,
            out,
            mc_base,
            local_base,
            mc_barrier,
            loc_barrier,
            state,
            stage_bytes,
            rank,
            world_size,
            slice_bytes,
            ctas,
            launch_with_pdl,
        )

    return SimpleNamespace(
        all_gather=all_gather, reduce_scatter_bf16=reduce_scatter_bf16
    )


@dataclass(frozen=True, slots=True)
class _SymmetricStageChannel:
    """One 3-stage symmetric-memory channel owned by the workspace."""

    buffer: SymmetricBuffer
    stage_bytes: int
    local_base: int
    mc_base: int
    loc_barrier: int
    mc_barrier: int
    peers: torch.Tensor
    state: torch.Tensor

    @property
    def use_mc(self) -> bool:
        return self.mc_base != 0

    @classmethod
    def allocate(
        cls,
        group: ProcessGroup,
        stage_bytes: int,
        device: torch.device,
        *,
        sentinel_init: bool,
        with_barrier: bool,
        require_multicast: bool,
        materialize_peers: bool,
    ) -> _SymmetricStageChannel:
        aligned_stage_bytes = _align_up(stage_bytes, _ALIGN_BYTES)
        data_bytes = _NUM_STAGES * aligned_stage_bytes
        total_bytes = data_bytes + (_BARRIER_BYTES if with_barrier else 0)

        symm_buf = SymmetricBuffer.allocate(
            (total_bytes // 4,),
            dtype=torch.int32,
            device=device,
            group=group,
            require_multicast=require_multicast,
            materialize_peer_addresses=materialize_peers,
        )

        data_words = data_bytes // 4
        if sentinel_init:
            symm_buf.tensor[:data_words].fill_(-1)
        else:
            symm_buf.tensor[:data_words].zero_()
        if with_barrier:
            symm_buf.tensor[data_words:].zero_()

        local_base = symm_buf.tensor.data_ptr()
        mc_base = (
            symm_buf.multicast_address
            if symm_buf.multicast_address is not None
            else int(symm_buf._handle.multicast_ptr or 0)
        )
        loc_barrier = local_base + data_bytes if with_barrier else 0
        mc_barrier = (mc_base + data_bytes) if (with_barrier and mc_base != 0) else 0
        peers = (
            symm_buf.peer_addresses
            if symm_buf.peer_addresses is not None
            else torch.empty(0, dtype=torch.int64, device=device)
        )
        return cls(
            buffer=symm_buf,
            stage_bytes=aligned_stage_bytes,
            local_base=local_base,
            mc_base=mc_base,
            loc_barrier=loc_barrier,
            mc_barrier=mc_barrier,
            peers=peers,
            state=torch.zeros(8, dtype=torch.int32, device=device),
        )


class MNNVLMulticastCollectiveWorkspace:
    """3-stage symmetric-memory workspace for CUDA-graph-safe NVSwitch collectives.

    - :meth:`all_gather`: 1-hop ``multimem.st`` (or peer unicast fallback)
      sentinel all-gather for 16-byte aligned payloads (word ``0xFFFFFFFF`` is
      sanitized to ``0x7FFFFFFF`` on write).
    - :meth:`reduce_scatter_bf16`: FP32-accumulated BF16 ``multimem.ld_reduce``
      reduce-scatter with a 3-stage multicast barrier.

    Construction and calls are collective over ``group``. Do not construct
    during CUDA graph capture.
    """

    def __init__(
        self,
        group: ProcessGroup,
        max_stage_bytes: int,
        *,
        enable_all_gather: bool = True,
        enable_reduce_scatter: bool = True,
        device: int | str | torch.device | None = None,
        launch_with_pdl: bool = True,
        rs_max_ctas: int = 128,
    ) -> None:
        if not enable_all_gather and not enable_reduce_scatter:
            raise ValueError(
                "at least one of enable_all_gather or enable_reduce_scatter must be True"
            )
        if max_stage_bytes <= 0:
            raise ValueError(f"max_stage_bytes must be positive, got {max_stage_bytes}")
        if rs_max_ctas <= 0:
            raise ValueError(f"rs_max_ctas must be positive, got {rs_max_ctas}")

        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        if world_size < 2:
            raise ValueError(f"world_size must be >= 2, got {world_size}")

        resolved = _resolve_cuda_device(device)
        if resolved is None:
            raise RuntimeError(
                "MNNVLMulticastCollectiveWorkspace requires a CUDA device"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MNNVLMulticastCollectiveWorkspace cannot be constructed during CUDA graph capture"
            )
        major, minor = torch.cuda.get_device_capability(resolved.index)
        if major not in _SUPPORTED_ARCH_MAJORS:
            raise RuntimeError(
                f"MNNVLMulticastCollectiveWorkspace requires SM90/SM10x, got SM{major}{minor}"
            )
        if symm_mem.get_backend(resolved) is None:
            raise RuntimeError(
                "PyTorch Symmetric Memory has no backend for the current device"
            )

        self.group = group
        self.world_size = world_size
        self.rank = rank
        self.device = resolved
        self.launch_with_pdl = bool(launch_with_pdl)
        self._stage_bytes = _align_up(max_stage_bytes, _ALIGN_BYTES)

        self._ag_channel: Optional[_SymmetricStageChannel] = (
            _SymmetricStageChannel.allocate(
                group=group,
                stage_bytes=self._stage_bytes,
                device=resolved,
                sentinel_init=True,
                with_barrier=False,
                require_multicast=False,
                materialize_peers=True,
            )
            if enable_all_gather
            else None
        )
        self._rs_channel: Optional[_SymmetricStageChannel] = (
            _SymmetricStageChannel.allocate(
                group=group,
                stage_bytes=self._stage_bytes,
                device=resolved,
                sentinel_init=False,
                with_barrier=True,
                require_multicast=True,
                materialize_peers=False,
            )
            if enable_reduce_scatter
            else None
        )

        sm_count = torch.cuda.get_device_properties(resolved).multi_processor_count
        # Grid barrier requires all CTAs to be co-resident (gridDim.x <= sm_count).
        self._rs_ctas = min(sm_count, rs_max_ctas)

        torch.cuda.synchronize(resolved)
        dist.barrier(group=group)

    @property
    def stage_bytes(self) -> int:
        return self._stage_bytes

    @property
    def all_gather_enabled(self) -> bool:
        return self._ag_channel is not None

    @property
    def all_gather_uses_multicast(self) -> bool:
        return self._ag_channel is not None and self._ag_channel.use_mc

    @property
    def reduce_scatter_enabled(self) -> bool:
        return self._rs_channel is not None and self._rs_channel.use_mc

    def _validate_output(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        expected_shape: tuple[int, ...],
        expected_dtype: torch.dtype,
    ) -> Optional[str]:
        if out.device != self.device:
            return f"out must be on {self.device}, got {out.device}"
        if out.dtype != expected_dtype:
            return f"out dtype ({out.dtype}) must match {expected_dtype}"
        if not out.is_contiguous():
            return "out must be contiguous"
        if tuple(out.shape) != expected_shape:
            return f"out shape must be {expected_shape}, got {tuple(out.shape)}"
        if (out.data_ptr() % _PACK_BYTES) != 0:
            return f"out must be {_PACK_BYTES}-byte aligned"
        if _tensors_overlap(inp, out):
            return "inp and out must not overlap"
        return None

    def _validate_all_gather_args(
        self, inp: torch.Tensor, out: Optional[torch.Tensor]
    ) -> Optional[str]:
        if self._ag_channel is None:
            return "all_gather channel is not enabled on this workspace"
        if inp.device != self.device:
            return f"inp must be on {self.device}, got {inp.device}"
        if inp.ndim < 1:
            return f"inp must have ndim >= 1, got {inp.ndim}"
        if not inp.is_contiguous():
            return "inp must be contiguous"
        nbytes = inp.nbytes
        if nbytes <= 0 or (nbytes % _PACK_BYTES) != 0:
            return f"inp byte size must be positive and a multiple of {_PACK_BYTES}, got {nbytes}"
        if (inp.data_ptr() % _PACK_BYTES) != 0:
            return f"inp must be {_PACK_BYTES}-byte aligned"
        gathered_bytes = nbytes * self.world_size
        if gathered_bytes > self._ag_channel.stage_bytes:
            return (
                f"gathered size ({gathered_bytes} bytes) exceeds workspace "
                f"stage_bytes ({self._ag_channel.stage_bytes} bytes)"
            )
        if out is not None:
            return self._validate_output(
                inp, out, (inp.shape[0] * self.world_size, *inp.shape[1:]), inp.dtype
            )
        return None

    def supports_all_gather(
        self, inp: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> bool:
        """Return True if this workspace can execute ``all_gather(inp, out=out)``."""
        return self._validate_all_gather_args(inp, out) is None

    def _validate_reduce_scatter_args(
        self, inp: torch.Tensor, out: Optional[torch.Tensor]
    ) -> Optional[str]:
        if self._rs_channel is None or not self._rs_channel.use_mc:
            return "reduce_scatter_bf16 channel is not enabled on this workspace"
        if inp.device != self.device:
            return f"inp must be on {self.device}, got {inp.device}"
        if inp.dtype != torch.bfloat16:
            return f"inp must have dtype torch.bfloat16, got {inp.dtype}"
        if inp.ndim < 1:
            return f"inp must have ndim >= 1, got {inp.ndim}"
        if not inp.is_contiguous():
            return "inp must be contiguous"
        if inp.shape[0] % self.world_size != 0:
            return (
                f"inp.shape[0] ({inp.shape[0]}) must be divisible by "
                f"world_size ({self.world_size})"
            )
        if (inp.data_ptr() % _PACK_BYTES) != 0:
            return f"inp must be {_PACK_BYTES}-byte aligned"
        total_bytes = inp.nbytes
        if total_bytes <= 0:
            return "inp must be non-empty"
        if total_bytes > self._rs_channel.stage_bytes:
            return (
                f"inp size ({total_bytes} bytes) exceeds workspace "
                f"stage_bytes ({self._rs_channel.stage_bytes} bytes)"
            )
        slice_bytes = total_bytes // self.world_size
        if (slice_bytes % _PACK_BYTES) != 0:
            return (
                f"per-rank slice byte size must be a multiple of {_PACK_BYTES}, "
                f"got {slice_bytes}"
            )
        if out is not None:
            return self._validate_output(
                inp,
                out,
                (inp.shape[0] // self.world_size, *inp.shape[1:]),
                torch.bfloat16,
            )
        return None

    def supports_reduce_scatter_bf16(
        self, inp: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> bool:
        """Return True if this workspace can execute ``reduce_scatter_bf16(inp, out=out)``."""
        return self._validate_reduce_scatter_args(inp, out) is None

    @flashinfer_api
    def all_gather(
        self, inp: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Gather rank-local shards into a rank-major tensor ``[world_size * N, ...]``."""
        if self._ag_channel is None:
            raise RuntimeError("all_gather channel is not enabled on this workspace")
        err = self._validate_all_gather_args(inp, out)
        if err is not None:
            raise ValueError(err)

        if out is None:
            out = torch.empty(
                (inp.shape[0] * self.world_size, *inp.shape[1:]),
                dtype=inp.dtype,
                device=inp.device,
            )

        ch = self._ag_channel
        _get_mnnvl_multicast_collectives_module().all_gather(
            inp,
            out,
            ch.mc_base,
            ch.local_base,
            ch.state,
            ch.stage_bytes,
            self.rank,
            self.world_size,
            inp.nbytes,
            ch.peers,
            ch.use_mc,
            self.launch_with_pdl,
        )
        return out

    @flashinfer_api
    def reduce_scatter_bf16(
        self, inp: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """SUM-reduce BF16 input across ranks with FP32 accumulation via NVSwitch multicast."""
        if self._rs_channel is None or not self._rs_channel.use_mc:
            raise RuntimeError(
                "reduce_scatter_bf16 channel is not enabled on this workspace"
            )
        err = self._validate_reduce_scatter_args(inp, out)
        if err is not None:
            raise ValueError(err)

        if out is None:
            out = torch.empty(
                (inp.shape[0] // self.world_size, *inp.shape[1:]),
                dtype=torch.bfloat16,
                device=inp.device,
            )

        ch = self._rs_channel
        _get_mnnvl_multicast_collectives_module().reduce_scatter_bf16(
            inp,
            out,
            ch.mc_base,
            ch.local_base,
            ch.mc_barrier,
            ch.loc_barrier,
            ch.state,
            ch.stage_bytes,
            self.rank,
            self.world_size,
            inp.nbytes // self.world_size,
            self._rs_ctas,
            self.launch_with_pdl,
        )
        return out
