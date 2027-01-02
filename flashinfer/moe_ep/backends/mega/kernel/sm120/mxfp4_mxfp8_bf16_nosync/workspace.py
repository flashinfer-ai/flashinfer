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

"""Workspace of the SM120 MXFP4 x MXFP8 nosync MegaMoE backend.

One symmetric buffer per rank holds the staged inputs, the expert pools, the
intermediate activations, the combine partials, the flags and the counters; the
BF16 output is a separate local tensor. With the ``"auto"`` / ``"nic"``
transports the buffer is an NCCL window and the workspace also owns the NCCL
device communicator the kernel's GIN puts use.
"""

from __future__ import annotations

import functools
import math
import socket
from typing import Any

import torch

ERROR_INDEX = 3
EPOCH_INDEX = 5
FLAG_INDEX = 8  # kCtrFlag: per kind, the epoch whose flags from every rank arrived
PFGO_INDEX = 16  # kCtrPfGo: wait-window prefetch release epoch
_CTR_SLOT = 13
# GIN contexts (queue-pair sets): CTAs spread their puts over them; on RTX 6000D EP8 four beat one
# (1.8 vs 2.5 ms at 128 tokens per rank) and sixteen added signal-poll cost at small batches.
GIN_CONTEXTS = 4
_AUTO_P2P_COMM_WEIGHT_RATIO = 0.037
_AUTO_P2P_DISPATCH_BYTES = 6 << 20
_AUTO_ALL_GIN_P2P_BYTES = 1 << 20
_AUTO_ALL_GIN_NIC_BYTES = 13 << 19
# Dimensionless crossover for combine_dtype="auto": switch from lossless BF16 to FP8 E4M3
# combine partials once bf16_comb_bytes / weight_bytes >= 0.008 (calibrated across EP8 P2P,
# EP8 hybrid auto, and EP16 auto on RTX 6000D).
_AUTO_FP8_COMB_WEIGHT_RATIO = 0.008


def counter_ints(wide: bool = False) -> int:
    """The kernel's counter block (sm120_mxfp4_mega_moe.cuh kCtrInts: per-call counters, per-expert
    and per-tile counts, GIN signal totals; error word at 3) in the default or the 32-rank build.
    The launcher checks the layout leaves this much room."""
    from .config import MAX_TOKENS_PER_RANK

    max_world = 32 if wide else 8
    max_local = 2048 // max_world
    # kMaxTiles: the capacity's tokens per rank, top-8, 8 per tile
    max_tiles = max_local + max_world * MAX_TOKENS_PER_RANK
    gin_counts = 3 + 4  # route, dispatch, combine, the four GIN row chunks (kGinCounts)
    max_p2p_chunks = 8  # kMaxP2pChunks
    # 19 scalar counters + kCtrNcopy[W] + kCtrCombSent[W] + kCtrP2pSub[W*8] + kCtrL1[T] + kCtrTile[T], aligned to 8B for u64 gin_cum
    ctr_cum = (19 + (2 + max_p2p_chunks) * max_world + 2 * max_tiles + 1) & ~1
    return ctr_cum + 2 * gin_counts * max_world


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def act_bytes(n: int, activation: str = "mxfp8") -> int:
    """Value bytes of ``n`` quantized activation channels (kernel: act_bytes)."""
    return n if activation == "mxfp8" else n // 2


def act_scale_bytes(n: int, activation: str = "mxfp8") -> int:
    """Scale bytes of ``n`` activation channels: one UE8M0 per 32, NVFP4 one UE4M3 per 16 (kernel: act_scale_bytes)."""
    return n // 16 if activation == "nvfp4" else n // 32


def pool_row_bytes(hidden: int, activation: str = "mxfp8") -> int:
    """An expert-pool row: quantized token + 16B-aligned scales + 16B meta tail (kernel: pool_row_bytes)."""
    return (
        act_bytes(hidden, activation)
        + _align(act_scale_bytes(hidden, activation), 16)
        + 16
    )


def comb_row_bytes(
    hidden: int, combine_dtype: str = "bf16", align128: bool = True
) -> int:
    """Byte stride of one combine partial row (kernel: comb_row_bytes).

    For ``"auto"``, returns the BF16 stride so one symmetric buffer accommodates both BF16
    and FP8 combine modules without reallocation."""
    if combine_dtype != "fp8":
        return hidden * 2
    scale_bytes = (hidden // 128) * 4
    if align128:
        return _align(hidden + scale_bytes, 128)
    return hidden + _align(scale_bytes, 16)


def auto_fp8_min_tokens(
    num_experts: int,
    world_size: int,
    top_k: int,
    hidden: int,
    intermediate: int,
) -> int | None:
    """Smallest uniform token count per rank where ``combine_dtype="auto"`` switches from
    lossless BF16 to FP8 E4M3 combine partials (``None`` for single-rank)."""
    if world_size <= 1:
        return None
    weight_bytes = (num_experts // world_size) * (3 * hidden * intermediate) // 2
    comb_per_tok = top_k * hidden * 2
    return max(1, math.ceil(_AUTO_FP8_COMB_WEIGHT_RATIO * weight_bytes / comb_per_tok))


def buffer_layout(
    ranks: int,
    experts: int,
    capacity: int,
    topk: int,
    hidden: int,
    intermediate: int,
    gin: bool = False,
    wide: bool = False,
    activation: str = "mxfp8",
    combine_dtype: str = "bf16",
) -> list[int]:
    """Byte offsets of the symmetric buffer, in the order the binding reads them:
    [total, x, x_sf, topk_idx, topk_weights, pool, recv_flag, comb, comb_flag, route,
    route_flag, inter, inter_s, ctr, qbuf, qmeta, stage_row, stage_comb, comb_gin, cidx,
    stage_route, p2p_comb_s]. Every region sits at the same offset on every rank; both P2P and GIN
    dispatch land directly in ``pool`` using unified tight per-sender packing."""
    epr = experts // ranks
    ps = capacity * min(topk, epr)
    rows = ranks * ps
    inter_rows = rows + epr * 64
    row_bytes = pool_row_bytes(hidden, activation)
    comb_rb = comb_row_bytes(hidden, combine_dtype, align128=True)
    p2p_comb_s_bytes = (
        ranks * capacity * topk * _align(hidden // 128, 4) * 4
        if combine_dtype != "bf16"
        else 0
    )
    sizes = (
        capacity * act_bytes(hidden, activation),
        capacity * act_scale_bytes(hidden, activation),
        capacity * topk * 8,
        capacity * topk * 4,
        rows * row_bytes,
        16 * ranks * 4,  # up to 8 P2P dispatch chunks per sender + headroom
        capacity * topk * comb_rb,
        ranks * 4,
        2 * ranks * (epr + 1) * 4,  # two halves, by epoch parity
        ranks * 4,
        inter_rows * act_bytes(intermediate, activation),
        inter_rows * act_scale_bytes(intermediate, activation),
        counter_ints(wide) * 4,
        capacity * row_bytes,
        capacity * topk * 8,
        ranks * ps * row_bytes if gin else 0,
        ranks * capacity * topk * comb_rb if gin else 0,
        ranks * capacity * topk * comb_rb if gin else 0,
        capacity * topk * 4 if gin else 0,
        2 * ranks * epr * 4 if gin else 0,  # two halves, by epoch parity
        p2p_comb_s_bytes,
    )
    offsets, cursor = [], 0
    for size in sizes:
        offsets.append(cursor)
        cursor = _align(cursor + size, 256)
    return [cursor, *offsets]


def wide_build(world_size: int) -> bool:
    """Groups of more than 8 ranks load the kernel build for up to 32 ranks."""
    from .......jit.megamoe import SM120_MAX_WORLD

    return world_size > SM120_MAX_WORLD


@functools.cache
def kernel_module(
    fast_math: bool,
    gin_type: int | None = None,
    wide: bool = False,
    activation: str = "mxfp8",
    combine_dtype: str = "bf16",
) -> Any:
    """The kernel's JIT module: P2P only, or with GIN pairs for one NCCL GIN backend; ``wide``
    for groups of 9 to 32 ranks; one build per (activation, combine_dtype) format."""
    from .......jit.megamoe import gen_megamoe_sm120_mxfp4_module

    return gen_megamoe_sm120_mxfp4_module(
        fast_math, gin_type, wide, activation, combine_dtype
    ).build_and_load()


@functools.cache
def _gin_session_module(wide: bool = False) -> Any:
    from .......jit.megamoe import gen_megamoe_sm120_gin_session_module

    return gen_megamoe_sm120_gin_session_module(wide).build_and_load()


class _DeviceBytes:
    """CUDA array interface over memory the workspace owns (the NCCL window), for torch.as_tensor."""

    def __init__(self, pointer: int, num_bytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (num_bytes,),
            "typestr": "|i1",
            "data": (pointer, False),
            "strides": None,
            "version": 3,
        }


class NosyncWorkspace:
    """Collective allocation (and rendezvous) over the EP group; must precede CUDA graph capture."""

    def __init__(
        self,
        *,
        group: Any,
        rank: int,
        world_size: int,
        num_experts: int,
        capacity: int,
        top_k: int,
        hidden: int,
        intermediate: int,
        transport: str | tuple[int, ...],
        fast_math: bool,
        activation: str = "mxfp8",
        combine_dtype: str = "bf16",
    ) -> None:
        if isinstance(transport, tuple):  # per-pair table (config.py): 1 P2P, 2 GIN
            if len(transport) != world_size * world_size:
                raise ValueError(
                    f"the transport table has {len(transport)} cells, expected "
                    f"{world_size * world_size} for {world_size} ranks"
                )
            if 2 not in transport:
                transport = "p2p"
        self.group = group
        self.rank = rank
        self.world_size = world_size
        self.num_experts = num_experts
        self.capacity = capacity
        self.top_k = top_k
        self.hidden = hidden
        self.intermediate = intermediate
        self.activation = activation
        self.combine_dtype = combine_dtype
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.staged_rows = 0
        self.compile_tokens_per_rank: int | None = None
        self._forward_uniform_t: int | None = None
        self._p2p_ws: NosyncWorkspace | None = None
        self._p2p_max_t = 0
        self._all_gin_min_t = 0
        self._fp8_min_t = self._resolve_fp8_min_tokens()
        self.last_call_combine_dtype = "fp8" if combine_dtype == "fp8" else "bf16"
        self.gin: list[
            int
        ] = []  # [device ncclDevComm*, ncclWindow_t, GIN rank mask, contexts, max_nic_peers]
        self._gin_type: int | None = None
        self._gin_session: tuple[Any, int] | None = None
        self._symm_handle: Any = None
        self.offsets = buffer_layout(
            world_size,
            num_experts,
            capacity,
            top_k,
            hidden,
            intermediate,
            gin=transport != "p2p",
            wide=wide_build(world_size),
            activation=activation,
            combine_dtype=combine_dtype,
        )
        num_bytes = self.offsets[0]
        if world_size == 1:
            self.buffer = torch.zeros(num_bytes, dtype=torch.int8, device=self.device)
            self.peer_ptrs = [self.buffer.data_ptr()]
        elif transport == "p2p":
            import torch.distributed._symmetric_memory as symm_mem

            self.buffer = symm_mem.empty(
                num_bytes, dtype=torch.int8, device=self.device
            )
            self._symm_handle = symm_mem.rendezvous(self.buffer, group=group)
            self.buffer.zero_()
            self.peer_ptrs = [int(p) for p in self._symm_handle.buffer_ptrs]
        else:
            self._init_nccl_window(num_bytes, transport, fast_math)
        gin_type = self._gin_type if self.gin else None
        wide = wide_build(world_size)
        base_combine = "fp8" if combine_dtype == "fp8" else "bf16"
        self.module = kernel_module(
            fast_math,
            gin_type,
            wide,
            activation,
            base_combine,
        )
        # In combine_dtype="auto", both BF16 and FP8 modules share the exact same symmetric
        # buffer, NCCL window, epoch counter, flags, and GIN counters; load the FP8 module
        # only when the workspace's capacity can reach the crossover.
        self._fp8_module: Any = (
            kernel_module(fast_math, gin_type, wide, activation, "fp8")
            if combine_dtype == "auto" and self._fp8_min_t <= capacity
            else None
        )
        if world_size > 1:
            torch.distributed.barrier(group=group)
        torch.cuda.synchronize(self.device)
        self.x = self._view(1, (capacity, act_bytes(hidden, activation)), torch.uint8)
        self.x_sf = self._view(
            2, (capacity, act_scale_bytes(hidden, activation)), torch.uint8
        )
        # unused placeholder views for non-NVFP4 alpha / pre-quantized x_bf16
        self._no_alpha = torch.empty(0, dtype=torch.float32, device=self.device)
        self._no_bf16 = torch.empty(0, dtype=torch.bfloat16, device=self.device)
        self.topk_idx = self._view(3, (capacity, top_k), torch.int64)
        self.topk_weights = self._view(4, (capacity, top_k), torch.float32)
        self.output = torch.zeros(
            capacity, hidden, dtype=torch.bfloat16, device=self.device
        )
        self._staged: tuple[Any, ...] = (
            0,
            0,
            self._no_bf16,
            self.x,
            self.x_sf,
            self.topk_idx,
            self.topk_weights,
        )
        self.destroyed = False

    def _resolve_fp8_min_tokens(self) -> int:
        if self.combine_dtype == "fp8":
            return 0
        if self.combine_dtype != "auto":
            return self.capacity + 1
        threshold = auto_fp8_min_tokens(
            self.num_experts,
            self.world_size,
            self.top_k,
            self.hidden,
            self.intermediate,
        )
        return self.capacity + 1 if threshold is None else threshold

    def active_combine_dtype(self, uniform_t: int) -> str:
        """The concrete combine format (``"bf16"`` or ``"fp8"``) used for a call with ``uniform_t``."""
        if self.combine_dtype == "fp8" or (
            self._fp8_module is not None and uniform_t >= self._fp8_min_t
        ):
            return "fp8"
        return "bf16"

    def _auto_p2p_max_tokens(self) -> int:
        row_bytes = pool_row_bytes(self.hidden, self.activation)
        # Transport cutoffs sit well above _AUTO_FP8_COMB_WEIGHT_RATIO, so "auto" is already FP8 there.
        comb_for_cutoff = "bf16" if self.combine_dtype == "bf16" else "fp8"
        comb_rb = comb_row_bytes(self.hidden, comb_for_cutoff, align128=False)
        comm_per_tok = self.top_k * (row_bytes + comb_rb)
        weight_bytes = (
            (self.num_experts // self.world_size)
            * (3 * self.hidden * self.intermediate)
            // 2
        )
        by_ratio = int((_AUTO_P2P_COMM_WEIGHT_RATIO * weight_bytes) // comm_per_tok)
        by_disp = int(_AUTO_P2P_DISPATCH_BYTES // (self.top_k * row_bytes))
        return min(by_ratio, by_disp)

    def _auto_all_gin_min_tokens(self, max_nic_peers: int) -> int:
        p2p_peers = (self.world_size - 1) - max_nic_peers
        if p2p_peers <= 0 or max_nic_peers <= 0:
            return 0
        row_bytes = pool_row_bytes(self.hidden, self.activation)
        comb_for_cutoff = "bf16" if self.combine_dtype == "bf16" else "fp8"
        comb_rb = comb_row_bytes(self.hidden, comb_for_cutoff, align128=False)
        comm_per_tok = self.top_k * (row_bytes + comb_rb)
        p2p_comm_per_tok = comm_per_tok * p2p_peers / float(self.world_size - 1)
        nic_comm_per_tok = comm_per_tok * max_nic_peers / float(self.world_size - 1)
        return max(
            1,
            math.ceil(_AUTO_ALL_GIN_P2P_BYTES / p2p_comm_per_tok),
            math.ceil(_AUTO_ALL_GIN_NIC_BYTES / nic_comm_per_tok),
        )

    def _can_p2p_all(self) -> bool:
        devs: list[Any] = [None] * self.world_size
        torch.distributed.all_gather_object(
            devs, torch.cuda.current_device(), group=self.group
        )
        my_dev = devs[self.rank]
        local_ok = len(set(devs)) == self.world_size and all(
            torch.cuda.can_device_access_peer(my_dev, d) for d in devs if d != my_dev
        )
        peer_ok: list[Any] = [None] * self.world_size
        torch.distributed.all_gather_object(peer_ok, local_ok, group=self.group)
        return all(peer_ok)

    def _init_nccl_window(
        self,
        num_bytes: int,
        transport: str | tuple[int, ...],
        fast_math: bool,
    ) -> None:
        """The buffer as one NCCL symmetric window on the group's communicator: load/store peer
        pointers where NCCL maps a pair, NCCL GIN for the rest ("auto"), for every other rank
        ("nic") or for the pairs a table marks GIN."""
        group, rank, ranks = self.group, self.rank, self.world_size
        torch.distributed.barrier(
            group=group
        )  # ProcessGroupNCCL creates its communicator lazily
        backend = group._get_backend(torch.device("cuda"))
        if not hasattr(backend, "_comm_ptr"):
            raise RuntimeError(
                "the NIC transport needs a ProcessGroupNCCL exposing _comm_ptr"
            )
        session = _gin_session_module(wide_build(ranks))
        handle = int(
            session.megamoe_sm120_gin_session_create(
                int(backend._comm_ptr()), rank, ranks, num_bytes, GIN_CONTEXTS
            )
        )
        self._gin_session = (session, handle)
        base, win, dev_comm, gin_type, contexts = (
            int(v) for v in session.megamoe_sm120_gin_session_info(handle)
        )
        peers = [int(p) for p in session.megamoe_sm120_gin_session_peers(handle)]
        mask = 0
        for w in range(ranks):
            if w == rank:
                continue
            if isinstance(transport, tuple):
                gin = transport[rank * ranks + w] == 2
                if not gin and peers[w] == 0:
                    raise RuntimeError(
                        f"the transport table puts ranks {rank} and {w} on P2P, but NCCL does "
                        "not map that pair for load/store"
                    )
            else:
                gin = transport == "nic" or peers[w] == 0
            if gin:
                mask |= 1 << w
        # the kernel sends and receives over the same transport per pair: the masks must agree
        masks: list[Any] = [None] * ranks
        torch.distributed.all_gather_object(masks, mask, group=group)
        for w in range(ranks):
            if (mask >> w & 1) != (masks[w] >> rank & 1):
                raise RuntimeError(
                    f"ranks {rank} and {w} disagree on the NIC transport between them "
                    "(asymmetric NCCL load/store mapping)"
                )
        if mask and dev_comm == 0:
            raise RuntimeError(
                f"ranks {[w for w in range(ranks) if mask >> w & 1]} need the NIC transport, "
                "but the NCCL communicator offers no GIN"
            )
        max_nic_peers = max(bin(int(m)).count("1") for m in masks)
        self.peer_ptrs = [0 if mask >> w & 1 else peers[w] for w in range(ranks)]
        self.gin = [dev_comm, win, mask, contexts, max_nic_peers] if mask else []
        self._gin_type = gin_type
        self.buffer = torch.as_tensor(_DeviceBytes(base, num_bytes), device="cuda")
        if transport == "auto" and max_nic_peers != 0:
            hosts: list[Any] = [None] * ranks
            torch.distributed.all_gather_object(
                hosts, socket.gethostname(), group=group
            )
            single_node = len(set(hosts)) == 1
            if single_node and ranks <= 8:
                p2p_max_t = self._auto_p2p_max_tokens()
                p2p_tcap = min(self.capacity, p2p_max_t)
                if p2p_tcap >= 1 and self._can_p2p_all():
                    self._p2p_ws = NosyncWorkspace(
                        group=group,
                        rank=rank,
                        world_size=ranks,
                        num_experts=self.num_experts,
                        capacity=p2p_tcap,
                        top_k=self.top_k,
                        hidden=self.hidden,
                        intermediate=self.intermediate,
                        transport="p2p",
                        fast_math=fast_math,
                        activation=self.activation,
                        combine_dtype=self.combine_dtype,
                    )
                    self._p2p_max_t = p2p_tcap
            if 0 < max_nic_peers < ranks - 1:
                self._all_gin_min_t = self._auto_all_gin_min_tokens(max_nic_peers)

    def _view(
        self, slot: int, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        itemsize = torch.empty((), dtype=dtype).element_size()
        numel = 1
        for s in shape:
            numel *= s
        offset = self.offsets[slot]
        return self.buffer[offset : offset + numel * itemsize].view(dtype).view(*shape)

    def launch(
        self,
        y: torch.Tensor,
        weights: Any,
        x_bf16: torch.Tensor,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        num_tokens: int,
        uniform_t: int,
        swiglu_limit: float,
        tokens_per_item: int | None,
        input_scale: float = 1.0,
        inter_scale: float = 1.0,
    ) -> None:
        if (
            self._p2p_ws is not None
            and uniform_t <= self._p2p_max_t
            and num_tokens <= self._p2p_ws.capacity
        ):
            self._p2p_ws.launch(
                y,
                weights,
                x_bf16,
                x_q,
                x_sf,
                topk_ids,
                topk_weights,
                num_tokens,
                uniform_t,
                swiglu_limit,
                tokens_per_item,
                input_scale,
                inter_scale,
            )
            self.last_call_combine_dtype = self._p2p_ws.last_call_combine_dtype
            return
        force_all_gin = self._all_gin_min_t > 0 and uniform_t >= self._all_gin_min_t
        use_fp8 = self._fp8_module is not None and uniform_t >= self._fp8_min_t
        module = self._fp8_module if use_fp8 else self.module
        self.last_call_combine_dtype = (
            "fp8" if (self.combine_dtype == "fp8" or use_fp8) else "bf16"
        )
        module.megamoe_sm120_mxfp4_fused(
            y,
            x_bf16,
            x_q,
            x_sf,
            topk_ids,
            topk_weights,
            self.buffer,
            self.peer_ptrs,
            self.rank,
            weights.w13,
            weights.w2,
            weights.w13_scale,
            weights.w2_scale,
            self._no_alpha if weights.w13_alpha is None else weights.w13_alpha,
            self._no_alpha if weights.w2_alpha is None else weights.w2_alpha,
            float(input_scale),
            float(inter_scale),
            self.offsets,
            [
                self.num_experts,
                self.top_k,
                self.hidden,
                self.intermediate,
                self.capacity,
            ],
            num_tokens,
            uniform_t,
            float(swiglu_limit),
            self.gin,
            tokens_per_item or 0,
            force_all_gin,
        )

    def error(self) -> int:
        """The error word of the last call, 0 when every spin wait completed. A wait that times out
        (a rank that never entered the call) records its code here and the kernel exits instead of
        hanging; each call clears it on entry. Synchronizes with the device."""
        ctr = self._view(_CTR_SLOT, (EPOCH_INDEX + 1,), torch.int32)
        err = int(ctr[ERROR_INDEX].item())
        if err == 0 and self._p2p_ws is not None:
            err = self._p2p_ws.error()
        return err

    def set_epoch(self, epoch: int) -> None:
        """Make ``epoch`` (modulo 2^32) the last call's epoch: the counter and the flags the other
        ranks wrote here. Tests use it to cross the epoch's wrap; every rank calls it between
        calls (no kernel in flight), then the EP group synchronizes."""
        if self._p2p_ws is not None:
            self._p2p_ws.set_epoch(epoch)
        value = (epoch + 2**31) % 2**32 - 2**31  # the int32 with these 32 bits
        ctr = self._view(_CTR_SLOT, (PFGO_INDEX + 1,), torch.int32)
        ctr[EPOCH_INDEX] = value
        ctr[FLAG_INDEX : FLAG_INDEX + 3] = value  # the local copies of the peers' flags
        ctr[PFGO_INDEX] = value
        # recv_flag (16 * W for chunked P2P), comb_flag (W), route_flag (W)
        self._view(6, (16 * self.world_size,), torch.int32).fill_(value)
        for slot in (8, 10):
            self._view(slot, (self.world_size,), torch.int32).fill_(value)
        torch.cuda.synchronize(self.device)

    def destroy(self) -> None:
        """Release the buffer (collective with the NIC transport, which deregisters the NCCL window)."""
        if self.destroyed:
            return
        self.destroyed = True
        if self._p2p_ws is not None:
            self._p2p_ws.destroy()
            self._p2p_ws = None
        torch.cuda.synchronize(self.device)
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        self.buffer = None
        self._symm_handle = None
        session, self._gin_session = self._gin_session, None
        if session is not None:
            session[0].megamoe_sm120_gin_session_close(session[1])


__all__ = [
    "NosyncWorkspace",
    "auto_fp8_min_tokens",
    "buffer_layout",
    "comb_row_bytes",
    "kernel_module",
    "pool_row_bytes",
]
