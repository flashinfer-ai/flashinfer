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
from typing import Any

import torch

ERROR_INDEX = 3
EPOCH_INDEX = 5
FLAG_INDEX = 8  # kCtrFlag: per kind, the epoch whose flags from every rank arrived
_CTR_SLOT = 14
# GIN contexts (queue-pair sets): CTAs spread their puts over them; on RTX 6000D EP8 four beat one
# (1.8 vs 2.5 ms at 128 tokens per rank) and sixteen added signal-poll cost at small batches.
GIN_CONTEXTS = 4


def counter_ints(wide: bool = False) -> int:
    """The kernel's counter block (sm120_mxfp4_mega_moe.cuh kCtrInts: per-call counters, per-expert
    and per-tile counts, GIN signal totals; error word at 3) in the default or the 32-rank build.
    The launcher checks the layout leaves this much room."""
    from .config import MAX_TOKENS_PER_RANK

    max_world = 32 if wide else 8
    max_local = 2048 // max_world
    # kMaxTiles: the capacity's tokens per rank, top-8, 8 per tile
    max_tiles = max_local + max_world * MAX_TOKENS_PER_RANK
    gin_counts = 2 + 4  # dispatch, combine, the four GIN row chunks (kGinCounts)
    return (
        14 + max_local + max_tiles + gin_counts * max_world + 2 * gin_counts * max_world
    )


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def act_bytes(n: int, activation: str = "mxfp8") -> int:
    """Value bytes of ``n`` quantized activation channels (kernel: act_bytes)."""
    return n if activation == "mxfp8" else n // 2


def act_scale_bytes(n: int, activation: str = "mxfp8") -> int:
    """Scale bytes of ``n`` activation channels: one UE8M0 per 32, NVFP4 one UE4M3 per 16 (kernel: act_scale_bytes)."""
    return n // 16 if activation == "nvfp4" else n // 32


def pool_row_bytes(hidden: int, activation: str = "mxfp8") -> int:
    """An expert-pool row: the quantized token, its scales and the source's (token * 8 + k), padded to 16 bytes."""
    return act_bytes(hidden, activation) + _align(
        act_scale_bytes(hidden, activation) + 4, 16
    )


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
) -> list[int]:
    """Byte offsets of the symmetric buffer, in the order the binding reads them:
    [total, x, x_sf, topk_idx, topk_weights, pool, recv_cnt, recv_flag, comb, comb_flag,
    route, route_flag, inter, inter_s, ctr, stage_row, inbox, stage_comb, comb_gin, cidx,
    stage_route]. Every region sits at the same offset on every rank; pool /
    recv_* / route* are written by the other ranks, comb by the expert ranks, the rest only
    locally. route holds, per source rank, its routes to each local expert and the number of its
    tokens routed here. The last six regions (empty without NIC pairs) serve GIN, which sends a
    token once per rank: per GIN rank a block staged for it / received from it, its slot table
    (packed in the expert rank's (local expert, slot) order, ending where the token rows start)
    then the token rows (packed), so one put carries both; the partials staged for and received
    from GIN ranks; the packed row of each (token, k); the routing counts staged for GIN ranks.
    ``wide``: the layout of the 32-rank kernel build (a larger counter block). ``activation``: the
    kernel's activation format (the staged rows, the pool rows and the intermediate shrink with 4-bit
    values)."""
    epr = experts // ranks
    # expert pool: per source rank its routes here, packed (a token reaches each local expert at
    # most once); the FC1 output: those rows plus each expert's last partial tile (64-token items)
    rows = ranks * capacity * min(topk, epr)
    inter_rows = rows + epr * 64
    row_bytes = pool_row_bytes(hidden, activation)
    gin_block = _align(capacity * topk * 4, 16) + capacity * row_bytes  # per GIN rank
    # staged per GIN rank: that block, or a call's routed copies when they go in chunks
    stage_block = max(gin_block, capacity * min(topk, epr) * row_bytes)
    sizes = (
        capacity * act_bytes(hidden, activation),
        capacity * act_scale_bytes(hidden, activation),
        capacity * topk * 8,
        capacity * topk * 4,
        rows * row_bytes,
        ranks * epr * 4,
        ranks * 4,
        capacity * topk * hidden * 2,
        ranks * 4,
        2 * ranks * (epr + 1) * 4,  # two halves, by epoch parity
        ranks * 4,
        inter_rows * act_bytes(intermediate, activation),
        inter_rows * act_scale_bytes(intermediate, activation),
        counter_ints(wide) * 4,
        ranks * stage_block if gin else 0,
        ranks * gin_block if gin else 0,
        ranks * capacity * topk * hidden * 2 if gin else 0,
        ranks * capacity * topk * hidden * 2 if gin else 0,
        capacity * topk * 4 if gin else 0,
        ranks * (epr + 1) * 4 if gin else 0,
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
) -> Any:
    """The kernel's JIT module: P2P only, or with GIN pairs for one NCCL GIN backend; ``wide``
    for groups of 9 to 32 ranks; one build per activation format."""
    from .......jit.megamoe import gen_megamoe_sm120_mxfp4_module

    return gen_megamoe_sm120_mxfp4_module(
        fast_math, gin_type, wide, activation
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
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.staged_rows = 0
        self.compile_tokens_per_rank: int | None = None
        self.gin: list[
            int
        ] = []  # [device ncclDevComm*, ncclWindow_t, GIN rank mask, contexts]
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
            self._init_nccl_window(num_bytes, transport)
        self.module = kernel_module(
            fast_math,
            self._gin_type if self.gin else None,
            wide_build(world_size),
            activation,
        )
        if world_size > 1:
            torch.distributed.barrier(group=group)
        torch.cuda.synchronize(self.device)
        self.x = self._view(1, (capacity, act_bytes(hidden, activation)), torch.uint8)
        self.x_sf = self._view(
            2, (capacity, act_scale_bytes(hidden, activation)), torch.uint8
        )
        # the dequantization inputs of the NVFP4 kernel, unused (empty) in the others
        self._no_alpha = torch.empty(0, dtype=torch.float32, device=self.device)
        self.topk_idx = self._view(3, (capacity, top_k), torch.int64)
        self.topk_weights = self._view(4, (capacity, top_k), torch.float32)
        self.output = torch.zeros(
            capacity, hidden, dtype=torch.bfloat16, device=self.device
        )
        self.destroyed = False

    def _init_nccl_window(
        self, num_bytes: int, transport: str | tuple[int, ...]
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
        self.peer_ptrs = [0 if mask >> w & 1 else peers[w] for w in range(ranks)]
        self.gin = [dev_comm, win, mask, contexts] if mask else []
        self._gin_type = gin_type
        self.buffer = torch.as_tensor(_DeviceBytes(base, num_bytes), device="cuda")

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
        num_tokens: int,
        swiglu_limit: float,
        tokens_per_item: int | None,
        inter_scale: float = 1.0,
    ) -> None:
        self.module.megamoe_sm120_mxfp4_fused(
            y,
            self.buffer,
            self.peer_ptrs,
            self.rank,
            weights.w13,
            weights.w2,
            weights.w13_scale,
            weights.w2_scale,
            self._no_alpha if weights.w13_alpha is None else weights.w13_alpha,
            self._no_alpha if weights.w2_alpha is None else weights.w2_alpha,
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
            float(swiglu_limit),
            self.gin,
            tokens_per_item or 0,
        )

    def error(self) -> int:
        """The error word of the last call, 0 when every spin wait completed. A wait that times out
        (a rank that never entered the call) records its code here and the kernel exits instead of
        hanging; each call clears it on entry. Synchronizes with the device."""
        ctr = self._view(_CTR_SLOT, (EPOCH_INDEX + 1,), torch.int32)
        return int(ctr[ERROR_INDEX].item())

    def set_epoch(self, epoch: int) -> None:
        """Make ``epoch`` (modulo 2^32) the last call's epoch: the counter and the flags the other
        ranks wrote here. Tests use it to cross the epoch's wrap; every rank calls it between
        calls (no kernel in flight), then the EP group synchronizes."""
        value = (epoch + 2**31) % 2**32 - 2**31  # the int32 with these 32 bits
        ctr = self._view(_CTR_SLOT, (FLAG_INDEX + 3,), torch.int32)
        ctr[EPOCH_INDEX] = value
        ctr[FLAG_INDEX : FLAG_INDEX + 3] = value  # the local copies of the peers' flags
        # recv_flag, comb_flag, route_flag: one int per source rank
        for slot in (7, 9, 11):
            self._view(slot, (self.world_size,), torch.int32).fill_(value)
        torch.cuda.synchronize(self.device)

    def destroy(self) -> None:
        """Release the buffer (collective with the NIC transport, which deregisters the NCCL window)."""
        if self.destroyed:
            return
        self.destroyed = True
        torch.cuda.synchronize(self.device)
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        self.buffer = None
        self._symm_handle = None
        session, self._gin_session = self._gin_session, None
        if session is not None:
            session[0].megamoe_sm120_gin_session_close(session[1])


__all__ = ["NosyncWorkspace", "buffer_layout", "kernel_module", "pool_row_bytes"]
