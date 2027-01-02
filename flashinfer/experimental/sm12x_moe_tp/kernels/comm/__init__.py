# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM120 PCIe IPC collective strategies and host tactic factory."""

import enum

from .all_reduce import (
    TP4_AR_SHARD_THRESH_PACKS,
    TP8_AR_NOFENCE_MAX_BYTES,
    TP8_AR_RING_SYNC_MAX_CTAS,
    TP8_AR_RING_SYNC_MIN_BYTES,
    CuteDslSm120PcieAllReduceFlat,
    CuteDslSm120PcieAllReduceTp4Hier,
    CuteDslSm120PcieAllReduceTp8Flat,
    CuteDslSm120PcieAllReduceTp8Hier,
)
from .ce_ring import (
    CE_ADD_DEFAULT_CTAS,
    CuteDslSm120PcieCeAllReduceRing,
    CuteDslSm120PcieCeAllReduceTp2Direct,
    CuteDslSm120PcieCeReduceScatter,
    CuteDslSm120PcieCeRingBase,
    RingAddMode,
    make_pcie_ce_tp_comm,
)
from .ipc_primitives import (
    IPC_BAR_ID,
    TP8_DEFAULT_MAX_CTAS,
    TP8_FLAG_STRIDE_WORDS,
    TP8_MAX_IPC_BLOCKS,
    CuteDslSm120PcieIpcBase,
    add_bf16x2,
    add_completion,
    encode_zero,
    gmem_to_rmem,
    has_zero,
    rmem_to_gmem,
    tp8_signal_layout,
)
from .reduce_scatter import (
    CuteDslSm120PcieReduceScatter,
    CuteDslSm120PcieReduceScatterTp8Flat,
    CuteDslSm120PcieReduceScatterTp8Hier,
)


class TpCollective(enum.Enum):
    ALL_REDUCE = enum.auto()
    REDUCE_SCATTER = enum.auto()


def pcie_tp_comm_regime_key(
    world_size, *, collective: TpCollective, hierarchical=False, band_bytes=None
):
    """Allocation-free host cache discriminator for make_pcie_tp_comm."""
    assert band_bytes is None or (type(band_bytes) is int and band_bytes > 0)
    if world_size == 8 and hierarchical:
        if band_bytes is not None and band_bytes <= TP8_AR_NOFENCE_MAX_BYTES:
            return (True, "nofence")
        if (
            collective is TpCollective.ALL_REDUCE
            and band_bytes is not None
            and band_bytes >= TP8_AR_RING_SYNC_MIN_BYTES
        ):
            return (True, "ring_sync")
        return (True, "sc")
    return (bool(hierarchical),)


def make_pcie_tp_comm(
    grid_x,
    release_columns,
    world_size=4,
    *,
    collective: TpCollective,
    num_warps=4,
    hierarchical=False,
    band_bytes=None,
):
    """Select the concrete PCIe IPC comm strategy (5D host-side tactic dispatch)."""
    assert type(world_size) is int and world_size in (2, 4, 8)
    assert isinstance(collective, TpCollective)
    assert band_bytes is None or (type(band_bytes) is int and band_bytes > 0)
    if world_size == 8:
        if collective is TpCollective.REDUCE_SCATTER:
            if hierarchical:
                barrier_sc = not (
                    band_bytes is not None and band_bytes <= TP8_AR_NOFENCE_MAX_BYTES
                )
                return CuteDslSm120PcieReduceScatterTp8Hier(
                    grid_x,
                    release_columns,
                    num_warps=num_warps,
                    barrier_sc=barrier_sc,
                )
            return CuteDslSm120PcieReduceScatterTp8Flat(
                grid_x, release_columns, num_warps=num_warps
            )
        if hierarchical:
            if band_bytes is not None and band_bytes <= TP8_AR_NOFENCE_MAX_BYTES:
                return CuteDslSm120PcieAllReduceTp8Hier(
                    grid_x,
                    release_columns,
                    num_warps=num_warps,
                    max_ctas=TP8_DEFAULT_MAX_CTAS,
                    barrier_sc=False,
                    ring_sync=False,
                )
            if band_bytes is not None and band_bytes >= TP8_AR_RING_SYNC_MIN_BYTES:
                return CuteDslSm120PcieAllReduceTp8Hier(
                    grid_x,
                    release_columns,
                    num_warps=num_warps,
                    max_ctas=TP8_AR_RING_SYNC_MAX_CTAS,
                    barrier_sc=True,
                    ring_sync=True,
                )
            return CuteDslSm120PcieAllReduceTp8Hier(
                grid_x,
                release_columns,
                num_warps=num_warps,
                max_ctas=TP8_DEFAULT_MAX_CTAS,
                barrier_sc=True,
                ring_sync=False,
            )
        return CuteDslSm120PcieAllReduceTp8Flat(
            grid_x, release_columns, num_warps=num_warps
        )
    if collective is TpCollective.REDUCE_SCATTER:
        return CuteDslSm120PcieReduceScatter(
            grid_x, release_columns, world_size, num_warps=num_warps
        )
    if world_size == 4 and hierarchical:
        return CuteDslSm120PcieAllReduceTp4Hier(
            grid_x, release_columns, num_warps=num_warps
        )
    return CuteDslSm120PcieAllReduceFlat(
        grid_x, release_columns, world_size, num_warps=num_warps
    )


__all__ = [
    "CE_ADD_DEFAULT_CTAS",
    "CuteDslSm120PcieCeAllReduceRing",
    "CuteDslSm120PcieCeAllReduceTp2Direct",
    "CuteDslSm120PcieCeReduceScatter",
    "CuteDslSm120PcieCeRingBase",
    "IPC_BAR_ID",
    "TP4_AR_SHARD_THRESH_PACKS",
    "TP8_AR_NOFENCE_MAX_BYTES",
    "TP8_AR_RING_SYNC_MAX_CTAS",
    "TP8_AR_RING_SYNC_MIN_BYTES",
    "TP8_DEFAULT_MAX_CTAS",
    "TP8_FLAG_STRIDE_WORDS",
    "TP8_MAX_IPC_BLOCKS",
    "CuteDslSm120PcieAllReduceFlat",
    "CuteDslSm120PcieAllReduceTp4Hier",
    "CuteDslSm120PcieAllReduceTp8Flat",
    "CuteDslSm120PcieAllReduceTp8Hier",
    "CuteDslSm120PcieIpcBase",
    "CuteDslSm120PcieReduceScatter",
    "CuteDslSm120PcieReduceScatterTp8Flat",
    "CuteDslSm120PcieReduceScatterTp8Hier",
    "RingAddMode",
    "TpCollective",
    "add_bf16x2",
    "add_completion",
    "encode_zero",
    "gmem_to_rmem",
    "has_zero",
    "make_pcie_ce_tp_comm",
    "make_pcie_tp_comm",
    "pcie_tp_comm_regime_key",
    "rmem_to_gmem",
    "tp8_signal_layout",
]
