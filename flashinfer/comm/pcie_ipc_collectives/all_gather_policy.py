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

Launch policy for the PCIe IPC all-gather.

The policy is deliberately a pure, conservative seed. Launch geometry contains
the actual CUDA grid size, not an upper bound that the launcher silently
reduces. Device-specific choices belong in the tuner.
"""

from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from typing import Optional

from ...api_logging import flashinfer_api
from ._constants import AG_RS_MAX_BLOCKS, AG_RS_MAX_THREADS, PACK_BYTES


# Historical seed heuristic in per-rank input bytes. It is not a universal
# measured crossover; tune() compares every admitted variant on this device.
_SEED_COPY_ENGINE_BYTES = 512 * 1024

# Recursive-doubling grid caps, in blocks of AG_RS_MAX_THREADS threads. On an
# 8-GPU PCIe host, one or two blocks stayed close to the fastest grid at TP4
# and TP8 while a grid sized to the payload ran up to several times slower, and
# FLAT_PUSH lost to recursive doubling at TP4 above the latency floor even at
# its own best grid. TP2's fastest grids grew with the payload, so it has no cap.
_SEED_RECURSIVE_DOUBLING_BLOCKS = {4: 2, 8: 1}


class PcieIpcAllGatherVariant(IntEnum):
    """All-gather kernel selected across the FFI boundary."""

    FLAT_PUSH = 0
    RECURSIVE_DOUBLING = 1
    COPY_ENGINE = 2


@dataclass(frozen=True)
class PcieIpcAllGatherLaunchConfig:
    blocks: int
    threads: int
    variant: PcieIpcAllGatherVariant


def _threads_for(num_packs: int) -> int:
    if num_packs <= 1024:
        return 64
    if num_packs <= 4096:
        return 128
    if num_packs <= 16384:
        return 256
    return AG_RS_MAX_THREADS


def _is_launchable(
    world_size: int,
    config: PcieIpcAllGatherLaunchConfig,
    max_blocks: int,
    ordered_4plus4: bool = False,
) -> bool:
    if (
        type(config.blocks) is not int
        or type(config.threads) is not int
        or not isinstance(config.variant, PcieIpcAllGatherVariant)
    ):
        return False
    if not 0 < config.blocks <= max_blocks:
        return False
    if not 32 <= config.threads <= AG_RS_MAX_THREADS or config.threads % 32 != 0:
        return False
    if config.variant == PcieIpcAllGatherVariant.COPY_ENGINE:
        return (
            world_size == 8
            and ordered_4plus4
            and config.blocks == 1
            and config.threads == 32
        )
    if config.variant == PcieIpcAllGatherVariant.FLAT_PUSH:
        return world_size == 4
    return config.variant == PcieIpcAllGatherVariant.RECURSIVE_DOUBLING


@lru_cache(maxsize=None)
@flashinfer_api
def get_pcie_ipc_all_gather_launch_config(
    world_size: int,
    shard_numel: int,
    max_blocks: int = AG_RS_MAX_BLOCKS,
    element_size: int = 2,
    ordered_4plus4: bool = False,
) -> Optional[PcieIpcAllGatherLaunchConfig]:
    """Return a deterministic all-gather launch seed.

    An ordered 4+4 TP8 workspace seeds the copy engine from 512 KiB per rank.
    Every other input seeds recursive doubling, with a grid that depends on the
    world size:

    - TP2: one 16-byte pack per thread, so the grid grows with the payload up
      to ``max_blocks``.
    - TP4: 512 threads and at most two blocks.
    - TP8: one block of 512 threads.

    ``FLAT_PUSH`` is not seeded. ``tune()`` measures every admitted variant and
    grid, including ``FLAT_PUSH``, on the system it runs on.

    Parameters
    ----------
    world_size : int
        Number of ranks in the collective: 2, 4, or 8.
    shard_numel : int
        Number of input elements on each rank. The input must occupy a
        positive, whole number of 16-byte packs.
    max_blocks : int, optional
        Workspace block capacity and launch-grid limit, from 1 to 64.
    element_size : int, optional
        Bytes per element: 2 for BF16/FP16 or 4 for FP32. Defaults to 2.
    ordered_4plus4 : bool, optional
        Whether topology discovery verified the supported TP8 placement with
        logical ranks 0-3 and 4-7 forming the two four-GPU islands. This admits
        the copy-engine variant; otherwise TP8 uses recursive doubling.

    Returns
    -------
    Optional[PcieIpcAllGatherLaunchConfig]
        Conservative launch configuration, or ``None`` for unsupported inputs.
        This is a seed policy, not a device-specific tuning result.
    """
    if world_size not in (2, 4, 8):
        return None
    if element_size not in (2, 4):
        return None
    payload_bytes = shard_numel * element_size
    if shard_numel <= 0 or payload_bytes % PACK_BYTES != 0:
        return None
    if max_blocks <= 0 or max_blocks > AG_RS_MAX_BLOCKS:
        return None

    if world_size == 8 and ordered_4plus4 and payload_bytes >= _SEED_COPY_ENGINE_BYTES:
        return PcieIpcAllGatherLaunchConfig(
            blocks=1,
            threads=32,
            variant=PcieIpcAllGatherVariant.COPY_ENGINE,
        )

    num_packs = payload_bytes // PACK_BYTES
    if world_size == 2:
        threads = _threads_for(num_packs)
        grid_cap = max_blocks
    else:
        threads = AG_RS_MAX_THREADS
        grid_cap = min(max_blocks, _SEED_RECURSIVE_DOUBLING_BLOCKS[world_size])
    blocks = min(grid_cap, (num_packs + threads - 1) // threads)
    config = PcieIpcAllGatherLaunchConfig(
        blocks, threads, PcieIpcAllGatherVariant.RECURSIVE_DOUBLING
    )
    return (
        config
        if _is_launchable(world_size, config, max_blocks, ordered_4plus4)
        else None
    )
