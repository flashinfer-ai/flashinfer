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

Properties of the PCIe IPC all-gather launch seed.

Every rank derives the seed from the same pure function, and the launcher
hard-checks the grid it is given, so a seed the launcher rejects fails the call
on every rank. Admission is pinned exactly: ``supports()`` reads ``None`` as
"use another backend". The seed's grids are pinned per world size because each
one is a measured choice, and the tuner, not the seed, is what keeps every
other variant reachable.

Nothing here needs a GPU: no CUDA, no process group.
"""

import pytest

from flashinfer.comm.pcie_ipc_collectives._ag_rs_tuning import candidate_configs
from flashinfer.comm.pcie_ipc_collectives._constants import (
    AG_RS_MAX_BLOCKS,
    AG_RS_MAX_THREADS,
    PACK_BYTES,
)
from flashinfer.comm.pcie_ipc_collectives.all_gather import _TUNING_SPEC
from flashinfer.comm.pcie_ipc_collectives.all_gather_policy import (
    PcieIpcAllGatherLaunchConfig,
    PcieIpcAllGatherVariant,
    _is_launchable,
    get_pcie_ipc_all_gather_launch_config,
)

_RD = PcieIpcAllGatherVariant.RECURSIVE_DOUBLING
_WORLD_SIZES = (2, 4, 8)
_ELEMENT_SIZES = (2, 4)
_MAX_BLOCKS = (1, 2, 3, 8, AG_RS_MAX_BLOCKS)
_COPY_ENGINE_BYTES = 512 * 1024

# One pack to 8 MiB per rank: powers of two, both sides of every thread-count,
# block-count and copy-engine boundary, and the measured hidden 256 and 5120
# BF16 shapes. Payloads below one 512-thread block's worth of packs are
# included on purpose; the TP4 and TP8 seeds launch a full block there.
_PACK_COUNTS = tuple(
    sorted(
        {1 << k for k in range(20)}
        | {n + d for n in (32, 512, 1024, 4096, 16384, 32768) for d in (-1, 1)}
        | {h * rows * 2 // PACK_BYTES for h in (256, 5120) for rows in (18, 144, 288)}
    )
)


def _seed(
    world_size, packs, max_blocks=AG_RS_MAX_BLOCKS, element_size=2, ordered=False
):
    return get_pcie_ipc_all_gather_launch_config(
        world_size,
        packs * PACK_BYTES // element_size,
        max_blocks,
        element_size,
        ordered,
    )


def _inputs(world_sizes=_WORLD_SIZES):
    """Every admitted (world_size, packs, max_blocks, element_size, ordered)."""
    for world_size in world_sizes:
        for packs in _PACK_COUNTS:
            for max_blocks in _MAX_BLOCKS:
                for element_size in _ELEMENT_SIZES:
                    for ordered in (False, True):
                        yield world_size, packs, max_blocks, element_size, ordered


def _payload_scaled_grid(packs, max_blocks):
    """The grid every recursive-doubling seed used before TP4 and TP8 were capped.

    Copied rather than imported, so a change to the TP2 seed fails here.
    """
    if packs <= 1024:
        threads = 64
    elif packs <= 4096:
        threads = 128
    elif packs <= 16384:
        threads = 256
    else:
        threads = 512
    return min(max_blocks, (packs + threads - 1) // threads), threads


@pytest.mark.cpu_only
def test_every_admitted_input_gets_a_launchable_config() -> None:
    """A config the launcher would reject must never leave the policy.

    At one pack per rank a 512-thread block leaves 511 threads idle. The
    kernels grid-stride over packs and every thread still reaches each block
    barrier, so that is legal; the launcher only bounds the grid.
    """
    for world_size, packs, max_blocks, element_size, ordered in _inputs():
        config = _seed(world_size, packs, max_blocks, element_size, ordered)
        assert config is not None, (world_size, packs, max_blocks, element_size)
        assert _is_launchable(world_size, config, max_blocks, ordered), config
        assert 0 < config.blocks <= max_blocks, config


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "world_size,shard_numel,max_blocks,element_size",
    [
        *[(ws, 4096, AG_RS_MAX_BLOCKS, 2) for ws in (0, 1, 3, 5, 6, 7, 16)],
        *[(4, 4096, AG_RS_MAX_BLOCKS, es) for es in (1, 3, 8)],
        *[(4, numel, AG_RS_MAX_BLOCKS, 2) for numel in (0, -8, 4, 4097, 4103)],
        *[(4, 4096, mb, 2) for mb in (0, -1, AG_RS_MAX_BLOCKS + 1)],
    ],
)
def test_unsupported_inputs_are_refused(
    world_size: int, shard_numel: int, max_blocks: int, element_size: int
) -> None:
    """The seed carries admission, so a grid change must not move ``None``."""
    for ordered in (False, True):
        assert (
            get_pcie_ipc_all_gather_launch_config(
                world_size, shard_numel, max_blocks, element_size, ordered
            )
            is None
        )


@pytest.mark.cpu_only
def test_tp8_recursive_doubling_seed_is_one_block_of_512_threads() -> None:
    """A TP8 grid that grows with the payload measured several times slower.

    So the seed stays at one block whatever the payload, including when
    ``max_blocks`` allows more.
    """
    expected = PcieIpcAllGatherLaunchConfig(1, AG_RS_MAX_THREADS, _RD)
    checked = 0
    for _, packs, max_blocks, element_size, ordered in _inputs((8,)):
        if ordered and packs * PACK_BYTES >= _COPY_ENGINE_BYTES:
            continue
        assert _seed(8, packs, max_blocks, element_size, ordered) == expected, (
            packs,
            max_blocks,
            ordered,
        )
        checked += 1
    assert checked


@pytest.mark.cpu_only
def test_tp4_seed_is_recursive_doubling_on_at_most_two_blocks() -> None:
    """``FLAT_PUSH`` is never seeded, and the grid stays at one or two blocks."""
    for _, packs, max_blocks, element_size, ordered in _inputs((4,)):
        config = _seed(4, packs, max_blocks, element_size, ordered)
        useful_blocks = (packs + AG_RS_MAX_THREADS - 1) // AG_RS_MAX_THREADS
        assert config == PcieIpcAllGatherLaunchConfig(
            min(max_blocks, 2, useful_blocks), AG_RS_MAX_THREADS, _RD
        ), (packs, max_blocks)


@pytest.mark.cpu_only
def test_tp2_seed_keeps_the_payload_scaled_grid() -> None:
    """TP2's fastest measured grids grow with the payload, unlike TP4 and TP8."""
    for _, packs, max_blocks, element_size, ordered in _inputs((2,)):
        blocks, threads = _payload_scaled_grid(packs, max_blocks)
        assert _seed(
            2, packs, max_blocks, element_size, ordered
        ) == PcieIpcAllGatherLaunchConfig(blocks, threads, _RD), (packs, max_blocks)


@pytest.mark.cpu_only
def test_copy_engine_is_seeded_only_for_ordered_tp8_from_512_kib() -> None:
    """Only a verified 4+4 TP8 placement can run it; the seed starts at 512 KiB."""
    copy_engine = PcieIpcAllGatherLaunchConfig(
        1, 32, PcieIpcAllGatherVariant.COPY_ENGINE
    )
    for world_size, packs, max_blocks, element_size, ordered in _inputs():
        config = _seed(world_size, packs, max_blocks, element_size, ordered)
        wants_copy_engine = (
            world_size == 8 and ordered and packs * PACK_BYTES >= _COPY_ENGINE_BYTES
        )
        assert (config == copy_engine) == wants_copy_engine, (
            world_size,
            packs,
            ordered,
            config,
        )
    boundary = _COPY_ENGINE_BYTES // PACK_BYTES
    assert _seed(8, boundary, ordered=True) == copy_engine
    assert _seed(8, boundary - 1, ordered=True).variant is _RD


@pytest.mark.cpu_only
def test_flat_push_stays_reachable_from_the_tuner_at_tp4() -> None:
    """The seed never picks it, so the tuner is its only way in."""
    for packs in _PACK_COUNTS:
        for world_size in _WORLD_SIZES:
            variants = {
                config.variant
                for config in candidate_configs(
                    _TUNING_SPEC,
                    world_size=world_size,
                    shard_numel=packs * PACK_BYTES // 2,
                    element_size=2,
                    max_blocks=AG_RS_MAX_BLOCKS,
                )
            }
            has_flat_push = PcieIpcAllGatherVariant.FLAT_PUSH in variants
            assert has_flat_push == (world_size == 4), (world_size, packs)
