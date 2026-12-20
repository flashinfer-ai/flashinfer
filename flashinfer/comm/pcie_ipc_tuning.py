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

Autotuning for the PCIe IPC all-reduce.

The seed in :mod:`~flashinfer.comm.pcie_ipc_policy` is a default, not a
measurement: one crossover, and no constants fitted to any machine. This module
measures the same choice, over the launch configurations the dispatch can
actually reach.

Two properties of the surrounding code shape everything here:

**The autotuner never looks at a kernel's output**, and this kernel family's
characteristic failure is wrong *and* fast. So every candidate is verified
against a reference before it is timed, and the verdict is reduced across the
group -- see :meth:`PcieIpcAllReduceRunner.get_valid_tactics`.

**Every wait in the kernels is an unbounded spin.** Ranks that disagree on the
launch configuration, or that issue different numbers of calls, hang rather
than raise. So the candidate list is a pure function of group-identical
arguments, the verification verdict is reduced before it is used, and the
resolved configuration is checked for group agreement before it is cached.

The policy module keeps three jobs here: admission decides which shapes are
supported at all, and the seed is both tactic ``-1`` and the fallback whenever a
tuned answer cannot be used.
"""

import logging
import os
import threading
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from ..autotuner import (
    DynamicTensorSpec,
    TunableRunner,
    TuningConfig,
    make_bucket_mapper,
)
from ..autotuner.autotuner import _collective_ranks
from .pcie_ipc_topology import PROFILE_ROOTCPLX
from .pcie_ipc_policy import (
    CE_MAX_PIECES,
    MAX_BLOCKS,
    IpcLaunchConfig,
    IpcVariant,
    _is_launchable,
)

logger = logging.getLogger(__name__)

# Baked into every persisted cache key, so renaming it silently invalidates
# every cache file rather than mis-resolving one.
PCIE_IPC_CUSTOM_OP = "flashinfer::pcie_ipc_all_reduce"

# Bump when a variant's meaning, the scratch-region assignment, or the
# candidate encoding changes. The autotuner's own metadata records library and
# driver versions but nothing about this op, and a dev checkout does not move
# the FlashInfer version.
PCIE_IPC_TUNE_VERSION = 3
# Only workspaces that admit stream publication search the additional tactics.
# Preserve their existing namespace without invalidating original-path caches.
# 5: the pipelined ring joined the candidates, and its chunk geometry follows
# the ring's slow hops, which the key now carries.
_PCIE_IPC_MEMOP_TUNE_VERSION = 5

# Not all powers of two: the extra entries are block counts the search selected
# on real hardware, and it cannot converge on a configuration its own grid
# cannot name.
TUNE_BLOCKS: Tuple[int, ...] = (1, 2, 4, 8, 12, 16, 32, 64, 96, 128)
TUNE_THREADS: Tuple[int, ...] = (64, 128, 256, 512, 1024)

# Batch buckets. Floor semantics, so a bucket is always a batch the tuner
# actually measured. Matches the benchmark's default sweep.
TUNE_BATCHES: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)

# Higher than the library defaults, which time too short a span to resolve
# candidates for a collective of this scale.
TUNE_WARMUP = 10
TUNE_REPEAT = 50

# Reference tactic. The autotuner reserves -1 for "the fallback that implements
# any shape"; here that is the policy module's seed configuration.
TABLE_TACTIC = -1

# Inputs are drawn from [0, INIT_MAX_VALUE) so the group sum stays integral and
# exactly representable, which is what lets verification use a zero tolerance
# despite the kernels summing in a different order than NCCL.
INIT_MAX_VALUE = 16


# Above this payload the grid is narrowed before profiling. The screen is a
# *policy* -- "not worth measuring here" -- not a capability claim, so it lives
# here and not in `_is_launchable`: an explicit `config=` naming a screened-out
# configuration must still run. The grid was sized for decode, where measuring
# every candidate is free; at prefill sizes the cost is dominated by candidates
# orders of magnitude off the winner, each still paying full warmup and repeat.
#
# Only the thread count is screened. A block-count bound was tried and removed:
# the block counts that win span the whole grid, so a bound fitted to one fabric
# silently drops another fabric's winner -- tuning faster and running slower,
# with no error. The thread floor stays because it sits below every winner a
# search has picked, with margin rather than fitted to them; guarded by
# `test_the_prefill_screen_keeps_every_measured_prefill_winner`.
PREFILL_SCREEN_BYTES = 4 * 1024 * 1024
PREFILL_MIN_THREADS = 256

# Below this many bytes per rank's chunk the pipelined ring is not measured.
# It pays a flag publication and a cross-stream edge per piece and per step,
# several microseconds each, that the single-piece ring does not. On the
# 8-GPU two-socket fabric it was measured on, 1.5 and 3 MiB chunks ran it
# anywhere from 1.7 % faster to 2.8 % slower than the single-piece ring from
# one run to the next under cold-L2 graph replay, while 6 MiB chunks won every
# run; tuning's warm-L2 timing picked it at 1.5 and 3 MiB all the same.
# Unlike a block-count bound this cannot drop a winner the tuner used to have:
# it only withholds the newer schedule, so a shape below it tunes exactly as
# it did before that schedule existed.
PIPED_MIN_CHUNK_BYTES = 4 * 1024 * 1024


def candidate_tactics(
    world_size: int,
    max_blocks: int = MAX_BLOCKS,
    blocks: Tuple[int, ...] = TUNE_BLOCKS,
    threads: Tuple[int, ...] = TUNE_THREADS,
    numel: Optional[int] = None,
    elem_size: int = 2,
    profile: Optional[str] = None,
    memop_supported: bool = False,
) -> Tuple[Tuple[int, int, int], ...]:
    """Every launch configuration worth profiling for this shape, as tactics.

    A pure function of group-identical arguments, so every rank derives the
    same list in the same order -- which the autotuner's collective profiling
    requires and cannot check. `numel` is group-identical too: every rank
    profiles the same shape.

    `numel=None` means "which configurations can exist at all", not "which are
    worth measuring here", and returns the unscreened grid.
    """
    return _candidate_tactics_cached(
        world_size,
        max_blocks,
        blocks,
        threads,
        numel,
        elem_size,
        profile,
        memop_supported,
    )


@lru_cache(maxsize=None)
def _candidate_tactics_cached(
    world_size, max_blocks, blocks, threads, numel, elem_size, profile, memop_supported
):
    screen = numel is not None and numel * elem_size >= PREFILL_SCREEN_BYTES
    out = []
    for variant in IpcVariant:
        if (
            variant
            in (IpcVariant.COPY_ENGINE_RING_MEMOP, IpcVariant.COPY_ENGINE_RING_PIPED)
            and not memop_supported
        ):
            continue
        # The island schedule's 4+4 grouping describes one topology, and on
        # fabrics it does not describe it measured worse than the flat ring and
        # the SM path it competes with, so leaving it reachable is worse than
        # not having it. `profile=None` means the caller is asking which
        # configurations can exist rather than which to measure here, and does
        # not filter.
        if (
            variant == IpcVariant.COPY_ENGINE_ISLAND
            and profile is not None
            and profile != PROFILE_ROOTCPLX
        ):
            continue
        if (
            variant == IpcVariant.COPY_ENGINE_RING_PIPED
            and numel is not None
            and numel * elem_size < PIPED_MIN_CHUNK_BYTES * world_size
        ):
            continue
        # The pipelined ring's depth is its own small grid, not a block count:
        # depth 3 wins shapes on the fabric it was measured on, and the block
        # grid has no 3.
        depths = (
            tuple(range(1, CE_MAX_PIECES + 1))
            if variant == IpcVariant.COPY_ENGINE_RING_PIPED
            else blocks
        )
        for b in depths:
            if variant == IpcVariant.COPY_ENGINE_RING_MEMOP and b != 1:
                continue
            for t in threads:
                if screen and t < PREFILL_MIN_THREADS:
                    continue
                if _is_launchable(
                    world_size,
                    IpcLaunchConfig(b, t, variant),
                    max_blocks,
                    numel,
                    elem_size,
                ):
                    out.append((int(variant), b, t))
    return tuple(out)


def config_to_tactic(config: IpcLaunchConfig) -> Tuple[int, int, int]:
    """Encode a configuration as a tactic.

    Plain ints, because a tactic has to survive a JSON round-trip: the
    autotuner writes ``[0, 32, 128]`` and reads back ``(0, 32, 128)``.
    Self-describing rather than an index into :func:`candidate_tactics`, so
    editing the grid cannot repoint a persisted entry at a different kernel.
    """
    return (int(config.variant), int(config.blocks), int(config.threads))


def tactic_to_config(tactic: Sequence[int]) -> IpcLaunchConfig:
    """Decode a tactic. Raises ``ValueError`` on anything malformed."""
    if len(tactic) != 3:
        raise ValueError(f"expected a 3-element tactic, got {tactic!r}")
    variant, blocks, threads = (int(v) for v in tactic)
    try:
        return IpcLaunchConfig(blocks, threads, IpcVariant(variant))
    except ValueError as exc:
        raise ValueError(f"tactic {tactic!r} names no variant: {exc}") from exc


def _cache_key_head(
    world_size: int,
    profile: str,
    max_blocks: int,
    max_numel: int,
    memop_supported: bool,
    slow_hops: int = 0,
) -> Tuple:
    head = (
        _PCIE_IPC_MEMOP_TUNE_VERSION if memop_supported else PCIE_IPC_TUNE_VERSION,
        int(world_size),
        str(profile),
        int(max_blocks),
        int(max_numel),
    )
    # Only stream-publication workspaces search the pipelined ring, the one
    # schedule whose geometry follows the slow hops.
    return head + (True, int(slow_hops)) if memop_supported else head


def _workspace_served_configs(
    world_size: int,
    profile: str,
    max_blocks: int,
    max_numel: int,
    memop_supported: bool = False,
    slow_hops: int = 0,
    *,
    group: Optional[dist.ProcessGroup] = None,
) -> Dict[str, Tuple[str, object]]:
    """Restrict a shared store to this runner and workspace, across dtypes."""
    from ..autotuner import AutoTuner

    head = _cache_key_head(
        world_size, profile, max_blocks, max_numel, memop_supported, slow_hops
    )
    # Anchor the extras after the shape tuple and include the dtype separator
    # so a capacity or slow-hop mask cannot match a longer decimal value.
    needle = f"), {repr(head)[:-1]}, "
    served = AutoTuner.get().get_served_configs(PCIE_IPC_CUSTOM_OP, group=group)
    return {
        key: value
        for key, value in served.items()
        if value[0] == PcieIpcAllReduceRunner.__name__ and needle in key
    }


def cache_covers_workspace(
    world_size: int,
    profile: str,
    max_blocks: int,
    max_numel: int,
    memop_supported: bool = False,
    slow_hops: int = 0,
) -> bool:
    """Whether the tuner serves any entry written for this workspace.

    ``max_numel`` is part of the key, so a workspace sized differently from the
    tuned one misses every entry at once rather than a few -- a configuration
    mistake rather than an untuned shape, and no single lookup can tell those
    apart, since the seed is a valid answer either way.

    dtype is not compared: one workspace serves both 2-byte dtypes and each gets
    its own entries, so a match would be required for a cache that covers the
    workspace perfectly well in the dtype the caller is not using.
    """
    return bool(
        _workspace_served_configs(
            world_size, profile, max_blocks, max_numel, memop_supported, slow_hops
        )
    )


def resolve_tuned_config(
    table_config: IpcLaunchConfig,
    tactic,
    world_size: int,
    max_blocks: int,
) -> IpcLaunchConfig:
    """Turn a tactic into a configuration, falling back to the seed.

    The autotuner does not check that a cached tactic can implement the shape
    it is being reused for, so a cache written against a larger ``max_blocks``
    would otherwise reach the launcher's hard checks and raise on every rank in
    the middle of a collective.
    """
    if tactic is None or tactic == TABLE_TACTIC:
        return table_config
    try:
        config = tactic_to_config(tactic)
    except (TypeError, ValueError):
        return table_config
    if not _is_launchable(world_size, config, max_blocks):
        return table_config
    return config


def small_int_initializer(
    shapes: Tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Synthesize profiling inputs that can be compared at zero tolerance.

    The autotuner's default fills tensors with ``rand() * 10 - 5``, which no
    reference can be compared against exactly. Small integers keep the group
    sum exact in both supported dtypes, so verification uses ``torch.equal``
    and cannot mistake a reduction-order difference for a protocol bug. Zero is
    in the range on purpose: the sentinel kernels rewrite real zeros in the
    payload, and that path should be exercised.
    """
    return torch.randint(
        0, INIT_MAX_VALUE, shapes, device=device, dtype=torch.int32
    ).to(dtype)


@lru_cache(maxsize=None)
def pcie_ipc_tuning_config(batches: Tuple[int, ...] = TUNE_BATCHES) -> TuningConfig:
    """Tuning configuration for one bucket set.

    Cached so that the serving-side cache lookup and the tuning-side search
    share one object: the bucket mapper has to be identity-stable or the
    autotuner's profile lookup degenerates.

    Only the batch dimension is dynamic. Hidden stays static so it lands
    verbatim in the cache key -- the configuration follows the payload in bytes,
    and a bucketed hidden would silently reuse another payload's answer.
    """
    return TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=batches,
                map_to_tuning_buckets=make_bucket_mapper(batches, round_map=False),
            ),
        ),
        tensor_initializers=((0, small_int_initializer),),
        # Capture is required, not preferred. Without it the profiler issues
        # each iteration separately, the host cannot keep up with a collective
        # this short, and the span it times is dominated by launch gaps -- it
        # would rank host overhead rather than kernels.
        use_cold_l2_cache=False,
        use_cuda_graph=True,
    )


def default_cache_path(world_size: int) -> str:
    """Where tuned configurations are persisted.

    World size is in the filename as well as the cache key so that a TP4 and a
    TP8 job on the same host never contend for one file.
    """
    import pathlib

    override = os.getenv("FLASHINFER_AUTOTUNE_DIR")
    if override:
        base = pathlib.Path(override)
    else:
        from ..jit.env import FLASHINFER_WORKSPACE_DIR

        base = FLASHINFER_WORKSPACE_DIR / "autotune"
    return str(base / f"pcie_ipc_all_reduce_ws{world_size}.json")


def cache_key_extras(
    world_size: int,
    profile: str,
    max_blocks: int,
    max_numel: int,
    dtype: torch.dtype,
    memop_supported: bool = False,
    slow_hops: int = 0,
) -> Tuple:
    """Everything the autotuner's own cache key leaves out.

    That key is only the bucketed input shapes, so without these a TP4 and a
    TP8 entry at the same shape would collide, a configuration tuned on one
    fabric would be reused on the other, and a cache written for one workspace
    size would be applied to another. ``max_numel`` matters because the epoch
    double buffer places its halves ``world_size * max_numel`` apart, so the
    best block count genuinely depends on it.

    Every field is a workspace immutable or the input dtype, which is what the
    autotuner requires: the tuple must come out the same for the caller's real
    tensors and for the ones it synthesizes.
    """
    return _cache_key_head(
        world_size, profile, max_blocks, max_numel, memop_supported, slow_hops
    ) + (str(dtype),)


def pack_config(config: IpcLaunchConfig) -> int:
    """Pack a configuration into one integer for a cross-rank comparison."""
    return (
        (int(config.variant) << 32) | (int(config.blocks) << 16) | int(config.threads)
    )


# How many candidates the ranking pass keeps. A fixed count, not a "within Nx of
# the best" rule: a threshold makes the number of survivors a function of
# measured floats, and ranks whose lists come out different lengths do not pick
# different kernels, they deadlock in the autotuner's per-tactic timing
# reduction. The pass only has to cut the tail, and the count is generous
# because the cost of being wrong is asymmetric -- too many survivors costs
# tuning time, too few loses a configuration the search can then never choose.
TUNE_SURVIVORS = 48

# Rounds of the ranking pass. One round separates a hopeless candidate from a
# contender but not the contenders from each other, and that matters: with a
# single sample the *set* of survivors is itself a random variable, so the
# fine-ranking sees a different candidate set each run and the final choice
# moves with it. The extra rounds cost a small fraction of the launches the
# survivors then get.
#
# The score is the minimum over the rounds, then MAX-reduced across ranks.
# Minimum because what is estimated is how fast the configuration can go, and a
# sample is only ever inflated -- by a neighbour, a clock excursion, a queued
# launch -- never deflated. MAX because every rank has to truncate to the same
# list: ranks returning different numbers of tactics deadlock in a kernel that
# spins with no timeout. No number of rounds settles a choice between candidates
# that differ by less than the capture domain resolves; those remedies -- pinned
# clocks, a larger repeat, a longer capture window for small shapes -- live
# outside get_valid_tactics.
TUNE_RANK_ROUNDS = 3


def _round_order(n: int, round_index: int) -> Iterable[int]:
    """Candidate indices for one ranking round; odd rounds run backward.

    In one fixed order the first copy-engine candidate always followed the last
    SM candidate, so every sample carried that switch and the minimum kept it.
    Depends only on its arguments, so every rank launches in the same order.
    """
    return reversed(range(n)) if round_index % 2 else range(n)


def reduce_timings(times: "torch.Tensor", group) -> "torch.Tensor":
    """Make every rank rank the candidates identically.

    ``MAX`` because a collective costs what its slowest rank costs; a mean would
    also make the ranks agree, but it would agree on a number no rank observed.

    Agreement is the load-bearing part, not the statistic: the truncated list
    this feeds decides how many times each rank enters the profiler, and the
    autotuner's timing reduction has no check for that. TUNE_SURVIVORS says
    what a rank that truncates to a different length costs the group.
    """
    dist.all_reduce(times, op=dist.ReduceOp.MAX, group=group)
    return times


def reduce_verdict(wrong: "torch.Tensor", group) -> "torch.Tensor":
    """Make every rank agree on which candidates computed the wrong answer.

    ``MAX`` over a per-candidate "was wrong" flag, which is the same decision
    as ``MIN`` over "was right": one rank seeing a mismatch condemns the
    candidate everywhere. A rank-local verdict would let ranks profile
    different candidate sets, and the autotuner's timing reduction then
    deadlocks on the first divergence.

    Corruption is not necessarily uniform across ranks: the cross-island race
    this protocol can produce leaves some of them clean, so a rank-local verdict
    can miss it entirely.

    Factored out so a test can assert the operator without a GPU.
    """
    dist.all_reduce(wrong, op=dist.ReduceOp.MAX, group=group)
    return wrong


MAX_GENERATED_BUCKETS = 14


def generate_tune_batches(
    hidden: int, max_numel: int, elem_size: int = 2
) -> Tuple[int, ...]:
    """A bucket ladder covering everything the workspace admits at this hidden.

    The default ``TUNE_BATCHES`` stops far below the payload a prefill-sized
    ``max_numel`` admits, so every large shape would be served by a measurement
    taken at a much smaller one -- and the configuration does change with the
    payload, the sub-chunk depth chosen at the bottom is not the one that wins
    at the top. Nothing warned, because ``tune_batches`` and ``max_numel`` are
    independent constructor arguments and only one of them is visible at the
    ``tune()`` call.

    So the ladder is derived from ``max_numel`` rather than fixed. Shape:

    * dense at the bottom, where the winning kernel genuinely moves from bucket
      to bucket;
    * dense again through the crossover, where the decision is which *data
      plane* to use and getting it wrong is the expensive mistake;
    * sparse above it -- geometric, so the count stays bounded -- where the
      bandwidth curve is flat, but not absent: the sub-chunk depth still moves
      across the largest payloads.

    ``MAX_GENERATED_BUCKETS`` caps the result, so an unexpectedly large
    ``max_numel`` cannot turn tuning into an all-night job. The bottom is
    thinned first: the decode end is the cheap end to measure, and the one with
    the most redundancy once the winner has settled.
    """
    # No rounding of `top` itself: the whole-pack constraint is on
    # ``batch * hidden``, not on the batch count, and it is already enforced by
    # _admits. Rounding here to a multiple of the pack size sent every
    # workspace whose largest batch is under eight to an empty ladder.
    top = int(max_numel) // int(hidden)
    if top < 1:
        return ()

    ladder = [1, 2, 4, 8, 16, 32, 64, 128]
    b = 256
    while b < top:
        ladder.append(b)
        b *= 4
    ladder.append(top)

    seen = sorted({b for b in ladder if 1 <= b <= top})
    if len(seen) > MAX_GENERATED_BUCKETS:
        head, tail = (
            seen[: len(seen) - MAX_GENERATED_BUCKETS],
            seen[-MAX_GENERATED_BUCKETS:],
        )
        seen = [head[0]] + tail if head else tail
    return tuple(seen)


def tuned_batches_for(
    hidden: int, batches: Tuple[int, ...], max_numel: int
) -> Tuple[int, ...]:
    """Drop buckets that would exceed the workspace at this hidden size."""
    return tuple(b for b in batches if b * hidden <= max_numel)


_no_tune_group_warned = False
_no_tune_group_warned_lock = threading.Lock()


def warn_no_tune_group(stacklevel: int = 2) -> None:
    """Log once per process why a tuning session left this collective untuned.

    Raised from two places that reach the same dead end -- the runner, when the
    autotuner does ask it for candidates, and the workspace, when it declines
    to ask at all. The generic "nothing is tuned" advice does not fit here: the
    caller *is* tuning, so telling them to tune is a dead end. What they are
    missing is the reduction group, and that is what this names.
    """
    global _no_tune_group_warned
    with _no_tune_group_warned_lock:
        if _no_tune_group_warned:
            return
        _no_tune_group_warned = True

    # Keep stacklevel for callers that previously adjusted warning attribution.
    logger.warning(
        "PCIe IPC all-reduce skipped autotuning: no matching "
        "autotune process group is installed on every rank. Call "
        "PcieIpcAllReduceWorkspace.tune(), or install one with "
        "set_autotune_process_group() before entering autotune()."
    )


class PcieIpcAllReduceRunner(TunableRunner):
    """Adapts the all-reduce to the autotuner, and screens candidates first.

    One instance per workspace, built once and kept: the autotuner puts
    ``hash(runner)`` in its in-memory cache key, so a fresh instance per call
    would miss every entry and re-tune.
    """

    def __init__(self, workspace) -> None:
        # A weak-ish coupling on purpose: the runner needs the raw launch and
        # the group, not the public API, whose admission checks would run once
        # per candidate and whose tracing decorator would recurse.
        self._ws = workspace
        # Only the in-process winner depends on membership. Persisted keys
        # stay portable across launches with different global rank numbering.
        self.collective_ranks = _collective_ranks(getattr(workspace, "group", None))
        # Named to end in _cache so the base __hash__ would skip it even if the
        # override below is ever removed.
        self._buf_cache: Dict[Tuple[Tuple[int, ...], torch.dtype], torch.Tensor] = {}

    def __hash__(self) -> int:
        # Everything that changes what this runner does, and nothing that
        # changes per call. The base implementation hashes __dict__ values and
        # would fold in the workspace object's identity, which differs between
        # processes and would defeat the persisted cache.
        ws = self._ws
        return hash(
            (
                type(self).__name__,
                *_cache_key_head(
                    ws.world_size,
                    ws.profile,
                    ws.max_blocks,
                    ws.max_numel,
                    ws.memop_supported,
                    getattr(ws, "slow_hops", 0),
                ),
            )
        )

    def get_cache_key_extras(self, inputs) -> Tuple:
        ws = self._ws
        return cache_key_extras(
            ws.world_size,
            ws.profile,
            ws.max_blocks,
            ws.max_numel,
            inputs[0].dtype,
            ws.memop_supported,
            getattr(ws, "slow_hops", 0),
        )

    def _output_for(self, inp: torch.Tensor) -> torch.Tensor:
        key = (tuple(inp.shape), inp.dtype)
        out = self._buf_cache.get(key)
        if out is None:
            out = torch.empty_like(inp)
            self._buf_cache[key] = out
        return out

    def _table_config(self, inp: torch.Tensor) -> Optional[IpcLaunchConfig]:
        return self._ws.launch_config(inp)

    def can_profile(self, device) -> bool:
        """Whether a real search is safe, as a group decision.

        Reduced rather than read locally because the answer decides how many
        times each rank enters the profiler. Ranks that search different numbers
        of candidates do not disagree, they deadlock.
        """
        from ..autotuner import get_autotune_process_group

        group = get_autotune_process_group()
        ok = group is not None and dist.get_world_size(group) == self._ws.world_size
        flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self._ws.group)
        return bool(flag.item())

    def get_valid_tactics(self, inputs, profile) -> List:
        """Candidates that computed the right answer, in a group-agreed order.

        This is the gate the autotuner does not have. It selects by ``argmin``
        on wall time and never inspects an output, while this kernel family's
        characteristic failure -- a sentinel poll returning stale data rather
        than waiting -- is wrong *and* fast. Screening here rather than during
        profiling keeps the verdict's collective out of the timed window, and
        costs one launch per candidate on a cache miss only.

        Cardinality is the hazard. Every rank must issue exactly these launches
        in exactly this order; an early return between the first launch and the
        verdict reduction leaves peers spinning inside a kernel this rank never
        issued, with no timeout. Hence: a barrier before the first collective
        launch, every persistent buffer allocated before it, and nothing between
        it and the reductions that branches on anything rank-local.
        """
        inp = inputs[0]
        ws = self._ws
        table_config = self._table_config(inp)
        if table_config is None:
            # The autotuner is being asked about a shape the kernels cannot run
            # at all. Nothing to choose between; the caller falls back.
            return [TABLE_TACTIC]

        if not self.can_profile(inp.device):
            # Tuning mode is process-global, so this op can be swept by a
            # caller that only meant to tune its GEMMs. Without a reduction
            # over the candidate timings the ranks would argmin independently
            # and pick different kernels, which this protocol does not survive.
            # Offering only the seed degrades that into a no-op.
            warn_no_tune_group(stacklevel=3)
            return [TABLE_TACTIC]

        tactics = candidate_tactics(
            ws.world_size,
            ws.max_blocks,
            numel=inp.numel(),
            elem_size=inp.element_size(),
            profile=ws.profile,
            memop_supported=ws.memop_supported,
        )
        configs = [table_config] + [tactic_to_config(t) for t in tactics]

        ref = inp.clone()
        dist.all_reduce(ref, group=ws.group)
        out = self._output_for(inp)
        wrong = torch.zeros(len(configs), dtype=torch.int32, device=inp.device)
        # Allocated before the loop, like every other buffer here: the loop body
        # must not allocate. Timing the launches costs nothing extra: this pass
        # already runs every candidate once.
        starts = [
            [torch.cuda.Event(enable_timing=True) for _ in configs]
            for _ in range(TUNE_RANK_ROUNDS)
        ]
        ends = [
            [torch.cuda.Event(enable_timing=True) for _ in configs]
            for _ in range(TUNE_RANK_ROUNDS)
        ]

        # One launch per distinct variant first. The first launch of a kernel
        # loads its module, which shows up as an order-of-magnitude outlier and
        # would demote whichever candidate happened to be that variant's first.
        # Per variant, not per candidate: block and thread counts do not pull in
        # a new module. These are collective launches already, so the barrier
        # goes in front of them: a rank that failed before this point leaves its
        # peers waiting in NCCL, which can be aborted, rather than in a kernel.
        dist.barrier(group=ws.group)
        seen_variants = set()
        for config in configs:
            if config.variant not in seen_variants:
                seen_variants.add(config.variant)
                ws._launch(inp, out, config)

        dist.barrier(group=ws.group)
        for r in range(TUNE_RANK_ROUNDS):
            for i in _round_order(len(configs), r):
                config = configs[i]
                # A kernel that leaves part of the payload unwritten would
                # otherwise show the previous candidate's correct result.
                out.fill_(float("nan"))
                starts[r][i].record()
                ws._launch(inp, out, config)
                ends[r][i].record()
                if r == 0:
                    # Enqueued after the closing event: inside the span, the
                    # ranking would be timing a full-payload compare too.
                    wrong[i] = torch.ne(out, ref).any()
        reduce_verdict(wrong, ws.group)

        verdict = wrong.tolist()
        if verdict[0]:
            # The seed computing the wrong answer is not something to route
            # around: it is what every untuned shape and every cache miss falls
            # back to. The verdict is group-wide, so
            # every rank raises together and the group unwinds cleanly.
            raise RuntimeError(
                "the seed configuration for shape "
                f"{tuple(inp.shape)} ({table_config}) does not match a "
                "reference all-reduce; refusing to tune on top of it"
            )
        # Reading the events synchronises with the device, which is why it
        # happens here and not in the loop above.
        torch.cuda.synchronize(inp.device)
        times = torch.tensor(
            [
                min(
                    starts[r][i].elapsed_time(ends[r][i])
                    for r in range(TUNE_RANK_ROUNDS)
                )
                for i in range(len(configs))
            ],
            dtype=torch.float64,
            device=inp.device,
        )
        reduce_timings(times, ws.group)
        scores = times.tolist()

        survivors = [
            (t, scores[i + 1])
            for i, (t, bad) in enumerate(zip(tactics, verdict[1:], strict=True))
            if not bad
        ]
        # Sorted by measured time, tie-broken on the tactic itself so the order
        # is a function of group-identical inputs alone.
        survivors.sort(key=lambda ts: (ts[1], ts[0]))
        kept = [t for t, _ in survivors[:TUNE_SURVIVORS]]
        # The seed stays first: the autotuner breaks ties toward the earlier
        # element, so this is what makes an exact tie resolve to it.
        return [TABLE_TACTIC] + kept

    def forward(
        self, inputs, tactic=TABLE_TACTIC, do_preparation: bool = False, **kwargs
    ):
        inp = inputs[0]
        out = self._output_for(inp)
        if do_preparation:
            # Buffer now allocated; launching here would make the call counts
            # depend on whether the autotuner decided to prepare.
            return out
        table_config = self._table_config(inp)
        if table_config is None:
            raise RuntimeError(
                f"shape {tuple(inp.shape)} is not one the kernels support; "
                "the tuner must not have been asked about it"
            )
        config = resolve_tuned_config(
            table_config, tactic, self._ws.world_size, self._ws.max_blocks
        )
        self._ws._launch(inp, out, config)
        return out


__all__ = [
    "PCIE_IPC_CUSTOM_OP",
    "PcieIpcAllReduceRunner",
    "PCIE_IPC_TUNE_VERSION",
    "TABLE_TACTIC",
    "TUNE_BATCHES",
    "TUNE_BLOCKS",
    "TUNE_REPEAT",
    "TUNE_THREADS",
    "TUNE_WARMUP",
    "cache_key_extras",
    "candidate_tactics",
    "config_to_tactic",
    "default_cache_path",
    "pack_config",
    "pcie_ipc_tuning_config",
    "reduce_verdict",
    "resolve_tuned_config",
    "small_int_initializer",
    "tactic_to_config",
    "tuned_batches_for",
]
