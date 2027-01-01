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

import functools
import hashlib
import json
import logging
import math
import os
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ..api_logging import flashinfer_api
from ..autotuner import (
    AutoTuner,
    TuningConfig,
    _tactic_to_json,
    autotune,
    get_autotune_process_group,
    set_autotune_process_group,
)
from ..trace.templates.comm import pcie_ipc_all_reduce_trace
from ..jit.comm import gen_pcie_ipc_comm_module
from ..utils import register_custom_op
from .pcie_ipc_collectives._constants import AR_MAX_BLOCKS, PACK_BYTES
from .pcie_ipc_collectives._lifecycle import bind_stream, joint_check, release_workspace
from .cuda_ipc import create_shared_buffer, free_shared_buffer
from .pcie_ipc_policy import IpcLaunchConfig, get_pcie_ipc_launch_config
from .pcie_ipc_topology import resolve_pcie_ipc_profile
from .pcie_ipc_tuning import (
    PCIE_IPC_CUSTOM_OP,
    TUNE_REPEAT,
    TUNE_WARMUP,
    generate_tune_batches,
    PcieIpcAllReduceRunner,
    _workspace_served_configs,
    default_cache_path,
    pack_config,
    pcie_ipc_tuning_config,
    TABLE_TACTIC,
    resolve_tuned_config,
    tuned_batches_for,
    warn_no_tune_group,
)

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
# Mirrors the launcher, which hard-checks a 2-byte element size: the kernels
# address whole 16-byte packs and are instantiated for half and nv_bfloat16
# only. Rejecting here turns that into an unsupported shape rather than an
# ICHECK partway through a collective.
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_FileCacheArg = Optional[Union[str, os.PathLike[str], Literal[False]]]
logger = logging.getLogger(__name__)


def _lookup_config(
    tuner: AutoTuner, config: TuningConfig, *, keep_buckets: bool = False
) -> TuningConfig:
    """Match choose_one's bucket mapping and measurement policy for search_cache."""
    overrides = getattr(tuner, "_tuning_overrides_active", False)
    policy = getattr(tuner, "_effective_measure_policy", None)
    if overrides or policy is not None:
        # Both transformations memoize derived configs in the shared tuner.
        with tuner._lock:
            if overrides:
                specs = config.dynamic_tensor_specs
                config = tuner._apply_tuning_overrides(config)
                if keep_buckets:
                    config = replace(config, dynamic_tensor_specs=specs)
            if policy is not None:
                config = tuner._apply_measure_policy(config, policy)
    return config


def _normalize_file_cache_arg(
    value: _FileCacheArg, name: str, default: Optional[str]
) -> Tuple[Optional[str], bool, Optional[str]]:
    """Return the path, whether it uses the default, and any validation error."""
    if value is False:
        return None, False, None
    if value is not None:
        invalid = f"{name} must be a text path, False or None"
        if not isinstance(value, (str, os.PathLike)):
            return None, False, invalid
        try:
            path = os.fspath(value)
        except Exception as exc:
            return None, False, f"{invalid}: {exc}"
        if not isinstance(path, str):
            return None, False, invalid
        if path:
            return path, False, None
    return default, True, None


def _spin_timeout_ns() -> int:
    """``FLASHINFER_PCIE_IPC_TIMEOUT_S``: seconds a rank may wait for a peer.

    Unset or 0 keeps the unbounded wait. Past the deadline the kernel reports
    where it was waiting and traps, so a peer that died fails the step instead
    of hanging it. The value does not change the protocol, so ranks that read
    different values still interoperate.
    """
    raw = os.environ.get("FLASHINFER_PCIE_IPC_TIMEOUT_S", "0")
    try:
        seconds = float(raw)
    except ValueError as e:
        raise ValueError(
            f"FLASHINFER_PCIE_IPC_TIMEOUT_S must be a number of seconds, got {raw!r}"
        ) from e
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(
            "FLASHINFER_PCIE_IPC_TIMEOUT_S must be a finite number of seconds >= 0, "
            f"got {raw!r}"
        )
    # Round up, so a tiny positive value never turns the guard off.
    ns = math.ceil(seconds * 1e9)
    if ns >= 2**64:
        raise ValueError(
            f"FLASHINFER_PCIE_IPC_TIMEOUT_S={raw!r} does not fit in 64-bit nanoseconds"
        )
    return ns


@functools.cache
def get_pcie_ipc_comm_module():
    timeout_ns = _spin_timeout_ns()
    # Without a timeout, call the generator with no argument: benchmarks and
    # tests swap it for zero-argument debug generators.
    spec = (
        gen_pcie_ipc_comm_module(timeout_ns)
        if timeout_ns
        else gen_pcie_ipc_comm_module()
    )
    module = spec.build_and_load()

    @register_custom_op("flashinfer::pcie_ipc_workspace_size", mutates_args=[])
    def workspace_size(
        world_size: int, max_numel: int, elem_size: int, max_blocks: int
    ) -> int:
        return module.pcie_ipc_workspace_size(
            world_size, max_numel, elem_size, max_blocks
        )

    @register_custom_op("flashinfer::pcie_ipc_init", mutates_args=["ipc_ptrs"])
    def init(
        ipc_ptrs: List[int],
        rank: int,
        max_numel: int,
        elem_size: int,
        max_blocks: int,
    ) -> int:
        return module.pcie_ipc_init(ipc_ptrs, rank, max_numel, elem_size, max_blocks)

    @register_custom_op("flashinfer::pcie_ipc_dispose", mutates_args=["handle"])
    def dispose(handle: int) -> None:
        module.pcie_ipc_dispose(handle)

    @register_custom_op("flashinfer::pcie_ipc_all_reduce", mutates_args=["out"])
    def all_reduce(
        handle: int,
        inp: torch.Tensor,
        out: torch.Tensor,
        blocks: int,
        threads: int,
        variant: int,
        enable_pdl: bool,
    ) -> None:
        module.pcie_ipc_all_reduce(
            handle, inp, out, blocks, threads, variant, enable_pdl
        )

    return SimpleNamespace(
        workspace_size=workspace_size,
        init=init,
        dispose=dispose,
        all_reduce=all_reduce,
        memop_supported=module.pcie_ipc_memop_supported,
        set_memop_enabled=module.pcie_ipc_set_memop_enabled,
        set_ce_slow_hops=module.pcie_ipc_set_ce_slow_hops,
    )


class PcieIpcAllReduceWorkspace:
    """Shared workspace for the PCIe IPC all-reduce.

    Allocates one slab per rank, shares it over CUDA IPC, and binds it to the
    kernels. The workspace is sized once and cannot grow, so ``max_numel`` must
    cover the largest collective that will be issued; anything larger must fall
    back to another backend.

    This is a **collective**, and an unusually strict one. The kernels spin on
    peer flags with no timeout and no metadata exchange, so every rank must
    issue the same sequence of calls, with the same shape, dtype and launch
    configuration, in the same order. A rank that skips a call, reorders two,
    or passes a different explicit ``config`` does not get an error -- the
    group hangs, or worse, one rank reads a neighbour's partial sums as if they
    were finished. :meth:`launch_config` is a pure function of shape, dtype and
    the workspace's own immutable attributes precisely so that every rank
    derives the same answer without having to agree on one at runtime; passing
    ``config`` explicitly moves that obligation to the caller.

    One workspace serves **one CUDA stream**. Its epoch and arrival counters
    assume the calls sharing it are totally ordered, which stream order gives
    and concurrent streams do not; the second stream is rejected. Build a
    separate workspace per stream.

    Size ``max_numel`` to the real workload rather than to a round number. The
    epoch double buffer places its two halves ``world_size * max_numel``
    elements apart, so an oversized workspace spreads them further than the
    payload needs and costs measurable time at small batch. The multiplier is
    the world size, not 2 -- rounding ``max_numel`` up by 4x at 8 ranks moves
    the halves 32x the payload apart.

    Parameters
    ----------
    group : ProcessGroup
        Process group whose ranks share the workspace. Every rank must build
        the workspace with identical arguments.
    max_numel : int
        Largest element count that will be all-reduced.
    dtype : torch.dtype
        bfloat16 or float16. Only the element *size* is binding, so one
        workspace serves both.
    max_blocks : int
        Upper bound on the block count any launch may request. Sizes the
        barrier and epoch slots.
    profile : str, optional
        Force the interconnect label (``"rootcplx"`` or ``"pcieswitch"``)
        instead of probing for it. The label does not pick a kernel; it
        partitions the tune cache so two topologies do not read each other's
        measurements. Probing is collective and runs before any allocation.
    ce_slow_hops : int, optional
        Force the mask of ring hops that cross the CPU interconnect (bit h is
        the hop from rank h to rank h+1) instead of deriving it from the probe.
        It shapes the pipelined copy-engine ring's chunks on SM120 and keys the
        tune cache; a wrong mask costs speed, not correctness.
    tune_cache : str, os.PathLike or False, optional
        JSON file to load at construction and save from :meth:`tune`. Defaults
        to a per-world-size file under ``FLASHINFER_AUTOTUNE_DIR`` or the
        workspace directory. Pass ``False`` to disable the file. An attached
        ``autotune_v2`` store takes precedence over any path. A context with
        ``persistent_cache=False`` disables both forms of disk persistence.

    Notes
    -----
    Launch configurations start from a seed default that is workable rather
    than fast (see :mod:`~flashinfer.comm.pcie_ipc_policy`). Tune once to
    replace it with measurements from this machine. With persistence enabled,
    later processes pick them up when the workspace is built. Tuning never changes
    which shapes are supported, only which kernel a supported shape runs.

    Examples
    --------
    >>> ws = PcieIpcAllReduceWorkspace(group=tp_group, max_numel=max_tokens * hidden)
    >>> if ws.supports(x):
    ...     out = ws.all_reduce(x)
    >>> ws.destroy()

    Tuning, once per machine:

    >>> ws.tune([hidden])  # collective; every rank calls it
    """

    def __init__(
        self,
        group: ProcessGroup,
        max_numel: int,
        dtype: torch.dtype = torch.bfloat16,
        max_blocks: int = AR_MAX_BLOCKS,
        profile: Optional[str] = None,
        tune_batches: Optional[Sequence[int]] = None,
        tune_cache: _FileCacheArg = None,
        ce_slow_hops: Optional[int] = None,
    ) -> None:
        # Construction is a staged transaction. Every rank must execute the same
        # sequence of collectives, so a rank that finds a problem does NOT raise
        # where it finds it -- it records an outcome and raises only at the next
        # gather, together with everyone else. Raising early would leave the
        # peers blocked in a collective that their partner has already left.
        self._ipc_ptrs: Optional[List[int]] = None
        self._handle: Optional[int] = None
        self.group = group
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        self.device = torch.device("cuda", torch.cuda.current_device())
        # Bound on first executing use; see _check_stream.
        self._stream: Optional[torch.cuda.Stream] = None
        self.elem_size = 0
        self.max_numel = max_numel
        self.max_blocks = max_blocks
        self.profile = ""
        self.memop_supported = False
        self.slow_hops = 0
        self.profile_reason = ""
        # Exact shape hits avoid both the tuner's global lock and a collective.
        self._tuned: Dict[Tuple[int, int, torch.dtype], IpcLaunchConfig] = {}
        self._tuned_cache_token: Optional[tuple] = None
        self._runner: Optional[PcieIpcAllReduceRunner] = None
        self._tune_group: Optional[ProcessGroup] = None
        # None means "derive a ladder from max_numel at tune() time". An
        # explicit list is honoured as given and only checked for coverage; see
        # _warn_if_coverage_falls_short for why that is a warning, not an error.
        self._tune_batches = (
            None if tune_batches is None else tuple(int(b) for b in tune_batches)
        )
        self._tune_cache_exists = False
        self._tuned_configs_loaded = False
        self._warned_untuned = False
        self._warned_stale_entry = False

        # --- stage 1: local validation, encoded rather than raised -----------
        try:
            # A cold tuner can fail while reading a rank-local blocklist.
            tuner = AutoTuner.get()
            managed_store = tuner.has_managed_store
            disk_enabled = tuner.disk_cache_enabled
            self._tune_cache, is_default, error = _normalize_file_cache_arg(
                tune_cache, "tune_cache", default_cache_path(self.world_size)
            )
        except Exception as exc:
            self._tune_cache = None
            is_default = managed_store = disk_enabled = False
            error = f"{type(exc).__name__}: {exc}"
        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            error = (
                f"world size {self.world_size} unsupported; "
                f"expected one of {_SUPPORTED_WORLD_SIZES}"
            )
        elif dtype not in _SUPPORTED_DTYPES:
            error = f"dtype {dtype} unsupported; expected one of {_SUPPORTED_DTYPES}"
        else:
            self.elem_size = torch.empty((), dtype=dtype).element_size()
            pack_elems = PACK_BYTES // self.elem_size
            if max_numel <= 0 or max_numel % pack_elems != 0:
                # The kernels address the scratch in 16-byte packs, so a
                # capacity that is not a whole number of packs is rejected by
                # the launcher on every call. Catch it here instead.
                error = (
                    f"max_numel must be a positive multiple of {pack_elems} "
                    f"for {dtype}, got {max_numel}"
                )
            elif max_blocks <= 0:
                error = f"max_blocks must be positive, got {max_blocks}"
            elif ce_slow_hops is not None and not (
                0 <= ce_slow_hops < (1 << self.world_size)
            ):
                error = (
                    f"ce_slow_hops must be a mask of {self.world_size} hops, "
                    f"got {ce_slow_hops}"
                )

        # Layout must be identical on every rank, or one of them reads a peer
        # slab at the wrong offsets. Gather the config alongside the outcome so
        # a single collective settles both.
        use_file = disk_enabled and not managed_store
        self._deferred_default = not use_file and is_default
        local = {
            "error": error,
            "max_numel": max_numel,
            "elem_size": self.elem_size,
            "max_blocks": max_blocks,
            "profile": profile,
            "ce_slow_hops": ce_slow_hops,
            # Buckets pick which shape a tuned entry is reused for, so ranks
            # that disagree would resolve different configurations.
            "tune_batches": self._tune_batches,
            # Inactive default paths can differ between ranks.
            "tune_cache": self._tune_cache if use_file else None,
            "managed_store": managed_store,
            "disk_enabled": disk_enabled,
        }
        self._joint_check(local, "validating arguments")

        # --- stage 2: topology, then module + workspace size -----------------
        # Both before any allocation, so an unsupported topology or a failed
        # JIT build costs nothing to unwind.
        try:
            decision = resolve_pcie_ipc_profile(group, requested=profile)
            self.profile = decision.profile
            self.profile_reason = decision.reason
            module = get_pcie_ipc_comm_module()
            local_memop_supported = bool(module.memop_supported())
            nbytes = module.workspace_size(
                self.world_size, max_numel, self.elem_size, max_blocks
            )
        except Exception as e:  # noqa: BLE001 - re-raised jointly below
            nbytes = 0
            self._joint_check({"error": f"{type(e).__name__}: {e}"}, "preparing")
            raise  # unreachable: _joint_check raises on every rank
        # Carry eligibility in the existing preparation exchange. Mixed groups
        # agree on the original protocol without adding a collective to it.
        prepared = self._joint_check(
            {"error": None, "memop_supported": local_memop_supported},
            "preparing",
            require_identical=False,
        )
        self.memop_supported = self.world_size in (4, 8) and all(
            entry["memop_supported"] for entry in prepared
        )
        # Only the pipelined ring reads the mask, and only stream-publication
        # groups run it. Every rank derived it from the same gathered probe.
        if self.memop_supported:
            self.slow_hops = (
                decision.slow_hops if ce_slow_hops is None else int(ce_slow_hops)
            )

        # --- stage 3: allocate and share, then bind --------------------------
        # NOTE: create_shared_buffer() runs its own all_gather_object and
        # barrier internally. A failure *inside* it leaves the group in a state
        # this constructor cannot repair; that is a property of the shared
        # helper, not something worked around here.
        self._ipc_ptrs = create_shared_buffer(nbytes, group=group)
        bind_error: Optional[str] = None
        try:
            self._handle = module.init(
                self._ipc_ptrs, self.rank, max_numel, self.elem_size, max_blocks
            )
            if self.memop_supported:
                module.set_memop_enabled(self._handle, True)
                if self.slow_hops:
                    module.set_ce_slow_hops(self._handle, self.slow_hops)
            # init() zeroes this rank's slab; no peer may push into it until
            # every rank has done so.
            torch.cuda.synchronize(self.device)
        except Exception as e:  # noqa: BLE001 - re-raised jointly below
            bind_error = f"{type(e).__name__}: {e}"

        # Whether to tear down is a group decision: the cleanup itself contains
        # barriers, so one rank must never enter it alone.
        try:
            self._joint_check({"error": bind_error}, "binding the workspace")
        except Exception:
            self.destroy()
            raise

        # --- stage 4: agree on the configurations available for replay ------
        try:
            self._init_tuning()
        except Exception:
            self.destroy()
            raise
        dist.barrier(group=group)

    def _joint_check(
        self, local: dict, what: str, *, require_identical: bool = True
    ) -> List[dict]:
        """Gather per-rank outcomes and fail the whole group, or none of it.

        Raises the same error on every rank, so the caller can rely on all
        ranks taking the same branch afterwards. Capability outcomes may differ
        when require_identical is false; callers receive the successful entries
        and choose one protocol for the whole group.
        """
        return joint_check(
            self.group,
            self.world_size,
            local,
            what,
            collective_name="pcie ipc workspace",
            require_identical=require_identical,
        )

    @property
    def handle(self) -> int:
        if self._handle is None:
            raise RuntimeError("workspace has been destroyed")
        return self._handle

    def _check_stream(self) -> None:
        """Bind the workspace to one stream, and reject use from another.

        The workspace carries mutable protocol state -- the epoch that selects
        which half of the scratch a call stages through, and the arrival
        counter that commits it. Both are advanced by the kernels themselves
        and are only well defined if the calls that share this workspace are
        totally ordered. Stream order gives that; two streams do not, and
        concurrent calls would interleave their epoch reads and commits and
        silently corrupt each other.

        Capture is exempt: `torch.cuda.graph` records on a side stream but
        nothing executes, and the captured nodes form a linear chain that
        replays in order. Replaying such a graph concurrently with other calls
        on the same workspace is still unsupported and cannot be checked from
        here.
        """
        self._stream = bind_stream(self.device, self._stream, "all_reduce")

    def rebind_stream(self) -> None:
        """Allow the next call to come from a different stream.

        The workspace rejects a second stream because it cannot tell "used
        sequentially from another stream" from "used concurrently", and only
        the latter is unsafe. A caller that knows the previous stream's work
        has completed -- because it synchronized, or recorded and waited on an
        event -- can say so here and move the binding.

        This is an assertion by the caller, not a check: calling it without
        actually ordering the two streams reintroduces the corruption it exists
        to prevent.
        """
        self._stream = None

    def launch_config(self, inp: torch.Tensor) -> Optional[IpcLaunchConfig]:
        """Seed launch configuration for ``inp``, or ``None`` if unsupported.

        The seed is a default, not a measurement -- see
        :mod:`~flashinfer.comm.pcie_ipc_policy`. :meth:`tuned_launch_config`
        is what returns a measured answer once :meth:`tune` has run.

        Depends only on shape, dtype and the workspace's own immutable
        attributes, never on rank-local state: every rank must reach the same
        answer or the collective deadlocks.

        Raises
        ------
        ValueError
            If ``inp`` is not on the workspace's device. This is deliberately
            not reported as "unsupported": a caller checking :meth:`supports`
            reads ``False`` as "use another backend", so answering ``False``
            here would turn a local bug into a silent fallback on one rank --
            and one rank taking a different branch hangs the rest.
        """
        # Checked before the workspace state so the diagnosis is the same
        # whether or not the workspace is still alive.
        if inp.device != self.device:
            raise ValueError(
                f"input is on {inp.device} but the workspace was built on {self.device}"
            )
        if self._handle is None:
            return None
        if inp.dtype not in _SUPPORTED_DTYPES:
            return None
        if inp.element_size() != self.elem_size:
            return None
        if not inp.is_contiguous() or inp.dim() == 0:
            return None
        numel = inp.numel()
        if numel > self.max_numel:
            return None
        return get_pcie_ipc_launch_config(
            self.world_size, numel, self.elem_size, self.max_blocks
        )

    def supports(self, inp: torch.Tensor) -> bool:
        """Whether the kernels can run ``inp`` at all.

        A capability question -- dtype, contiguity, workspace capacity, and
        enough payload for the reduce-scatter to give every rank a share. It
        does not mean the shape has been measured on this machine; call
        :meth:`tune` for that.

        Raises the same way :meth:`launch_config` does on a device mismatch --
        that is a caller bug, not an unsupported shape.

        Autotuning never changes this answer: it only picks a faster
        configuration for a shape that is already supported.
        """
        return self.launch_config(inp) is not None

    def _init_tuning(self) -> None:
        """Build the runner and load any persisted configurations. Collective."""
        self._runner = PcieIpcAllReduceRunner(self)
        tuner = AutoTuner.get()
        path = self._tune_cache
        exists = (
            path is not None
            and not tuner.has_managed_store
            and tuner.disk_cache_enabled
            and os.path.isfile(path)
        )
        # Whether the file is there has to be a group fact before anyone acts
        # on it: half a group running tuned configurations and half running the
        # seed is a hang, not a slowdown.
        self._joint_check(
            {"error": None, "cache": exists, "managed_store": tuner.has_managed_store},
            "checking the tune cache",
        )
        self._tune_cache_exists = exists
        error = None
        try:
            if exists and path is not None:
                tuner.load_configs(path, group=self.group)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        self._verify_tuning_agreement(error, managed=tuner.has_managed_store)

    def _cache_source_label(self) -> str:
        tuner = AutoTuner.get()
        if tuner.has_managed_store:
            return "the attached autotune_v2 store"
        if self._tune_cache is not None and tuner.disk_cache_enabled:
            return self._tune_cache
        return "the in-memory autotune cache"

    def _warn_stale_tuned_entry(self, tactic) -> None:
        """Say once that the cache holds entries this build no longer accepts."""
        if self._warned_stale_entry:
            return
        self._warned_stale_entry = True
        logger.warning(
            f"PCIe IPC all-reduce ignored a tuned entry from {self._cache_source_label()}: "
            f"tactic {tactic!r} is not launchable in this build, so this shape "
            "falls back to a seed configuration. The cache key still matches, "
            "so this is not a stale workspace -- it is a cache written before "
            "the set of legal configurations narrowed. Re-tune to regain the "
            "measured configurations; other shapes in the same cache may still "
            "be in use, so the loss is partial and otherwise unsignalled."
        )

    def _warn_if_untuned(self) -> None:
        """Say once that this workspace resolved to seed configurations.

        Two causes with different fixes, so two messages: a machine nobody
        tuned, or a cache keyed for a different workspace (see
        :func:`~flashinfer.comm.pcie_ipc_tuning.cache_covers_workspace`).

        On the cold path only, so the steady state is untouched: a serving loop
        reaches this at most once per distinct shape, and the flag makes it once
        per workspace. Warning here rather than in ``__init__`` keeps it tied to
        actually using the kernels, not to building a workspace the caller may
        never route to.
        """
        if self._tuned_configs_loaded or self._warned_untuned:
            return
        self._warned_untuned = True
        source = self._cache_source_label()
        if self._tune_cache_exists and source == self._tune_cache:
            # Stream-publication workspaces also key on the ring's slow hops,
            # which follow the rank-to-GPU mapping and can be pinned with
            # ce_slow_hops= so tuning and serving agree.
            hops = (
                f", stream publication, slow_hops={self.slow_hops:#x}"
                if self.memop_supported
                else ""
            )
            logger.warning(
                f"PCIe IPC all-reduce loaded {source} but it holds no "
                f"entry for this workspace ({self.world_size} ranks, "
                f"max_numel={self.max_numel}, max_blocks={self.max_blocks}, "
                f"profile={self.profile}{hops}); it was tuned for a different one, so "
                "every shape falls back to a seed configuration. Re-tune with "
                "this workspace's parameters, or build it with the ones the "
                "cache was written for."
            )
        else:
            logger.warning(
                "PCIe IPC all-reduce is running seed launch configurations: "
                f"no entry for this workspace ({self.world_size} ranks) in "
                f"{source}. Call workspace.tune([hidden]) on every rank."
            )

    def _served_configs(self) -> Dict[str, Tuple[str, object]]:
        return _workspace_served_configs(
            self.world_size,
            self.profile,
            self.max_blocks,
            self.max_numel,
            self.memop_supported,
            self.slow_hops,
            group=self.group,
        )

    def _cache_digest(
        self, served: Optional[Dict[str, Tuple[str, object]]] = None
    ) -> str:
        """Compare the same workspace's winners across rank-local cache roots."""
        if served is None:
            served = self._served_configs()
        entries = [
            (key, runner, _tactic_to_json(tactic))
            for key, (runner, tactic) in sorted(served.items())
        ]
        payload = json.dumps(
            entries, sort_keys=True, separators=(",", ":"), default=repr
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def tuned_launch_config(self, inp: torch.Tensor) -> Optional[IpcLaunchConfig]:
        """Launch configuration for ``inp``, measured if one has been persisted.

        Admission is asked first and is final: a shape the kernels cannot run
        returns ``None`` here too, whatever the cache holds.

        Inside an ``autotune(True)`` context this runs the search; outside one
        it is a lookup. Same split as the other tunable ops in this library.
        """
        return self._tuned_launch_config(inp, allow_file_reload=True)

    def _sync_tuned_cache(self, tuner: AutoTuner) -> None:
        token = tuner.get_served_cache_token(
            PCIE_IPC_CUSTOM_OP, self._runner.collective_ranks
        )
        if token != self._tuned_cache_token:
            self._tuned.clear()
            self._tuned_configs_loaded = bool(self._served_configs())
            self._tuned_cache_token = token

    def _tuned_launch_config(
        self,
        inp: torch.Tensor,
        *,
        allow_file_reload: bool,
        lookup_only: bool = False,
        tuning_config: Optional[TuningConfig] = None,
        keep_buckets: bool = True,
        profiled_shapes: Optional[set[Tuple[int, int]]] = None,
    ) -> Optional[IpcLaunchConfig]:
        seed = self.launch_config(inp)
        if seed is None:
            return None
        tuner = AutoTuner.get()
        key = (inp.numel(), inp.shape[-1], inp.dtype)
        sync_exc: Optional[Exception] = None
        try:
            self._sync_tuned_cache(tuner)
        except Exception as exc:
            # A warm serving peer skips resolution entirely. Only cold or
            # tuning lookups can report failures through the reduction.
            if not lookup_only and not tuner.is_tuning_mode and key in self._tuned:
                raise
            self._tuned.clear()
            sync_exc = exc
        # The hot cache is skipped while tuning, so a search that has more
        # shapes to cover is not short-circuited by an earlier answer.
        if sync_exc is None and (lookup_only or not tuner.is_tuning_mode):
            cached = self._tuned.get(key)
            if cached is not None:
                return cached
        # Resolving is collective and reads the verdict back to the host, so it
        # cannot happen inside a graph capture. Say that here: the CUDA-level
        # failure is "Cannot copy between CPU and CUDA tensors during CUDA
        # graph capture", which names neither this workspace nor the fix.
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"the launch configuration for shape {tuple(inp.shape)} dtype "
                f"{inp.dtype} has not been resolved yet, and resolving it "
                "inside a CUDA graph capture is not possible: the ranks agree "
                "on it with a collective whose result is read back on the "
                "host. Call workspace.prepare() with every shape you intend to "
                "capture -- after tune(), which clears this cache -- or pass "
                "config= explicitly at the call site."
            )
        config = self._resolve_tuned(
            inp,
            seed,
            tuner,
            allow_file_reload=allow_file_reload,
            lookup_only=lookup_only,
            tuning_config=tuning_config,
            keep_buckets=keep_buckets,
            profiled_shapes=profiled_shapes,
            lookup_exc=sync_exc,
        )
        # Profiling may have replaced a bucket shared with older exact hits.
        if tuner.is_tuning_mode:
            self._sync_tuned_cache(tuner)
        self._tuned[key] = config
        return config

    def _resolve_tuned(
        self,
        inp: torch.Tensor,
        seed: IpcLaunchConfig,
        tuner,
        *,
        allow_file_reload: bool = True,
        lookup_only: bool = False,
        tuning_config: Optional[TuningConfig] = None,
        keep_buckets: bool = True,
        profiled_shapes: Optional[set[Tuple[int, int]]] = None,
        lookup_exc: Optional[Exception] = None,
    ) -> IpcLaunchConfig:
        """Cold path: search or look up, then make the group agree."""
        hidden = inp.shape[-1]
        batch = inp.numel() // hidden
        tuning = tuner.is_tuning_mode and not lookup_only
        can_profile = tuning and self._runner.can_profile(inp.device)
        config = seed
        if can_profile:
            # Every rank must still execute choose_one's collectives even
            # when a local cache refresh failed.
            if tuning_config is None:
                tuning_config = pcie_ipc_tuning_config(self._batches_for(hidden))
            if profiled_shapes is not None:
                profiled_shapes.add((batch, hidden))
            _, tactic = tuner.choose_one(
                PCIE_IPC_CUSTOM_OP, [self._runner], tuning_config, [inp]
            )

        if lookup_exc is None:
            try:
                if not can_profile:
                    # tune() supplies its effective config. Other lookups keep
                    # the workspace ladder unless prepare() overrode buckets.
                    base_config = None
                    if tuning_config is None:
                        base_config = pcie_ipc_tuning_config(self._batches_for(hidden))
                        tuning_config = _lookup_config(
                            tuner, base_config, keep_buckets=keep_buckets
                        )
                    # An enclosing autotune context may belong to another operator and
                    # may have replaced the global file cache. Without a matching
                    # distributed tune group, profiling this collective is unsafe.
                    # Restore the workspace's explicit tune cache before lookup.
                    if tuning:
                        # The runner would have said this had it been asked for
                        # candidates; short-circuiting before ``choose_one`` is what
                        # would otherwise swallow it. It is the actionable half of the
                        # diagnosis -- the caller is tuning, so "go tune" is not.
                        warn_no_tune_group(stacklevel=5)
                        if (
                            allow_file_reload
                            and self._tune_cache_exists
                            and self._tune_cache is not None
                            and not getattr(tuner, "has_managed_store", False)
                            and getattr(tuner, "disk_cache_enabled", True)
                        ):
                            tuner.load_configs(self._tune_cache, group=self.group)
                    lookup_args = PCIE_IPC_CUSTOM_OP, [self._runner], ((batch, hidden),)
                    hit, _, tactic, _ = tuner.search_cache(
                        *lookup_args, tuning_config, inputs=[inp]
                    )
                    if (
                        not hit
                        and tactic == TABLE_TACTIC
                        and tuner.is_tuning_mode
                        and base_config is not None
                        and tuning_config.cuda_graph_profile_replays
                        != base_config.cuda_graph_profile_replays
                        and tuner._v2_local.replay_report is None
                    ):
                        # An unrelated tune may time a different number of replays.
                        # Retry only that field, preserving the bucket and v2 policy.
                        fallback = replace(
                            tuning_config,
                            cuda_graph_profile_replays=base_config.cuda_graph_profile_replays,
                        )
                        _, _, tactic, _ = tuner.search_cache(
                            *lookup_args, fallback, inputs=[inp]
                        )
                config = resolve_tuned_config(
                    seed, tactic, self.world_size, self.max_blocks
                )
                if tactic != TABLE_TACTIC and config is seed:
                    # A matching key with an unusable value: world size, profile,
                    # max_blocks, max_numel, dtype and the tune version are all in the
                    # key, so the legal set narrowed without the version moving with it.
                    #
                    # Worth its own message because the two existing ones cannot reach
                    # it: both are gated on `_tuned_configs_loaded`, which is settled
                    # from the loaded *keys*, so they ask "did anyone tune this?" and
                    # not "is this value still legal?". The loss is otherwise silent
                    # and partial -- some shapes keep their tuned configuration, others
                    # quietly drop to the seed.
                    self._warn_stale_tuned_entry(tactic)
            except Exception as exc:
                config = seed
                lookup_exc = exc

        # Unconditional, even when the cache missed and `config is seed`. The
        # ranks would otherwise have to agree on whether to run this collective
        # before running it, and disagreeing about that is the hang it exists
        # to prevent. It costs one small reduction per distinct shape.
        packed = pack_config(config)
        bounds = torch.tensor(
            [packed, -packed, 1 if lookup_exc is not None else 0],
            dtype=torch.int64,
            device=self.device,
        )
        dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=self.group)
        if int(bounds[2]) != 0:
            lookup_error = (
                f"{type(lookup_exc).__name__}: {lookup_exc}"
                if lookup_exc is not None
                else None
            )
            try:
                self._joint_check(
                    {"error": lookup_error},
                    "resolving tuned launch configuration",
                    require_identical=False,
                )
            except ValueError:
                if (
                    isinstance(lookup_exc, RuntimeError)
                    and tuner._v2_local.strict_replay
                ):
                    raise lookup_exc from None
                raise
        if int(bounds[0]) != -int(bounds[1]):
            # Fall back rather than raise: the seed is a pure function, so it
            # is agreed by construction and the group stays alive.
            logger.warning(
                "ranks resolved different tuned configurations for shape "
                f"{tuple(inp.shape)}; falling back to the seed configuration. "
                f"Check {self._cache_source_label()} and re-tune on every rank."
            )
            return seed
        if config is seed and not tuner.is_tuning_mode:
            self._warn_if_untuned()
        return config

    @flashinfer_api(trace=pcie_ipc_all_reduce_trace)
    def all_reduce(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        config: Optional[IpcLaunchConfig] = None,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        """Out-of-place all-reduce.

        Parameters
        ----------
        inp : torch.Tensor
            Contiguous CUDA tensor whose byte size is a multiple of 16.
        out : torch.Tensor, optional
            Destination. Allocated when omitted.
        config : IpcLaunchConfig, optional
            Launch geometry and kernel selection. Resolved from the tune cache
            or the seed when omitted; pass one explicitly only to benchmark or
            to reach a kernel neither would choose. Ranks that disagree on it
            hang -- see the collective contract in the class docstring.
        enable_pdl : bool
            Programmatic dependent launch. **Currently rejected.** The TP8
            block kernel triggers launch completion before it writes its
            island ack and barrier flag, so a dependent kernel could start
            while this call's protocol state is still being written.

        Returns
        -------
        torch.Tensor
            The reduced tensor.

        Raises
        ------
        ValueError
            If the kernels cannot run this shape. Check :meth:`supports` first
            and fall back to another backend.
        """
        if config is None:
            config = self.tuned_launch_config(inp)
            if config is None:
                raise ValueError(
                    f"unsupported shape {tuple(inp.shape)} dtype {inp.dtype} "
                    f"at {self.world_size} ranks; check supports() first"
                )
        self._check_stream()
        # Raise rather than fall back: a device mismatch is a caller bug, and
        # silently opting this rank out would hang every other rank.
        if inp.device != self.device:
            raise ValueError(
                f"input is on {inp.device} but the workspace was built on {self.device}"
            )
        if out is None:
            out = torch.empty_like(inp)
        elif out.device != self.device:
            raise ValueError(
                f"output is on {out.device} but the workspace was built on "
                f"{self.device}"
            )
        self._launch(inp, out, config, enable_pdl)
        return out

    def _launch(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        config: IpcLaunchConfig,
        enable_pdl: bool = False,
    ) -> None:
        """Issue one collective with an explicit configuration.

        The launch without the admission, device and stream checks around it.
        Callers that have already done those -- the tuner, which sweeps many
        configurations over one validated pair of buffers -- use this so the
        checks do not run once per candidate.
        """
        get_pcie_ipc_comm_module().all_reduce(
            self.handle,
            inp,
            out,
            config.blocks,
            config.threads,
            int(config.variant),
            enable_pdl,
        )

    def prepare(
        self,
        shapes: Sequence[Tuple[int, int]],
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Dict[Tuple[int, int], Optional[IpcLaunchConfig]]:
        """Resolve the launch configuration for each shape now. **Collective.**

        Resolution is lazy by default: the first call at a given shape looks the
        configuration up and then makes the group agree on it, which costs one
        small reduction whose verdict is read back on the host. That is fine in
        eager mode and impossible inside a CUDA graph capture, so a shape first
        used inside a capture fails to capture.

        This moves that work to a point the caller chooses. During profiling,
        shapes invalidated by a later measurement are resolved again before
        returning. Afterwards every listed shape is served from the in-process
        cache, so a capture of it touches no collective at all.

        Call it **after** :meth:`tune`, which clears that cache, and list every
        shape that will be captured: shapes left out are still resolved lazily
        and still cannot be captured. Serving frameworks pad the batch to the
        bucket they capture, so list the padded sizes, not the real ones.

        Parameters
        ----------
        shapes : sequence of (batch, hidden)
            Shapes to resolve. Every rank must pass the same list in the same
            order -- resolution is collective, so a rank with a different list
            deadlocks the group rather than disagreeing.
        dtype : torch.dtype
            Which of the two supported dtypes to resolve for. The cache is
            keyed by dtype, so resolve each one that will be used.

        Returns
        -------
        dict
            ``{(batch, hidden): config}``, with ``None`` for shapes the kernels
            do not support -- those fall back to another backend at call time
            and never reach a capture.
        """
        shapes = [(int(batch), int(hidden)) for batch, hidden in shapes]
        # A coordinated store switch can leave one rank on its original store.
        # Agree on misses before a warm rank can skip a peer's reduction.
        tuner = AutoTuner.get()
        token = tuner.get_served_cache_token(
            PCIE_IPC_CUSTOM_OP, self._runner.collective_ranks
        )
        cache_stale = token != self._tuned_cache_token
        cold_shapes = (
            ()
            if cache_stale
            else tuple(
                i
                for i, (batch, hidden) in enumerate(shapes)
                if (batch * hidden, hidden, dtype) not in self._tuned
            )
        )
        entries = self._joint_check(
            {
                "error": None,
                "shapes": shapes,
                "dtype": str(dtype),
                "cache_stale": cache_stale,
                "cold_shapes": cold_shapes,
            },
            "preparing launch configurations",
            require_identical=False,
        )
        mismatched = {
            key: [entry[key] for entry in entries]
            for key in ("shapes", "dtype")
            if any(entry[key] != entries[0][key] for entry in entries)
        }
        if mismatched:
            raise ValueError(
                "every rank must use identical collective arguments, "
                f"but these differ: {mismatched}"
            )
        if any(entry["cache_stale"] for entry in entries):
            self._tuned.clear()
            self._tuned_configs_loaded = bool(self._served_configs())
            self._tuned_cache_token = token
        else:
            for i in {i for entry in entries for i in entry["cold_shapes"]}:
                batch, hidden = shapes[i]
                self._tuned.pop((batch * hidden, hidden, dtype), None)

        resolved: Dict[Tuple[int, int], Optional[IpcLaunchConfig]] = {}
        # Reuse can_profile's collective verdict on retry. The local tune
        # group alone may differ between ranks.
        profiled_shapes: set[Tuple[int, int]] = set()
        for batch, hidden in shapes:
            probe = torch.empty((batch, hidden), dtype=dtype, device=self.device)
            resolved[(batch, hidden)] = self._tuned_launch_config(
                probe, allow_file_reload=True, profiled_shapes=profiled_shapes
            )
        # A later measurement can replace an earlier shape's bucket. Replay
        # evicted shapes without profiling again or advancing the generation.
        if AutoTuner.get().is_tuning_mode:
            for (batch, hidden), config in resolved.items():
                if config is None or (batch * hidden, hidden, dtype) in self._tuned:
                    continue
                probe = torch.empty((batch, hidden), dtype=dtype, device=self.device)
                pass1_profiled = (batch, hidden) in profiled_shapes
                resolved[batch, hidden] = self._tuned_launch_config(
                    probe,
                    allow_file_reload=False,
                    lookup_only=True,
                    keep_buckets=not pass1_profiled,
                )
        return resolved

    def tune(
        self,
        hiddens: Sequence[int],
        *,
        dtype: torch.dtype = torch.bfloat16,
        cache: _FileCacheArg = None,
        tune_group=None,
        warmup: int = TUNE_WARMUP,
        repeat: int = TUNE_REPEAT,
    ) -> Dict[Tuple[int, int], IpcLaunchConfig]:
        """Measure the launch configuration for every tuned shape. Collective.

        Ranks check their arguments and reduce timings over a gloo subgroup
        so every rank picks the same kernel. Each rank publishes its winners
        to the active ``autotune_v2`` store. When using a separate JSON file,
        only rank zero writes it.

        Every rank must call this with identical arguments, and clocks should be
        pinned first (``nvidia-smi -lgc``): boost drift is larger than the
        differences being ranked.

        Parameters
        ----------
        hiddens : Sequence[int]
            Hidden sizes to tune -- the ones this job will actually run. There
            is no default: admission does not constrain the hidden size, so
            there is no finite set to enumerate, and guessing would quietly tune
            a shape nobody uses.

            The **batch** dimension is not here. It comes from ``tune_batches``
            on the constructor, because the buckets have to be the same on the
            tuning side and the lookup side, which makes them a property of the
            workspace rather than of one call.
        dtype : torch.dtype
            Which of the two supported dtypes to measure. Both are 2 bytes so
            the traffic is identical, but they take different conversion paths.
        cache : str, os.PathLike or False, optional
            Override the workspace's JSON path for this save, or pass
            ``False`` to skip JSON reads and writes during this call.
            An active ``autotune_v2`` store or ``persistent_cache=False``
            context takes precedence.
        tune_group : ProcessGroup, optional
            Group used to reduce per-candidate timings so every rank picks the
            same winner. Built here as a gloo subgroup when the workspace spans
            the default process group; must be supplied otherwise, because
            ``new_group`` is collective over the *default* group and building
            one here would hang a job whose workspace is a strict subgroup.
        warmup, repeat : int
            Untimed and timed iterations per candidate. ``warmup`` must be
            nonnegative and ``repeat`` positive. This collective needs more
            samples than the library defaults to distinguish fast candidates.

        Returns
        -------
        dict
            ``{(hidden, batch): config}`` for every shape that was measured, so
            the caller can see what tuning actually covered and what it chose.

        Raises
        ------
        ValueError
            If ranks disagree on arguments or winners, sample counts are
            invalid, no requested shape is supported, or a full run cannot
            persist a managed winner.
        """
        # Everything the collective profiling contract requires to match, in
        # one gather. A blocklist set on one rank alone silently shortens that
        # rank's candidate list, and the timing reduction then deadlocks on the
        # first divergence.
        try:
            if type(warmup) is not int:
                raise ValueError("warmup must be an integer")
            if type(repeat) is not int:
                raise ValueError("repeat must be an integer")
            # A nonmember sees size -1 even if another rank sees the expected size.
            if (
                tune_group is not None
                and dist.get_world_size(tune_group) != self.world_size
            ):
                raise ValueError(
                    f"tune_group spans {dist.get_world_size(tune_group)} ranks but "
                    f"the workspace spans {self.world_size}"
                )
            hiddens = tuple(int(h) for h in hiddens)
            tuner = AutoTuner.get()
            path, is_default, error = _normalize_file_cache_arg(
                cache, "cache", self._tune_cache
            )
            managed = tuner.has_managed_store
            if managed or not tuner.disk_cache_enabled:
                path = None
            local = {
                "error": error,
                "hiddens": hiddens,
                "dtype": str(dtype),
                # No file was loaded at construction. Only rank zero uses its
                # deferred default, but all ranks must agree to save.
                "cache": True
                if path is not None and is_default and self._deferred_default
                else path,
                "managed_store": managed,
                "warmup": warmup,
                "repeat": repeat,
                "tune_group": getattr(tune_group, "group_name", None),
                "tune_batches": self._tune_batches,
                "blocklist": os.environ.get("FLASHINFER_TACTICS_BLOCKLIST", ""),
            }
        except Exception as exc:
            # Invalid arguments may themselves be unsafe to serialize.
            local = {
                "error": f"{type(exc).__name__}: {exc}",
                "cache": None,
                "managed_store": False,
            }
        self._joint_check(local, "starting a tuning run")

        if warmup < 0 or repeat <= 0:
            raise ValueError("warmup must be nonnegative and repeat must be positive")
        insufficient_samples = warmup < TUNE_WARMUP or repeat < TUNE_REPEAT

        if tune_group is None:
            tune_group = self._make_tune_group()

        # A legacy hit cannot satisfy managed persistence. Restore the caller's
        # replay sources before comparing even the buckets we did not tune.
        with (
            tuner.managed_tuning() if managed else nullcontext(),
            tuner._suppress_managed_publish()
            if insufficient_samples
            else nullcontext(),
        ):
            results, covered_keys, error = self._run_tuning(
                hiddens, dtype, path, tune_group, warmup, repeat
            )
        self._verify_tuning_agreement(error, managed=managed, covered_keys=covered_keys)
        # What makes this worth refusing rather than warning is stated to the
        # caller below. The mechanism is not: the copy-engine path has several
        # internal streams and kernels to load, which a shortened warmup does
        # not absorb, so too few samples can pick the wrong data plane outright
        # rather than merely a worse block count within the right one.
        if insufficient_samples:
            if self.rank == 0 and (managed or path is not None):
                logger.warning(
                    f"not persisting the tuned configurations: they were "
                    f"measured with warmup={warmup} repeat={repeat}, below the "
                    f"defaults ({TUNE_WARMUP}/{TUNE_REPEAT}). Too few samples "
                    f"can pick the wrong variant outright, and a file written "
                    f"here is indistinguishable from a good one to every "
                    f"process that later loads it. The results are live in this "
                    f"process; re-run at the default counts to persist them."
                )
        elif path is not None:
            save_error = None
            save_refusal: Optional[Tuple[str, str]] = None
            if self.rank == 0:
                try:
                    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                    reason = tuner._save_configs_with_status(path, group=self.group)
                    if reason is not None:
                        save_refusal = (path, reason)
                except Exception as exc:  # noqa: BLE001 - re-raised collectively
                    save_error = f"{type(exc).__name__}: {exc}"
            entries = self._joint_check(
                {"error": save_error, "refusal": save_refusal},
                "saving the tuning cache",
                require_identical=False,
            )
            refusal = entries[0]["refusal"]
            if refusal is not None:
                refused_path, reason = refusal
                logger.warning(
                    f"not persisting the tuned configurations to {refused_path}: "
                    f"{reason} The results are live in this process."
                )
        return results

    @contextmanager
    def _tuning_preparation(self, what: str):
        """Agree on rank-local preparation before any peer enters a collective."""
        local: dict = {"error": None}
        try:
            yield local
        except Exception as exc:
            local["error"] = f"{type(exc).__name__}: {exc}"
        self._joint_check(local, what)

    def _run_tuning(
        self,
        hiddens: Sequence[int],
        dtype: torch.dtype,
        path: Optional[str],
        tune_group: ProcessGroup,
        warmup: int,
        repeat: int,
    ) -> Tuple[Dict[Tuple[int, int], IpcLaunchConfig], set[str], Optional[str]]:
        tuner = AutoTuner.get()
        previous_group = get_autotune_process_group()
        previous_counts = (tuner.warmup, tuner.repeat)
        set_autotune_process_group(tune_group)
        # The library defaults time too short a span to resolve candidates at
        # this operator's scale.
        tuner.warmup, tuner.repeat = warmup, repeat
        covered: List[Tuple[int, int, TuningConfig]] = []
        skipped: List[int] = []
        try:
            for hidden in hiddens:
                with ExitStack() as stack:
                    with self._tuning_preparation("preparing tuning batches") as local:
                        requested = self._batches_for(hidden)
                        if self._tune_batches is not None:
                            self._warn_if_coverage_falls_short(requested, hidden, dtype)
                        batches = [
                            b
                            for b in tuned_batches_for(
                                hidden, requested, self.max_numel
                            )
                            if self.launch_config(
                                torch.empty(
                                    (b, hidden), dtype=dtype, device=self.device
                                )
                            )
                            is not None
                        ]
                        local["batches"] = batches
                        if batches:
                            torch.cuda.synchronize(self.device)
                            self.rebind_stream()
                            buckets = tuple(sorted(set(batches)))
                            tuning_config = pcie_ipc_tuning_config(buckets)
                            stack.enter_context(
                                autotune(True, tuning_buckets=buckets, round_up=False)
                            )
                            lookup_config = _lookup_config(tuner, tuning_config)
                    if not batches:
                        # Recorded rather than skipped silently: the call would
                        # otherwise return cleanly having measured nothing.
                        skipped.append(hidden)
                        continue
                    for batch in batches:
                        with self._tuning_preparation("preparing tuning inputs"):
                            inp = torch.randint(
                                0,
                                16,
                                (batch, hidden),
                                dtype=torch.int32,
                                device=self.device,
                            ).to(dtype)
                        tuner.choose_one(
                            PCIE_IPC_CUSTOM_OP, [self._runner], tuning_config, [inp]
                        )
                        covered.append((hidden, batch, lookup_config))
        finally:
            tuner.warmup, tuner.repeat = previous_counts
            # Restore rather than clear: a caller may be tuning something else
            # around this.
            set_autotune_process_group(previous_group)

        if skipped:
            message = (
                f"tune() measured nothing for hidden {skipped} at "
                f"{self.world_size} ranks: the kernels do not support those "
                "shapes, and tuning does not widen what is supported."
            )
            if not covered:
                raise ValueError(message)
            logger.warning(message)

        # Winners live in the in-memory cache now, so drop anything this
        # workspace resolved from the seed.
        self._tuned.clear()
        self._tuned_configs_loaded = True
        dist.barrier(group=self.group)
        results = {}
        error = None
        covered_keys = set()
        # Keep the measured mapping and policy after the inner context exits.
        for hidden, batch, lookup_config in covered:
            with self._tuning_preparation("preparing tuned lookup"):
                inp = torch.empty((batch, hidden), dtype=dtype, device=self.device)
            results[hidden, batch] = self._tuned_launch_config(
                inp,
                allow_file_reload=path is not None,
                lookup_only=True,
                tuning_config=lookup_config,
            )
            # Finish every collective lookup even if one rank cannot persist.
            if tuner.has_managed_store and error is None:
                try:
                    file_key = tuner.ensure_managed_winner(
                        PCIE_IPC_CUSTOM_OP,
                        self._runner,
                        [inp],
                        lookup_config,
                    )
                    if file_key is not None:
                        covered_keys.add(file_key)
                except Exception as exc:
                    error = f"managed cache write failed for {(hidden, batch)}: {exc}"
        return results, covered_keys, error

    def _verify_tuning_agreement(
        self,
        error: Optional[str],
        *,
        managed: bool,
        covered_keys: Optional[set[str]] = None,
    ) -> None:
        # Managed roots may differ after a partial write or tuning another
        # subgroup. Only buckets measured by this call must already agree.
        local: dict = {"error": error}
        try:
            # Restore the caller's token too: the next lookup must not replace
            # the group's coverage verdict with a rank-local one.
            token = AutoTuner.get().get_served_cache_token(
                PCIE_IPC_CUSTOM_OP, self._runner.collective_ranks
            )
            if token != self._tuned_cache_token:
                self._tuned.clear()
                self._tuned_cache_token = token
            served = self._served_configs()
            local["covers"] = bool(served)
            local["digest"] = self._cache_digest(served)
            if managed and covered_keys is not None:
                local["covered_digest"] = self._cache_digest(
                    {k: served[k] for k in covered_keys if k in served}
                )
        except Exception as exc:
            local["error"] = error or f"{type(exc).__name__}: {exc}"
        entries = self._joint_check(
            local,
            "loading the tune cache"
            if covered_keys is None
            else "finishing a tuning run",
            require_identical=not managed,
        )
        digests_match = len({e["digest"] for e in entries}) == 1
        self._tuned_configs_loaded = digests_match and all(e["covers"] for e in entries)
        if (
            managed
            and covered_keys is not None
            and len({e["covered_digest"] for e in entries}) != 1
        ):
            raise ValueError(
                "ranks disagree on tuned configurations for covered buckets"
            )
        if not digests_match:
            logger.warning(
                "PCIe IPC managed stores differ across ranks. Per-shape agreement "
                "will fall back to the seed for conflicting configurations until "
                "tune() repairs those buckets on every rank."
            )

    def _make_tune_group(self):
        """A gloo subgroup for reducing candidate timings.

        gloo because the reduction carries one float64 and an NCCL collective
        immediately after a spin-waiting IPC kernel is exactly the interference
        a timing loop does not want.
        """
        if self._tune_group is not None:
            return self._tune_group
        ranks = dist.get_process_group_ranks(self.group)
        if len(ranks) != dist.get_world_size():
            raise ValueError(
                "tune() cannot build its own reduction group for a workspace "
                "that spans a strict subgroup: new_group() is collective over "
                "the default process group, so every process would have to "
                "call it. Pass tune_group= built by all ranks instead."
            )
        self._tune_group = dist.new_group(ranks=ranks, backend="gloo")
        return self._tune_group

    def _batches_for(self, hidden: int) -> Tuple[int, ...]:
        """Single source for the ladder: the tuning search and the serving
        lookup must agree on it exactly, so both read it from here rather than
        each deriving it.
        """
        if self._tune_batches is not None:
            return self._tune_batches
        ladder = generate_tune_batches(hidden, self.max_numel, self.elem_size)
        # A workspace too small to hold even one row at this hidden yields an
        # empty ladder, and an empty bucket set is rejected outright by
        # autotune(). Such a shape is not admissible anyway -- the caller is
        # about to be told so -- but the lookup path reaches here first, so give
        # it a one-bucket ladder rather than an exception from three frames down.
        return ladder or (1,)

    def _warn_if_coverage_falls_short(
        self, batches: Sequence[int], hidden: int, dtype: torch.dtype
    ) -> None:
        """Say when an explicit bucket list leaves the top of the range untuned.

        Buckets map with floor semantics, so a shape above the largest one is
        served by whatever was measured there. That is fine when the gap is
        small and wrong when it is two orders of magnitude: at hidden 6144 the
        default list stops at 1.5 MiB, and the configuration it picks there runs
        a 96 MiB collective 30% slower than the one measured at 96 MiB.

        A warning rather than an error, because tuning only the decode range is
        a legitimate choice -- a deployment that never issues a prefill
        collective has no reason to pay for measuring one.
        """
        if not batches:
            return
        elem = torch.empty((), dtype=dtype).element_size()
        tuned_bytes = max(batches) * hidden * elem
        admitted_bytes = self.max_numel * elem
        if tuned_bytes * 8 >= admitted_bytes:
            return
        logger.warning(
            f"tuning stops at {max(batches)} rows ({tuned_bytes >> 20} MiB at "
            f"hidden {hidden}) but this workspace admits up to "
            f"{admitted_bytes >> 20} MiB. Buckets map downwards, so every "
            f"larger shape will run the configuration measured at the top of "
            f"this list. Pass tune_batches covering the shapes you serve, or "
            f"leave it unset to have the ladder derived from max_numel."
        )

    def destroy(self) -> None:
        """Release the handle and the shared slab.

        Collective: every rank must call this, and the peer unmapping is
        separated from the free by a barrier inside ``free_shared_buffer``.
        """
        release_workspace(
            self,
            dispose=lambda handle: get_pcie_ipc_comm_module().dispose(handle),
            free=free_shared_buffer,
        )
        if self._tune_group is not None:
            dist.destroy_process_group(self._tune_group)
            self._tune_group = None
        self._tuned.clear()

    def __enter__(self) -> "PcieIpcAllReduceWorkspace":
        return self

    def __exit__(self, *exc_info) -> None:
        self.destroy()
