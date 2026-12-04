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

"""Pipeline choice, token buckets, shared workspaces and launches of the
``mxfp4_w4a4_sm100`` kernel.

Every call runs one of the pipelines in ``programs/``, chosen per call from the
token count ``T``, ``T * top_k`` and the expert geometry (:func:`pipeline_for`).
All pipelines read the same prepared weights (:func:`prepare_weights`), so a
layer holds one copy of its experts whatever the token count.

A *group* is one expert geometry and token ceiling on one device. Its token
counts ``1 .. max_tokens`` split into *buckets*: maximal ranges served by one
pipeline with one compile key. :meth:`Group.prepare` compiles every bucket,
allocates one workspace per pipeline sized for the largest token count that
pipeline serves, and launches every bucket once on a dummy problem, eagerly; a
call then only looks up its plan (cached per token count) and launches. Groups
are shared by every layer of that geometry on the device, so the workspaces are
too: calls of one group must run in stream order on one stream, as the layers
of a model do.
"""

from __future__ import annotations

import functools
import importlib
import sys
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import torch

# Pipeline modules (programs/<name>.py).
COMPACT_DECODE = "compact_decode"
SMALL_BATCH = "small_batch"
DECODE_MULTIBOX = "decode_multibox"
DECODE_BULK_MULTIBOX = "decode_bulk_multibox"
PREFILL_BLOCKED = "prefill_blocked"
PREFILL_NMAJOR_MEDIUM = "prefill_nmajor_medium"
PREFILL_NMAJOR_WIDE = "prefill_nmajor_wide"
PREFILL_EP = "prefill_ep"
PIPELINES = (
    COMPACT_DECODE,
    SMALL_BATCH,
    DECODE_MULTIBOX,
    DECODE_BULK_MULTIBOX,
    PREFILL_BLOCKED,
    PREFILL_NMAJOR_MEDIUM,
    PREFILL_NMAJOR_WIDE,
    PREFILL_EP,
)

# Routing modes of the pipelines.
ROUTING_FROM_LOGITS = 0  # DeepSeek-V3 routing from fp32 logits + bias
ROUTING_PRECOMPUTED = 2  # given top-k ids + weights

# Plans cached per group (token counts), most recently used first out.
_PLAN_CACHE_SIZE = 512


class Geometry(NamedTuple):
    """Expert geometry of a layer (all pipelines are specialized on it)."""

    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    num_local_experts: int


def pipeline_for(num_tokens: int, g: Geometry) -> Optional[str]:
    """The pipeline that runs a ``num_tokens`` call of geometry ``g``, or ``None``
    when no pipeline of this kernel covers it.

    Range rules on ``T``, ``T * top_k``, the intermediate size and whether the
    layer holds every expert; nothing depends on the call's data.
    """
    t, i = num_tokens, g.intermediate_size
    e, el, h = g.num_experts, g.num_local_experts, g.hidden_size
    tk = t * g.top_k
    if el == e and 256 <= i < 1024 and 8192 <= tk < 32768:
        return PREFILL_NMAJOR_MEDIUM
    if el == e and i >= 1024 and 2048 <= tk < 65536:
        return PREFILL_NMAJOR_WIDE
    if el < e:
        # At intermediate size 256 too, compact decode + blocked prefill beat the
        # small-batch pipeline on an expert-parallel slice (up to 1.2x at 129..4088
        # assignments); compact decode also beats the blocked pipeline up to 24
        # tokens there.
        if i >= 1024 or i <= 256:
            if tk <= 64 or (i <= 256 and t <= 24):
                return COMPACT_DECODE if t <= 36 and i <= 2048 else None
            return PREFILL_BLOCKED if tk <= 4096 else PREFILL_EP
        return SMALL_BATCH if t < 512 else PREFILL_EP
    if t == 1:
        # One token: the compact pipeline needs no grid-wide rendezvous.
        return COMPACT_DECODE if i <= 2048 else None
    if tk <= 128:
        if i == 256 and h % 256 == 0:
            return COMPACT_DECODE
        if i <= 256:
            return SMALL_BATCH
        return COMPACT_DECODE if i <= 2048 else None
    if i <= 256:
        # Above T * top_k = 128 the blocked prefill is faster than the small-batch
        # pipeline at every token count (measured to T = 128 on SM100 and SM103).
        return PREFILL_BLOCKED
    if i <= 512 and tk <= 384:
        return DECODE_MULTIBOX
    if i > 512 and tk <= 256:
        return DECODE_BULK_MULTIBOX
    return PREFILL_BLOCKED


def uncovered_token_count(g: Geometry, max_tokens: int) -> Optional[int]:
    """The smallest token count in ``1 .. max_tokens`` no pipeline covers, or ``None``."""
    for t in range(1, max_tokens + 1):
        if pipeline_for(t, g) is None:
            return t
    return None


@functools.cache
def _module(name: str):
    return importlib.import_module(f"{__package__}.programs.{name}")


# ---------------------------------------------------------------------------
# Weights: one layout for every pipeline
# ---------------------------------------------------------------------------


def _interleave_w13(w: torch.Tensor, intermediate_size: int) -> torch.Tensor:
    """Rows ``[up (0..I-1); gate (I..2I-1)]`` -> per 128-row tile ``[64 up | 64 gate]``."""
    num_experts = w.shape[0]
    rest = w.shape[2:]
    up = w[:, :intermediate_size].reshape(
        num_experts, intermediate_size // 64, 64, *rest
    )
    gate = w[:, intermediate_size:].reshape(
        num_experts, intermediate_size // 64, 64, *rest
    )
    return (
        torch.cat([up, gate], dim=2)
        .reshape(num_experts, 2 * intermediate_size, *rest)
        .contiguous()
    )


def _k_step_major(w: torch.Tensor) -> torch.Tensor:
    """``[E, N, K/2]`` packed rows -> k-step-major slabs ``[E][K/256][N][128 B]``
    (same shape and bytes): every (128-row, 256-element) TMA box is one contiguous
    16 KB block."""
    num_experts, rows, packed = w.shape
    return (
        w.reshape(num_experts, rows, packed // 128, 128)
        .permute(0, 2, 1, 3)
        .contiguous()
        .reshape(num_experts, rows, packed)
    )


def _swizzle_sf(sf: torch.Tensor) -> torch.Tensor:
    """``[E, R, C]`` UE8M0 scales (``R % 128 == 0``, ``C % 4 == 0``) -> tcgen05
    scale-factor atom order, same shape."""
    num_experts, rows, cols = sf.shape
    v = sf.reshape(num_experts, rows // 128, 4, 32, cols // 4, 4)
    return v.permute(0, 1, 4, 3, 2, 5).contiguous().reshape(num_experts, rows, cols)


def prepare_weights(
    w1_q: torch.Tensor,
    w1_sf: torch.Tensor,
    w2_q: torch.Tensor,
    w2_sf: torch.Tensor,
    intermediate_size: int,
) -> Dict[str, torch.Tensor]:
    """The weight layout every pipeline reads, from canonical MXFP4 weights.

    ``w1_q`` ``uint8 [E, 2I, H/2]`` (packed E2M1, rows ``[up; gate]``), ``w1_sf``
    ``uint8 [E, 2I, H/32]`` (UE8M0, linear), ``w2_q`` ``uint8 [E, H, I/2]``,
    ``w2_sf`` ``uint8 [E, H, I/32]``. W13 rows are interleaved ``[64 up | 64
    gate]`` per 128-row tile; both weights are stored k-step-major; the scales
    are in the tcgen05 scale-factor atom order.
    """
    return {
        "w13": _k_step_major(_interleave_w13(w1_q, intermediate_size)),
        "w13_sf": _swizzle_sf(_interleave_w13(w1_sf, intermediate_size)),
        "w2": _k_step_major(w2_q.contiguous()),
        "w2_sf": _swizzle_sf(w2_sf.contiguous()),
    }


# ---------------------------------------------------------------------------
# Groups: buckets, workspaces, launches
# ---------------------------------------------------------------------------


class Bucket(NamedTuple):
    lo: int
    hi: int
    pipeline: str
    key: Tuple[Any, ...]


def plan_for(num_tokens: int, g: Geometry, num_sms: int):
    """The launch plan (``programs/_plan.Plan``) of a ``num_tokens`` call."""
    name = pipeline_for(num_tokens, g)
    if name is None:
        raise ValueError(f"no pipeline covers num_tokens={num_tokens} of {g}")
    return name, _module(name).plan(num_tokens, *g, num_sms)


def buckets_for(g: Geometry, max_tokens: int, num_sms: int) -> Tuple[Bucket, ...]:
    """Token counts ``1 .. max_tokens`` as maximal ranges of one pipeline and one
    compile key."""
    out: List[Bucket] = []
    for t in range(1, max_tokens + 1):
        name, plan = plan_for(t, g, num_sms)
        if out and out[-1].pipeline == name and out[-1].key == plan.key:
            out[-1] = out[-1]._replace(hi=t)
        else:
            out.append(Bucket(t, t, name, plan.key))
    return tuple(out)


def _numel(shape: Tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


class Group:
    """Compiled programs, workspaces and plans of one geometry and token
    ceiling on one device (shared by every layer of that geometry)."""

    def __init__(
        self, device: torch.device, g: Geometry, max_tokens: int, num_sms: int
    ):
        self.device = device
        self.geometry = g
        self.max_tokens = max_tokens
        self.num_sms = num_sms
        self.buckets: Tuple[Bucket, ...] = ()
        self.programs: Dict[Tuple[str, Tuple[Any, ...]], Any] = {}
        self.arenas: Dict[str, Dict[str, torch.Tensor]] = {}
        self.derived: Dict[str, Dict[str, torch.Tensor]] = {}
        self.dummies: Dict[str, torch.Tensor] = {}
        self.state = "new"  # "new" -> "ready" | "failed"
        self.error: Optional[str] = None
        self.seconds: Dict[str, float] = {}
        self._plans: "OrderedDict[int, tuple]" = OrderedDict()
        self._lock = threading.Lock()

    # -- preparation (eager only) ------------------------------------------
    def prepare(self, weights: Dict[str, torch.Tensor]) -> None:
        """Compile every bucket, allocate the workspaces and launch every bucket
        once on a dummy problem in both routing modes (eagerly, synchronized).
        ``weights``: a prepared weight view of this geometry on this device."""
        with self._lock:
            if self.state == "ready":
                return
            if self.state == "failed":
                raise RuntimeError(self.error)
            try:
                with torch.cuda.device(self.device):
                    self._prepare(weights)
            except Exception as exc:
                self.state = "failed"
                self.error = f"{type(exc).__name__}: {exc}"[:2000]
                self._release()
                raise
            self.state = "ready"

    def _release(self) -> None:
        """Drop the workspaces of a failed preparation (the group stays cached
        with its ``error`` and never launches). Their memory returns to the
        caching allocator in stream order, after any warm-up launch already
        queued on them."""
        self.arenas = {}
        self.derived = {}
        self.dummies = {}
        self._plans.clear()

    def _prepare(self, weights: Dict[str, torch.Tensor]) -> None:
        g = self.geometry
        start = time.perf_counter()
        self.buckets = buckets_for(g, self.max_tokens, self.num_sms)
        self.seconds["plan"] = time.perf_counter() - start

        start = time.perf_counter()
        for b in self.buckets:
            id_ = (b.pipeline, b.key)
            if id_ not in self.programs:
                self.programs[id_] = (
                    _module(b.pipeline).plan(b.hi, *g, self.num_sms).build()
                )
        self.seconds["compile"] = time.perf_counter() - start

        start = time.perf_counter()
        # One workspace per pipeline, sized for the largest call it serves.
        sizes: Dict[str, Dict[str, Tuple[int, torch.dtype, Optional[int]]]] = {}
        largest: Dict[str, int] = {}
        for b in self.buckets:
            largest[b.pipeline] = max(largest.get(b.pipeline, 0), b.hi)
            spec = _module(b.pipeline).plan(b.hi, *g, self.num_sms).workspace
            pipe = sizes.setdefault(b.pipeline, {})
            for name, (shape, dtype, fill) in spec.items():
                n = _numel(shape)
                if name not in pipe or pipe[name][0] < n:
                    pipe[name] = (n, dtype, fill)
        for pipeline, pipe in sizes.items():
            arena: Dict[str, torch.Tensor] = {}
            for name, (n, dtype, fill) in pipe.items():
                if fill is None:
                    continue
                if fill == 0:
                    arena[name] = torch.zeros(n, dtype=dtype, device=self.device)
                else:
                    arena[name] = torch.full(
                        (n,), fill, dtype=dtype, device=self.device
                    )
            self.arenas[pipeline] = arena
            module = _module(pipeline)
            derive = getattr(module, "derive_workspace", None)
            if derive is not None:
                plan = module.plan(largest[pipeline], *g, self.num_sms)
                self.derived[pipeline] = derive(
                    self._views(pipeline, plan.workspace), self.device
                )
        e, k = g.num_experts, g.top_k
        t = self.max_tokens
        self.dummies = {
            "logits": torch.zeros(t, e, dtype=torch.float32, device=self.device),
            "bias": torch.zeros(e, dtype=torch.float32, device=self.device),
            "ids": torch.zeros(t, k, dtype=torch.int32, device=self.device),
            "weights": torch.zeros(t, k, dtype=torch.float32, device=self.device),
        }
        torch.cuda.synchronize(self.device)
        self.seconds["allocate"] = time.perf_counter() - start

        start = time.perf_counter()
        self._warm_up(weights)
        self.seconds["warm_up"] = time.perf_counter() - start

    def _views(self, pipeline: str, spec) -> Dict[str, torch.Tensor]:
        arena = self.arenas[pipeline]
        derived = self.derived.get(pipeline, {})
        views = {}
        for name, (shape, _dtype, fill) in spec.items():
            if fill is None:
                if name in derived:
                    views[name] = derived[name]
                continue
            views[name] = arena[name][: _numel(shape)].view(shape)
        return views

    def _warm_up(self, weights: Dict[str, torch.Tensor]) -> None:
        """First launch of every bucket outside any capture (module load, kernel
        attributes), on all-zero activations, whose output must be exactly zero."""
        g = self.geometry
        e, k = g.num_experts, g.top_k
        for b in self.buckets:
            t = b.lo
            hidden = torch.zeros(
                t, g.hidden_size, dtype=torch.bfloat16, device=self.device
            )
            ids = (torch.arange(t * k, dtype=torch.int32, device=self.device) % e).view(
                t, k
            )
            topk_weights = torch.full(
                (t, k), 1.0 / k, dtype=torch.float32, device=self.device
            )
            logits = torch.zeros(t, e, dtype=torch.float32, device=self.device)
            for mode in (ROUTING_PRECOMPUTED, ROUTING_FROM_LOGITS):
                out = torch.empty(
                    t, g.hidden_size, dtype=torch.bfloat16, device=self.device
                )
                self.launch(
                    hidden,
                    logits if mode == ROUTING_FROM_LOGITS else None,
                    None,
                    ids if mode == ROUTING_PRECOMPUTED else None,
                    topk_weights if mode == ROUTING_PRECOMPUTED else None,
                    weights,
                    out,
                    local_expert_offset=0,
                    n_group=1,
                    topk_group=1,
                    routed_scaling_factor=1.0,
                    routing_mode=mode,
                )
                torch.cuda.synchronize(self.device)
                if bool(out.any()):
                    raise RuntimeError(
                        f"warm-up of the {b.pipeline} pipeline (num_tokens={t}, "
                        f"routing_mode={mode}) on all-zero activations produced a "
                        "nonzero output"
                    )

    # -- per call ------------------------------------------------------------
    def _plan(self, num_tokens: int) -> tuple:
        entry = self._plans.get(num_tokens)
        if entry is None:
            name, plan = plan_for(num_tokens, self.geometry, self.num_sms)
            program = self.programs.get((name, plan.key))
            if program is None:
                raise RuntimeError(
                    f"no compiled program for num_tokens={num_tokens} ({name}); "
                    "the group was prepared for a different token ceiling"
                )
            entry = (
                name,
                _module(name).launch,
                program,
                self._views(name, plan.workspace),
                plan.params,
            )
            self._plans[num_tokens] = entry
            if len(self._plans) > _PLAN_CACHE_SIZE:
                self._plans.popitem(last=False)
        else:
            self._plans.move_to_end(num_tokens)
        return entry

    def launch(
        self,
        hidden_states: torch.Tensor,
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        topk_ids: Optional[torch.Tensor],
        topk_weights: Optional[torch.Tensor],
        weights: Dict[str, torch.Tensor],
        output: torch.Tensor,
        *,
        local_expert_offset: int,
        n_group: int,
        topk_group: int,
        routed_scaling_factor: float,
        routing_mode: int,
    ) -> str:
        """Run one call into ``output``; returns the pipeline that ran it.

        No allocation, compilation, synchronization or device query: safe under
        CUDA-graph capture once :meth:`prepare` has run. The routing inputs the
        mode does not consume may be ``None`` (dummies of the right shape are
        passed)."""
        t = int(hidden_states.shape[0])
        name, launch, program, ws, params = self._plan(t)
        d = self.dummies
        launch(
            program,
            ws,
            params,
            routing_logits if routing_logits is not None else d["logits"][:t],
            routing_bias if routing_bias is not None else d["bias"],
            topk_ids if topk_ids is not None else d["ids"][:t],
            topk_weights if topk_weights is not None else d["weights"][:t],
            hidden_states,
            weights["w13"],
            weights["w13_sf"],
            weights["w2"],
            weights["w2_sf"],
            local_expert_offset,
            n_group,
            topk_group,
            routed_scaling_factor,
            routing_mode,
            output,
        )
        return name

    def workspace_bytes(self) -> int:
        n = 0
        for arena in self.arenas.values():
            for t in arena.values():
                n += t.numel() * t.element_size()
        return n


_groups: Dict[Tuple[int, Geometry, int], Group] = {}
_groups_lock = threading.Lock()


def group_for(
    device: torch.device, g: Geometry, max_tokens: int, num_sms: int
) -> Group:
    """The (shared) group of ``g`` with token ceiling ``max_tokens`` on ``device``."""
    key = (device.index, g, max_tokens)
    group = _groups.get(key)
    if group is None:
        with _groups_lock:
            group = _groups.get(key)
            if group is None:
                group = Group(device, g, max_tokens, num_sms)
                _groups[key] = group
    return group


def groups() -> List[Group]:
    return list(_groups.values())


def compiled_program_count() -> int:
    n = 0
    for name in PIPELINES:
        module = sys.modules.get(f"{__package__}.programs.{name}")
        if module is not None:
            n += len(getattr(module, "_COMPILED", {}))
    return n
