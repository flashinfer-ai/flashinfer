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

"""Synthetic decode inputs, Full + GVRv2 and public routes, and decode rows."""

import inspect
import math
import os
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace

import torch

from flashinfer.experimental.attn_scores.prims_ts.tools.benchmark_utils import (
    _capture_replays,
    _comparison_from_blocks,
    _context_capacity,
    _fuse_paged_kv,
    benchmark_block,
    benchmark_pair,
    build_fp8_tensors,
    check_topk_equivalence,
    forbid_jit,
    full_check_failed,
    full_check_status,
    identical_decode_routes,
    natural_comparison,
    public_chain_autotune,
    record_full_check,
    source_identity,
)


@dataclass
class DecodeInputs:
    q: torch.Tensor
    weights: torch.Tensor
    pool: torch.Tensor
    lengths: torch.Tensor
    table: torch.Tensor
    keys: list
    scales: list
    physical_keys: int
    capacity: int
    compression_ratio: int
    page_size: int
    top_k: int
    original_prefix: torch.Tensor
    shared_output: torch.Tensor | None = None

    @property
    def next_n(self):
        return self.q.shape[1]

    def row_lengths(self):
        """Consecutive compressed bounds, synthetic for multi-query CR4."""
        offsets = torch.arange(self.next_n, device=self.lengths.device)
        return (self.lengths[:, None] - self.next_n + offsets + 1).clamp_min(0)

    def set_lengths(self, lengths):
        """Refresh compressed lengths and Full's original-token prefixes together."""
        self.lengths.copy_(lengths)
        torch.cumsum(
            self.lengths * self.compression_ratio,
            dim=0,
            dtype=torch.int32,
            out=self.original_prefix[1:],
        )


def build_decode_inputs(
    *,
    batch,
    heads,
    original_tokens,
    compression_ratio=4,
    page_size=64,
    top_k=512,
    seed=91,
    max_context_length=None,
    next_n=1,
    request_lengths=None,
):
    """Shared caller tensors with independent keys and disjoint pages per request."""
    _, capacity = _context_capacity(
        original_tokens, max_context_length, compression_ratio
    )
    physical_keys = original_tokens // compression_ratio
    if batch * capacity * compression_ratio >= 2**31:
        raise ValueError("cumulative original-token prefixes must fit int32")
    if next_n < 1:
        raise ValueError("next_n must be positive")
    q, keys, scales, weights = build_fp8_tensors(
        batch,
        next_n,
        heads,
        128,
        capacity,
        seed,
        distribution="normalized",
        positive_weights=True,
        weights_before_keys=True,
    )
    q = q.reshape(batch, next_n, heads, 128).contiguous()
    weights = weights.view(batch, next_n, heads)
    pages = [
        _fuse_paged_kv(k, scale, page_size)
        for k, scale in zip(keys, scales, strict=True)
    ]
    pool = torch.cat(pages).flip(0).contiguous()
    per_request = math.ceil(capacity / page_size)
    table = (
        pool.shape[0]
        - 1
        - torch.arange(batch * per_request, device="cuda", dtype=torch.int32)
    ).reshape(batch, per_request)
    if request_lengths is not None and (
        len(request_lengths) != batch
        or any(
            type(n) is not int or n < 0 or n > physical_keys for n in request_lengths
        )
    ):
        raise ValueError(
            "request_lengths must contain one compressed-key length per request within capacity"
        )
    lengths = (
        torch.full((batch,), physical_keys, device="cuda", dtype=torch.int32)
        if request_lengths is None
        else torch.tensor(request_lengths, device="cuda", dtype=torch.int32)
    )
    original_prefix = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * (
        physical_keys * compression_ratio
    )
    return DecodeInputs(
        q,
        weights,
        pool,
        lengths,
        table,
        keys,
        scales,
        physical_keys,
        capacity,
        compression_ratio,
        page_size,
        top_k,
        original_prefix,
    )


@dataclass(frozen=True)
class _DecodeCapture:
    """Keep a graph's wrapper and its launch together without retaining the route."""

    owner: object
    launch: Callable

    def __call__(self):
        return self.launch()


@dataclass
class DecodeRoute:
    owner: object
    graph: object
    output: torch.Tensor
    identity: dict
    status: torch.Tensor | None = None
    capture: object = None
    capture_factory: object = None
    # The per-layer chain without the step's metadata, when the route has one.
    layer_graph: object = None
    layer_capture_factory: object = None
    layer_owner: object = None
    layer_publish: object = None
    timed_owner: object = None
    timed_graph: object = None

    def replay(self):
        self.graph.replay()

    def replay_layer(self):
        """Replay a layer after its own workspace has published the step bounds."""
        (self.layer_graph or self.graph).replay()


def _capture_route(call):
    graph = torch.cuda.CUDAGraph()
    with forbid_jit("decode graph capture"), torch.cuda.graph(graph):
        call()
    with forbid_jit("decode graph replay"):
        graph.replay()
    torch.cuda.synchronize()
    return graph


def build_decode_full_route(inputs):
    from flashinfer import top_k_varlen
    from flashinfer.attn_scores import (
        compute_paged_mqa_logits_schedule,
        fp8_paged_mqa_logits,
    )
    from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes

    batch, next_n, heads, dimension = inputs.q.shape
    rows = batch * next_n
    padded_heads = max(8, math.ceil(heads / 8) * 8)
    q, weights = inputs.q, inputs.weights.view(rows, heads)
    if padded_heads != heads:
        q = torch.zeros(
            (batch, next_n, padded_heads, dimension), device=q.device, dtype=q.dtype
        )
        q[:, :, :heads].copy_(inputs.q)
        weights = torch.zeros(
            (rows, padded_heads), device=q.device, dtype=torch.float32
        )
        weights[:, :heads].copy_(inputs.weights.view(rows, heads))
    columns = max(8192, inputs.top_k, math.ceil(inputs.capacity / 256) * 256)
    scores = torch.empty((rows, columns), device=q.device, dtype=torch.float32)
    logical_scores = scores[:, : inputs.capacity]
    output = torch.empty((rows, inputs.top_k), device=q.device, dtype=torch.int32)
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    schedule = torch.empty((sms + 1, 2), device=q.device, dtype=torch.int32)
    workspace = {
        "gvr2_workspace": torch.zeros(
            workspace_bytes(), device=q.device, dtype=torch.uint8
        ).view(torch.int32)
    }

    def prepare():
        compute_paged_mqa_logits_schedule(
            inputs.lengths, next_n=next_n, variant="fp8", out=schedule
        )

    def scorer():
        fp8_paged_mqa_logits(
            q,
            inputs.pool,
            weights,
            inputs.table,
            inputs.lengths,
            inputs.capacity,
            output_dtype=torch.float32,
            epi_dtype=torch.float32,
            schedule_meta=schedule,
            out=scores,
        )

    def layer():
        scorer()
        top_k_varlen(
            logical_scores,
            inputs.lengths,
            inputs.top_k,
            next_n=next_n,
            compress_ratio=1,
            backend="gvr_2",
            return_values=False,
            out_indices=output,
            workspace=workspace,
        )

    def run():
        prepare()
        layer()

    run()
    return DecodeRoute(
        {
            "q": q,
            "weights": weights,
            "scores": scores,
            "schedule": schedule,
            "workspace": workspace,
            "prepare": prepare,
            "scorer": scorer,
        },
        _capture_route(run),
        output,
        {
            **source_identity(),
            "route": "native_paged_full_gvr2",
            "adapter": "native",
            "query_tile": next_n,
            "padded_heads": padded_heads,
            "scorer_schedule": "public persistent SM schedule",
            "scorer_ctas": sms,
            "gvr_variant": "gvr_2",
            "lengths_ptr": inputs.lengths.data_ptr(),
            "page_table_ptr": inputs.table.data_ptr(),
            "graph_boundary": "schedule + native paged scorer + gvr_2; static Q/weight padding outside graph",
            "layer_boundary": "schedule + native paged scorer + gvr_2 in every layer",
        },
        capture=run,
    )


@contextmanager
def tactic_scope(overrides):
    """Bind a validator-resolved experimental offer to the public chain.

    This benchmark adapter overrides the work-item length before workspace allocation, so
    METADATA, BALANCE and the selector consume the candidate's actual layout.
    It does not add a production dispatch rule or infer tactic legality.
    """
    from dataclasses import replace
    from unittest.mock import patch

    from flashinfer.experimental.attn_scores import selective_decode
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        AttnScoreTactic,
        active_tactic,
        use_tactic,
    )

    geometry = dict(overrides)
    unit = geometry.pop("kv_per_work_item", None)
    original = selective_decode.decode_candidate_plan

    def bind(**problem):
        return original(**(problem | {"kv_per_work_item": unit}))

    with (
        use_tactic(replace(active_tactic() or AttnScoreTactic(), **geometry))
        if geometry
        else nullcontext(),
        patch.object(selective_decode, "decode_candidate_plan", bind)
        if unit is not None
        else nullcontext(),
    ):
        yield


def decode_plan_config(plan):
    """Static config and launch length of one paged decode candidate plan."""
    cfg = plan.kernel.cfg
    return dict(
        resolved_config=asdict(cfg),
        kv_per_work_item=plan.kv_per_work_item or cfg.unroll_tokens,
    )


def publish_observed_config(identity, configs):
    """Fill config fields the route did not record from the last planner call."""
    for key, value in (configs[-1] if configs else {"resolved_config": None}).items():
        identity.setdefault(key, value)


@contextmanager
def observe_decode_config():
    """Record the static config and launch length returned by the public factory."""
    from unittest.mock import patch

    from flashinfer.experimental.attn_scores import selective_decode

    original = selective_decode.decode_candidate_plan
    configs = []

    def observe(**kwargs):
        plan = original(**kwargs)
        configs.append(decode_plan_config(plan))
        return plan

    with patch.object(selective_decode, "decode_candidate_plan", observe):
        yield configs


def build_decode_public_route(
    inputs,
    *,
    global_pooled=None,
    split_kv=None,
    math_mode="relu_fast",
    wrapper_factory=None,
    plan_autotune=None,
    tactic_overrides=None,
):
    overrides = dict(tactic_overrides or {})
    if global_pooled is not None:
        overrides["_global_pooled"] = global_pooled
    if split_kv is not None:
        overrides["_balanced_kv"] = split_kv
    with tactic_scope(overrides), observe_decode_config() as configs:
        route = _build_decode_public_route(
            inputs,
            global_pooled=global_pooled,
            split_kv=split_kv,
            math_mode=math_mode,
            wrapper_factory=wrapper_factory,
            plan_autotune=plan_autotune,
            overrides=overrides,
        )
    route.identity["requested_config"] = tactic_overrides or {}
    publish_observed_config(route.identity, configs)
    return route


def _build_decode_public_route(
    inputs,
    *,
    global_pooled=None,
    split_kv=None,
    math_mode="relu_fast",
    wrapper_factory=None,
    plan_autotune=None,
    overrides=None,
):
    """Prepare the public API, including recovery; each graph gets its own wrapper."""
    if wrapper_factory is None:
        from flashinfer import FP8PagedMQATopKWrapper

        wrapper_factory = FP8PagedMQATopKWrapper
    batch, next_n, heads, _ = inputs.q.shape

    def make_wrapper():
        # One input shape of a wrapper serves one caller graph.
        made = wrapper_factory(
            num_heads=heads,
            max_context_length=inputs.capacity * inputs.compression_ratio,
            max_chunk_size=batch * next_n,
            max_batch_size=batch,
            device=inputs.q.device,
            page_size=inputs.page_size,
            top_k=inputs.top_k,
            compression_ratio=inputs.compression_ratio,
            math_mode=math_mode,
        )
        made.plan(inputs.lengths, inputs.table, next_n=next_n)
        return made

    wrapper = make_wrapper()

    def run(owner=wrapper, *, destination=None):
        return owner.run(
            inputs.q,
            inputs.weights,
            inputs.pool,
            out=getattr(inputs, "shared_output", None)
            if destination is None
            else destination,
        )

    with public_chain_autotune(plan_autotune) as profiling:
        output = run()
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        resolved_kernel_names,
    )

    bound_workspace = getattr(wrapper, "_last_workspace", None)

    def resolved_plan(workspace):
        return getattr(workspace, "candidate_plan", None) or getattr(
            workspace, "shortlist_plan", None
        )

    def capture_identity(workspace):
        selected = resolved_plan(workspace)
        return (
            getattr(workspace, "tactic", None),
            getattr(workspace, "sampler_tactic", None),
            getattr(workspace, "metadata_mode", None),
            decode_plan_config(selected) if selected is not None else None,
        )

    plan = resolved_plan(bound_workspace)
    expected = capture_identity(bound_workspace)
    kernels = resolved_kernel_names(
        k1=getattr(bound_workspace, "_sampler_variant", None),
        k2=None if plan is None else plan.kernel.cfg,
        launches=getattr(bound_workspace, "_stages", ()),
    )
    graph = _capture_route(run)

    def prepare_graph():
        # Give each caller graph its own wrapper while retaining the route's
        # checked output buffer.
        def capture():
            return run(owner, destination=output)

        with tactic_scope(overrides or {}):
            owner = make_wrapper()
            with public_chain_autotune(False if plan_autotune is False else None):
                capture()
        workspace = getattr(owner, "_last_workspace", None)
        if capture_identity(workspace) != expected:
            raise RuntimeError("timing graph resolved a different decode tactic")
        torch.cuda.synchronize()
        return _DecodeCapture(owner, capture)

    def layer_call(binding):
        # Older source trees publish METADATA in every run.
        if (
            binding is None
            or "step_metadata" not in inspect.signature(binding.run).parameters
        ):
            return None
        return lambda: binding.run(step_metadata=False)

    def prepare_layer_capture():
        # Unlike prefill plan(), the first paged run publishes the step's
        # bounds. Prime this binding before capturing a layer that reuses them.
        capture = prepare_graph()
        layer = layer_call(getattr(capture.owner, "_last_workspace", None))
        return replace(capture, launch=layer) if layer is not None else capture

    route = DecodeRoute(
        wrapper,
        graph,
        output,
        {
            **source_identity(),
            "route": "public_paged_selective",
            "dispatch_source": "table",
            "tactic": getattr(bound_workspace, "tactic", None),
            "kernel_names": kernels,
            "autotune": plan_autotune,
            "autotune_profiling": profiling,
            "global_pooled": getattr(wrapper, "_global_pooled", global_pooled),
            "split_kv": getattr(wrapper, "_split_kv", split_kv),
            "math_mode": math_mode,
            "next_n": next_n,
            # Autotune plans every offer; report the one the workspace runs.
            **({} if plan is None else decode_plan_config(plan)),
        },
        getattr(wrapper, "status", None),
        capture=run,
        capture_factory=prepare_graph,
        layer_capture_factory=prepare_layer_capture,
    )
    if layer_call(bound_workspace) is not None:
        # Recovery binds a workspace to one caller graph; this graph gets its own.
        publish = prepare_graph()
        layer_owner = publish.owner
        route.layer_owner = layer_owner

        def publish_layer():
            layer_owner.plan(inputs.lengths, inputs.table, next_n=next_n)
            return publish()

        route.layer_publish = publish_layer
        layer_fn = layer_call(getattr(layer_owner, "_last_workspace", None)) or publish
        route.layer_graph = _capture_route(layer_fn)
        route.identity["layer_boundary"] = (
            "a later layer: K1 reuses the step's published request bounds"
        )
    return route


def check_decode_routes(
    inputs,
    routes,
    *,
    replays=1,
    poison_workspace=False,
    record_full_errors=False,
    publish_layer=True,
    timed_graphs=None,
):
    """Keep selective failures strict; optionally record and retry Full failures.

    Independent dense reference and tie-aware all-row checks, outside timing.
    """
    start = torch.zeros(1, device=inputs.q.device, dtype=torch.int32)
    ends = inputs.row_lengths()
    references = list(_decode_reference_rows(inputs, ends))

    def verify_output(name, route, owner):
        torch.cuda.synchronize()
        status = getattr(owner, "status", route.status)
        if status is not None and bool(status.any()):
            raise AssertionError(f"{name}: paged validation status {status.tolist()}")
        ties = 0
        for row, (request, query, reference) in enumerate(references):
            result = check_topk_equivalence(
                route.output[row : row + 1],
                reference,
                inputs.q[request, query][None],
                inputs.keys[request],
                inputs.scales[request],
                inputs.weights[request, query][None],
                start,
                ends[request, query : query + 1],
            )
            if not result["ok"]:
                raise AssertionError(f"{name}, request {row}: {result['failures']}")
            ties += result["tie_rows"]
        return ties

    def poison(owner):
        if poison_workspace and hasattr(owner, "_last_workspace"):
            owner._last_workspace._reset[3].fill_(0x51515151)

    def check(name, route):
        def check_replays(label, replay, owner):
            ties = 0
            for _ in range(replays):
                route.output.fill_(-2)
                poison(owner)
                replay()
                ties += verify_output(label, route, owner)
            return ties

        result = dict(
            rows=len(references) * replays,
            tie_rows=check_replays(name, route.replay, route.owner),
            poisoned_replays=replays,
            layer_checked=route.layer_graph is not None,
        )
        if route.layer_graph is not None:
            # Older comparison trees have no hook to refresh layer bounds.
            publish = getattr(route, "layer_publish", None)
            if publish_layer and publish is not None:
                publish()
            result["layer_tie_rows"] = check_replays(
                f"{name} (layer)",
                route.replay_layer,
                getattr(route, "layer_owner", None) or route.owner,
            )
        if timed_graphs and name in timed_graphs:
            result["batch_tie_rows"] = check_replays(
                f"{name} (timed batch)",
                timed_graphs[name].replay,
                getattr(route, "timed_owner", None),
            )
        return result

    checked = {}
    for name, route in routes.items():
        full = getattr(route, "identity", {}).get("route") in (
            "native_paged_full_gvr2",
            "r21_paged_full_gvr2",
        )
        checked[name] = (
            record_full_check(lambda: check(name, route), lambda: None)
            if full and record_full_errors
            else check(name, route)
        )
    return checked


def _decode_reference_rows(inputs, row_lengths):
    """Yield local TopK IDs for each request and causal query row."""
    for request, (key, scale) in enumerate(
        zip(inputs.keys, inputs.scales, strict=True)
    ):
        for query, end in enumerate(row_lengths[request]):
            length = int(end)
            score = (
                (inputs.q[request, query].float() @ key[:length].float().T).relu()
                * inputs.weights[request, query, :, None]
            ).sum(0) * scale[:length]
            reference = torch.full(
                (1, inputs.top_k), -1, device=inputs.q.device, dtype=torch.int32
            )
            count = min(inputs.top_k, length)
            reference[0, :count] = score.topk(count).indices.int()
            yield request, query, reference


def prepare_timed_graph(route, args):
    """Keep one replay batch per route, captured under its source tree."""
    graph = getattr(route, "timed_graph", None)
    if graph is not None:
        return graph

    if (
        getattr(args, "timing_scope", "layer") == "layer"
        and route.layer_capture_factory
    ):
        capture = route.layer_capture_factory()
    elif route.capture_factory:
        capture = route.capture_factory()
    else:
        capture = route.capture
    if capture is None:
        return None

    graph = _capture_replays(capture, args.replay_batch)
    # Older trees return a bare callable and retain their own wrappers.
    route.timed_owner = getattr(capture, "owner", None)
    route.timed_graph = graph
    return graph


def run_decode_row(original_tokens, args, builders=None, *, build=None):
    """Check and time arms A and B of one decode cell.

    ``builders(inputs)`` maps "a" and "b" to route factories; by default A is
    the native Full + GVRv2 control and B the public wrapper. ``build`` makes
    each route of a public A/B pair: both arms then write one output buffer,
    and identical routes share one graph.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    inputs = build_decode_inputs(
        batch=args.batch_size,
        heads=args.num_heads,
        original_tokens=original_tokens,
        compression_ratio=args.compression_ratio,
        page_size=args.page_size,
        top_k=args.top_k,
        seed=args.seed,
        max_context_length=args.max_context_length,
        next_n=args.q,
    )
    if build is not None:
        inputs.shared_output = torch.empty(
            (args.batch_size * inputs.next_n, inputs.top_k),
            device=inputs.q.device,
            dtype=torch.int32,
        )
    if builders is None:
        factories = {
            "a": lambda: build_decode_full_route(inputs),
            "b": lambda: build_decode_public_route(
                inputs,
                math_mode=args.math_mode or "relu_fast",
                plan_autotune=bool(getattr(args, "autotune", False)),
            ),
        }
    else:
        factories = builders(inputs)
    routes = {}
    full_unavailable = None
    for role in "ab" if args.construction_order == "a-first" else "ba":
        factory = factories[role]
        try:
            routes[role] = factory() if build is None else build(factory)
        except ValueError as error:
            if build is not None or role != "a":
                raise
            full_unavailable = str(error)
    checks = dict(record_full_errors=getattr(args, "record_full_errors", False))
    before = check_decode_routes(
        inputs,
        routes,
        replays=3,
        poison_workspace=getattr(args, "audit_workspace_poison", False),
        **checks,
    )
    # Exercise address-stable lengths on both arms before measuring the full cell.
    lengths = inputs.lengths.clone()
    short = torch.arange(args.batch_size, device=lengths.device) % 3 + 1
    inputs.set_lengths((lengths - short * args.page_size).clamp_min(1))
    shortened = check_decode_routes(inputs, routes, **checks)
    inputs.set_lengths(lengths)
    identities = {role: route.identity for role, route in routes.items()}
    identical = build is not None and identical_decode_routes(identities)
    if identical:
        # Identical binaries and layouts can use the same graph and workspace,
        # removing allocation order as a variable in this control measurement.
        routes["b"] = routes["a"]
    for route in routes.values():
        publish = getattr(route, "layer_publish", None)
        if publish is not None:
            publish()
        for _ in range(args.warmups):
            route.replay()
            if route.layer_graph is not None:
                route.replay_layer()
    torch.cuda.synchronize()
    # Each layer reuses the step's metadata, published by the warm-up replays.
    per_layer = getattr(args, "timing_scope", "layer") == "layer"
    timed = {
        role: route.replay_layer if per_layer else route.replay
        for role, route in routes.items()
    }

    natural = getattr(args, "timing_protocol", "block") == "natural"
    timed_graphs = {}
    if natural:
        for role, route in routes.items():
            graph = prepare_timed_graph(route, args)
            if graph is not None:
                timed_graphs[role] = graph
        comparison = natural_comparison(
            timed,
            warmup_seconds=args.settle_seconds,
            pause_seconds=args.pause_seconds,
            min_seconds=args.min_seconds,
            replay_batch=args.replay_batch,
            captured_graphs=timed_graphs,
        )
    else:
        timing = dict(
            warmup_seconds=args.settle_seconds,
            samples=args.repeats,
            pause_seconds=args.pause_seconds,
            target_seconds=getattr(args, "block_seconds", 1.0),
        )
        if full_unavailable:
            comparison = {"blocks": {"b": benchmark_block(timed["b"], **timing)}}
        else:
            comparison = benchmark_pair(timed["a"], timed["b"], **timing)
            if identical:
                comparison = _comparison_from_blocks(
                    comparison["aa"], comparison["pairs"], identical_config=True
                )
    activities = {}
    if repeats := getattr(args, "stage_activity_replays", 0):
        from flashinfer.experimental.attn_scores.prims_ts.tools.benchmark_utils import (
            graph_activities,
        )

        activities = {
            role: graph_activities(timed[role], repeats, mode="required", required=())
            for role in routes
        }
    after = check_decode_routes(
        inputs, routes, publish_layer=False, timed_graphs=timed_graphs, **checks
    )
    mismatch = full_check_failed((before, shortened, after))
    return {
        "status": full_check_status((before, shortened, after)),
        "full_mismatch": mismatch,
        "bs": args.batch_size,
        "q": inputs.next_n,
        "num_heads": args.num_heads,
        "head_dim": 128,
        "kv": original_tokens,
        "physical_keys": inputs.physical_keys,
        "physical_capacity": inputs.capacity,
        "full_unavailable": full_unavailable,
        "compression_ratio": args.compression_ratio,
        "page_size": args.page_size,
        "top_k": args.top_k,
        "input_units": "kv is original tokens; physical_keys counts compressed keys",
        "construction_order": args.construction_order,
        "timing_scope": "per layer: PrimsTS reuses the step's request bounds; "
        "Full + GVRv2 schedules every layer"
        if per_layer
        else "per step: the layer that publishes PrimsTS's request bounds",
        "pid": os.getpid(),
        "routes": identities,
        "comparison": comparison,
        **({"activities": activities} if activities else {}),
        "correctness": {"before": before, "shortened": shortened, "after": after},
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
