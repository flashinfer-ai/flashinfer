#!/usr/bin/env python3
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
"""Compare the selective FP8 MQA TopK wrappers with Full logits + GVRv2,
or compare two source trees (``--a-tree`` / ``--b-tree``) head-to-head.

Prefill measures ``FP8MQATopKWrapper`` and decode measures
``FP8PagedMQATopKWrapper`` on identical seeded inputs, checking every row
against an FP32 TopK reference before and after timing::

    python benchmarks/bench_mqa_topk.py --phase prefill --num-heads 8 --q 8192 --keys 32768
    python benchmarks/bench_mqa_topk.py --phase prefill --backend cutedsl --total-q 8192 --batch-size 4 --kv 32768 --num-heads 64 --top-k 2048
    python benchmarks/bench_mqa_topk.py --phase prefill --num-heads 8 --q 8192 --keys 32768 --a-tree ../base --b-tree .
    python benchmarks/bench_mqa_topk.py --phase decode --batch-size 8 --num-heads 8 --keys 8192
    python benchmarks/bench_mqa_topk.py --phase decode --keys 8192 --a-tree ../base --b-tree .
    python benchmarks/bench_mqa_topk.py --summarize results/*.json

Per-step setup runs once per forward pass and is shared by all indexer layers.
Full builds row/group metadata and request IDs, gathers the page table, and
computes the scorer schedule. Selective binds continuous K/scales and calls
plan(): prefix copy, validation, row metadata, scorer schedules, and
sampling-metadata refresh. Layer is one indexer TopK operation: Full calls
fp8_paged_mqa_logits followed by top_k_varlen(backend="gvr_2"); selective
calls run(), including sampling, candidate publication, selection, and exact
repair. For L indexer layers, model cost per forward pass is per-step setup +
L * layer; a standalone single call costs per-step setup + layer.

Both phases default to fresh processes with opposite route-construction
orders, each running own-route A/A followed by AB/BA with 0-JIT CUDA-graph
replay and SM clock monitoring. Each block warms for 100 ms, then measures
30 replay batches targeting one second in total, with at least ten replays
per sample and a one-second pause. --timing-protocol legacy keeps prefill's
single-replay protocol. Stderr defaults to warnings/errors; --log-level INFO
adds progress. --summarize regenerates the report without CUDA; its inputs
must share one environment, GPU and schema. --max-context-length reserves a
fixed original-token capacity while --kv sets the live context.

With --a-tree and --b-tree, both prefill (primsts or cutedsl) and decode
build each arm from its own source tree with isolated JIT caches, record
compiled stage cubins and launch sources, share one graph and report
"identical config" when arms match, and run the same FP32 oracle and paired
AB/BA timing protocol. Decode also supports --config, --a-config, and
--b-config tactic overrides (see --phase decode --list-config).

See README_mqa_topk.md for more examples.
"""

import argparse
import hashlib
import importlib
import importlib.util
import inspect
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from flashinfer.experimental.attn_scores.prims_ts.tools.benchmark_utils import (
    DEFAULT_PAUSE_SECONDS,
    _LOG,
    _DenseGVR,
    _FullGVR,
    _ReferenceGroups,
    _check_reference,
    _comparison_from_blocks,
    _configure_logging,
    _context_capacity,
    _decode_mxfp4,
    _fuse_paged_kv,
    _model_quantize,
    _native_tolerance,
    _paired_events,
    _parse_timing_order,
    _quantize,
    _stage,
    _summarize,
    _timing_order,
    _validate_pauses,
    _validated_summary,
    add_comparison_options,
    benchmark_pair,
    comparison_cells,
    forbid_jit,
    full_check_failed,
    full_check_status,
    identical_public_routes,
    natural_comparison,
    object_cubins,
    optional_prefill_full,
    positive_head_weights,
    prefill_partition_info,
    public_chain_autotune,
    render_decode_result,
    result_protocol,
    run_cells,
)
from flashinfer.experimental.attn_scores.prims_ts.tools.decode_benchmark_inputs import (
    build_decode_full_route,
    build_decode_public_route,
    observe_decode_config,
    prepare_timed_graph,
    publish_observed_config,
    run_decode_row,
    tactic_scope,
)

# Report column names of the selective route, by FP8MQATopKWrapper backend.
SELECTIVE_NAMES = {"cutedsl": "Indexer-throwaway + TopK", "primsts": "PrimsTS + TopK"}


_KERNEL_CUBINS = {}


def config_fields():
    """List only knobs the public decode wrapper forwards to its PrimsTS factory."""
    return (
        "inline_balanced",
        "kv_per_work_item",
        "publish_buffer_bytes",
        "publish_pipeline",
        "store_warps_kv",
        "store_warps_q",
        "stage_unroll",
        "tile_q",
        "warp_local_store",
    )


def parse_config(values):
    result = {}
    for value in values:
        field, separator, raw = value.partition("=")
        if not separator or field not in config_fields():
            raise ValueError(f"unsupported decode config {value!r}; use --list-config")
        if field in result:
            raise ValueError(f"duplicate config field: {field}")
        try:
            result[field] = json.loads(raw)
        except json.JSONDecodeError:
            result[field] = raw
    return result


def object_cubin_hashes(path):
    """SHA-256 of complete CUDA ELFs, including their program-header table.

    This is the v2 hash definition; saved section-extent v1 hashes must be
    rebaselined from the same object before they are compared with these.
    """
    hashes = [hashlib.sha256(cubin).hexdigest() for cubin in object_cubins(path)]
    if not hashes:
        raise RuntimeError(f"no CUDA binary in cached object: {path}")
    return hashes


def tree_source_info(tree):
    """Record resolved path, git commit, and dirty flag for a comparison tree."""
    resolved = Path(tree).resolve()
    commit = None
    dirty = None
    try:
        head = subprocess.run(
            ["git", "-C", str(resolved), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if head.returncode == 0:
            commit = head.stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(resolved), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if status.returncode == 0:
            dirty = bool(status.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"tree": str(resolved), "commit": commit, "dirty": dirty}


@contextmanager
def observe_kernel_cubins(directory, registry):
    """Hash the compiled stage binaries before comparing two public routes."""
    import cutlass.cute as cute

    original = cute.compile
    original_load = cute.runtime.load_module
    counter = itertools.count()

    class ModuleView:
        def __init__(self, module, hashes):
            self.module, self.hashes = module, hashes

        def __getattr__(self, name):
            value = getattr(self.module, name)
            if callable(value):
                registry[id(value)] = (value, self.hashes)
            return value

    def load_module(path, *args, **kwargs):
        return ModuleView(
            original_load(path, *args, **kwargs), object_cubin_hashes(path)
        )

    def compile_stage(stage, *arguments, **kwargs):
        stage_dir = Path(directory) / f"stage-{next(counter)}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        existing = kwargs.get("options", "")
        extra = f"--dump-dir={stage_dir}"
        if "--keep-cubin" not in existing:
            extra = "--keep-cubin " + extra
        kwargs["options"] = f"{existing} {extra}".strip()
        compiled = original(stage, *arguments, **kwargs)
        raw = getattr(compiled, "__cubin__", None)
        hashes = []
        if isinstance(raw, (str, Path)):
            raw = Path(raw).read_bytes()
        if raw:
            hashes = [hashlib.sha256(raw).hexdigest()]
        else:
            for cubin_file in sorted(stage_dir.glob("*.cubin")):
                hashes.append(hashlib.sha256(cubin_file.read_bytes()).hexdigest())
            if not hashes:
                for obj_file in sorted(stage_dir.glob("*.o")):
                    hashes.extend(object_cubin_hashes(obj_file))
        if not hashes:
            raise RuntimeError("cannot establish compiled kernel identity")
        registry[id(compiled)] = (compiled, hashes)
        return compiled

    cute.compile = compile_stage
    cute.runtime.load_module = load_module
    try:
        yield
    finally:
        cute.compile = original
        cute.runtime.load_module = original_load


def _lookup_stage_cubins(function, registry, *, depth=0, seen=None):
    """Resolve compiled CuTe cubin hashes through common wrapper/closure layers."""
    if function is None or depth > 3:
        return []
    seen = set() if seen is None else seen
    ident = id(function)
    if ident in seen:
        return []
    seen.add(ident)
    entry = registry.get(ident)
    if entry is not None and entry[0] is function:
        return list(entry[1])
    hashes = []
    for attr in ("function", "compiled_fn", "func", "__wrapped__"):
        inner = getattr(function, attr, None)
        if inner is not None and inner is not function:
            for digest in _lookup_stage_cubins(
                inner, registry, depth=depth + 1, seen=seen
            ):
                if digest not in hashes:
                    hashes.append(digest)
    if hashes:
        return hashes
    closure = getattr(function, "__closure__", None) or ()
    for cell in closure:
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if callable(value):
            for digest in _lookup_stage_cubins(
                value, registry, depth=depth + 1, seen=seen
            ):
                if digest not in hashes:
                    hashes.append(digest)
    return hashes


def route_kernel_cubins(route, registry):
    workspace = route.owner._last_workspace
    stages = []
    for name, function, _ in workspace._stages:
        if name == "K1" and hasattr(function, "proposal"):
            stages.extend(
                (("K1_SCORE", function.score), ("K1_PROPOSAL", function.proposal))
            )
        else:
            stages.append((name, function))
    if workspace._recovery is not None:
        stages.append(("K4_RECOVERY", workspace._recovery._recover))
    binaries = []
    for name, function in stages:
        hashes = _lookup_stage_cubins(function, registry)
        if not hashes:
            raise RuntimeError(f"missing compiled binary identity for {name}")
        binaries.append({"stage": name, "sha256": hashes})
    return binaries


def route_launch_sources(route):
    workspace = route.owner._last_workspace
    return {
        name: hashlib.sha256(
            Path(inspect.unwrap(type(owner).run).__code__.co_filename).read_bytes()
        ).hexdigest()
        for name, owner in (
            ("wrapper", route.owner),
            ("workspace", workspace),
            ("recovery", workspace._recovery),
        )
        if owner is not None
    }


def prefill_kernel_cubins(selective, registry):
    """Collect compiled stage cubin hashes from a prepared prefill wrapper."""
    engine = getattr(selective._capacity_plan, "_engine", None)
    if engine is None or not getattr(engine, "stages", None):
        raise RuntimeError("missing prefill engine stages for binary identity")
    stages = []
    for name, launch in engine.stages:
        function = getattr(launch, "compiled_fn", launch)
        if name == "K1" and hasattr(function, "proposal"):
            stages.extend(
                (("K1_SCORE", function.score), ("K1_PROPOSAL", function.proposal))
            )
        else:
            stages.append((name, function))
    binaries = []
    for name, function in stages:
        hashes = _lookup_stage_cubins(function, registry)
        if not hashes:
            raise RuntimeError(f"missing compiled binary identity for prefill {name}")
        binaries.append({"stage": name, "sha256": hashes})
    return binaries


def prefill_launch_sources(selective):
    """Hash launch-side Python sources for a prepared prefill wrapper."""
    plan = getattr(selective, "_capacity_plan", None)
    engine = getattr(plan, "_engine", None) if plan is not None else None
    sources = {}
    for name, owner in (
        ("wrapper", selective),
        ("capacity_plan", plan),
        ("engine", engine),
    ):
        if owner is None or not hasattr(type(owner), "run"):
            continue
        sources[name] = hashlib.sha256(
            Path(inspect.unwrap(type(owner).run).__code__.co_filename).read_bytes()
        ).hexdigest()
    return sources


def _prefill_kv_per_work_item(engine):
    """Extract the resolved runtime kv_per_work_item for prefill route identity."""
    plan = getattr(engine, "_candidate_plan", None)
    value = getattr(plan, "kv_per_work_item", None)
    if value is not None:
        return value
    for stage in getattr(engine, "stages", ()):
        if getattr(stage, "name", None) == "K2":
            stage_args = getattr(stage, "args", ())
            if stage_args and isinstance(stage_args[-1], int):
                return stage_args[-1]
    return None


def prefill_tactic_label(selective, backend):
    """Concise deterministic label of the winning prefill tactic."""
    if backend != "primsts":
        return backend
    engine = getattr(selective._capacity_plan, "_engine", None)
    choice = getattr(engine, "_candidate_plan", None)
    if choice is not None:
        return (
            f"{choice.publication}:split={choice.split_kv}:"
            f"epi={choice.epi_wg_kv}:qcols={choice.query_columns}"
        )
    resolved = getattr(engine, "_candidate_config", None)
    if resolved is not None:
        return f"primsts:{type(resolved).__name__}"
    return backend


@contextmanager
def tree_flashinfer_context(tree):
    """Temporarily import FlashInfer from ``tree`` with isolated JIT caches."""
    tree = Path(tree).resolve()
    saved_modules = {
        key: value
        for key, value in sys.modules.items()
        if key == "flashinfer" or key.startswith("flashinfer.")
    }
    saved_path = sys.path[:]
    variables = ("FLASHINFER_WORKSPACE_BASE", "CUDA_CACHE_PATH")
    saved_env = {key: os.environ.get(key) for key in variables}
    tag = hashlib.sha256(str(tree).encode()).hexdigest()[:16]
    try:
        for key in saved_modules:
            del sys.modules[key]
        sys.path.insert(0, str(tree))
        cache_root = (
            Path(saved_env[variables[0]]).parent
            if saved_env[variables[0]]
            else Path.home() / ".cache/flashinfer-bench"
        )
        cache = cache_root / (tree.name + "-" + tag[-8:])
        for directory in (cache / "flashinfer", cache / "cuda"):
            directory.mkdir(parents=True, exist_ok=True)
        os.environ[variables[0]] = str(cache / "flashinfer")
        os.environ[variables[1]] = str(cache / "cuda")
        importlib.invalidate_caches()
        library = importlib.import_module("flashinfer")
        if Path(library.__file__).resolve() != tree / "flashinfer/__init__.py":
            raise RuntimeError(
                "FlashInfer import did not resolve to the requested tree"
            )
        yield library, tree, tag
    finally:
        for key in list(sys.modules):
            if key == "flashinfer" or key.startswith("flashinfer."):
                del sys.modules[key]
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def tree_route_builders(tree):
    """Import a tree's decode builders and fully prepare its routes before switching.

    A thin commit-comparison driver can use this context for each arm, retain
    the graph owners, then time replay only. Lazy imports must finish here.
    """
    with tree_flashinfer_context(tree) as (_, resolved, tag):
        name = "_mqa_benchmark_" + tag
        tools = resolved / "flashinfer/experimental/attn_scores/prims_ts/tools"
        # Older trees keep the route builders in api_benchmark.py or, before
        # that, in the benchmark script.
        try:
            for builders in (
                tools / "decode_benchmark_inputs.py",
                tools / "api_benchmark.py",
                resolved / "benchmarks/bench_fp8_mqa_selective_logits.py",
            ):
                if not builders.exists():
                    continue
                spec = importlib.util.spec_from_file_location(name, builders)
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                if hasattr(module, "build_decode_public_route"):
                    break
            else:
                raise ValueError(
                    "comparison trees must contain the shared route builders"
                )
            yield module
        finally:
            sys.modules.pop(name, None)


def run_decode_ab_row(original_tokens, args):
    """Build arms A and B of one decode cell, then check and time them."""

    options = dict(
        global_pooled=args.global_pooled,
        split_kv=args.split_kv,
        math_mode=args.math_mode or "relu_fast",
    )

    def public(inputs, config, tree):
        if tree is None:
            route = build_decode_public_route(
                inputs,
                **options,
                plan_autotune=bool(args.autotune),
                tactic_overrides=config,
            )
            route.identity.setdefault("backend", "primsts")
            return route
        with tree_route_builders(tree) as module:
            build_route = module.build_decode_public_route
            params = inspect.signature(build_route).parameters
            kwargs = options.copy()
            if "plan_autotune" in params:
                kwargs["plan_autotune"] = bool(args.autotune)
            elif args.autotune:
                raise ValueError(f"{tree} does not support --autotune")
            # Older builders read overrides only from the ambient scope.
            if "tactic_overrides" in params:
                kwargs["tactic_overrides"] = config
                scope = nullcontext()
            else:
                scope = tactic_scope(config)
            with scope, observe_decode_config() as configs:
                route = build_route(inputs, **kwargs)
                if args.timing_protocol == "natural":
                    prepare_timed_graph(route, args)
            publish_observed_config(route.identity, configs)
            route.identity["requested_config"] = config
            route.identity.setdefault("backend", "primsts")
            route.identity.update(tree_source_info(tree))
            return route

    compare_public = bool(args.a_config or args.a_tree is not None)

    def builders(inputs):
        return {
            "a": (lambda: public(inputs, args.resolved_a_config, args.a_tree))
            if compare_public
            else lambda: build_decode_full_route(inputs),
            "b": lambda: public(inputs, args.resolved_b_config, args.b_tree),
        }

    if not compare_public:
        return run_decode_row(original_tokens, args, builders)
    with tempfile.TemporaryDirectory(prefix="mqa-kernel-identity-") as directory:

        def build(factory):
            with observe_kernel_cubins(directory, _KERNEL_CUBINS):
                route = factory()
            route.identity["kernel_cubins"] = route_kernel_cubins(route, _KERNEL_CUBINS)
            route.identity["launch_sources"] = route_launch_sources(route)
            return route

        return run_decode_row(original_tokens, args, builders, build=build)


def add_decode_options(parser):
    """Optional decode arm overrides for the public comparison."""
    parser.add_argument(
        "--timing-scope",
        choices=("layer", "step"),
        default="layer",
        help="Decode: time a later layer, where PrimsTS reuses the step's "
        "request bounds (default), or the step's first layer, which publishes "
        "them. Full + GVRv2 runs its schedule in every layer.",
    )
    parser.add_argument(
        "--record-full-errors",
        action="store_true",
        help="Record Full output-check failures, retry once, and "
        "continue with its timings. Selective checks remain strict.",
    )
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        metavar="FIELD=VALUE",
        help="Existing public PrimsTS tactic override; repeat for multiple fields.",
    )
    parser.add_argument(
        "--a-config",
        action="append",
        default=[],
        metavar="FIELD=VALUE",
        help="Decode config A/B: override the A PrimsTS tactic.",
    )
    parser.add_argument(
        "--b-config",
        action="append",
        default=[],
        metavar="FIELD=VALUE",
        help="Decode config A/B: override the B PrimsTS tactic.",
    )
    parser.add_argument(
        "--list-config",
        "--list-tactic-fields",
        action="store_true",
        help="List tactic fields forwarded by this phase's public wrapper, without CUDA.",
    )
    parser.add_argument(
        "--audit-workspace-poison",
        action="store_true",
        help="Audit-only: poison the selective route's private candidate workspace before replay.",
    )
    parser.add_argument(
        "--global-pooled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override pooled publication. Omit to use production dispatch.",
    )
    parser.add_argument(
        "--split-kv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Private balanced KV override for the production dispatcher; requires global-pooled.",
    )
    parser.add_argument(
        "--a-tree",
        type=Path,
        help="Compare two FlashInfer source trees (both --phase prefill and --phase decode), "
        "each with isolated JIT caches, compiled cubin identity, and paired AB/BA timing.",
    )
    parser.add_argument(
        "--b-tree",
        type=Path,
        help="Second FlashInfer source tree for --a-tree/--b-tree comparison.",
    )
    parser.add_argument(
        "--stage-activity-replays",
        type=int,
        default=0,
        help="Decode: record this many CUPTI stage timelines per arm after timing.",
    )


def configure_decode_arms(args):
    args.resolved_a_config = parse_config(args.config) | parse_config(args.a_config)
    args.resolved_b_config = parse_config(args.config) | parse_config(args.b_config)
    if (args.resolved_a_config or args.resolved_b_config) and not args.global_pooled:
        raise ValueError("decode publication tactics require --global-pooled")
    if args.split_kv and not args.global_pooled:
        raise ValueError("split-kv requires global-pooled")
    if (args.a_tree is None) != (args.b_tree is None):
        raise ValueError("a-tree and b-tree must be supplied together")
    if args.stage_activity_replays < 0:
        raise ValueError("stage-activity-replays must be nonnegative")


def list_config():
    print(
        "decode public tactic fields (FIELD=VALUE; booleans true/false, null resets):"
    )
    print("\n".join(config_fields()))


def add_public_options(parser):
    """Add the options of the public comparison with Full + GVRv2."""
    add_comparison_options(parser)
    parser.add_argument(
        "--summarize",
        nargs="+",
        type=Path,
        metavar="JSON",
        help="Validate existing result JSON and print Markdown without CUDA.",
    )
    parser.add_argument("--phase", choices=("prefill", "decode"), default="prefill")
    parser.add_argument(
        "--table",
        choices=("prefill", "decode"),
        help="Four prefill gate cells or the 60-cell decode table (compressed key counts).",
    )
    parser.add_argument(
        "--compare-cutedsl",
        action="store_true",
        help="Natural prefill: time cutedsl and PrimsTS in the same "
        "process as Full. Bound PrimsTS partitions to cutedsl's "
        "selected bank count and report actual topologies.",
    )
    parser.add_argument(
        "--weights",
        choices=("positive", "signed"),
        help="Head weights: positive is FP32 uniform [0, 1), scale 1 "
        "(prefill and decode); signed is normal (0, 1). Overrides only weights; "
        "omission preserves the input profile's weight distribution.",
    )
    parser.add_argument(
        "--weights-dtype", choices=("float32", "bfloat16", "float16"), default="float32"
    )
    parser.add_argument("--qkv-dtype", choices=("fp8", "mxfp4", "mxfp8"), default="fp8")
    parser.add_argument(
        "--logits-dtype", choices=("float32", "float16", "bfloat16"), default="float32"
    )
    parser.add_argument(
        "--acc-dtype",
        choices=("float32", "float16"),
        default="float32",
        help="QK accumulation type of the selective filter; float16 needs "
        "FP8 inputs, --weights-dtype float16 and --logits-dtype float16, "
        "and implies --math-mode native_fp16. It "
        "does not change the inputs: see --q-full-range",
    )
    parser.add_argument(
        "--q-full-range",
        action="store_true",
        help="with --input-distribution model, scale every Q vector to 448 / amax "
        "before quantization, the range FP16 accumulation needs for Q; applies "
        "to every accumulation type, so both can be timed on the same inputs",
    )
    parser.add_argument(
        "--total-q",
        type=int,
        help="Prefill only: split this total equally across --batch-size requests.",
    )
    parser.add_argument("--exact-oracle", action="store_true")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Break cutoff ties toward smaller token indices.",
    )
    parser.add_argument(
        "--sort",
        action="store_true",
        help="Return each row's indices in ascending token order.",
    )
    parser.add_argument(
        "--input-distribution",
        choices=("signed", "model"),
        default="signed",
        help="signed/normalized controls or standard-normal model inputs with positive weights; MXFP4 model inputs use BF16 public quantization",
    )
    parser.add_argument(
        "--model-profile",
        choices=(
            "DS-V3.2",
            "DS-V4-Flash",
            "DS-V4-Pro",
            "GLM-5.3-Flash",
            "GLM-5.3",
            "Qwen3.8-Flash-Next",
            "Kimi-K3.1-Pro",
            "DS-V4.1-Flash",
        ),
        help="Synthetic model input contract, independent of the optional model configuration.",
    )
    parser.add_argument(
        "--model-config",
        choices=(
            "DS-V3.2",
            "DS-V4-Flash",
            "DS-V4-Pro",
            "GLM-5.3-Flash",
            "GLM-5.3",
            "Qwen3.8-Flash-Next",
            "Kimi-K3.1-Pro",
            "DS-V4.1-Flash",
        ),
    )
    parser.add_argument(
        "--reverse-order",
        action="store_true",
        help="Legacy prefill only: measure selective before the Full anchor.",
    )
    parser.add_argument("--full-query-tile", type=int)
    parser.add_argument(
        "--layer-only",
        action="store_true",
        help="Measure only the per-layer pair; omit per-step setup measurements.",
    )
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument(
        "--backend",
        choices=tuple(SELECTIVE_NAMES),
        default=None,
        help="FP8MQATopKWrapper backend of the selective route. primsts replaces "
        "only the K2 candidate scorer; unsupported inputs are rejected.",
    )
    return parser


def parser():
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_public_options(p)
    add_decode_options(p)
    return p


def _compression_ratio(model_config, explicit_ratio):
    if explicit_ratio is not None:
        return explicit_ratio
    if model_config is None:
        return 1
    from flashinfer.experimental.attn_scores.indexer_config import MODEL_CONFIGS

    return MODEL_CONFIGS[model_config][3]


def _validate_backend(requested: str, resolved: str) -> None:
    # A wrapper fallback must not be timed under the requested backend's name.
    if resolved != requested:
        raise ValueError(
            f"backend={requested!r} does not support this configuration; "
            f"the wrapper resolved it to {resolved!r}"
        )


def prefill_partition_match(partitions):
    """A matched headline needs a packaged plan and equal physical topology."""
    selective, native = partitions.get("selective", {}), partitions.get("cutedsl", {})
    fields = ("split_kv", "kv_streams", "selector_kv_parts", "banks_per_row")
    return (
        selective.get("from_packaged_shortlist") is True
        and selective.get("publication") == native.get("publication") == "banked"
        and all(
            selective.get(field) is not None and selective[field] == native.get(field)
            for field in fields
        )
    )


def run_row(kv_len, args):
    """Benchmark equivalent full/GVR and selective routes on original-token bounds."""
    pause_seconds = getattr(args, "pause_seconds", DEFAULT_PAUSE_SECONDS)
    max_context, physical_capacity = _context_capacity(
        kv_len, getattr(args, "max_context_length", None), args.compression_ratio
    )
    if kv_len < args.q:
        raise ValueError("original KV length must be at least Q per request")
    total_rows = args.batch_size * args.q
    physical_length = kv_len // args.compression_ratio
    encoding = getattr(args, "qkv_dtype", "fp8")
    model = getattr(args, "model_config", None)
    input_model = getattr(args, "model_profile", None) or model
    distribution = getattr(args, "input_distribution", "signed")
    model_inputs = distribution == "model"
    logits_name = getattr(args, "logits_dtype", "float32")
    logits_dtype = getattr(torch, logits_name)
    acc_dtype = getattr(torch, getattr(args, "acc_dtype", "float32"))
    q_full_range = getattr(args, "q_full_range", False)
    fp4 = encoding == "mxfp4"
    mxfp8 = encoding == "mxfp8"
    tile = args.full_query_tile
    if tile is None:
        family_tile = 2 if fp4 else 16 if args.num_heads == 8 else 4
        tile = family_tile if args.q % family_tile == 0 else 1
    if args.q % tile:
        raise ValueError("uniform request Q must be divisible by full-query-tile")
    groups = _ReferenceGroups.build(
        [i * args.q for i in range(args.batch_size + 1)],
        [i * kv_len for i in range(args.batch_size + 1)],
        args.compression_ratio,
        tile,
    )
    if groups.token_prefix[-1] >= 2**31:
        raise ValueError("cumulative original-token prefixes must fit int32")
    torch.backends.cuda.matmul.allow_tf32 = False
    backend = getattr(args, "backend", "cutedsl")
    compare_trees = getattr(args, "a_tree", None) is not None
    _LOG.info(
        "Cell: %s; %s B%d Q%s H%d D%d TopK %d, "
        "original context %s -> %s keys (compression %d), page size %d",
        f"two-tree {backend} A/B"
        if compare_trees
        else f"Full+GVR2 vs selective {backend}",
        encoding,
        args.batch_size,
        f"{args.q:,}",
        args.num_heads,
        args.head_dim,
        args.top_k,
        f"{kv_len:,}",
        f"{physical_length:,}",
        args.compression_ratio,
        args.page_size,
    )
    done = _stage("Generating and quantizing Q")
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    if model_inputs:
        q, query_scales = _model_quantize(
            total_rows * args.num_heads,
            args.head_dim,
            generator=generator,
            fp4=fp4,
            full_range=q_full_range,
        )
        q = q.reshape(total_rows, args.num_heads, args.head_dim // (2 if fp4 else 1))
        if fp4:
            query_scales = query_scales.reshape(total_rows, args.num_heads, 4)
            q_scale = query_scales.contiguous().view(torch.int32).squeeze(-1)
            reference_q = _decode_mxfp4(q, query_scales)
        else:
            q_scale, reference_q = None, q
    elif fp4:
        q = torch.randint(
            0,
            256,
            (total_rows, args.num_heads, args.head_dim // 2),
            device="cuda",
            dtype=torch.uint8,
            generator=generator,
        )
        q_scale = torch.full(
            (total_rows, args.num_heads), 0x7F7F7F7F, device="cuda", dtype=torch.int32
        )
        reference_q = _decode_mxfp4(q)
    else:
        q, _ = _quantize(
            total_rows * args.num_heads, args.head_dim, generator=generator
        )
        q = q.reshape(total_rows, args.num_heads, args.head_dim)
        q_scale, reference_q = None, q
    if mxfp8:
        q_scale = torch.full(
            (total_rows, args.num_heads), 0x7F7F7F7F, device="cuda", dtype=torch.int32
        )
    torch.cuda.synchronize()
    done()
    done = _stage(
        f"Generating K and building the paged KV cache ({args.batch_size} request(s))"
    )
    keys, scales, pages = [], [], []
    continuous_keys, continuous_scales = [], []
    # Generate one independent request at a time to bound the FP32 temporary.
    for _ in range(args.batch_size):
        if mxfp8:
            key = torch.randn(
                (physical_length, args.head_dim), device="cuda", generator=generator
            ).to(torch.float8_e4m3fn)
            scale = torch.full(
                (physical_length, 4), 127, device="cuda", dtype=torch.uint8
            )
            keys.append(key)
            scales.append(torch.ones(physical_length, device="cuda"))
        elif model_inputs:
            key, scale = _model_quantize(
                physical_length, args.head_dim, generator=generator, fp4=fp4
            )
            if fp4:
                keys.append(_decode_mxfp4(key, scale))
                scales.append(torch.ones(physical_length, device="cuda"))
            else:
                scale = (
                    torch.rand(physical_length, device="cuda", generator=generator)
                    * 0.1
                    + 0.01
                )
                if input_model == "Qwen3.8-Flash-Next":
                    scale.fill_(1)
                keys.append(key)
                scales.append(scale)
        elif fp4:
            key = torch.randint(
                0,
                256,
                (physical_length, args.head_dim // 2),
                device="cuda",
                dtype=torch.uint8,
                generator=generator,
            )
            scale = torch.full(
                (physical_length, 4), 127, device="cuda", dtype=torch.uint8
            )
            keys.append(_decode_mxfp4(key))
            scales.append(torch.ones(physical_length, device="cuda"))
        else:
            key, scale = _quantize(physical_length, args.head_dim, generator=generator)
            if input_model == "Qwen3.8-Flash-Next":
                scale.fill_(1)
            keys.append(key)
            scales.append(scale)
        continuous_keys.append(key)
        continuous_scales.append(scale)
        if not compare_trees:
            # A dummy page keeps the public paged ABI valid for all-empty ratio4.
            live_pages = (
                _fuse_paged_kv(key, scales[-1] if mxfp8 else scale, args.page_size)
                if physical_length
                else torch.zeros(
                    (1, args.page_size, 1, args.head_dim // (2 if fp4 else 1) + 4),
                    device="cuda",
                    dtype=torch.uint8,
                )
            )
            capacity_pages = max(1, math.ceil(physical_capacity / args.page_size))
            if capacity_pages > live_pages.shape[0]:
                padded_pages = torch.zeros(
                    (capacity_pages, *live_pages.shape[1:]),
                    device=live_pages.device,
                    dtype=live_pages.dtype,
                )
                padded_pages[: live_pages.shape[0]].copy_(live_pages)
                live_pages = padded_pages
            pages.append(live_pages)
    dense_keys = torch.cat(continuous_keys)
    dense_scales = torch.cat(continuous_scales)
    storage_keys = max(1, args.batch_size * physical_capacity)
    if fp4 or mxfp8:
        storage_keys = (storage_keys + 255) // 256 * 256
    if dense_keys.shape[0] < storage_keys:
        padded_keys = torch.zeros(
            (storage_keys, *dense_keys.shape[1:]),
            device=dense_keys.device,
            dtype=dense_keys.dtype,
        )
        padded_scales = torch.full(
            (storage_keys, *dense_scales.shape[1:]),
            127 if fp4 or mxfp8 else 1,
            device=dense_scales.device,
            dtype=dense_scales.dtype,
        )
        padded_keys[: dense_keys.shape[0]].copy_(dense_keys)
        padded_scales[: dense_scales.shape[0]].copy_(dense_scales)
        dense_keys, dense_scales = padded_keys, padded_scales
    if compare_trees:
        kv_fused, block_table = None, None
        pages_per_request = max(1, math.ceil(physical_capacity / args.page_size))
    else:
        kv_fused = torch.cat(pages).flip(0).contiguous()
        pages_per_request = pages[0].shape[0]
        block_table = (
            kv_fused.shape[0]
            - 1
            - torch.arange(
                args.batch_size * pages_per_request, device="cuda", dtype=torch.int32
            )
        ).view(args.batch_size, pages_per_request)
    del pages
    torch.cuda.synchronize()
    done()
    done = _stage("Generating head weights and index prefixes")
    weight_option = getattr(args, "weights", None)
    weight_distribution = weight_option or ("positive" if model_inputs else "signed")
    weight_shape = (total_rows, args.num_heads)
    weights = (
        positive_head_weights(weight_shape, generator=generator)
        if weight_distribution == "positive"
        else torch.randn(
            weight_shape, device="cuda", dtype=torch.float32, generator=generator
        )
    )
    if weight_option is None and model_inputs:
        weights.mul_(0.01)
    constant_weight = (
        128**-0.5
        if weight_option is None and input_model == "Qwen3.8-Flash-Next"
        else None
    )
    if constant_weight is not None:
        weights.fill_(constant_weight)
    weights = weights.to(getattr(torch, getattr(args, "weights_dtype", "float32")))
    cu_q = torch.tensor(groups.q_prefix, device="cuda", dtype=torch.int32)
    cu_tokens = torch.tensor(groups.token_prefix, device="cuda", dtype=torch.int32)
    deterministic = getattr(args, "deterministic", False)
    sort = getattr(args, "sort", False)
    torch.cuda.synchronize()
    done()

    def build_full():
        done = _stage("Building the Full+GVR2 route")
        if fp4 or mxfp8:
            full = _DenseGVR(reference_q, keys, scales, weights, groups, args.top_k)
        else:
            full = _FullGVR(
                q,
                kv_fused,
                weights.float(),
                block_table,
                groups,
                args.top_k,
                qo_indptr=cu_q,
                kv_indptr=cu_tokens,
                physical_capacity=physical_capacity,
            )
        torch.cuda.synchronize()
        done()
        # Compile both step and layer paths before capturing their independent pairs.
        # On a cold JIT cache these first calls compile their kernels.
        done = _stage("Full+GVR2 first per-step setup (eager)")
        full.step()
        torch.cuda.synchronize()
        done()
        done = _stage("Full+GVR2 first layer: logits and GVR2 top-k (eager)")
        full.layer()
        torch.cuda.synchronize()
        done()
        full_graph, full_step_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with forbid_jit("full graph capture"), torch.cuda.graph(full_graph):
            full.layer()
        with forbid_jit("full step graph capture"), torch.cuda.graph(full_step_graph):
            full.step()
        return full, full_graph, full_step_graph

    autotune_profiles = {}

    def build_selective(
        route_backend=backend,
        max_partitions=None,
        *,
        tree=None,
        role=None,
        cubin_dir=None,
    ):
        tree_ctx = tree_flashinfer_context(tree) if tree is not None else nullcontext()
        cubin_ctx = (
            observe_kernel_cubins(cubin_dir, _KERNEL_CUBINS)
            if cubin_dir is not None
            else nullcontext()
        )
        label_suffix = f" ({role}: {Path(tree).name})" if tree is not None else ""
        with tree_ctx, cubin_ctx:
            from flashinfer.attn_scores import FP8MQATopKWrapper as WrapperClass

            done = _stage(
                f"Allocating the selective {route_backend} wrapper "
                f"(FP8MQATopKWrapper){label_suffix}"
            )
            scope = (
                tactic_scope({"_max_partitions": max_partitions})
                if max_partitions is not None
                else nullcontext()
            )
            with scope:
                selective = WrapperClass(
                    backend=route_backend,
                    num_heads=args.num_heads,
                    head_dim=args.head_dim,
                    top_k=args.top_k,
                    math_mode=getattr(args, "math_mode", None),
                    acc_dtype=acc_dtype,
                    weights_dtype=getattr(
                        torch, getattr(args, "weights_dtype", "float32")
                    ),
                    compression_ratio=args.compression_ratio,
                    max_context_length=max_context,
                    max_chunk_size=q.shape[0],
                    max_batch_size=args.batch_size,
                    device=q.device,
                    qkv_dtype=encoding,
                    logits_dtype=logits_dtype,
                    model_config=model,
                    deterministic=deterministic,
                    sort=sort,
                )
            torch.cuda.synchronize()
            done()
            done = _stage(f"Staging Q, weights and prefixes{label_suffix}")
            _validate_backend(route_backend, selective.resolved_backend)
            staged = selective.input_buffers()
            staged["q"].copy_(q)
            launch_weights = (
                constant_weight
                if getattr(selective, "uniform_query_weight", False)
                else staged["weights"].copy_(weights)
            )
            if fp4 or mxfp8:
                staged["q_scale"].copy_(q_scale)
            staged["qo_indptr"].copy_(cu_q)
            staged["kv_indptr"].copy_(cu_tokens)
            torch.cuda.synchronize()
            done()
            done = _stage(f"Selective first plan (eager){label_suffix}")
            selective.plan(staged["qo_indptr"], staged["kv_indptr"])
            torch.cuda.synchronize()
            done()
            done = _stage(
                f"Selective first run (eager), binding the contiguous K pool{label_suffix}"
            )
            run_options = dict(q_scale=staged["q_scale"]) if fp4 or mxfp8 else {}

            def layer():
                return selective.run(
                    staged["q"],
                    launch_weights,
                    dense_keys,
                    k_scale=dense_scales,
                    **run_options,
                )

            enabled = (
                bool(getattr(args, "autotune", False)) and route_backend == "primsts"
            )
            with public_chain_autotune(enabled) as profiling:
                layer()
            autotune_profiles[role or route_backend] = profiling
            torch.cuda.synchronize()
            done()
            selective_graph, step_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            # Prefill plans the chunk before scoring. Each layer consumes newly
            # staged dense inputs and needs the complete result, including repair.
            with forbid_jit("prefill graph capture"), torch.cuda.graph(selective_graph):
                selective_output = layer()
            with (
                forbid_jit("prefill step graph capture"),
                torch.cuda.graph(step_graph),
            ):
                selective.plan(staged["qo_indptr"], staged["kv_indptr"])
            engine_local = getattr(selective._capacity_plan, "_engine", None)
            resolved_local = getattr(engine_local, "_candidate_config", None)
            identity = {
                "route": "public_prefill_selective",
                "backend": route_backend,
                "requested_config": {},
                "configuration_mode": "autotuned" if enabled else "public dispatch",
                "tactic": prefill_tactic_label(selective, route_backend),
                "resolved_config": asdict(resolved_local)
                if resolved_local is not None
                else None,
                "kv_per_work_item": _prefill_kv_per_work_item(engine_local),
                "partitions": prefill_partition_info(selective),
                **(tree_source_info(tree) if tree is not None else {}),
            }
            if cubin_dir is not None:
                identity["kernel_cubins"] = prefill_kernel_cubins(
                    selective, _KERNEL_CUBINS
                )
                identity["launch_sources"] = prefill_launch_sources(selective)
            return (
                selective,
                staged,
                selective_output,
                selective_graph,
                step_graph,
                layer,
                identity,
            )

    cutedsl_route, cutedsl_unavailable = None, None
    full_unavailable = None
    partition_limit = None
    if compare_trees:
        with tempfile.TemporaryDirectory(prefix="mqa-prefill-identity-") as cubin_dir:
            builders = {
                "a": lambda: build_selective(
                    backend, tree=args.a_tree, role="a", cubin_dir=cubin_dir
                ),
                "b": lambda: build_selective(
                    backend, tree=args.b_tree, role="b", cubin_dir=cubin_dir
                ),
            }
            routes = {
                role: builders[role]()
                for role in ("ab" if args.construction_order == "a-first" else "ba")
            }
    elif getattr(args, "compare_cutedsl", False):
        from flashinfer.experimental.attn_scores._selective_math_policy import (
            resolve_prefill_backend,
        )

        try:
            resolve_prefill_backend(
                "cutedsl",
                num_heads=args.num_heads,
                head_dim=args.head_dim,
                qkv_dtype=encoding,
                weights_dtype=weights.dtype,
                logits_dtype=logits_dtype,
                math_mode=getattr(args, "math_mode", None),
                acc_dtype=acc_dtype,
            )
        except ValueError as error:
            cutedsl_unavailable = str(error)
        full_route, full_unavailable = optional_prefill_full(build_full)
        routes = {"a": full_route}
        if cutedsl_unavailable is None:
            cutedsl_route = build_selective("cutedsl")
            native_parts = prefill_partition_info(cutedsl_route[0])["banks_per_row"]
            if partition_limit is None:
                partition_limit = native_parts
        routes["b"] = build_selective(max_partitions=partition_limit)
    else:
        builders = {
            "a": build_full,
            "b": lambda: build_selective(max_partitions=partition_limit),
        }
        routes = {
            role: builders[role]()
            for role in ("ab" if args.construction_order == "a-first" else "ba")
        }
    if compare_trees:
        (
            selective_a,
            _,
            output_a,
            graph_a,
            step_graph_a,
            capture_a,
            identity_a,
        ) = routes["a"]
        (
            selective,
            staged,
            selective_output,
            selective_graph,
            step_graph,
            selective_capture,
            identity_b,
        ) = routes["b"]
        full, full_graph, full_step_graph = None, None, None
        route_identities = {"a": identity_a, "b": identity_b}
        with forbid_jit("prefill graph replay"):
            graph_a.replay()
            selective_graph.replay()
        torch.cuda.synchronize()
    else:
        full, full_graph, full_step_graph = routes["a"] or (None, None, None)
        (
            selective,
            staged,
            selective_output,
            selective_graph,
            step_graph,
            selective_capture,
            identity_b,
        ) = routes["b"]
        selective_a, output_a, graph_a, step_graph_a, capture_a = (
            None,
            None,
            None,
            None,
            None,
        )
        route_identities = {"a": {"route": "native_full_gvr2"}, "b": identity_b}
        with forbid_jit("prefill graph replay"):
            if full_graph is not None:
                full_graph.replay()
            selective_graph.replay()
        torch.cuda.synchronize()
    atol, rtol = (5e-5, 1e-5) if args.q == 1 else (1e-4, 1e-4)
    if getattr(args, "exact_oracle", False):
        atol, rtol = 0.0, 0.0
    engine = getattr(selective._capacity_plan, "_engine", None)
    fp16_acc = getattr(engine, "fp16_acc", False)
    rescale_q = fp16_acc and model != "Qwen3.8-Flash-Next"

    def check_outputs(label):
        def check(outputs):
            return _check_reference(
                outputs,
                reference_q,
                keys,
                scales,
                weights,
                groups,
                args.top_k,
                atol=atol,
                rtol=rtol,
                logits_dtype=logits_dtype,
                native_scores=full.scores if full is not None else None,
                math_mode=selective.math_mode,
                encoding=encoding,
                label=label,
                deterministic=deterministic,
                sort=sort,
                fp16_acc=fp16_acc,
                rescale_q=rescale_q,
            )

        if compare_trees:
            return check({"a": output_a, "b": selective_output})
        outputs = {"selective": selective_output}
        if cutedsl_route is not None:
            outputs["cutedsl"] = cutedsl_route[2]
        if full is None:
            errors, recall = check(outputs)
            return dict(
                selective=errors,
                full_gvr2=dict(status="unavailable", reason=full_unavailable),
            ), recall
        return check({"full_gvr2": full.output, **outputs})

    def _check_selective_errors(stage_label):
        for role_name, wrapper in (
            (("a", selective_a), ("b", selective))
            if compare_trees
            else (("selective", selective),)
        ):
            if int(wrapper.error.item()):
                raise AssertionError(
                    f"{role_name} device capacity validation failed ({stage_label})"
                )
            if int(wrapper.repair_error.item()):
                raise AssertionError(
                    f"{role_name} exact completion failed ({stage_label}): "
                    f"{int(wrapper.repair_error.item())}"
                )

    if cutedsl_route is not None:
        with forbid_jit("cutedsl graph replay"):
            cutedsl_route[3].replay()
        torch.cuda.synchronize()
    errors, _ = check_outputs("Reference check before timing")
    _check_selective_errors("before timing")
    identical = compare_trees and identical_public_routes(route_identities)
    timed_a_graph = graph_a if compare_trees else full_graph
    timed_b_graph = graph_a if identical else selective_graph
    timed_a_step = step_graph_a if compare_trees else full_step_graph
    timed_b_step = step_graph_a if identical else step_graph
    timed_a_capture = capture_a if compare_trees else (full.layer if full else None)
    timed_b_capture = capture_a if identical else selective_capture
    natural = getattr(args, "timing_protocol", "legacy") == "natural"
    layer_only = getattr(args, "layer_only", False) or natural
    modern = getattr(args, "timing_protocol", "legacy") == "block"
    timing_options = dict(
        warmup_seconds=args.settle_seconds,
        samples=args.repeats,
        pause_seconds=pause_seconds,
        target_seconds=getattr(args, "block_seconds", 1.0),
    )
    comparison = None
    step_comparison = None
    step = None
    if not layer_only and modern:
        step_comparison = benchmark_pair(
            timed_a_step.replay, timed_b_step.replay, **timing_options
        )
        if identical:
            step_comparison = _comparison_from_blocks(
                step_comparison["aa"], step_comparison["pairs"], identical_config=True
            )
    if not layer_only and not modern and not natural:
        step_full_us, step_selective_us, step_pauses = _paired_events(
            full_step_graph.replay,
            step_graph.replay,
            args.warmups,
            args.repeats,
            reverse=getattr(args, "reverse_order", False),
            settle_seconds=args.settle_seconds,
            pause_seconds=pause_seconds,
            label="Per-step setup timing",
            names=("Full+GVR2", f"selective {backend}"),
        )
        step = {
            "full_gvr2": {**_summarize(step_full_us), "raw_us": step_full_us},
            "selective": {**_summarize(step_selective_us), "raw_us": step_selective_us},
            "post_component_pauses": step_pauses,
        }
    _check_selective_errors("after step timing")
    if natural:
        if compare_trees:
            calls = {"a": timed_a_graph.replay, "b": timed_b_graph.replay}
            captures = {"a": timed_a_capture, "b": timed_b_capture}
        else:
            calls = {"full_gvr2": full_graph.replay} if full is not None else {}
            if cutedsl_route is not None:
                calls["cutedsl"] = cutedsl_route[3].replay
            calls["selective"] = selective_graph.replay
            captures = {"selective": selective_capture}
            if full is not None:
                captures["full_gvr2"] = full.layer
            if cutedsl_route is not None:
                captures["cutedsl"] = cutedsl_route[5]
        comparison = natural_comparison(
            calls,
            capture_calls=captures,
            warmup_seconds=args.settle_seconds,
            pause_seconds=pause_seconds,
            min_seconds=args.min_seconds,
            replay_batch=args.replay_batch,
        )
        if compare_trees:
            full_us = comparison["blocks"]["a"]["samples_us"]
            selective_us = comparison["blocks"]["b"]["samples_us"]
        else:
            full_us = comparison["blocks"].get("full_gvr2", {}).get("samples_us", [])
            selective_us = comparison["blocks"]["selective"]["samples_us"]
        pauses = []
    elif modern:
        comparison = benchmark_pair(
            timed_a_graph.replay, timed_b_graph.replay, **timing_options
        )
        if identical:
            comparison = _comparison_from_blocks(
                comparison["aa"], comparison["pairs"], identical_config=True
            )
        full_us = comparison["pairs"]["ab"]["a"]["samples_us"]
        selective_us = comparison["pairs"]["ab"]["b"]["samples_us"]
        pauses = []
    else:
        full_us, selective_us, pauses = _paired_events(
            full_graph.replay,
            selective_graph.replay,
            args.warmups,
            args.repeats,
            reverse=getattr(args, "reverse_order", False),
            settle_seconds=args.settle_seconds,
            pause_seconds=pause_seconds,
            label="Layer timing",
            names=("Full+GVR2", f"selective {backend}"),
        )
    # Check outputs from the measured replay, not only the pre-timing warmup.
    errors_after, recall = check_outputs("Reference check after timing")
    _check_selective_errors("after timing")
    exact_error = int(selective.repair_error.item()) + (
        int(selective_a.repair_error.item()) if selective_a is not None else 0
    )
    full_median, selective_median = (
        statistics.median(full_us) if full_us else None,
        statistics.median(selective_us),
    )
    _LOG.info(
        "Cell done: layer median %s %s us, %s %.3f us",
        f"Arm A ({backend})" if compare_trees else "Full+GVR2",
        f"{full_median:.3f}" if full_median is not None else "N/A",
        f"Arm B ({backend})" if compare_trees else f"selective {backend}",
        selective_median,
    )
    if compare_trees:
        partitions = {
            "a": identity_a["partitions"],
            "b": identity_b["partitions"],
        }
    else:
        partitions = {"selective": identity_b["partitions"]}
        if cutedsl_route is not None:
            partitions["cutedsl"] = cutedsl_route[6]["partitions"]
    matched = prefill_partition_match(partitions) if cutedsl_route is not None else None
    partition_status = (
        "cutedsl_unavailable"
        if cutedsl_unavailable
        else "not_compared"
        if cutedsl_route is None
        else "matched"
        if matched
        else "fallback"
        if not partitions["selective"]["from_packaged_shortlist"]
        else "unmatched"
    )
    mismatch = full_check_failed((errors, errors_after))
    rep_a = (
        comparison["representative"]["a_median_us"]
        if modern and comparison is not None
        else full_median
    )
    rep_b = (
        comparison["representative"]["b_median_us"]
        if modern and comparison is not None
        else selective_median
    )
    return {
        **(
            {
                "comparison": comparison,
                "step_comparison": step_comparison,
                "physical_keys": physical_length,
                "routes": route_identities,
            }
            if modern
            else {}
        ),
        **(
            {
                "natural_comparison": comparison,
                "physical_keys": physical_length,
                "routes": route_identities,
            }
            if natural
            else {}
        ),
        "partitions": partitions,
        "autotune_profiling": (
            {"a": autotune_profiles.get("a"), "b": autotune_profiles.get("b")}
            if compare_trees
            else autotune_profiles.get(backend)
        ),
        "partition_limit": partition_limit,
        "matched_partitions": matched,
        "partition_status": partition_status,
        "headline_eligible": partition_status in ("matched", "not_compared"),
        "status": full_check_status((errors, errors_after)),
        "full_mismatch": mismatch,
        "cutedsl": comparison["blocks"]["cutedsl"]
        if natural and cutedsl_route is not None
        else None,
        "cutedsl_unavailable": cutedsl_unavailable,
        "full_unavailable": full_unavailable,
        "bs": args.batch_size,
        "backend": backend,
        "qkv_dtype": encoding,
        "model_config": model,
        "model_profile": input_model,
        "deterministic": deterministic,
        "sort": sort,
        "input_distribution": distribution,
        "head_weights": {
            "option": weight_option,
            "distribution": "constant"
            if constant_weight is not None
            else (
                "uniform [0, 1)"
                if weight_distribution == "positive"
                else "normal (0, 1)"
            ),
            "scale": 0.01
            if model_inputs and weight_option is None and constant_weight is None
            else 1.0,
            "constant": constant_weight,
            "uniform_query_weight": getattr(selective, "uniform_query_weight", False),
        },
        "math_mode": selective.math_mode,
        "acc_dtype": str(selective.acc_dtype).removeprefix("torch."),
        "filter_acc_dtype": "float16" if fp16_acc else "float32",
        "q_full_range": q_full_range,
        "weights_dtype": getattr(args, "weights_dtype", "float32"),
        "logits_dtype": logits_name,
        "q": args.q,
        "total_q": total_rows,
        "kv": kv_len,
        "physical_kv": physical_length,
        "max_context_length": max_context,
        "physical_capacity": physical_capacity,
        "capacity_pages_per_request": pages_per_request,
        "compression_ratio": args.compression_ratio,
        "top_k": args.top_k,
        "num_heads": args.num_heads,
        "head_dim": args.head_dim,
        "page_size": args.page_size,
        "construction_order": args.construction_order,
        "route_label": (
            f"two-tree-public-selective-topk-{backend}"
            if compare_trees
            else "public-"
            + encoding
            + "-scorer-gvr2-vs-public-selective-topk-"
            + backend
        ),
        "execution_mode": "cuda-graph-replay",
        "full_config": {
            "scorer_encoding": "fp32" if fp4 or mxfp8 else "fp8",
            "logits_dtype": "float32",
            "query_chunks": [(first, stop) for first, stop, _ in full.scorer_chunks],
            "scorer_mode": full.scorer_mode,
            "config_scope": "PyTorch FP32 dense fallback"
            if fp4 or mxfp8
            else "public FP8 paged scorer",
            "logical_score_width": physical_length
            if fp4 or mxfp8
            else physical_capacity,
            "scorer_max_seq_len": full.scorer_width,
            "query_materialization": "head padding when required"
            if not (fp4 or mxfp8)
            else "decoded FP32",
            "step_metadata": "device prefix-derived row/group ends and request IDs; "
            "live table gather and capturable public schedule builder",
            "gvr_mode": "per-row physical ends; next_n=1, compress_ratio=1",
        }
        if full is not None
        else None,
        "selective_policy": {
            "backend": backend,
            "needs_sampling": True,
            "sample_threshold_policy": "stratified",
        },
        "full_gvr2": (
            None
            if compare_trees
            else ({**_summarize(full_us), "raw_us": full_us} if full_us else None)
        ),
        "selective": {**_summarize(selective_us), "raw_us": selective_us},
        "full_over_selective": (
            None if compare_trees else (rep_a / rep_b if rep_a is not None else None)
        ),
        "step": step,
        "correctness": {
            "reference": "all-row independent FP32 math; lower-precision selective "
            "uses native-rounded FMA reference when requested; Full remains FP32; "
            "TF32 disabled; outside timing",
            "oracle_dtypes": {"full_gvr2": "float32", "selective": logits_name},
            "exact_score_multiset": atol == 0 and rtol == 0,
            "oracle_tolerances": {
                "full_gvr2": {"atol": atol, "rtol": rtol},
                "selective": (
                    {
                        "atol": max(atol, _native_tolerance(fp16_acc)),
                        "rtol": max(rtol, _native_tolerance(fp16_acc)),
                    }
                    if selective.math_mode in ("native_bf16", "native_fp16")
                    else {"atol": 0.0, "rtol": 0.0}
                    if logits_dtype != torch.float32
                    else {"atol": atol, "rtol": rtol}
                ),
                "native_producer_fp32": (
                    {"atol": atol, "rtol": rtol}
                    if logits_dtype != torch.float32
                    else None
                ),
            },
            "atol": atol,
            "rtol": rtol,
            "max_topk_value_error_before": errors,
            "max_topk_value_error_after": errors_after,
            "topk_recall": recall,
            "exact_error": exact_error,
            "rows": groups.q_prefix[-1],
            "full_physical_page_mapping": "global reverse permutation; independent requests",
            "selective_kv_layout": "continuous request-concatenated K",
        },
        "protocol": {
            "timing_protocol": getattr(args, "timing_protocol", "legacy"),
            "warmups_per_route": args.warmups,
            "steady_state_warmup_requested_s": args.settle_seconds,
            "steady_state_warmup_route": "same route as the following timed block",
            "samples_per_route": args.repeats,
            "order": " then ".join(comparison["blocks"])
            if natural
            else _timing_order(getattr(args, "reverse_order", False), pause_seconds),
            "samples_per_block": args.repeats,
            "sleep_between_samples": False,
            "a": "arm_a" if compare_trees else "full_gvr2",
            "b": "arm_b" if compare_trees else "selective",
            "component": (
                "one layer graph replay; per-step setup pair omitted"
                if layer_only
                else "one layer graph replay; separate per-step setup graph pair"
            ),
            "selective_inputs": "Q/weights/indptr staging outside timing; "
            "continuous K/scales bound directly"
            if args.batch_size == 1
            else "packed Q/weights/prefix staging outside timing; continuous K/scales bound directly for token selection",
            "layer_work": "full logits+GVR2; selective run including resets, "
            "publication, selection, repair and output",
            "step_work": (
                "dense fallback setup is a no-op"
                if fp4 or mxfp8
                else "paged FP8 builds row/group metadata and request IDs, gathers the page table and computes the scorer schedule"
            )
            + "; selective plan with staged prefixes, "
            "validation, metadata, schedules and sampling-metadata refresh",
            "step_order": "prepared once outside timing; no per-step setup measurements"
            if layer_only
            else "per-step setup pair before layer pair; each pair "
            + _timing_order(getattr(args, "reverse_order", False), pause_seconds),
            "capacity_scope": "fixed original-token context capacity; live prefixes "
            "and oracle remain request-local; no multi-layer amortization"
            if max_context != kv_len
            else "exact-fit uniform query-topology bucket; "
            "no measured multi-layer amortization or oversized-bucket claim",
            "post_component_sleep_requested_s": pause_seconds,
            "post_component_pauses": pauses,
            "inner": args.replay_batch if natural else 1,
            "min_seconds": args.min_seconds if natural else None,
            "seed": args.seed,
            "cache_flush": False,
            "percentiles": "inclusive linear interpolation",
            **(
                {
                    "order": "own AA then AB/BA",
                    "inner": "calibrated, minimum 10",
                    "target_seconds": timing_options["target_seconds"],
                    "post_component_pauses": None,
                    "step_order": "own AA then AB/BA" if not layer_only else "omitted",
                }
                if modern
                else {}
            ),
            **(
                {
                    "samples_per_route": None,
                    "samples_per_block": None,
                    "measured_samples_per_arm": {
                        role: len(block["samples_us"])
                        for role, block in comparison["blocks"].items()
                    },
                    "step_order": "omitted; setup prepared outside timing",
                }
                if natural
                else {}
            ),
        },
    }


def _validated_routes(component, repeats):
    summaries = []
    for route in ("full_gvr2", "selective"):
        summary = _validated_summary(component[route]["raw_us"], repeats)
        for field, value in zip(
            ("median_us", "p10_us", "p90_us"), summary, strict=True
        ):
            if not math.isclose(
                component[route][field], value, rel_tol=1e-12, abs_tol=1e-9
            ):
                raise ValueError(f"raw/summary mismatch: {route}, {field}")
        summaries.append(summary)
    return summaries


def render_summary(paths):
    """Render one environment/GPU's block-paired JSON without CUDA work."""
    results = [(str(path), json.loads(path.read_text())) for path in paths]
    return _render_results(results)


def _render_results(results):
    if not results:
        raise ValueError("expected nonempty results from one environment/GPU")
    _, first = results[0]

    def identity(result):
        return {
            "schema": result["schema_version"],
            "device": result["device"],
            "environment": result["environment"],
            "protocol": result_protocol(result),
        }

    expected = identity(first)
    if any(identity(result) != expected for _, result in results):
        raise ValueError(
            "expected results from one environment/GPU with a common schema and timing protocol"
        )
    if expected["protocol"] != "legacy":
        return "\n\n".join(render_decode_result(result) for _, result in results)

    schema = expected["schema"]
    rows, seen, partial = [], set(), []
    for path, result in results:
        if result["status"] != "complete":
            partial.append(str(path))
        for row in result["rows"]:
            flags = ("deterministic", "sort")
            if not any(flag in row for flag in flags):
                row = {**row, "deterministic": "unrecorded", "sort": "unrecorded"}
            elif any(type(row.get(flag)) is not bool for flag in flags):
                raise ValueError(f"invalid deterministic/sort flags: {path}")
            key = tuple(
                row[field]
                for field in (
                    "bs",
                    "q",
                    "num_heads",
                    "top_k",
                    "compression_ratio",
                    "kv",
                    "deterministic",
                    "sort",
                )
            )
            if key in seen:
                raise ValueError(f"duplicate comparison: {key}")
            seen.add(key)
            protocol = row["protocol"]
            reverse, pause_seconds = _parse_timing_order(protocol["order"])
            if (
                pause_seconds
                != protocol.get("post_component_sleep_requested_s", pause_seconds)
                or type(protocol["samples_per_route"]) is not int
                or protocol["samples_per_route"] <= 0
                or protocol["samples_per_block"] != protocol["samples_per_route"]
                or protocol["sleep_between_samples"] is not False
                or protocol["a"] != "full_gvr2"
                or protocol["b"] != "selective"
            ):
                raise ValueError(f"unexpected timing protocol: {key}")
            repeats = protocol["samples_per_route"]
            settling = (
                protocol["steady_state_warmup_requested_s"] if schema >= 17 else None
            )
            _validate_pauses(
                protocol["post_component_pauses"],
                repeats,
                reverse,
                settling,
                pause_seconds,
            )
            if row["correctness"]["exact_error"] != 0:
                raise ValueError(f"exact repair failed: {key}")
            if not row.get("headline_eligible", True):
                partial.append(
                    f"{path}: {row.get('partition_status', 'unmatched')}; context only"
                )
                continue
            summaries = _validated_routes(row, repeats)
            step_summaries = None
            if schema == 21:
                if not row.get("step"):
                    raise ValueError(
                        "setup/layer schema requires per-step setup samples"
                    )
                _validate_pauses(
                    row["step"]["post_component_pauses"],
                    repeats,
                    reverse,
                    settling,
                    pause_seconds,
                )
                step_summaries = _validated_routes(row["step"], repeats)
            elif row.get("step") is not None:
                raise ValueError(
                    "layer-only schema must omit per-step setup measurements"
                )
            rows.append((row, summaries, step_summaries))
    if not rows:
        raise ValueError("expected nonempty results from one environment/GPU")
    settling_modes = {
        row["protocol"].get("steady_state_warmup_requested_s", 0.0)
        for row, _, _ in rows
    }
    if len(settling_modes) != 1:
        raise ValueError("cannot combine different pre-block warmup durations")
    settling_seconds = next(iter(settling_modes))
    pause_modes = {
        _parse_timing_order(row["protocol"]["order"])[1] for row, _, _ in rows
    }
    if len(pause_modes) != 1:
        raise ValueError("cannot combine different post-block pause durations")
    pause_seconds = next(iter(pause_modes))
    # Results written before --backend existed measured the cutedsl backend.
    backends = {row.get("backend", "cutedsl") for row, _, _ in rows}
    if len(backends) != 1:
        raise ValueError("cannot combine different selective backends in one report")
    selective_name = SELECTIVE_NAMES[next(iter(backends))]
    sample_counts = {row["protocol"]["samples_per_route"] for row, _, _ in rows}
    median_scope = (
        f"median of {next(iter(sample_counts))} consecutive replays"
        if len(sample_counts) == 1
        else "medians of the configured consecutive replay blocks"
    )
    lines = [
        f"GPU `{first['device']['name']}`. {len(rows)} comparisons.",
        "",
        f"Latency in ms: {median_scope}.",
        f"Same-route settling warmup immediately before each timed block: {settling_seconds:g} seconds; {pause_seconds:g}-second pauses after each block.",
        "",
        "Per-step setup runs once per forward pass and is shared across indexer layers: paged FP8 builds row/group metadata and request IDs, gathers the page table and computes the scorer schedule; the MXFP4/MXFP8 dense fallback has no setup work; selective calls plan() with pre-staged prefixes to validate and publish step metadata.",
        "Layer is one indexer TopK operation: FP8 full calls fp8_paged_mqa_logits + top_k_varlen(gvr_2); block-scaled full uses a PyTorch FP32 dense fallback; selective calls run().",
        "For L indexer layers, model cost per forward pass is per-step setup + L * layer; a standalone single call costs per-step setup + layer.",
    ]
    rows.sort(
        key=lambda item: (
            -item[0]["q"],
            item[0]["bs"],
            str(item[0]["deterministic"]),
            str(item[0]["sort"]),
            item[0]["num_heads"],
            item[0]["top_k"],
            item[0]["compression_ratio"],
            item[0]["kv"],
        )
    )
    groups = {}
    for item in rows:
        row = item[0]
        groups.setdefault(
            (
                row["bs"],
                row["q"],
                row["deterministic"],
                row["sort"],
            ),
            [],
        ).append(item)
    for (batch, query, deterministic, sort), group in groups.items():
        mode = "Decode" if query == 1 else "Prefill"
        dimension = "MTP (Q/request)" if query == 1 else "Chunk Size"
        profiles = sorted(
            {
                (row["num_heads"], row["top_k"], row["compression_ratio"])
                for row, _, _ in group
            }
        )
        show_top_k = len({(heads, ratio) for heads, _, ratio in profiles}) != len(
            profiles
        )
        heads_label = "Heads / TopK" if show_top_k else "Heads"
        profile_text = "; ".join(
            f"H{heads}/K{top_k}/R{ratio}" for heads, top_k, ratio in profiles
        )
        lines.extend(
            [
                "",
                f"#### {mode} (B{batch}/Q{query}, deterministic={deterministic}, sort={sort})",
                "",
                "Profiles: " + profile_text + ".",
                "",
                f"| {heads_label} | Compression Ratio | {dimension} | Original context | Full indexer + GVRv2 layer (ms) | {selective_name} layer (ms) | Layer speedup |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row, summaries, _ in group:
            context = str(row["kv"])
            if row["kv"] % 2**20 == 0:
                context = f"{row['kv'] // 2**20}M"
            elif row["kv"] % 1024 == 0:
                context = f"{row['kv'] // 1024}K"
            heads = (
                f"{row['num_heads']} / {row['top_k']}"
                if show_top_k
                else str(row["num_heads"])
            )
            size = query if query == 1 else batch * query
            lines.append(
                f"| {heads} | {row['compression_ratio']} | {size} | {context} | "
                f"{summaries[0][0] / 1000:.6f} | {summaries[1][0] / 1000:.6f} | "
                f"{summaries[0][0] / summaries[1][0]:.4f}x |"
            )
    lines.extend(
        [
            "",
            "Per-row A x N, pause, B x N, pause, or the reverse order, as recorded in protocol.order; one event-timed replay per sample, no deliberate intra-arm sleep. Host event/enqueue gaps remain. Device snapshots do not establish power isolation.",
        ]
    )
    if schema == 21:
        lines.extend(
            [
                "",
                "### Per-step setup (ms)",
                "",
                "Selective includes device validation and table copy; full does not provide equivalent validation.",
                "",
                f"| B / Q / H / K / ratio / KV | Deterministic | Sort | Full indexer + GVRv2 per-step setup | {selective_name} per-step setup |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for row, _, steps in rows:
            label = " / ".join(
                str(row[k])
                for k in ("bs", "q", "num_heads", "top_k", "compression_ratio", "kv")
            )
            lines.append(
                f"| {label} | {row['deterministic']} | {row['sort']} | "
                f"{steps[0][0] / 1000:.6f} | {steps[1][0] / 1000:.6f} |"
            )
    if partial:
        lines.extend(["", "Partial successful prefixes only: " + ", ".join(partial)])
    return "\n".join(lines)


def run(args, argv, *, script) -> None:
    """Run parsed options; construction-order strata re-execute ``script`` with ``argv``.

    Run parsed options; construction-order strata re-execute this module.
    """
    _configure_logging(args.log_level)
    if args.summarize is not None:
        print(render_summary(args.summarize))
        return
    args.compression_ratio = _compression_ratio(
        args.model_config, args.compression_ratio
    )
    if args.table:
        args.phase = args.table
    if args.weights is not None and args.phase != "prefill":
        raise ValueError("--weights is supported only by the prefill API benchmark")
    if args.list_config:
        list_config()
        return
    if args.construction_order is None:
        args.construction_order = (
            "both"
            if args.timing_protocol == "block" and not args.autotune
            else "a-first"
        )
    if args.timing_protocol != "block" and args.construction_order == "both":
        raise ValueError("natural and legacy timing require one construction order")
    if args.autotune and args.construction_order == "both":
        # Fresh construction processes may tune to different tactics.
        # Each fresh-process order tunes on its own and may pick another tactic.
        raise ValueError("--autotune requires one construction order")
    if args.total_q is not None:
        if args.q is not None:
            raise ValueError("use either --q or --total-q")
        batch = args.batch_size if args.batch_size is not None else 1
        if batch <= 0 or args.total_q % batch:
            raise ValueError("--total-q must be divisible by a positive --batch-size")
        args.q = args.total_q // batch
    args.q = args.q if args.q is not None else (1 if args.phase == "decode" else 256)
    args.batch_size = (
        args.batch_size
        if args.batch_size is not None
        else (8 if args.phase == "decode" else 1)
    )
    args.settle_seconds = (
        args.settle_seconds
        if args.settle_seconds is not None
        else (2.0 if args.timing_protocol == "legacy" else 0.1)
    )
    args.backend = args.backend or (
        "cutedsl"
        if args.phase == "prefill" and args.acc_dtype == "float16"
        else "primsts"
    )
    if args.phase == "prefill" and args.model_config == "Qwen3.8-Flash-Next":
        if args.weights is not None or args.model_profile not in (
            None,
            args.model_config,
        ):
            raise ValueError(
                "Qwen requires constant head weights and a matching model profile"
            )
    if args.phase == "prefill" and args.timing_protocol == "natural":
        args.layer_only = True
    if args.compare_cutedsl and (
        args.phase != "prefill"
        or args.backend != "primsts"
        or args.timing_protocol != "natural"
        or args.construction_order != "a-first"
    ):
        raise ValueError(
            "compare-cutedsl requires natural prefill, primsts and a-first"
        )
    if args.reverse_order and args.timing_protocol != "legacy":
        raise ValueError(
            "block timing already measures AB and BA; --reverse-order requires --timing-protocol legacy"
        )
    if args.q <= 0 or args.batch_size <= 0 or args.warmups < 0:
        raise ValueError("q and batch-size must be positive; warmups nonnegative")
    if args.q_full_range and args.input_distribution != "model":
        raise ValueError("--q-full-range needs --input-distribution model")
    if args.phase == "prefill" and args.num_heads not in (4, 8, 32, 64):
        raise ValueError("selective prefill requires H4/H8/H32/H64")
    if (
        args.phase == "prefill"
        and args.backend != "cutedsl"
        and (args.batch_size != 1 or args.deterministic or args.sort)
    ):
        raise ValueError(
            "batched, deterministic or sorted prefill requires --backend cutedsl"
        )
    if args.phase == "decode":
        if args.timing_protocol == "legacy":
            raise ValueError("legacy timing is prefill only")
        if args.q != 1 and args.table:
            raise ValueError("the decode table uses Q1; select a cell for MTP")
        if args.reverse_order:
            raise ValueError(
                "decode measures AB and BA together; reverse-order applies only to prefill"
            )
        if (
            args.head_dim != 128
            or args.backend != "primsts"
            or args.qkv_dtype != "fp8"
            or args.weights_dtype != "float32"
            or args.logits_dtype != "float32"
            or args.acc_dtype != "float32"
            or args.top_k not in (512, 2048)
            or args.math_mode not in (None, "relu_fast", "relu_strict")
            or args.input_distribution != "signed"
            or args.model_profile
            or args.model_config
            or args.full_query_tile not in (None, 1)
            or args.layer_only
            or args.exact_oracle
            or args.deterministic
            or args.sort
            or args.total_q is not None
        ):
            raise ValueError(
                "decode requires FP8 D 128, FP32 weights/logits, primsts, TopK 512/2048 and relu math; prefill-only options are unsupported"
            )
    if args.full_query_tile is not None and args.full_query_tile <= 0:
        raise ValueError("full-query-tile must be positive")
    if (args.a_tree is None) != (args.b_tree is None):
        raise ValueError("a-tree and b-tree must be supplied together")
    if args.a_tree is not None:
        for flag, path in (("--a-tree", args.a_tree), ("--b-tree", args.b_tree)):
            if not Path(path).is_dir():
                raise ValueError(f"{flag} must be an existing directory: {path}")
        if args.timing_protocol == "legacy":
            raise ValueError("--a-tree/--b-tree requires block or natural timing")
        if args.compare_cutedsl:
            raise ValueError(
                "--a-tree/--b-tree cannot be combined with --compare-cutedsl"
            )
    decode_options = (
        args.config
        or args.a_config
        or args.b_config
        or args.global_pooled is not None
        or args.split_kv is not None
        or args.record_full_errors
        or args.audit_workspace_poison
        or args.stage_activity_replays
        or args.timing_scope != "layer"
    )
    if args.phase == "decode":
        configure_decode_arms(args)
    elif decode_options:
        raise ValueError("decode arm options require --phase decode")
    cells = comparison_cells(args)

    def render(result):
        return _render_results([("benchmark", result)])

    run_cell = run_decode_ab_row if args.phase == "decode" else run_row
    run_cells(args, cells, run_cell, render, argv=argv, script=script)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    cli = parser()
    args = cli.parse_args(argv)
    try:
        run(args, argv, script=__file__)
    except ValueError as error:
        if args.phase == "decode":
            cli.error(str(error))
        raise


if __name__ == "__main__":
    main()
