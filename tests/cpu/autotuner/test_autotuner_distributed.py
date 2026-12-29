"""Tests for distributed-aware autotuning.

Covers the real risks introduced by ``set_autotune_process_group``. Because the
production ``_profile_single_kernel`` needs CUDA (and NCCL) it cannot run under
CI, so the coverage is split into three complementary, GPU-free checks:

1. **Source-level (AST) guards on the production code** — assert that the real
   ``AutoTuner._profile_single_kernel`` keeps its all-reduce on every path
   (including when ``pure_profile`` raises), and that ``AutoTuner.choose_one``
   does not unconditionally re-raise OOM when a tune group is set. These guard
   the actual functions, not a copy.
2. **Runtime (gloo) check of the reduce pattern** — a standalone 2-process
   ``gloo`` reimplementation of the try/except→``inf``→all-reduce pattern,
   confirming that one rank failing does not block peers on the collective.
   This validates gloo's behavior for the pattern, not the production call path
   (which #1 guards).
3. **Runtime (gloo) check of preparation OOM** — two processes call the real
   ``AutoTuner.choose_one`` control flow and confirm that one rank's preparation
   OOM produces the same fallback on every rank.

Uses ``gloo`` (CPU) to avoid depending on CUDA or NCCL. No GPU required.
"""

import ast
import inspect
import sys
import textwrap

import pytest

from flashinfer.autotuner import AutoTuner
from tests.autotuner.distributed_utils import run_rank_workers


@pytest.mark.cpu_only
def test_profile_single_kernel_preserves_collective_cardinality_on_exception():
    """Source-level guard: an exception inside ``pure_profile`` must NOT skip the all-reduce.

    If ``pure_profile`` raises (OOM, ptxas mismatch, illegal instruction
    in a bad tactic, etc.) and the rank that failed exits
    ``_profile_single_kernel`` *without* participating in the
    all-reduce, peer ranks are left blocked waiting for it. The next
    tactic's reduce then has off-by-one cardinality and deadlocks —
    the exact class of hang this API was added to prevent. We assert
    the source still has the required shape:

    * ``pure_profile(...)`` is called inside a ``try/except`` whose
      handler sets ``avg_time = float("inf")``.
    * ``dist.all_reduce`` appears AFTER that ``try/except`` (so it
      runs on both success and caught-exception paths).
    * A ``raise`` follows, so ``choose_one``'s outer handler still
      sees the original failure for logging / OOM fallback.

    AST-based, not substring-based, so comments / formatting / variable
    renames don't produce spurious failures.
    """
    src = textwrap.dedent(inspect.getsource(AutoTuner._profile_single_kernel))
    func = ast.parse(src).body[0]
    assert isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef))

    # Find the Try whose body contains a call to ``pure_profile``.
    wrapping_try = None
    for node in ast.walk(func):
        if not isinstance(node, ast.Try):
            continue
        for sub in ast.walk(ast.Module(body=list(node.body), type_ignores=[])):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id == "pure_profile"
            ):
                wrapping_try = node
                break
        if wrapping_try is not None:
            break
    assert wrapping_try is not None, (
        "pure_profile(...) must be called inside a try/except so an "
        "exception on one rank does not skip the cross-rank all-reduce"
    )

    def _is_inf_assign(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "avg_time" for t in node.targets
            )
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "float"
            and len(node.value.args) == 1
            and isinstance(node.value.args[0], ast.Constant)
            and node.value.args[0].value == "inf"
        )

    handler_ok = any(
        _is_inf_assign(n)
        for h in wrapping_try.handlers
        for n in ast.walk(ast.Module(body=list(h.body), type_ignores=[]))
    )
    assert handler_ok, (
        "the except handler around pure_profile must set "
        "avg_time = float('inf') so the reduced tactic becomes inf "
        "on every rank"
    )

    # The reduce + reraise must follow the wrapping Try in the function body.
    try_index = func.body.index(wrapping_try)
    post_try = func.body[try_index + 1 :]
    has_all_reduce = any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "all_reduce"
        for stmt in post_try
        for n in ast.walk(stmt)
    )
    assert has_all_reduce, (
        "dist.all_reduce must appear AFTER the try/except so every "
        "rank reaches exactly one reduce per _profile_single_kernel "
        "call (collective-cardinality invariant)"
    )

    has_reraise = any(
        isinstance(n, ast.Raise) for stmt in post_try for n in ast.walk(stmt)
    )
    assert has_reraise, (
        "the caught exception must be re-raised after the reduce so "
        "choose_one's outer handler still records the failure"
    )


@pytest.mark.cpu_only
def test_choose_one_oom_preserves_cardinality_under_group():
    """Source guard: ``choose_one`` must not unconditionally re-raise OOM when a
    tune group is set.

    A per-rank ``OutOfMemoryError`` inside the tactic loop must be handled like
    any other failed tactic when ``_tune_process_group`` is set (disqualify with
    ``inf`` and keep looping), so this rank stays in lockstep on every
    subsequent tactic's all-reduce. If it re-raised unconditionally,
    ``choose_one``'s outer OOM handler would early-return ``runners[0], -1`` and
    this rank would leave the tuning loop while peers keep reducing -> deadlock.

    AST-based, so comments / formatting don't cause spurious failures. We locate
    the ``try`` that wraps ``self._profile_single_kernel(...)`` and assert its
    ``except ...OutOfMemoryError`` handler both gates on ``_tune_process_group``
    and disqualifies the tactic with ``float("inf")`` (rather than *only*
    re-raising).
    """
    src = textwrap.dedent(inspect.getsource(AutoTuner.choose_one))
    func = ast.parse(src).body[0]
    assert isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef))

    # The per-tactic try is the *innermost* try wrapping
    # self._profile_single_kernel (distinct from the outer prep/OOM try, which
    # transitively contains the same call and early-returns on OOM).
    def _wraps_profile(t: ast.Try) -> bool:
        return any(
            isinstance(c, ast.Call)
            and isinstance(c.func, ast.Attribute)
            and c.func.attr == "_profile_single_kernel"
            for c in ast.walk(ast.Module(body=list(t.body), type_ignores=[]))
        )

    def _has_nested_wrapping_try(t: ast.Try) -> bool:
        return any(
            isinstance(sub, ast.Try) and sub is not t and _wraps_profile(sub)
            for sub in ast.walk(ast.Module(body=list(t.body), type_ignores=[]))
        )

    candidates = [
        t
        for t in ast.walk(func)
        if isinstance(t, ast.Try)
        and _wraps_profile(t)
        and not _has_nested_wrapping_try(t)
    ]
    assert candidates, (
        "could not find the innermost try/except wrapping "
        "self._profile_single_kernel(...)"
    )
    prof_try = candidates[0]

    def _is_oom_handler(h: ast.ExceptHandler) -> bool:
        t = h.type
        candidates = t.elts if isinstance(t, ast.Tuple) else [t]
        return any(
            isinstance(x, ast.Attribute) and x.attr == "OutOfMemoryError"
            for x in candidates
            if x is not None
        )

    oom_handlers = [h for h in prof_try.handlers if _is_oom_handler(h)]
    assert oom_handlers, (
        "expected an `except torch.cuda.OutOfMemoryError` handler around "
        "_profile_single_kernel"
    )
    handler_body = ast.Module(body=list(oom_handlers[0].body), type_ignores=[])

    gates_on_group = any(
        isinstance(n, ast.Name) and n.id == "_tune_process_group"
        for n in ast.walk(handler_body)
    )
    assert gates_on_group, (
        "the per-tactic OOM handler must gate on `_tune_process_group` so a "
        "distributed OOM is disqualified (inf) instead of unconditionally "
        "re-raising (which desyncs the per-tactic all-reduce)"
    )

    disqualifies_with_inf = any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "float"
        and len(n.args) == 1
        and isinstance(n.args[0], ast.Constant)
        and n.args[0].value == "inf"
        for n in ast.walk(handler_body)
    )
    assert disqualifies_with_inf, (
        "the distributed OOM path must disqualify the tactic with "
        "`float('inf')` and continue, preserving collective cardinality"
    )


# Standalone worker for the runtime gloo check. Run as ``python -c`` in its own
# subprocess so it imports ONLY torch — never this test module — which makes it
# independent of how the harness imported the tests (a ``spawn`` worker that
# re-imports the test module dies with ``ModuleNotFoundError: No module named
# 'tests'`` when the package isn't importable in the fresh interpreter). Uses a
# FileStore rendezvous (``file://``) so there is no TCP-port race, and a bounded
# ``init_process_group`` timeout so a failed rendezvous errors instead of hanging.
# It reimplements ``_profile_single_kernel``'s try/except→``inf``→all-reduce shape
# (the production structure itself is guarded by the AST tests above).
_GLOO_WORKER_SRC = r"""
import datetime, os, sys
import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
store_file = os.environ["GLOO_STORE_FILE"]

dist.init_process_group(
    backend="gloo",
    init_method="file://" + store_file,
    rank=rank,
    world_size=world_size,
    timeout=datetime.timedelta(seconds=60),
)
try:
    group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
    profile_exc = None
    try:
        if rank == 0:
            raise RuntimeError("simulated tactic failure on rank 0")
        avg_time = 2.0
    except Exception as e:
        avg_time = float("inf")
        profile_exc = e

    t = torch.tensor([avg_time], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM, group=group)
    reduced = t.item() / dist.get_world_size(group)

    expect_raised = rank == 0
    if (profile_exc is not None) != expect_raised:
        sys.exit("rank %d: unexpected raised=%s" % (rank, profile_exc is not None))
    if reduced != float("inf"):
        sys.exit("rank %d: reduced=%r != inf" % (rank, reduced))
    print("rank %d: OK reduced=inf" % rank)
finally:
    dist.destroy_process_group()
"""


@pytest.mark.cpu_only
def test_exception_path_does_not_deadlock_the_reduce(tmp_path):
    """Empirical: one rank raising must NOT block peers on the cross-rank reduce.

    Runs the reduce *pattern* (see module docstring) on a real 2-rank gloo group,
    each rank in its own subprocess importing only torch — independent of how the
    harness imported this module — with a FileStore rendezvous (no TCP-port race).
    The production ``_profile_single_kernel`` / ``choose_one`` structure is guarded
    by the AST tests above. Rank 0 fails (``inf``) while rank 1 succeeds with
    ``avg_time=2``; both must still reach the all-reduce and observe the mean
    ``(inf + 2) / 2 == inf``. A hung reduce is caught by the subprocess timeout.
    """
    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _GLOO_WORKER_SRC]] * 2,
        timeout=180,
        GLOO_STORE_FILE=str(tmp_path / "gloo_rendezvous"),
    )

    # Both ranks reaching "OK reduced=inf" proves the failing rank did not skip
    # the reduce (else the peer would have hung and hit the timeout above).
    assert all("OK reduced=inf" in output for output in outputs), diagnostic


_PREPARATION_OOM_WORKER_SRC = r"""
import datetime, os, sys
import torch
import torch.distributed as dist

from flashinfer.autotuner import (
    AutoTuner,
    TunableRunner,
    TuningConfig,
    autotune,
    set_autotune_process_group,
)

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
store_file = os.environ["GLOO_STORE_FILE"]
failure_phase = os.environ["FAILURE_PHASE"]


class PreparationRunner(TunableRunner):
    def get_valid_tactics(self, inputs, profile):
        return (0,)

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        if do_preparation and rank == 0 and failure_phase != "nested_input":
            raise MemoryError("simulated workspace allocation failure")
        return inputs[0]


class NestedRunner(TunableRunner):
    from flashinfer.fused_moe.runners import _CutlassRunnerBase

    get_valid_tactics = _CutlassRunnerBase.get_valid_tactics
    _num_top_tactics_per_stage = 2
    backend_key = "cutlass"
    _device_arch = 90
    _sm8x = None

    def __init__(self):
        self._inner = PreparationRunner()

    def _require_built(self):
        pass

    def _validate_input_count(self, inputs):
        pass

    def forward(self, inputs, tactic=-1, **kwargs):
        return inputs[0]


def profile(self, *args, **kwargs):
    elapsed = torch.tensor([1.0], dtype=torch.float64)
    dist.all_reduce(elapsed, op=dist.ReduceOp.SUM)
    return elapsed.item() / world_size


prepare_inputs = AutoTuner._prepare_input_tensors
preparation_calls = 0


def prepare(self, *args, **kwargs):
    global preparation_calls
    preparation_calls += 1
    if failure_phase == "nested_input" and rank == 0 and preparation_calls == 2:
        raise MemoryError("simulated nested input allocation failure")
    return prepare_inputs(self, *args, **kwargs)


dist.init_process_group(
    backend="gloo",
    init_method="file://" + store_file,
    rank=rank,
    world_size=world_size,
    timeout=datetime.timedelta(seconds=60),
)
try:
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.cuda.empty_cache = lambda: None
    AutoTuner._profile_single_kernel = profile
    AutoTuner._prepare_input_tensors = prepare
    set_autotune_process_group(dist.group.WORLD)

    with autotune(True):
        _, tactic = AutoTuner.get().choose_one(
            "distributed_preparation_oom",
            [PreparationRunner() if failure_phase == "runner" else NestedRunner()],
            TuningConfig(),
            [torch.empty((8, 8)) for _ in range(6)],
        )

    if tactic != -1:
        sys.exit("rank %d: tactic=%r" % (rank, tactic))
    print("rank %d: fallback" % rank)
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


@pytest.mark.cpu_only
@pytest.mark.parametrize("failure_phase", ("runner", "nested_input", "nested_runner"))
def test_preparation_memory_error_falls_back_on_every_rank(tmp_path, failure_phase):
    """A rank-local preparation OOM produces one group-wide fallback."""
    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _PREPARATION_OOM_WORKER_SRC]] * 2,
        timeout=180,
        GLOO_STORE_FILE=str(tmp_path / "preparation_oom_rendezvous"),
        FAILURE_PHASE=failure_phase,
        TORCH_DISTRIBUTED_DEBUG="DETAIL",
        # Lockstep: every rank prepares every runner.
        FLASHINFER_AUTOTUNE_SPLIT="0",
    )
    assert all(
        f"rank {rank}: fallback" in output for rank, output in enumerate(outputs)
    ), diagnostic


_CACHE_HIT_WORKER_SRC = r"""
import datetime, os
from pathlib import Path
import torch
import torch.distributed as dist
from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig, autotune, set_autotune_process_group
from flashinfer.autotune_cache import autotune_v2, autotune_v2_reload, ManagedAutotuneCache
from flashinfer.autotuner.autotuner import _ProfilingCandidates, _all_ranks_hit_cache

rank = int(os.environ["RANK"])
case = os.environ["CACHE_CASE"]
world_size = int(os.environ["WORLD_SIZE"])
root = Path(os.environ["CASE_ROOT"])
tactic_revision = 0
ranked_signature = None

class RunnerA(TunableRunner):
    def get_tactic_cache_key(self, inputs):
        if case == "ranked_partial_signature":
            return ranked_signature
        return (tactic_revision,) if case == "partial_tactic_coverage" else None
    def get_cache_key_extras(self, inputs):
        return (0 if case in ("concurrent_publish", "all_hit_stale_memory") else rank,)
    def get_valid_tactics(self, inputs, profile):
        return [0, 1]
    def forward(self, inputs, tactic=-1):
        return inputs[0]

class RunnerB(RunnerA):
    pass

config = TuningConfig()
inputs = [torch.zeros(8, 8)]
runners = [RunnerA(), RunnerB()]
op = "test::distributed_cache_hit"
tuner = AutoTuner.get()
tuner.clear_cache()
calls = []

def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
    calls.append((type(runner).__name__, tactic))
    elapsed = torch.tensor([1.0 if isinstance(runner, RunnerB) and tactic == 1 else 5.0])
    dist.all_reduce(elapsed)
    if case == "failed_profile":
        return float("inf")
    return elapsed.item() / world_size

AutoTuner._profile_single_kernel = profile
# CPU tests replace only CUDA measurement/capture queries; cache lookup,
# invalidation, publication, choose_one and distributed collectives are real.
torch.cuda.is_current_stream_capturing = lambda: False
dist.init_process_group("gloo", init_method="file://" + str(root / "rendezvous"),
                        rank=rank, world_size=world_size, timeout=datetime.timedelta(seconds=30))
try:
    context = (autotune(True) if case in ("partial_memory", "partial_file")
               else autotune_v2(cache_root=root / "cache"))
    with context:
        key = tuner._get_cache_key(op, runners[0], (inputs[0].shape,), config,
                                   runners[0].get_cache_key_extras(inputs))
        policy = tuner._profiling_policy(config)
        candidates = _ProfilingCandidates.from_runners(
            runners, inputs, race_default=tuner._in_v2_context
        )
        store = tuner._active_managed_store
        all_hit = case in ("all_hit", "all_hit_different_tactics", "all_hit_different_runners", "all_hit_stale_memory", "partial_tactic_coverage")
        if all_hit or (rank == 0 and case not in ("all_miss", "concurrent_publish")):
            if case == "partial_memory":
                tuner._winner_cache()[key] = (0, None)
                tuner._profiling_cache_candidates[(tuner._winner_cache_identity(), key)] = candidates
            elif case == "partial_file":
                tuner._file_configs[key.file_key] = ("RunnerA", 0)
                tuner._file_config_selections[key.file_key] = {"candidate_keys": candidates.file_keys}
            else:
                if case == "all_hit_different_runners" and rank == 1:
                    key = tuner._get_cache_key(op, runners[1], (inputs[0].shape,), config,
                                              runners[1].get_cache_key_extras(inputs))
                cached_tactic = rank if case == "all_hit_different_tactics" else 0
                store.publish(key.file_key, key.runner_class_name, cached_tactic, key_fields=key.key_fields,
                              profiling_policy=policy, candidate_keys=candidates.file_keys)
        if case == "partial_tactic_coverage" and rank == 0:
            # Only one rank rejects its cached comparison's tactic signature.
            tactic_revision = 1
        dist.barrier()
        if case == "all_hit_stale_memory":
            # The shared artifact is identical, but process-local memoized
            # winners may still differ before the final managed-cache reload.
            tuner._winner_cache()[key] = (rank % 2, None)
            tuner._profiling_cache_policies[(tuner._winner_cache_identity(), key)] = policy
            tuner._profiling_cache_candidates[(tuner._winner_cache_identity(), key)] = candidates
        search = tuner.search_cache
        first = True
        def ordered_search(*args, **kwargs):
            global first
            if not first:
                return search(*args, **kwargs)
            first = False
            if case != "concurrent_publish":
                result = search(*args, **kwargs)
                expected_hit = all_hit or (rank == 0 and case != "all_miss")
                if case == "partial_tactic_coverage":
                    expected_hit = rank != 0
                assert result[0] == expected_hit, (rank, case, result)
                return result
            if rank == 0:
                result = search(*args, **kwargs)
                assert not result[0]
                dist.barrier()
                return result
            dist.barrier()
            # Model another deployment publishing between the two lookups.
            writer = ManagedAutotuneCache(store.manifest, root=store.root)
            writer.publish(key.file_key, "RunnerA", 0, key_fields=key.key_fields,
                           profiling_policy=policy, candidate_keys=candidates.file_keys)
            result = search(*args, **kwargs)
            assert result[0]
            return result
        tuner.search_cache = ordered_search
        set_autotune_process_group(dist.group.WORLD)
        if case == "all_hit":
            # Persistent JSON lists and in-memory tuples describe the same
            # compound tactic. A bad value on one rank must still participate
            # in the reduce, and must not poison the following agreement.
            compound = (16, (32, 64), None) if rank == 0 else [16, [32, 64], None]
            assert _all_ranks_hit_cache(True, ("RunnerA", compound))
            for invalid in (object(), float("nan")):
                assert not _all_ranks_hit_cache(True, invalid if rank == 1 else 0)
            assert _all_ranks_hit_cache(True, ("RunnerA", 0))
        # A nested rank_tactics shortlist has its own process-local cache.
        ranked_key = tuner._get_cache_key("test::ranked", runners[0],
            (inputs[0].shape,), config, runners[0].get_cache_key_extras(inputs))
        # Shortlists are stored with the policy and the pool signature.
        ranked_identity = (policy, runners[0].get_tactic_cache_key(inputs))
        if rank == 0:
            tuner._ranked_cache()[ranked_key] = (ranked_identity, (1, 0))
        elif case in ("ranked_different_order", "ranked_all_hit", "ranked_partial_signature"):
            tuner._ranked_cache()[ranked_key] = (
                ranked_identity, (0, 1) if case == "ranked_different_order" else (1, 0))
        if case == "ranked_partial_signature" and rank == 0:
            # Only one rank's pool changed since its identical shortlist was stored.
            ranked_signature = ("rev", 1)
        ranked = tuner.rank_tactics("test::ranked", [runners[0]], config, inputs, k=2)
        ranked_signature = None
        expected_ranked = ([-1] if case == "failed_profile" else
                           [1, 0] if case == "ranked_all_hit" else [0, 1])
        assert ranked == expected_ranked
        assert bool(calls) == (case != "ranked_all_hit")
        calls.clear()
        expected = ("RunnerA", 0) if case == "all_hit" else (
            ("RunnerA", -1) if case == "failed_profile" else ("RunnerB", 1))
        chosen, tactic = tuner.choose_one(op, runners, config, inputs)
        assert (type(chosen).__name__, tactic) == expected
        assert bool(calls) == (case != "all_hit")
        count = len(calls)
        chosen, tactic = tuner.choose_one(op, runners, config, inputs)
        assert (type(chosen).__name__, tactic) == expected
        if case == "failed_profile":
            assert len(calls) == 2 * count, "failed profiling must remain retryable"
        else:
            assert len(calls) == count, "second call must reuse the coordinated winner"
        count = len(calls)
        set_autotune_process_group(None)
        tuner.search_cache = search
    dist.barrier()
    if store is not None:
        autotune_v2_reload()
    # Serving remains collective-free even if the caller has left the group set.
    set_autotune_process_group(dist.group.WORLD)
    original_reduce = dist.all_reduce
    def unexpected_reduce(*args, **kwargs):
        raise AssertionError("serving must not synchronize")
    dist.all_reduce = unexpected_reduce
    chosen, tactic = tuner.choose_one(op, runners, config, inputs)
    assert (type(chosen).__name__, tactic) == expected, "reload revived an old runner"
    assert len(calls) == count
    # Even warm distributed tuning cannot perform a host collective in capture.
    torch.cuda.is_current_stream_capturing = lambda: True
    with autotune(True):
        try:
            tuner.choose_one(op, runners, config, inputs)
        except RuntimeError as error:
            assert "CUDA Graph capture" in str(error)
        else:
            raise AssertionError("distributed tuning in capture must fail")
    dist.all_reduce = original_reduce
    print("cache agreement OK", rank, case, count, flush=True)
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


_REJECTED_CACHE_WORKER_SRC = r"""
import datetime, json, os
from pathlib import Path
import torch
import torch.distributed as dist
from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig, autotune, set_autotune_process_group
from flashinfer.autotune_cache import autotune_v2, autotune_v2_reload

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
case = os.environ["CACHE_CASE"]
root = Path(os.environ["CASE_ROOT"])

class Runner(TunableRunner):
    def get_valid_tactics(self, inputs, profile):
        return [0, 1]
    def forward(self, inputs, tactic=-1):
        return inputs[0]

torch.cuda.is_current_stream_capturing = lambda: False
tuner, runner, config, inputs = AutoTuner.get(), Runner(), TuningConfig(), [torch.zeros(1)]
op = "test::rejected_cache"
key = tuner._get_cache_key(op, runner, ((1,),), config)
calls = []
def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
    calls.append(tactic)
    elapsed = torch.tensor([float("inf")])
    dist.all_reduce(elapsed)
    return elapsed.item()
AutoTuner._profile_single_kernel = profile
dist.init_process_group("gloo", init_method="file://" + str(root / "rendezvous"),
    rank=rank, world_size=world, timeout=datetime.timedelta(seconds=30))
try:
    legacy = case == "rejected_legacy"
    managed = case != "rejected_shortlist_v1"
    if legacy and rank == 0:
        path = root / "legacy.json"
        path.write_text(json.dumps({key.file_key: ["Runner", 0]}))
        assert tuner.load_configs(str(path))
    context = autotune_v2(cache_root=root / "cache") if managed else autotune(True)
    with context:
        if not legacy:
            policy = tuner._profiling_policy(config)
            winner = rank % 2
            tuner._winner_cache()[key] = (winner, None)
            tuner._profiling_cache_policies[(tuner._winner_cache_identity(), key)] = policy
            tuner._ranked_cache()[key] = (
                (policy, runner.get_tactic_cache_key(inputs)), (winner, 1 - winner))
        dist.barrier()
        set_autotune_process_group(dist.group.WORLD)
        if legacy:
            assert tuner.choose_one(op, [runner], config, inputs)[1] == -1
        else:
            assert tuner.rank_tactics(op, [runner], config, inputs, k=2) == [-1]
        assert calls
        set_autotune_process_group(None)
    # Serving and finalization must not revive either rejected cache source.
    assert tuner.choose_one(op, [runner], config, inputs)[1] == -1
    if managed:
        dist.barrier()
        autotune_v2_reload()
        assert tuner.choose_one(op, [runner], config, inputs)[1] == -1
    if legacy:
        # Rejection belongs to this managed identity, not the global v1 file.
        with autotune_v2(mode="replay", cache_root=root / "other"):
            assert tuner.choose_one(op, [runner], config, inputs)[1] == (0 if rank == 0 else -1)
        with autotune_v2(mode="replay", cache_root=root / "cache"):
            assert tuner.choose_one(op, [runner], config, inputs)[1] == -1
    print("cache agreement OK", rank, case, flush=True)
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


_FINAL_SELECTION_WORKER_SRC = r"""
import datetime, os
from pathlib import Path
import torch
import torch.distributed as dist
from flashinfer.autotuner import AutoTuner, DynamicTensorSpec, TunableRunner, TuningConfig, autotune, set_autotune_process_group
from flashinfer.autotune_cache import autotune_v2, autotune_v2_reload
from flashinfer.utils import last_positive_power_of_2

rank = int(os.environ["RANK"])
case = os.environ["CACHE_CASE"]
single_runner = case.startswith("final_single_runner_")
different_valid_tactics = case == "final_single_runner_different_valid_tactics"
retire_and_retune = case == "final_rejected_no_borrow_and_retune"
failed_unlink = case == "final_cached_disagreement_managed_failed_unlink"
cached_disagreement = case.startswith("final_cached_disagreement")
managed = case.startswith("final_cached_disagreement_managed") or retire_and_retune
complete = single_runner or cached_disagreement or retire_and_retune
agreed = case in ("final_incomplete_agreement", "final_single_runner_agreement")
allow_rejected_bucket = False
root = Path(os.environ["CASE_ROOT"])

class RunnerA(TunableRunner):
    def get_valid_tactics(self, inputs, profile):
        return [0]
    def forward(self, inputs, tactic=-1):
        return inputs[0]

class RunnerB(RunnerA):
    def get_valid_tactics(self, inputs, profile):
        return [0, 1] if different_valid_tactics else super().get_valid_tactics(inputs, profile)
    def validate_tactic_for_profile(self, inputs, tactic, profile):
        return True
    def validate_tactic(self, inputs, tactic):
        if retire_and_retune:
            return allow_rejected_bucket or inputs[0].shape[0] == 4 or rank == 0
        return agreed or different_valid_tactics or rank == 0

profiled = []

def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
    profiled.append(runner)
    if isinstance(runner, RunnerB):
        best_tactic = 1 if different_valid_tactics and inputs[0].shape[0] == 8 else 0
        elapsed = torch.tensor(1.0 if tactic == best_tactic else 2.0)
    else:
        elapsed = torch.tensor(2.0 if complete else float("inf"))
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return elapsed.item()

AutoTuner._profile_single_kernel = profile
torch.cuda.is_current_stream_capturing = lambda: False
dist.init_process_group("gloo", init_method="file://" + str(root / "rendezvous"),
                        rank=rank, world_size=int(os.environ["WORLD_SIZE"]),
                        timeout=datetime.timedelta(seconds=30))
try:
    set_autotune_process_group(dist.group.WORLD)
    tuner = AutoTuner.get()
    winner = RunnerB()
    runners = [winner] if single_runner else [RunnerA(), winner]
    inputs = [torch.zeros(8, 8)]
    config = TuningConfig()
    expected_profiled = [runners[0], *runners] if managed else runners
    if different_valid_tactics:
        # Agree on each bucket's winner before selecting with rank-local inputs.
        inputs = [torch.zeros(4 if rank == 0 else 8, 8)]
        config = TuningConfig(
            dynamic_tensor_specs=(
                DynamicTensorSpec(
                    input_idx=(0,),
                    dim_idx=(0,),
                    gen_tuning_buckets=(4, 8),
                    map_to_tuning_buckets=last_positive_power_of_2,
                ),
            ),
        )
        expected_profiled = [winner] * 4
    if retire_and_retune:
        config = TuningConfig(
            dynamic_tensor_specs=(
                DynamicTensorSpec(
                    input_idx=(0,),
                    dim_idx=(0,),
                    gen_tuning_buckets=(4, 8),
                    map_to_tuning_buckets=last_positive_power_of_2,
                ),
            ),
        )
        expected_profiled = [runners[0], *runners] * 2
    expected = (winner, 0) if agreed else (runners[0], -1)
    selections = []
    def context():
        return autotune_v2(cache_root=root / "cache") if managed else autotune(True)
    with context():
        if failed_unlink:
            key = tuner._get_cache_key("test::final_selection", winner, ((8, 8),), config)
            stale_entry = tuner._active_managed_store._entry_path(key.file_key)
            unlink = Path.unlink
            def fail_for_stale_entry(path, *args, **kwargs):
                if path == stale_entry:
                    raise PermissionError("injected cache unlink failure")
                return unlink(path, *args, **kwargs)
            Path.unlink = fail_for_stale_entry
        repeats = (False,) if failed_unlink else (False, True)
        for repeat in repeats:
            profiled.clear()
            selections.append(tuner.choose_one("test::final_selection", runners, config, inputs))
            if retire_and_retune:
                # Bucket 4 hits after the first pass; only bucket 8 is retried.
                expected_calls = expected_profiled if not repeat else [runners[0], *runners]
            else:
                expected_calls = [] if repeat and complete and agreed else expected_profiled
            assert profiled == expected_calls
    assert selections == [expected] * len(repeats), (
        rank, case, [(type(runner).__name__, tactic) for runner, tactic in selections]
    )
    if complete:
        set_autotune_process_group(None)
        if managed:
            dist.barrier()
            if failed_unlink:
                assert stale_entry.is_file()
                assert tuner.choose_one("test::final_selection", runners, config, inputs) == expected
            autotune_v2_reload()
        serving = tuner.choose_one("test::final_selection", runners, config, inputs)
        assert serving == expected, (rank, case, type(serving[0]).__name__, serving[1])
        if retire_and_retune:
            small_serving = tuner.choose_one(
                "test::final_selection", runners, config, [torch.zeros(4, 8)]
            )
            assert small_serving == (winner, 0)
            allow_rejected_bucket = True
            set_autotune_process_group(dist.group.WORLD)
            with context():
                profiled.clear()
                assert tuner.choose_one(
                    "test::final_selection", runners, config, inputs
                ) == (winner, 0)
                assert profiled == [runners[0], *runners]
            set_autotune_process_group(None)
            dist.barrier()
            autotune_v2_reload()
            assert tuner.choose_one(
                "test::final_selection", runners, config, inputs
            ) == (winner, 0)
    print("cache agreement OK", rank, case, flush=True)
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


_BLOCKLISTED_RECORD_WORKER_SRC = r"""
import datetime, json, os
from pathlib import Path
import torch
import torch.distributed as dist
from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig, set_autotune_process_group
from flashinfer.autotune_cache import ManagedAutotuneCache, autotune_v2

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
case = os.environ["CACHE_CASE"]
root = Path(os.environ["CASE_ROOT"])
op = "test::blocklisted_record"
oom = case.startswith("blocklisted_record_oom")
prewarmed = case.endswith("_prewarmed_miss")

class Runner(TunableRunner):
    def get_valid_tactics(self, inputs, profile):
        return [0, 1, 2]
    def forward(self, inputs, tactic=-1):
        return inputs[0]

entry = None
on_disk_while_profiling = []

def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
    # The group retired the key before profiling; the record must still be there.
    on_disk_while_profiling.append(
        json.loads(entry.read_text())["tactic"] if entry.exists() else None)
    # Tactic 1 would win; the blocklist removes it, so tactic 2 does.
    elapsed = torch.tensor([{0: 5.0, 1: 1.0, 2: 3.0}.get(tactic, 10.0)])
    dist.all_reduce(elapsed)
    return elapsed.item() / world

prepare_inputs = AutoTuner._prepare_input_tensors

def prepare(self, *args, **kwargs):
    if oom and rank == 0:
        raise MemoryError("simulated input allocation failure")
    return prepare_inputs(self, *args, **kwargs)

AutoTuner._profile_single_kernel = profile
AutoTuner._prepare_input_tensors = prepare
torch.cuda.is_current_stream_capturing = lambda: False
torch.cuda.empty_cache = lambda: None
dist.init_process_group("gloo", init_method="file://" + str(root / "rendezvous"),
                        rank=rank, world_size=world, timeout=datetime.timedelta(seconds=30))
try:
    config = TuningConfig()
    inputs = [torch.zeros(8, 8)]
    runner = Runner()
    blocklist = root / "blocklist.json"
    if rank == 0:
        # No metadata section: the list applies in any environment.
        blocklist.write_text(json.dumps({"invalid_tactics": {op + "::Runner": [1]}}))
    dist.barrier()
    os.environ["FLASHINFER_TACTICS_BLOCKLIST"] = str(blocklist)
    tuner = AutoTuner.get()
    assert tuner._blocklist.is_blocked(op, "Runner", 1)
    with autotune_v2(cache_root=root / "cache"):
        store = tuner._active_managed_store
        key = tuner._get_cache_key(op, runner, (inputs[0].shape,), config,
                                   runner.get_cache_key_extras(inputs))
        entry = store._entry_path(key.file_key)
        if prewarmed:
            # Every rank remembers a miss before the record appears.
            assert store.lookup(key.file_key) is None
            dist.barrier()
        if rank == 0:
            # A complete record from a deployment without the blocklist (one
            # runner, so no candidate coverage is recorded). After a
            # remembered miss it comes from another store instance, as from
            # another process.
            writer = (ManagedAutotuneCache(store.manifest, root / "cache")
                      if prewarmed else store)
            writer.publish(key.file_key, "Runner", 1, key_fields=key.key_fields,
                           profiling_policy=tuner._profiling_policy(config))
        dist.barrier()
        set_autotune_process_group(dist.group.WORLD)
        _, tactic = tuner.choose_one(op, [runner], config, inputs)
        set_autotune_process_group(None)
        dist.barrier()
    # Every rank rejects the listed record or remembers a miss, so the group
    # retires the key before profiling. The record must survive that
    # retirement: only a successful retune replaces it.
    expected = -1 if oom else 2
    assert tactic == expected, (rank, case, tactic)
    if not oom:
        assert set(on_disk_while_profiling) == {1}, (rank, case, on_disk_while_profiling)
    assert json.loads(entry.read_text())["tactic"] == (1 if expected == -1 else 2)
    print("cache agreement OK", rank, case, flush=True)
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case",
    [
        "all_hit",
        "all_hit_different_tactics",
        "all_hit_different_runners",
        "all_hit_stale_memory",
        "ranked_different_order",
        "ranked_all_hit",
        "ranked_partial_signature",
        "all_miss",
        "partial_memory",
        "partial_file",
        "partial_managed",
        "partial_tactic_coverage",
        "concurrent_publish",
        "failed_profile",
        "final_incomplete_disagreement",
        "final_incomplete_agreement",
        "final_cached_disagreement",
        "final_cached_disagreement_managed",
        "final_cached_disagreement_managed_failed_unlink",
        "final_rejected_no_borrow_and_retune",
        "final_single_runner_disagreement",
        "final_single_runner_agreement",
        "final_single_runner_different_valid_tactics",
        "rejected_legacy",
        "rejected_shortlist_v1",
        "rejected_shortlist_managed",
        "blocklisted_record_oom",
        "blocklisted_record_retune",
        "blocklisted_record_oom_prewarmed_miss",
        "blocklisted_record_retune_prewarmed_miss",
    ],
)
@pytest.mark.parametrize("world_size", [2, 4])
def test_cache_hit_disagreement_reprofiles_together(tmp_path, case, world_size):
    """Group lookups converge despite partial, racing, or divergent caches."""
    if case.startswith("final_"):
        worker_src = _FINAL_SELECTION_WORKER_SRC
    elif case.startswith("rejected_"):
        worker_src = _REJECTED_CACHE_WORKER_SRC
    elif case.startswith("blocklisted_"):
        worker_src = _BLOCKLISTED_RECORD_WORKER_SRC
    else:
        worker_src = _CACHE_HIT_WORKER_SRC
    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", worker_src]] * world_size,
        timeout=120,
        CACHE_CASE=case,
        CASE_ROOT=str(tmp_path),
        TORCH_DISTRIBUTED_DEBUG="DETAIL",
        # These workers count lockstep profiling calls.
        FLASHINFER_AUTOTUNE_SPLIT="0",
    )
    assert all("cache agreement OK" in output for output in outputs), diagnostic


@pytest.mark.cpu_only
def test_split_deal_is_deterministic_balanced_and_sticky():
    """Each rank gets ``ceil(pairs / world)`` at most, the same in every
    process, and a tactic keeps its rank when the tactic list shrinks."""
    from flashinfer.autotuner.autotuner import _deal_tactics

    class Runner:
        pass

    tactics = [(tile, stages) for tile in (64, 128, 256) for stages in range(7)]
    for world in (2, 3, 4, 8):
        load = [0] * world
        owners = _deal_tactics(Runner(), tactics, load)
        assert owners == _deal_tactics(Runner(), tactics, [0] * world)
        assert sorted(load) == sorted(owners.count(r) for r in range(world))
        assert max(load) == -(-len(tactics) // world)
        # A second runner fills the remaining capacity of the shape.
        _deal_tactics(Runner(), tactics[:5], load)
        assert max(load) == -(-(len(tactics) + 5) // world)
        # A subset (another shape) keeps most tactics on their rank.
        subset = tactics[::2]
        kept = _deal_tactics(Runner(), subset, [0] * world)
        same = sum(o == owners[2 * i] for i, o in enumerate(kept))
        assert same >= len(subset) // 2, (world, same)


_SPLIT_WORKER_SRC = r"""
import datetime, os, sys, tempfile
import torch
import torch.distributed as dist
from flashinfer.autotune_cache import autotune_v2
from flashinfer.autotuner import (AutoTuner, TunableRunner, TuningConfig, autotune,
                                  get_autotune_process_group, set_autotune_process_group)
from flashinfer.autotuner.autotuner import _TuningGroupError

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
dist.init_process_group("gloo", init_method="file://" + os.environ["STORE"],
                        rank=rank, world_size=world, timeout=datetime.timedelta(seconds=30))
torch.cuda.is_current_stream_capturing = lambda: False
case = ""
calls = []  # (runner, tactic, reduced over the tune group)
# B0 is the fastest pair; A1 and B4 tie at 4.0.
TIMES = {**{("A", t): 3.0 + t for t in range(6)}, **{("B", t): 2.0 + t / 2 for t in range(6)}}
PAIRS = sorted(TIMES)
# The 8 fastest (the default finalists), in enumeration order.
TOP8 = [("A", 0), ("A", 1)] + [("B", t) for t in range(6)]

def identity(tactic):
    return tactic[0] if isinstance(tactic, tuple) else tactic

class A(TunableRunner):
    def get_valid_tactics(self, inputs, profile):
        if case == "opaque":  # process-local descriptors, as cuBLASLt's
            return [(t, os.getpid()) for t in range(6)]
        return [0] if case == "mismatch" and rank == 1 else list(range(6))
    def get_tactic_identity(self, inputs, tactic):
        return identity(tactic)
    def precompile_tactics(self, inputs, tactics, profile, **kwargs):
        # Preparing another rank's finalists runs out of memory.
        if (case == "prep_oom" and rank == world - 1
                and sys._getframe(1).f_code.co_name == "_merge_split_times"):
            raise MemoryError("simulated preparation OOM")
        return False
    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        return inputs[0]

class B(A):
    pass

def profile(self, runner, inputs, tactic, config, **kwargs):
    # Mirrors _profile_single_kernel: a failure still joins the reduce.
    pair = (type(runner).__name__, identity(tactic))
    reduced = get_autotune_process_group() is not None
    calls.append((*pair, reduced))
    fail = (case == "failure" and pair == ("A", 3)) or (
        case == "failure" and pair == ("B", 0) and rank == world - 1) or (
        # Only B0 times, and only on its owner: re-timing fails on one rank.
        case == "lone" and (pair != ("B", 0) or (reduced and rank == world - 1)))
    local = float("inf") if fail else TIMES.get(pair, 1.0)  # ("A", -1): v2's default
    if case == "bias" and pair == ("B", 0) and not reduced:
        local += 0.6  # this pair's owner measures it slow
    if case == "v2" and pair == ("A", -1) and not reduced:
        local += 9.0
    if reduced:
        t = torch.tensor([local], dtype=torch.float64)
        dist.all_reduce(t, group=get_autotune_process_group())
        local = t.item() / get_autotune_process_group().size()
    if fail:
        raise RuntimeError("simulated tactic failure")
    return local

AutoTuner._profile_single_kernel = profile
singles = [dist.new_group([r], backend="gloo") for r in range(world)]

def tune(config=TuningConfig(), warm=True, context=None, **group_kwargs):
    group = group_kwargs.pop("group", dist.group.WORLD)
    AutoTuner._instance = AutoTuner()
    calls.clear()
    set_autotune_process_group(group, **group_kwargs)
    runners = [A(), B()]
    try:
        with context or autotune(True):
            runner, tactic = AutoTuner.get().choose_one("test::split", runners, config, [torch.zeros(8, 8)])
            count = len(calls)
            if warm:
                assert AutoTuner.get().choose_one("test::split", runners, config, [torch.zeros(8, 8)]) == (runner, tactic)
                assert len(calls) == count, "a warm hit profiled again"
    finally:
        set_autotune_process_group(None)
    winners = [None] * world
    dist.all_gather_object(winners, (type(runner).__name__, identity(tactic)))
    assert len(set(winners)) == 1, winners
    return winners[0]

def check_split(finalists):
    local = [(r, t) for r, t, reduced in calls if not reduced]
    everyone = [None] * world
    dist.all_gather_object(everyone, local)
    timed = [p for share in everyone for p in share]
    assert sorted(timed) == PAIRS, timed  # every pair once, on one rank
    assert max(map(len, everyone)) == -(-len(PAIRS) // world), everyone
    reduced = [(r, t) for r, t, red in calls if red]
    assert reduced == finalists, reduced  # re-timed on every rank, in order

try:
    for case in ("default", "lockstep", "lockstep_env", "config", "single", "no_group",
                 "bias", "failure", "mismatch", "lone", "opaque", "plan", "factorized",
                 "prep_oom", "v2"):
        os.environ.pop("FLASHINFER_AUTOTUNE_SPLIT", None)
        if case == "default":
            assert tune() == ("B", 0)
            check_split(TOP8)
            # The audit record compares the re-timed finalists only.
            (record,) = AutoTuner.get()._profiling_cache_selections.values()
            assert record["candidates"] == len(TOP8), record
        elif case in ("lockstep", "lockstep_env", "config", "single"):
            kwargs = {"lockstep": {"split": False}, "config": {"config": TuningConfig(split_profiling=False)},
                      "single": {"group": singles[rank]}}.get(case, {})
            if case == "lockstep_env":
                os.environ["FLASHINFER_AUTOTUNE_SPLIT"] = "0"
            assert tune(**kwargs) == ("B", 0)
            assert calls == [(*p, True) for p in PAIRS], calls  # exactly lockstep
        elif case == "no_group":
            AutoTuner._instance = AutoTuner()
            calls.clear()
            with autotune(True):
                _, tactic = AutoTuner.get().choose_one("test::split", [A(), B()], TuningConfig(), [torch.zeros(8, 8)])
            assert tactic == 0 and calls == [(*p, False) for p in PAIRS], calls
        elif case == "bias":
            # One finalist keeps the merged argmin; more re-time it on every rank.
            assert tune(split_finalists=1) == ("B", 1)
            check_split([("B", 1)])
            assert tune() == ("B", 0)
            check_split(TOP8)
        elif case == "failure":
            # A3 fails where it is timed; B0 fails on the last rank only.
            assert tune() == ("B", 1)
        elif case == "mismatch":
            try:
                tune()
            except _TuningGroupError:
                assert not calls
            else:
                raise AssertionError("mismatched candidates must fail on every rank")
        elif case == "factorized":
            # An op factorized MoE search covers stays in lockstep (these
            # tactics have no factorization, so the search times them all);
            # under exhaustive search it splits.
            A.get_factorized_tactic_space = lambda self, inputs: None
            try:
                for strategy in ("factorized", "exhaustive"):
                    os.environ["FLASHINFER_MOE_SEARCH_STRATEGY"] = strategy
                    assert tune() == ("B", 0)
                    if strategy == "factorized":
                        assert calls == [(*p, True) for p in PAIRS], calls
                    else:
                        check_split(TOP8)
            finally:
                del A.get_factorized_tactic_space
                os.environ.pop("FLASHINFER_MOE_SEARCH_STRATEGY")
        elif case in ("lone", "prep_oom"):
            # No finalist survives, or one rank cannot prepare: every rank
            # takes the fallback together.
            assert tune(warm=False) == ("A", -1)
        elif case == "opaque":
            # Each agreed candidate still has exactly one owner.
            assert tune() == ("B", 0)
            check_split(TOP8)
        elif case == "v2":
            # The raced default's owner measures it slow, so it misses the one
            # finalist slot, but it is always re-timed and wins on the group.
            with tempfile.TemporaryDirectory() as root:
                assert tune(warm=False, context=autotune_v2(cache_root=root),
                            split_finalists=1) == ("A", -1)
        elif case == "plan":
            for kwargs in ({"split": rank != 0}, {"split_finalists": 1 + (rank == 0)}):
                try:
                    tune(**kwargs)
                except _TuningGroupError:
                    assert not calls
                else:
                    raise AssertionError("mismatched split settings must fail on every rank")
        dist.barrier()
        print("OK", rank, case, flush=True)
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_split_profiling_agrees_and_opts_out(tmp_path, world_size):
    """Split mode (the default) times each pair on one rank and agrees on the
    winner; ``split=False``, ``FLASHINFER_AUTOTUNE_SPLIT=0``,
    ``TuningConfig.split_profiling=False`` and one-rank groups stay lockstep.
    Process-local descriptors are dealt by identity; mismatched split settings
    fail the plan; ops factorized MoE search covers stay lockstep; a finalist
    that fails everywhere or an OOM preparing one falls back on every rank."""
    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _SPLIT_WORKER_SRC]] * world_size,
        timeout=120,
        STORE=str(tmp_path / "rendezvous"),
        # The defaults, whatever the caller's environment sets.
        FLASHINFER_AUTOTUNE_SPLIT="1",
        FLASHINFER_AUTOTUNE_SPLIT_FINALISTS="8",
    )
    for rank, output in enumerate(outputs):
        assert f"OK {rank} prep_oom" in output, diagnostic
