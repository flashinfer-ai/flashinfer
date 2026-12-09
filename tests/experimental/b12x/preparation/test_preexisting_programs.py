"""A preparation leaves loaded the programs it found loaded when it started.

A kernel launched outside any plan is owned by no plan and retained by no one,
yet a CUDA graph captured earlier may still replay it. Evicting it lets the
collector unload its CUDA library and the next replay launches a dead function
(#9670).
"""

import os
import subprocess
import sys

import pytest

from b12x._lib import compile_plan, program_cache
from b12x._lib.compile_plan import CompiledCuTeProgram, ProgramKey
from b12x.preparation import PreparedCall
from ..conftest import require_b12x
from .test_defaults import contract
from .test_session import _deterministic_timer, declaration, request, session


def _process_cached_program(monkeypatch):
    """A process-cached program outside any plan, the only owner of its executable."""
    key = ProgramKey("cute", "9" * 64, "outside_any_plan")
    built = []

    @program_cache.program_cache
    def factory():
        built.append(CompiledCuTeProgram(lambda: None, key))
        return built[-1]

    monkeypatch.setattr(program_cache, "_CACHES", {factory})
    monkeypatch.setattr(program_cache, "_MAPPING_CACHES", [])
    monkeypatch.setattr(compile_plan, "_NATIVE_JITS", set())
    return factory, built


# Issue #9670, expected behavior: "a first-use preparation leaves alone the
# programs that were already loaded when it started."
def test_completed_preparation_leaves_programs_loaded_before_it(tmp_path, monkeypatch):
    factory, built = _process_cached_program(monkeypatch)
    loaded = factory()
    with session(tmp_path, autotune=False, compile_workers=0) as engine:
        engine.prepare((request(name="first_use"),))
        assert factory() is loaded
    assert built == [loaded]


# Issue #9670, expected behavior, on the path where the preparation fails and
# reclaims programs instead of completing.
def test_failed_preparation_leaves_programs_loaded_before_it(tmp_path, monkeypatch):
    factory, built = _process_cached_program(monkeypatch)
    loaded = factory()

    def fail(state):
        raise RuntimeError("prepare call failed")

    failing = declaration().request(name="failing", prepare_call=fail)
    with session(tmp_path, autotune=False, compile_workers=0) as engine:
        with pytest.raises(RuntimeError, match="prepare call failed"):
            engine.prepare((failing,))
        assert factory() is loaded
    assert built == [loaded]


# Issue #9670, expected behavior, on the path where the caller closes a job
# before it completes.
def test_cancelled_preparation_leaves_programs_loaded_before_it(tmp_path, monkeypatch):
    factory, built = _process_cached_program(monkeypatch)
    loaded = factory()
    with session(tmp_path, autotune=False, compile_workers=0) as engine:
        job = engine.begin((request(name="cancelled"),))
        job.close()
        assert factory() is loaded
    assert built == [loaded]


# reclaim_device_memory sets the stack to "the larger of that limit and the
# retained kernels' largest local size"; with #9670, the programs a
# preparation leaves loaded are among the kernels that stay launchable.
def test_stack_reclaim_counts_programs_loaded_before_the_preparation(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    factory, _ = _process_cached_program(monkeypatch)
    (program,) = compile_plan.program_keys(factory())
    reclaimed = []
    monkeypatch.setattr(
        program_cache,
        "reclaim_device_memory",
        lambda keep, *, stack_limit: reclaimed.append(frozenset(keep)),
    )

    def benchmark(state):
        return PreparedCall(run=lambda: state.value, produce=lambda: None)

    with session(tmp_path) as engine:
        result = engine.prepare(
            (request(name="raced", tuning=contract(), benchmark=benchmark),)
        )
        assert result.benchmarked_candidates == 3
    assert len(reclaimed) == 1
    assert program in reclaimed[0]


# Issue #9670: the fix narrows what a preparation evicts to what it loaded
# itself; programs it loaded and nothing retains are still reclaimed.
def test_preparation_still_evicts_unretained_programs_it_loaded(tmp_path, monkeypatch):
    factory, built = _process_cached_program(monkeypatch)

    def load_then_run(state):
        factory()
        return PreparedCall(run=lambda: None)

    loading = declaration().request(name="loading", prepare_call=load_then_run)
    with session(tmp_path, autotune=False, compile_workers=0) as engine:
        engine.prepare((loading,))
        assert len(built) == 1
        factory()
        assert len(built) == 2


_GRAPH_REPLAY = r"""
import gc
import sys

import cutlass
import cutlass.cute as cute
import torch

from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.gemm.blockscaled import _reduce
from b12x.norm import hyperconnection as hc
from b12x.norm.hyperconnection import _impl
from b12x.preparation import FrozenMapping, PreparedCall, prepare_default

device = torch.device("cuda", int(sys.argv[1]))
slices, rows = 2, 4
# Replaying an unloaded function is undefined: it may still run while its code
# stays mapped. Several distinct kernels make a missed failure unlikely.
widths = [256 * (i + 1) for i in range(8)]
partials = {n: torch.randn((slices, rows, n), device=device, dtype=torch.float32) for n in widths}
outputs = {n: torch.empty((rows, n), device=device, dtype=torch.bfloat16) for n in widths}
expected = {n: partials[n].sum(0).to(torch.bfloat16) for n in widths}


def launch(reduce, n):
    reduce(
        make_ptr(cutlass.Float32, partials[n].data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, outputs[n].data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        rows,
        current_cuda_stream(),
    )


# Compiled and warmed outside any plan; once captured, only their process
# cache owns them.
reduces = {n: _reduce.compile_reduce(n, slices, device.index) for n in widths}
for n in widths:
    launch(reduces[n], n)
torch.cuda.synchronize(device)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    for n in widths:
        launch(reduces[n], n)
torch.cuda.synchronize(device)
del reduces

# A first-use preparation of an unrelated operation, as a serving engine
# meets a new shape after capture.
source = torch.randn((1, 12), device=device, dtype=torch.bfloat16)
swiglu = torch.empty((1, 6), device=device, dtype=torch.bfloat16)
declaration = hc.plan(
    hc.Caps(device=device, max_tokens=1, hidden_size=6),
    invocation=FrozenMapping({"operation": "swiglu", "limit": 2.0}),
)
prepare_default(
    declaration.request(
        name="first_use",
        prepare_call=lambda state: PreparedCall(
            run=lambda: _impl.run_swiglu_impl(source, limit=2.0, out=swiglu, plan=state)
        ),
    )
)
gc.collect()

for n in widths:
    outputs[n].fill_(float("nan"))
graph.replay()
torch.cuda.synchronize(device)
for n in widths:
    torch.testing.assert_close(outputs[n], expected[n], rtol=0, atol=0)
"""


# Issue #9670: a graph captured before a first-use preparation replays a
# kernel launched outside any plan. CONTRIBUTING/AGENTS: for CUDA graphs,
# "an eager run alone does not prove captured buffers remain valid", so the
# graph is replayed after the preparation. A dead function segfaults, hence
# the child process.
def test_graph_replays_a_kernel_outside_any_plan_after_first_use_preparation():
    device = require_b12x()
    result = subprocess.run(
        [sys.executable, "-c", _GRAPH_REPLAY, str(device.index or 0)],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-4000:]
