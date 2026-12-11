"""A failed lazy (first-use) preparation drops only the programs it added."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.compile_plan import ProgramKey
from b12x._lib.program_cache import (
    discard_added_programs,
    program_cache,
    program_cache_snapshot,
    register_program_cache,
)


class _Program:
    """A fake compiled program: the cache sees it through ``__b12x_programs__``."""

    def __init__(self, name):
        self.__b12x_programs__ = (ProgramKey("cute", f"fake-{name}", name),)


def test_discard_removes_only_entries_added_after_the_snapshot():
    @program_cache
    def compile_fake(name):
        if name == "boom":
            raise RuntimeError("compiler failed half-way")
        return _Program(name)

    mapping, mirror = {}, {}
    register_program_cache(mapping, mirrors=(mirror,))
    old = compile_fake("old")  # used before the failing preparation
    mapping["old"] = old
    snapshot = program_cache_snapshot()

    new = compile_fake("new")  # the failing preparation compiles one program ...
    live = compile_fake("live")  # ... and one that a live plan also uses
    mapping["new"], mirror["new"] = new, "derived"
    with pytest.raises(RuntimeError):
        compile_fake("boom")  # ... then fails
    other = compile_fake("other")  # another job compiles meanwhile
    owned = new.__b12x_programs__ + live.__b12x_programs__

    removed = discard_added_programs(snapshot, owned, keep=live.__b12x_programs__)
    assert removed == 2  # "new" in the memo and in the mapping cache
    assert compile_fake("old") is old  # entries from before survive
    assert compile_fake("live") is live  # programs of live plans survive
    assert compile_fake("other") is other  # another job's program survives
    assert compile_fake("new") is not new  # the added program was dropped
    assert mapping == {"old": old} and "new" not in mirror
    # A cache created after the snapshot counts as all-new.
    later = program_cache(lambda name: _Program(name))
    stale = later("late")
    discard_added_programs(snapshot, stale.__b12x_programs__)
    assert later("late") is not stale


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_failed_first_use_preparation_keeps_earlier_programs_and_graphs():
    """A first-use preparation that fails after compiling leaves the cache as it
    was (plus live plans); a graph captured earlier still replays, and the same
    plan prepares and runs afterwards."""
    from b12x.gemm import blockscaled
    from b12x.preparation import PreparedCall, prepare_default
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    generator = torch.Generator().manual_seed(17)

    def weight(n, k):
        seeds = torch.randint(0, 65536, (n, k // 8), generator=generator)
        scales = (torch.randn(n, k // 128, generator=generator) * 0.02).to(
            torch.float8_e4m3fn
        )
        return blockscaled.pack_weight(
            seeds.to(torch.uint16).to(device).view(torch.uint8),
            scales.to(device),
            recipe="prq2",
        )

    def plan_for(x, w):
        return blockscaled.plan(
            blockscaled.query_from_call(x, w, activation_mode="a16")
        )

    x_a = torch.randn(8, 512, device=device).bfloat16()
    w_a = weight(256, 512)
    plan_a = plan_for(x_a, w_a)
    expected_a = blockscaled.mm(x_a, w_a, plan=plan_a)  # first use: prepared lazily
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = blockscaled.mm(x_a, w_a, plan=plan_a)

    x_b = torch.randn(8, 1024, device=device).bfloat16()
    w_b = weight(384, 1024)
    plan_b = plan_for(x_b, w_b)
    snapshot = program_cache_snapshot()

    def failing_call(state):
        raise RuntimeError("preparation failed after compilation")

    with pytest.raises(RuntimeError, match="after compilation"):
        prepare_default(plan_b.request(name="fails", prepare_call=failing_call))
    after = program_cache_snapshot()
    a_programs = set(plan_a.prepared.programs)
    from b12x._lib.compile_plan import program_keys

    left = set()
    for entries, keys in after.values():
        known = snapshot.get(id(entries))
        before = known[1] if known is not None and known[0] is entries else set()
        for key in keys - before:
            left |= set(program_keys(entries[key])) - a_programs
    # Everything the failed job compiled is gone (live plan A keeps its own).
    assert not left, left

    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, expected_a)
    plan_b = plan_for(x_b, w_b)
    prepare_default(
        plan_b.request(name="ok", prepare_call=lambda s: PreparedCall(run=lambda: None))
    )
    out_b = blockscaled.mm(x_b, w_b, plan=plan_b)
    assert torch.isfinite(out_b.float()).all()
