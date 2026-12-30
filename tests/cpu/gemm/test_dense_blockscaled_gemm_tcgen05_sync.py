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

"""TMEM accumulator hand-offs of the CuTe DSL dense block-scaled GEMMs
(flashinfer/gemm/kernels/dense_blockscaled_gemm_sm100.py and
dense_blockscaled_gemm_sm107.py, runners of ``mm_mxfp8(backend="cute-dsl")``),
checked in their generated PTX.

The MMA warp and the epilogue warps pass the TMEM accumulator back and forth
through mbarriers. The PTX ISA's tcgen05 memory consistency model (canonical
synchronization patterns, non-pipelined instructions in different threads)
orders a tcgen05.ld before another thread's tcgen05.mma only through
``tcgen05.wait::ld`` and ``tcgen05.fence::before_thread_sync`` ahead of the
releasing arrive, and ``tcgen05.fence::after_thread_sync`` after the waiting
thread's mbarrier wait; the same holds for a tcgen05.mma (published by
tcgen05.commit) before the epilogue's tcgen05.ld. These are memory-model
orderings: the kernels return the same results with or without them, so a
numerical test cannot tell them apart. The test compiles the kernels on the
host (no GPU needed) and inspects the PTX.
"""

import re

import pytest

pytestmark = pytest.mark.cpu_only

_SF_VEC_SIZE = 32  # MXFP8

# (kernel, gpu arch, tactic). SM107 tactics are (mma_tiler_mn,
# cluster_shape_mn, swap_ab, mma_inst_shape_m); an instruction M of 256 is the
# 2-CTA MMA. SM100 tactics are (mma_tiler_mn, cluster_shape_mn, swap_ab); a
# tile N of 256 is the single-buffered accumulator released early in the
# epilogue.
_CASES = [
    ("sm107", "sm_107a", ((128, 64), (1, 1), False, 128)),
    ("sm107", "sm_107a", ((256, 64), (4, 1), True, 256)),
    ("sm100", "sm_100a", ((128, 128), (1, 1), False)),
    ("sm100", "sm_100a", ((256, 256), (2, 1), False)),
]


def _make_kernel(kernel, tactic):
    if kernel == "sm107":
        from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm107 import (
            Sm107BlockScaledPersistentDenseGemmKernel,
        )

        (tile_m, tile_n), cluster, _, inst_m = tactic
        # The mm_mxfp8 SM107 runner's construction (instruction K 64, tile K 128).
        return Sm107BlockScaledPersistentDenseGemmKernel(
            _SF_VEC_SIZE, (inst_m, tile_n, 64), (tile_m, tile_n, 128), cluster
        )
    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100 import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )

    tile, cluster, _ = tactic
    return Sm100BlockScaledPersistentDenseGemmKernel(_SF_VEC_SIZE, tile, cluster)


@pytest.fixture(
    scope="module", params=_CASES, ids=lambda c: f"{c[0]}-{c[2][0]}-{c[2][1]}"
)
def ptx(request, tmp_path_factory) -> list[str]:
    from flashinfer.cute_dsl.availability import (
        is_cute_dsl_available,
        is_rubin_cute_dsl_available,
    )

    kernel, arch, tactic = request.param
    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")
    if kernel == "sm107" and not is_rubin_cute_dsl_available():
        pytest.skip("The SM107 kernel needs nvidia-cutlass-dsl >= 4.8.")
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    gemm = _make_kernel(kernel, tactic)
    swap_ab = tactic[2]
    cluster_size = tactic[1][0] * tactic[1][1]
    # The operands _make_blockscaled_gemm_compile_fn passes: symbolic m / n / k,
    # so the PTX is the one the runtime JIT build produces for this tactic.
    sym_m, sym_k, sym_n = cute.sym_int(), cute.sym_int(), cute.sym_int()
    fp8 = cutlass.Float8E4M3FN
    a = cute.runtime.make_fake_compact_tensor(
        fp8, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16
    )
    b = cute.runtime.make_fake_compact_tensor(
        fp8, (sym_n, sym_k), stride_order=(1, 0), assumed_align=16
    )
    c_shape, c_order = ((sym_n, sym_m), (0, 1)) if swap_ab else ((sym_m, sym_n), (1, 0))
    c = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, c_shape, stride_order=c_order, assumed_align=16
    )
    a_sf = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
    b_sf = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
    alpha = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (1,), assumed_align=4
    )
    dump_dir = tmp_path_factory.mktemp(f"{kernel}_{arch}")
    compiled = cute.compile(
        gemm.wrapper,
        a,
        b,
        c,
        4,  # sf_m, sf_n, sf_k: runtime values, any compiles the same code
        4,
        40,
        1,  # batch
        a_sf,
        b_sf,
        alpha,
        148 // cluster_size,  # max_active_clusters
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        swap_ab,
        options=f"--opt-level 2 --enable-tvm-ffi --gpu-arch {arch} "
        f"--keep-ptx --dump-dir {dump_dir}",
    )
    assert compiled.__ptx__ is not None
    # Instruction lines only, in program text order.
    return [
        line.strip()
        for line in compiled.__ptx__.splitlines()
        if line.strip() and not line.strip().startswith("//")
    ]


_PRED = r"(@!?%\w+\s+)?"
_LD = r"tcgen05\.ld\."
_MMA_OR_CP = r"tcgen05\.(mma|cp)\."
_TMA_LOAD = r"cp\.async\.bulk\.tensor\."
_WAIT = r"mbarrier\.try_wait\."
_HAND_OFF = r"(mbarrier\.arrive\.|tcgen05\.dealloc\.)"
# Matched with re.match, not _is: a predicated one may be skipped, so it orders nothing.
_WAIT_LD = r"tcgen05\.wait::ld\b"
_FENCE_BEFORE = r"tcgen05\.fence::before_thread_sync;"
_FENCE_AFTER = r"tcgen05\.fence::after_thread_sync;"


def _is(pattern, line):
    return re.match(_PRED + pattern, line) is not None


def _find(lines, pattern, start=0, stop=None):
    stop = len(lines) if stop is None else stop
    return [i for i in range(start, stop) if _is(pattern, lines[i])]


def _successors(lines):
    """Control-flow successors of every instruction. Only branches to PTX
    labels are followed; the spin loops inside inline-asm blocks (local labels)
    fall through."""
    labels = {}
    for i, line in enumerate(lines):
        m = re.match(r"(\$L__\w+):$", line)
        if m:
            labels[m.group(1)] = i
    succ = []
    for i, line in enumerate(lines):
        branch = re.match(_PRED + r"bra(?:\.uni)?\s+(\$L__\w+);", line)
        if branch:
            nxt = [labels[branch.group(2)]] + ([i + 1] if branch.group(1) else [])
        elif re.match(r"(ret|exit|trap);", line):
            nxt = []
        else:
            nxt = [i + 1]
        succ.append([j for j in nxt if j < len(lines)])
    return succ


def _paths_violating(lines, starts, step):
    """Walks every control-flow path from starts; step(line, state) returns the
    next state, "ok" to end the path, or "bad" to report the line."""
    succ = _successors(lines)
    worklist = [(i, 0) for i in starts]
    seen, bad = set(worklist), set()
    while worklist:
        i, state = worklist.pop()
        state = step(lines[i], state)
        if state == "bad":
            bad.add(lines[i])
            continue
        if state == "ok":
            continue
        for j in succ[i]:
            if (j, state) not in seen:
                seen.add((j, state))
                worklist.append((j, state))
    return sorted(bad)


def test_epilogue_tmem_loads_follow_a_fenced_wait(ptx):
    # The epilogue reads the accumulator the MMA warp's tcgen05.commit
    # published through the accumulator-full mbarrier: on every path from an
    # mbarrier wait to a tcgen05.ld, tcgen05.fence::after_thread_sync comes
    # after the wait.
    def step(line, state):
        if re.match(_FENCE_AFTER, line):
            return "ok"
        if _is(_LD, line):
            return "bad"
        return state

    assert _find(ptx, _LD)
    assert _paths_violating(ptx, _find(ptx, _WAIT), step) == []


def test_epilogue_waits_and_fences_its_loads_before_the_hand_off(ptx):
    # On every path from a tcgen05.ld to the next TMEM hand-off -- the arrive
    # that returns the accumulator stage to the MMA warp, the 2-CTA rendezvous
    # before the dealloc, or the dealloc itself -- the thread executes
    # tcgen05.wait::ld and then tcgen05.fence::before_thread_sync.
    def step(line, state):
        if _is(_LD, line):
            return 0
        if re.match(_WAIT_LD, line):
            return 1
        if state == 1 and re.match(_FENCE_BEFORE, line):
            return "ok"
        if _is(_HAND_OFF, line):
            return "bad"
        return state

    loads = _find(ptx, _LD)
    assert loads
    assert _paths_violating(ptx, loads, step) == []


def test_mma_follows_a_fenced_accumulator_wait(ptx):
    # The MMA warp waits for the epilogue to release an accumulator stage and
    # then overwrites it with tcgen05.mma: tcgen05.fence::after_thread_sync
    # follows that wait, before the warp's first tcgen05.cp / tcgen05.mma.
    # The MMA warp's code starts after the producer warp's last TMA load.
    first = min(_find(ptx, _MMA_OR_CP))
    start = max(_find(ptx, _TMA_LOAD, 0, first))
    waits = _find(ptx, _WAIT, start, first)
    assert waits, "no mbarrier wait before the first tcgen05.mma / tcgen05.cp"
    assert any(re.match(_FENCE_AFTER, line) for line in ptx[waits[0] : first])


if __name__ == "__main__":
    pytest.main([__file__])
