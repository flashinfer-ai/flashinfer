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

"""TMEM accumulator hand-offs of the SM103 dense, bmm_fp8, and SM100 split-K
block-scaled CuTe DSL GEMMs (issue #10709), checked in their generated PTX.

Follow-up to #10635. The MMA warp and epilogue warps pass the TMEM accumulator
through mbarriers; under the PTX ISA tcgen05 memory consistency model, every
cross-thread hand-off requires ``tcgen05.wait::ld`` +
``tcgen05.fence::before_thread_sync`` ahead of the releasing arrive/dealloc,
and ``tcgen05.fence::after_thread_sync`` after the waiting thread's mbarrier
wait. Compiles the kernels on the host (no GPU needed) and verifies every
control-flow path in the generated PTX.
"""

import re

import pytest

pytestmark = pytest.mark.cpu_only

_CASES = [
    ("sm103", "sm_103a", ((128, 128), (1, 1), False, True)),
    ("sm103", "sm_103a", ((256, 128), (2, 1), False, True)),
    ("sm103", "sm_103a", ((128, 256), (1, 1), False, False)),
    ("sm100_splitk", "sm_100a", ((128, 16), 2, True)),
    ("bmm_fp8_sm100", "sm_100a", ((128, 128), (1, 1), False, True)),
    ("bmm_fp8_sm100", "sm_100a", ((128, 128), (1, 1), False, False)),
    (
        "bmm_fp8_sm107",
        "sm_107a",
        ((128, 128, 128), (128, 128, 64), (1, 1), False, True),
    ),
]


def _compile_ptx(kernel: str, arch: str, tactic: tuple, dump_dir) -> list[str]:
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    opts = (
        f"--opt-level 2 --enable-tvm-ffi --gpu-arch {arch} "
        f"--keep-ptx --dump-dir {dump_dir}"
    )

    if kernel == "sm103":
        from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm103 import (
            Sm103BlockScaledPersistentDenseGemmKernel,
        )

        tile, cluster, swap_ab, use_tma_store = tactic
        gemm = Sm103BlockScaledPersistentDenseGemmKernel(
            16, tile, cluster, use_tma_store, False
        )
        sym_m, sym_k, sym_n = (
            cute.sym_int(),
            cute.sym_int(divisibility=32),
            cute.sym_int(),
        )
        fp4 = cutlass.Float4E2M1FN
        a = cute.runtime.make_fake_compact_tensor(
            fp4, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16
        )
        b = cute.runtime.make_fake_compact_tensor(
            fp4, (sym_n, sym_k), stride_order=(1, 0), assumed_align=16
        )
        c = cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (sym_m, sym_n), stride_order=(1, 0), assumed_align=16
        )
        a_sf = make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, 16)
        b_sf = make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, 16)
        alpha = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (1,), assumed_align=4
        )
        cluster_size = cluster[0] * cluster[1]
        compiled = cute.compile(
            gemm.wrapper,
            a,
            b,
            c,
            4,
            4,
            40,
            1,
            a_sf,
            b_sf,
            alpha,
            148 // cluster_size,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            swap_ab,
            options=opts,
        )
    elif kernel == "sm100_splitk":
        from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100_splitk import (
            Sm100BlockScaledSplitKGemmKernel,
        )

        tile, slices, swap_ab = tactic
        gemm = Sm100BlockScaledSplitKGemmKernel(32, tile, slices, False)
        sym_m, sym_k, sym_n = cute.sym_int(), cute.sym_int(), cute.sym_int()
        fp8 = cutlass.Float8E4M3FN
        a = cute.runtime.make_fake_compact_tensor(
            fp8, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16
        )
        b = cute.runtime.make_fake_compact_tensor(
            fp8, (sym_n, sym_k), stride_order=(1, 0), assumed_align=16
        )
        c_shape, c_order = (
            ((sym_n, sym_m), (0, 1)) if swap_ab else ((sym_m, sym_n), (1, 0))
        )
        c = cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, c_shape, stride_order=c_order, assumed_align=16
        )
        a_sf = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
        b_sf = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
        alpha = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (1,), assumed_align=4
        )
        compiled = cute.compile(
            gemm.wrapper,
            a,
            b,
            c,
            4,
            4,
            40,
            1,
            a_sf,
            b_sf,
            alpha,
            148 // slices,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            swap_ab,
            options=opts,
        )
    elif kernel == "bmm_fp8_sm100":
        from flashinfer.gemm.kernels.bmm_fp8_blackwell import (
            PersistentDenseGemmKernel,
        )

        tile, cluster, use_2cta, use_tma_store = tactic
        sym_m, sym_n, sym_k, sym_l = (
            cute.sym_int(),
            cute.sym_int(),
            cute.sym_int(),
            cute.sym_int(),
        )
        a_f = cute.runtime.make_fake_compact_tensor(
            cutlass.Float8E4M3FN,
            (sym_m, sym_k, sym_l),
            stride_order=(1, 0, 2),
            assumed_align=16,
        )
        b_f = cute.runtime.make_fake_compact_tensor(
            cutlass.Float8E4M3FN,
            (sym_n, sym_k, sym_l),
            stride_order=(1, 0, 2),
            assumed_align=16,
        )
        c_f = cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16,
            (sym_m, sym_n, sym_l),
            stride_order=(1, 0, 2),
            assumed_align=16,
        )
        as_f = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (1,), assumed_align=4
        )
        bs_f = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (1,), assumed_align=4
        )
        stream_f = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        gemm = PersistentDenseGemmKernel(
            cutlass.Float32, use_2cta, tile, cluster, use_tma_store
        )
        compiled = cute.compile(
            gemm,
            a_f,
            b_f,
            c_f,
            148 // (cluster[0] * cluster[1]),
            stream_f,
            as_f,
            bs_f,
            lambda x: x,
            options=opts,
        )
    else:
        from flashinfer.gemm.kernels.bmm_fp8_rubin import (
            SM107PersistentDenseGemmKernel,
        )

        tiler, inst_shape, cluster, use_2cta, use_tma_store = tactic
        sym_m, sym_n, sym_k, sym_l = (
            cute.sym_int(),
            cute.sym_int(),
            cute.sym_int(),
            cute.sym_int(),
        )
        a_f = cute.runtime.make_fake_compact_tensor(
            cutlass.Float8E4M3FN,
            (sym_m, sym_k, sym_l),
            stride_order=(1, 0, 2),
            assumed_align=16,
        )
        b_f = cute.runtime.make_fake_compact_tensor(
            cutlass.Float8E4M3FN,
            (sym_n, sym_k, sym_l),
            stride_order=(1, 0, 2),
            assumed_align=16,
        )
        c_f = cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16,
            (sym_m, sym_n, sym_l),
            stride_order=(1, 0, 2),
            assumed_align=16,
        )
        as_f = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (1,), assumed_align=4
        )
        bs_f = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (1,), assumed_align=4
        )
        stream_f = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        gemm = SM107PersistentDenseGemmKernel(
            cutlass.Float32,
            use_2cta,
            tiler,
            inst_shape,
            cluster,
            use_tma_store,
        )
        compiled = cute.compile(
            gemm,
            a_f,
            b_f,
            c_f,
            148 // (cluster[0] * cluster[1]),
            stream_f,
            as_f,
            bs_f,
            lambda x: x,
            options=opts,
        )

    assert compiled.__ptx__ is not None
    return [
        line.strip()
        for line in compiled.__ptx__.splitlines()
        if line.strip() and not line.strip().startswith("//")
    ]


@pytest.fixture(
    scope="module",
    params=_CASES,
    ids=lambda c: f"{c[0]}-{c[2][0]}-{c[2][-1]}",
)
def ptx(request, tmp_path_factory) -> list[str]:
    from flashinfer.cute_dsl.availability import (
        is_cute_dsl_available,
        is_rubin_cute_dsl_available,
    )

    kernel, arch, tactic = request.param
    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")
    if kernel == "bmm_fp8_sm107" and not is_rubin_cute_dsl_available():
        pytest.skip("The SM107 kernel needs nvidia-cutlass-dsl >= 4.8.")
    from cutlass.base_dsl.common import DSLRuntimeError

    dump_dir = tmp_path_factory.mktemp(f"{kernel}_{arch}")
    try:
        return _compile_ptx(kernel, arch, tactic, dump_dir)
    except DSLRuntimeError as exc:
        # DSL 4.9 exposes rubin_helpers even when its bundled toolkit rejects SM107.
        if arch == "sm_107a" and (
            f"Unsupported GPU architecture '{arch}' with CUDA toolkit version"
            in str(exc)
        ):
            pytest.skip("The installed CuTe DSL toolkit cannot target SM107.")
        raise


_PRED = r"(@!?%\w+\s+)?"
_LD = r"tcgen05\.ld\."
_MMA = r"tcgen05\.mma\."
_WAIT = r"mbarrier\.try_wait\."
_HAND_OFF = r"(mbarrier\.arrive\.(?!expect_tx)|tcgen05\.dealloc\.)"
_WAIT_LD = r"tcgen05\.wait::ld\b"
_FENCE_BEFORE = r"tcgen05\.fence::before_thread_sync;"
_FENCE_AFTER = r"tcgen05\.fence::after_thread_sync;"


def _is(pattern: str, line: str) -> bool:
    return re.match(_PRED + pattern, line) is not None


def _find(lines: list[str], pattern: str, start: int = 0, stop: int | None = None):
    stop = len(lines) if stop is None else stop
    return [i for i in range(start, stop) if _is(pattern, lines[i])]


def _successors(lines: list[str]) -> list[list[int]]:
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


def _predicate_edges(line, edges, facts, guards):
    # SM103 guards the accumulator acquire with is_first_iteration. The bypass
    # edge is impossible on entry (mov.pred true, then not.pred). Keep both
    # edges for unknown predicates.
    known = dict(facts)
    branch = re.match(r"@(!?)(%p\d+)\s+bra", line)
    if branch and len(edges) == 2 and branch[2] in known:
        taken = known[branch[2]] != bool(branch[1])
        return [edges[0 if taken else 1]], facts
    write = re.match(_PRED + r"(\S+)\s+(%p\d+),\s*([^,;\s]+)", line)
    if write and write[3] in guards:
        pred, op, dst, src = write.groups()
        value = known.get(src)
        known.pop(dst, None)
        if not pred and op == "mov.pred" and src in ("-1", "1", "0"):
            known[dst] = src != "0"
        elif not pred and op == "not.pred" and value is not None:
            known[dst] = not value
    return edges, frozenset(known.items())


def _paths_violating(lines: list[str], step) -> list[str]:
    succ = _successors(lines)
    # Don't fork the traversal state for predicates used only as MMA operands.
    guards = set(re.findall(r"@!?(%\w+)", "\n".join(lines)))
    guards.update(re.findall(r"not\.pred\s+%\w+,\s*(%\w+)", "\n".join(lines)))
    worklist = [(0, 0, frozenset())]
    seen, bad = set(worklist), set()

    def enqueue(edges, state, facts):
        for j in edges:
            if (j, state, facts) not in seen:
                seen.add((j, state, facts))
                worklist.append((j, state, facts))

    while worklist:
        i, state, facts = worklist.pop()
        # Branch predicates select edges. For predicated instructions a false
        # guard skips the instruction itself, including its synchronization.
        guard = re.match(r"@(!?)(%\w+)\b(?!\s+bra\b)", lines[i])
        if guard:
            value = dict(facts).get(guard[2])
            if value is None or value == bool(guard[1]):
                enqueue(succ[i], state, facts)
                if value is not None:
                    continue
        edges, facts = _predicate_edges(lines[i], succ[i], facts, guards)
        state = step(i, lines[i], state)
        if state == "bad":
            bad.add(lines[i])
            continue
        if state == "ok":
            continue
        enqueue(edges, state, facts)
    return sorted(bad)


def _unfenced_loads(ptx):
    def step(_, line, state):
        if _is(_WAIT, line):
            return 1
        if _is(_FENCE_AFTER, line) and state == 1:
            return 2
        if _is(_LD, line) and state != 2:
            return "bad"
        return state

    return _paths_violating(ptx, step)


def test_epilogue_tmem_loads_follow_a_fenced_wait(ptx):
    assert _find(ptx, _LD)
    assert _unfenced_loads(ptx) == []


def _unfenced_releases(ptx):
    def step(_, line, state):
        if _is(_LD, line):
            return 1
        if state == 1 and _is(_WAIT_LD, line):
            return 2
        if state == 2 and _is(_FENCE_BEFORE, line):
            return 0
        if state and _is(_HAND_OFF, line):
            return "bad"
        return state

    return _paths_violating(ptx, step)


def test_epilogue_waits_and_fences_its_loads_before_the_hand_off(ptx):
    assert _find(ptx, _LD)
    assert _unfenced_releases(ptx) == []


def _cta_parity_paths(ptx):
    # In 2-CTA SM103 only the leader issues MMA. A CTA cannot skip the
    # first iteration as a follower and become the leader on the next one.
    parity = re.compile(
        r"mov\.u32\s+(%r\d+),\s*%ctaid\.x;\n"
        r"and\.b32\s+(%r\d+),\s*\1,\s*1;\n"
        r"setp\.ne\.b32\s+(%p\d+),\s*\2,\s*0;"
    )
    code = "\n".join(ptx)
    if not parity.search(code):
        yield ptx
        return
    for bit in (0, 1):
        yield parity.sub(rf"mov.pred \3, {bit};", code).splitlines()


def _unfenced_first_mmas(ptx):
    # Start at entry: the TMA producer and MMA warp can take different branches.
    # Stop at the first MMA on each path, including paths that skip the wait.
    reached_mma = False

    def step(i, line, state):
        nonlocal reached_mma
        if _is(_MMA, line):
            reached_mma = True
            return "ok" if state == 2 else "bad"
        if i == acc_wait:
            return 1
        if _is(_FENCE_AFTER, line) and state == 1:
            return 2
        return state

    bad = []
    for path in _cta_parity_paths(ptx):
        # Identify the accumulator acquire independently of the fence. In
        # SM103 it's the last blocking wait before MMA. BMM and split-K
        # acquire it first after the operand probe, then wait for operands.
        first = _find(path, _MMA)[0]
        waits = _find(path, _WAIT, stop=first)
        probe = max((i for i in waits if ".acquire." in path[i]), default=-1)
        blocking = [i for i in waits if i > probe]
        assert blocking, "no accumulator wait before MMA"
        sm103 = any(line.startswith(".target sm_103") for line in path)
        acc_wait = blocking[-1] if sm103 else blocking[0]
        bad.extend(_paths_violating(path, step))
    assert reached_mma, "no reachable tcgen05.mma"
    return bad


def test_mma_follows_a_fenced_accumulator_wait(ptx):
    assert _unfenced_first_mmas(ptx) == []


def test_epilogue_wait_branch_bypass():
    load = "tcgen05.ld.sync.aligned.32x32b.x1.b32;"
    ptx = [
        "@%p0 bra $L__load;",
        "mbarrier.try_wait.parity.shared.b64 P1, [%r1], 0;",
        "tcgen05.fence::after_thread_sync;",
        "$L__load:",
        load,
    ]
    assert _unfenced_loads(ptx) == [load]


def test_accumulator_wait_order():
    wait = "mbarrier.try_wait.parity.shared.b64 P1, [%r1], 0;"
    mma = "tcgen05.mma.cta_group::1.kind::f16;"
    seq = [wait, "tcgen05.fence::after_thread_sync;", wait.replace("%r1", "%r2"), mma]
    assert _unfenced_first_mmas([".target sm_103a", *seq]) == [mma]
    assert _unfenced_first_mmas([".target sm_100a", *seq]) == []


@pytest.mark.parametrize("init", ["mov.pred %p0, 0;", "mov.pred %p0, -1;", ""])
def test_predicated_sync(init):
    # An unknown predicate must retain the path that skips the instruction.
    enabled = "-1" in init
    wait = "mbarrier.try_wait.parity.shared.b64 P1, [%r1], 0;"
    fence = "@%p0 tcgen05.fence::after_thread_sync;"
    mma = "tcgen05.mma.cta_group::1.kind::f16;"
    load = "tcgen05.ld.sync.aligned.32x32b.x1.b32;"
    release = "mbarrier.arrive.shared.b64 %rd1, [%r2], 1;"
    assert bool(_unfenced_first_mmas([init, wait, fence, mma])) != enabled
    assert bool(_unfenced_loads([init, wait, fence, load])) != enabled
    for guarded in (0, 1):
        sync = ["tcgen05.wait::ld.sync.aligned;", "tcgen05.fence::before_thread_sync;"]
        sync[guarded] = "@%p0 " + sync[guarded]
        assert bool(_unfenced_releases([init, load, *sync, release])) != enabled


@pytest.mark.parametrize("bypass", ["wait", "fence", "both", "first_iteration", None])
def test_mma_wait_branch_bypass(bypass):
    mma = "tcgen05.mma.cta_group::1.kind::f16;"
    ptx = [
        "mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r1], 0;",
        "$L__fence:",
        "tcgen05.fence::after_thread_sync;",
        "$L__mma:",
        mma,
    ]
    if bypass == "wait":
        ptx[:0] = [
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r2], 0;",
            "@%p0 bra $L__fence;",
        ]
    elif bypass == "fence":
        ptx.insert(1, "@%p0 bra $L__mma;")
    elif bypass == "both":
        ptx.insert(0, "@%p0 bra $L__mma;")
    elif bypass == "first_iteration":
        ptx[:0] = ["mov.pred %p1, -1;", "not.pred %p0, %p1;", "@%p0 bra $L__mma;"]
    expected = [mma] if bypass in ("wait", "fence", "both") else []
    assert _unfenced_first_mmas(ptx) == expected
