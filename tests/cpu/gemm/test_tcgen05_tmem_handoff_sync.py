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
import sys
from pathlib import Path

import pytest

if not __package__:
    for checkout in Path(__file__).resolve().parents:
        if (checkout / "tests/cpu/gemm/tcgen05_ptx.py").is_file():
            sys.path.insert(0, str(checkout))
            break
    else:
        raise ImportError("Could not locate the FlashInfer checkout for this test")

from tests.cpu.gemm.tcgen05_ptx import (
    _FENCE_AFTER,
    _FENCE_BEFORE,
    _LD,
    _WAIT,
    _WAIT_LD,
    _compile_ptx,
    _find,
    _is,
    _paths_violating,
    _require_cute_dsl,
)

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


@pytest.fixture(
    scope="module",
    params=_CASES,
    ids=lambda c: f"{c[0]}-{c[2][0]}-{c[2][-1]}",
)
def ptx(request, tmp_path_factory) -> list[str]:
    kernel, arch, tactic = request.param
    _require_cute_dsl(arch)
    dump_dir = tmp_path_factory.mktemp(f"{kernel}_{arch}")

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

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
        return _compile_ptx(
            arch,
            dump_dir,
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
        return _compile_ptx(
            arch,
            dump_dir,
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
        return _compile_ptx(
            arch,
            dump_dir,
            gemm,
            a_f,
            b_f,
            c_f,
            148 // (cluster[0] * cluster[1]),
            stream_f,
            as_f,
            bs_f,
            lambda x: x,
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
        return _compile_ptx(
            arch,
            dump_dir,
            gemm,
            a_f,
            b_f,
            c_f,
            148 // (cluster[0] * cluster[1]),
            stream_f,
            as_f,
            bs_f,
            lambda x: x,
        )


_MMA = r"tcgen05\.mma\."
# Only the allocating warp executes dealloc. Other direct-store warps hand
# off their loads at barrier 3, distinct from the epilogue loop barriers.
_HAND_OFF = (
    r"(mbarrier\.arrive\.(?!expect_tx)|tcgen05\.dealloc\."
    r"|bar(?:rier)?\.sync(?:\.aligned)?\s+3(?=\s*[,;]))"
)


def _unfenced_loads(ptx):
    def step(_, line, state):
        if _is(_WAIT, line):
            return 1
        if _is(_FENCE_AFTER, line) and state == 1:
            return 2
        if _is(_LD, line) and state != 2:
            return "bad"
        return state

    return _paths_violating(ptx, [0], step, track_predicates=True)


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

    return _paths_violating(ptx, [0], step, track_predicates=True)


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
        bad.extend(_paths_violating(path, [0], step, track_predicates=True))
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


@pytest.mark.parametrize("guard", ["@%p0", "@!%p0"])
def test_reused_predicate(guard):
    wait = "mbarrier.try_wait.parity.shared.b64 P1, [%r1], 0;"
    fence = f"{guard} tcgen05.fence::after_thread_sync;"
    load = f"{guard} tcgen05.ld.sync.aligned.32x32b.x1.b32;"
    # A skipped fence also skips the load, unless the predicate was rewritten.
    assert _unfenced_loads([wait, fence, load]) == []
    for write in ("setp.ne.b32 %p0, %r1, 0;", "elect.sync %r0|%p0, -1;"):
        assert _unfenced_loads([wait, fence, write, load]) == [load]


@pytest.mark.parametrize("barrier", ["bar.sync 3, 128;", "barrier.sync.aligned 3;"])
def test_tmem_dealloc_barrier(barrier):
    # A non-allocating warp ends here without executing tcgen05.dealloc.
    loads = ["tcgen05.ld.sync.aligned.32x32b.x1.b32;", "tcgen05.wait::ld.sync.aligned;"]
    fence = "tcgen05.fence::before_thread_sync;"
    assert _unfenced_releases([*loads, barrier, "ret;"]) == [barrier]
    assert _unfenced_releases([*loads, "bar.sync 1, 128;", fence, barrier]) == []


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
