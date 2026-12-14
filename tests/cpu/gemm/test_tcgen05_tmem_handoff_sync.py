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

"""TMEM accumulator hand-offs of the SM103 dense block-scaled GEMM,
SM100/SM107 FP8 batched GEMM, and SM100 split-K block-scaled GEMM kernels,
checked in their generated PTX (follow-up to #10635, refs #10709).
"""

import re

import pytest

pytestmark = pytest.mark.cpu_only

_CASES = [
    ("sm103", "sm_103a", ((128, 128), (1, 1), False)),
    ("sm103", "sm_103a", ((256, 256), (2, 1), False)),
    ("sm100_splitk", "sm_100a", ((128, 128), (1, 1), False)),
    ("bmm_fp8_sm100", "sm_100a", ((128, 128), (1, 1), True)),
    ("bmm_fp8_sm100", "sm_100a", ((128, 128), (1, 1), False)),
    ("bmm_fp8_sm107", "sm_107a", ((128, 128), (1, 1), True)),
]


def _compile_ptx(kernel, arch, tactic, dump_dir) -> str:
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    tile, cluster, flag = tactic
    cluster_size = cluster[0] * cluster[1]
    opts = (
        f"--opt-level 2 --enable-tvm-ffi --gpu-arch {arch} "
        f"--keep-ptx --dump-dir {dump_dir}"
    )

    if kernel == "sm103":
        from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm103 import (
            Sm103BlockScaledPersistentDenseGemmKernel,
        )

        gemm = Sm103BlockScaledPersistentDenseGemmKernel(16, tile, cluster)
        sym_m = cute.sym_int()
        sym_n = cute.sym_int()
        sym_k = cute.sym_int(divisibility=32)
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
            flag,
            options=opts,
        )
        return compiled.__ptx__

    if kernel == "sm100_splitk":
        from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100_splitk import (
            Sm100BlockScaledSplitKPersistentDenseGemmKernel,
        )

        gemm = Sm100BlockScaledSplitKPersistentDenseGemmKernel(32, tile, cluster)
        sym_m, sym_k, sym_n = cute.sym_int(), cute.sym_int(), cute.sym_int()
        fp8 = cutlass.Float8E4M3FN
        a = cute.runtime.make_fake_compact_tensor(
            fp8, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16
        )
        b = cute.runtime.make_fake_compact_tensor(
            fp8, (sym_n, sym_k), stride_order=(1, 0), assumed_align=16
        )
        c = cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (sym_m, sym_n), stride_order=(1, 0), assumed_align=16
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
            148 // cluster_size,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            flag,
            options=opts,
        )
        return compiled.__ptx__

    if kernel == "bmm_fp8_sm100":
        from flashinfer.gemm.kernels.bmm_fp8_blackwell import (
            BlackwellPersistentDenseGemmKernel,
        )

        gemm = BlackwellPersistentDenseGemmKernel(
            cutlass.Float32,
            False,
            tile,
            cluster,
            use_tma_store=flag,
        )
    else:
        from flashinfer.gemm.kernels.bmm_fp8_rubin import (
            SM107PersistentDenseGemmKernel,
        )

        gemm = SM107PersistentDenseGemmKernel(
            cutlass.Float32,
            False,
            tile,
            cluster,
            use_tma_store=flag,
        )

    sym_m, sym_n, sym_k, sym_l = (
        cute.sym_int(),
        cute.sym_int(),
        cute.sym_int(),
        cute.sym_int(),
    )
    fp8 = cutlass.Float8E4M3FN
    a = cute.runtime.make_fake_compact_tensor(
        fp8, (sym_m, sym_k, sym_l), stride_order=(1, 0, 2), assumed_align=16
    )
    b = cute.runtime.make_fake_compact_tensor(
        fp8, (sym_n, sym_k, sym_l), stride_order=(1, 0, 2), assumed_align=16
    )
    c = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16,
        (sym_m, sym_n, sym_l),
        stride_order=(1, 0, 2),
        assumed_align=16,
    )
    scale = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (1,), assumed_align=4
    )
    compiled = cute.compile(
        gemm,
        a,
        b,
        c,
        148 // cluster_size,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        scale,
        options=opts,
    )
    return compiled.__ptx__


@pytest.fixture(
    scope="module",
    params=_CASES,
    ids=lambda c: f"{c[0]}-{c[2][0]}-{c[2][1]}-{c[2][2]}",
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
    dump_dir = tmp_path_factory.mktemp(f"{kernel}_{arch}")
    ptx_text = _compile_ptx(kernel, arch, tactic, dump_dir)
    assert ptx_text is not None
    return [
        line.strip()
        for line in ptx_text.splitlines()
        if line.strip() and not line.strip().startswith("//")
    ]


_PRED = r"(@!?%\w+\s+)?"
_LD = r"tcgen05\.ld\."
_MMA = r"tcgen05\.mma\."
_TMA_LOAD = r"cp\.async\.bulk\.tensor\."
_WAIT = r"mbarrier\.try_wait\."
# Exclude mbarrier.arrive.expect_tx used for the in-cluster split-K mailbox.
_HAND_OFF = r"(mbarrier\.arrive\.(?!expect_tx)|tcgen05\.dealloc\.)"
_WAIT_LD = r"tcgen05\.wait::ld\b"
_FENCE_BEFORE = r"tcgen05\.fence::before_thread_sync;"
_FENCE_AFTER = r"tcgen05\.fence::after_thread_sync;"


def _is(pattern, line):
    return re.match(_PRED + pattern, line) is not None


def _find(lines, pattern, start=0, stop=None):
    stop = len(lines) if stop is None else stop
    return [i for i in range(start, stop) if _is(pattern, lines[i])]


def _successors(lines):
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
    def step(line, state):
        if _is(_FENCE_AFTER, line):
            return "ok"
        if _is(_LD, line):
            return "bad"
        return state

    assert _find(ptx, _LD)
    assert _paths_violating(ptx, _find(ptx, _WAIT), step) == []


def test_epilogue_waits_and_fences_its_loads_before_the_hand_off(ptx):
    def step(line, state):
        if _is(_LD, line):
            return 0
        if _is(_WAIT_LD, line):
            return 1
        if state == 1 and _is(_FENCE_BEFORE, line):
            return "ok"
        if _is(_HAND_OFF, line):
            return "bad"
        return state

    loads = _find(ptx, _LD)
    assert loads
    assert _paths_violating(ptx, loads, step) == []


def test_mma_follows_a_fenced_accumulator_wait(ptx):
    first = min(_find(ptx, _MMA))
    start = max(_find(ptx, _TMA_LOAD, 0, first))
    waits = _find(ptx, _WAIT, start, first)
    assert waits, "no mbarrier wait before the first tcgen05.mma"
    assert _find(ptx, _FENCE_AFTER, waits[0], first), ptx[first]


if __name__ == "__main__":
    pytest.main([__file__])
