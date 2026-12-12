# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The Lean coupling of the W4A16 MoE classes (``flashinfer/batch_invariant/lean/``: ``MoEW4a16.lean`` and the generated
``MoEW4a16Cases.lean``).

Device-free (the CI jobs that collect this module): the committed ``MoEW4a16Cases.lean`` is byte for byte what the Python
spec emits, so a change to the chains (the bf16 classes' terms the class inherits, GEMM2's conversion) or to the record
space (the W4A16 swapped body's token tiles) that was not propagated to the Lean cases fails here without a toolchain. With
``lake`` installed: ``lake build`` elaborates the model and the generated cases (kernel ``decide`` throughout: the cases add
nothing to the axiom policy), ``lake exe moew4a16conformance`` prints the Lean model's terms, compared here with the Python
S-expressions of every case, and ``lake exe axioms`` enforces the axiom policy of the whole library.
"""

import os
import shutil
import subprocess

import pytest

from flashinfer.fused_moe.batch_invariant import lean_cases, lean_cases_w4a16

LAKE = shutil.which("lake") or os.path.expanduser("~/.elan/bin/lake")
needs_lake = pytest.mark.skipif(
    not os.path.exists(LAKE), reason="Lean toolchain (elan / lake) not installed"
)


def test_generated_cases_are_current():
    with open(lean_cases_w4a16.CASES_PATH) as f:
        committed = f.read()
    assert committed == lean_cases_w4a16.render(), (
        "regenerate with: python -m flashinfer.fused_moe.batch_invariant.lean_cases_w4a16"
    )
    cases = lean_cases_w4a16.moe_w4a16_cases()
    names = [name for name, _, _, _ in cases]
    assert len(names) == len(set(names))
    assert {
        "gemm2",
        "gemm1_swiglu",
        "gemm1_gelu_tanh",
        "gemm1_situ_kimi",
        "gemm1_relu2",
        "gemm1_identity",
    } == set(names)
    for name, sx, _, as_thm in cases:
        assert as_thm == (len(sx) <= lean_cases.THEOREM_MAX_BYTES)
        if as_thm:
            assert f"theorem moe_w4a16_{name} :" in committed
    # the chains are the bf16 classes' terms: the same S-expressions as the bf16 generator's cases of the same activation
    bf16 = {name: sx for name, sx, _, _ in lean_cases.moe_cases()}
    own = {name: sx for name, sx, _, _ in cases}
    assert own["gemm1_swiglu"] == bf16["swiglu"]
    assert own["gemm1_gelu_tanh"] == bf16["glu_gelu"]
    assert own["gemm1_situ_kimi"] == bf16["glu_situ_default"]
    assert own["gemm1_identity"] == bf16["act_identity"]
    # the record space: every token tile of the body at the 128-row weight tile (no 192- or 256-token tile)
    space = lean_cases_w4a16.swap_space()
    assert [int(r.split(",")[1]) for r in space] == [8, 16, 32, 64, 128]
    assert set(lean_cases_w4a16.default_space()) <= set(space)
    assert "sorry" not in committed and "native_decide" not in committed


def _lake(*args, timeout):
    env = dict(
        os.environ,
        ELAN_NO_OVERRIDE_NOTICE="1",
        PATH=os.path.dirname(LAKE) + os.pathsep + os.environ["PATH"],
    )
    return subprocess.run(
        [LAKE, *args],
        cwd=lean_cases.LEAN_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@needs_lake
def test_lean_model_matches_python_spec():
    r = _lake("build", timeout=3600)
    assert r.returncode == 0, "Lean proofs failed:\n" + (r.stdout + r.stderr)[-4000:]
    r = _lake("build", "moew4a16conformance", timeout=1800)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
    r = _lake("exe", "moew4a16conformance", timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    lean = {}
    space = None
    for line in r.stdout.splitlines():
        tag, rest = line.split(" ", 1)
        if tag == "moew4a16swapspace":
            space = int(rest)
            continue
        assert tag == "moew4a16", line[:80]
        name, sx = rest.split(" ", 1)
        assert name not in lean, f"duplicate conformance case {name}"
        lean[name] = sx
    checked = 0
    for name, sx, _, _ in lean_cases_w4a16.moe_w4a16_cases():
        assert lean[name] == sx, f"W4A16 MoE model differs from the Python spec: {name}"
        checked += 1
    assert checked == len(lean) == len(lean_cases_w4a16.moe_w4a16_cases())
    assert space == len(lean_cases_w4a16.swap_space())


@needs_lake
def test_axioms_policy():
    r = _lake("exe", "axioms", timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "0 with sorry, 0 violations" in r.stdout, r.stdout
