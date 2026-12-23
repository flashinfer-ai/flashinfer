# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Check attention, block-scale FP8 GEMM and the GEMM configuration spaces shared with MoE.

The device-free checks compare all generated modules with their Python sources. With
``lake`` installed, also build the proofs, compare the Lean terms with the Python
S-expressions and enforce the axiom policy.
"""

import os
import re
import shutil
import subprocess

import pytest

from flashinfer.batch_invariant import lean_cases

LAKE = shutil.which("lake") or os.path.expanduser("~/.elan/bin/lake")
needs_lake = pytest.mark.skipif(
    not os.path.exists(LAKE), reason="Lean toolchain (elan / lake) not installed"
)


def test_generated_cases_are_current():
    modules = lean_cases.render_modules()
    root = os.path.dirname(lean_cases.CASES_PATH)
    # the generated modules on disk: a stale one (it carries the generator's marker) fails here, a hand-written file does not
    on_disk = ["Cases.lean"] + [
        f"Cases/{name}" for name in lean_cases.generated_parts(lean_cases.CASES_DIR)
    ]
    hint = "regenerate with: python -m flashinfer.batch_invariant.lean_cases"
    assert sorted(on_disk) == sorted(modules), hint
    committed = ""
    for rel, text in modules.items():
        with open(os.path.join(root, rel), encoding="utf-8") as f:
            module = f.read()
        assert module == text, f"{rel}: {hint}"
        assert len(text.encode("utf-8")) <= lean_cases.PART_HARD_LIMIT, rel
        committed += module
    assert "sorry" not in committed
    assert committed.count("native_decide") == len(lean_cases.DECIDED_THEOREMS)
    for name in lean_cases.DECIDED_THEOREMS:
        assert f"theorem {name} " in committed
    with open(os.path.join(lean_cases.LEAN_DIR, "Axioms.lean"), encoding="utf-8") as f:
        axioms = f.read()
    for name in lean_cases.DECIDED_THEOREMS + lean_cases.MODULE_DECIDED_THEOREMS:
        assert f"``BIK.{name}" in axioms, f"{name} is not pinned in Axioms.lean"
    # Catch stale GEMM entries even on hosts that cannot elaborate Axioms.lean.
    assert set(re.findall(r"``BIK\.(gemm_\w+)", axioms)) == {
        name for name in lean_cases.DECIDED_THEOREMS if name.startswith("gemm_")
    }


def test_writing_removes_only_stale_generated_modules(tmp_path):
    """The write step on a fake rendering: the modules are written next to the umbrella, a generated module the rendering no
    longer emits is removed, and a file without the generator's marker (hand-written Lean, anything else) is left alone."""
    part = "\n".join(
        lean_cases.LICENSE
        + lean_cases.BASE_IMPORTS
        + ["namespace BIK", lean_cases.GENERATED, "", "def x : Nat := 0", "end BIK"]
    )
    cases = tmp_path / "Cases"
    cases.mkdir()
    (cases / "Old1.lean").write_text(part + "\n", encoding="utf-8")
    (cases / "Family1.lean").write_text(
        part.replace(":= 0", ":= 7") + "\n", encoding="utf-8"
    )
    hand_written = "\n".join(
        lean_cases.LICENSE + ["import BIKernels.GEMM", "theorem mine : True := trivial"]
    )
    (cases / "Notes.lean").write_text(hand_written + "\n", encoding="utf-8")
    (cases / "README.txt").write_text(lean_cases.GENERATED + "\n", encoding="utf-8")
    assert lean_cases.generated_parts(str(cases)) == ["Family1.lean", "Old1.lean"]
    modules = {
        "Cases/Family1.lean": part + "\n",
        "Cases/Family2.lean": part.replace("def x", "def y") + "\n",
        "Cases.lean": "import BIKernels.Cases.Family1\nimport BIKernels.Cases.Family2\n",
    }
    lean_cases.write_modules(str(tmp_path / "Cases.lean"), modules)
    assert sorted(p.name for p in cases.iterdir()) == [
        "Family1.lean",
        "Family2.lean",
        "Notes.lean",
        "README.txt",
    ]
    for rel, text in modules.items():
        assert (tmp_path / rel).read_text(encoding="utf-8") == text
    assert (cases / "Notes.lean").read_text(encoding="utf-8") == hand_written + "\n"
    assert lean_cases.generated_parts(str(cases)) == ["Family1.lean", "Family2.lean"]


def test_rendering_takes_the_nominal_parts():
    """Device queries can change the FP8 dispatch but must leave the generated cases unchanged."""
    from flashinfer.gemm.batch_invariant import heuristic as H
    from flashinfer.gemm.batch_invariant.schedule import default_config

    key = ("sm_100", 148)

    def device_picks():
        return [
            default_config(M, N, K, 1, "k", 148, "sm_100", lean_cases.FP8BS_FMT)
            for N, K in lean_cases.GEMM_FP8BS_PAIRS
            for M in lean_cases.GEMM_FP8BS_MS
        ]

    saved = (H._QUERIED_CAPACITY.pop(key, None), H._QUERIED_L2.pop(key, None))
    try:
        before = lean_cases.fp8bs_dispatch_cases()
        device_before = device_picks()
        H.register_capacity("sm_100", 148, 4, 30)
        H.register_capacity("sm_100", 148, 8, 14)
        H.register_l2("sm_100", 148, 32 * 2**20)
        assert H.capacity_for("sm_100", 148)[4] == 30
        assert H.capacity_for("sm_100", 148, nominal=True)[4] == 33
        assert H.l2_for("sm_100", 148) == 32 * 2**20
        assert H.l2_for("sm_100", 148, nominal=True) == H.PART_TABLE["sm_100"].l2_bytes
        assert lean_cases.fp8bs_dispatch_cases() == before
        assert device_picks() != device_before
    finally:
        H._QUERIED_CAPACITY.pop(key, None)
        H._QUERIED_L2.pop(key, None)
        if saved[0] is not None:
            H._QUERIED_CAPACITY[key] = saved[0]
        if saved[1] is not None:
            H._QUERIED_L2[key] = saved[1]
        H.rank.cache_clear()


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
def test_lean_model_matches_python_engine_and_spec():
    r = _lake("build", timeout=3600)
    assert r.returncode == 0, "Lean proofs failed:\n" + (r.stdout + r.stderr)[-4000:]
    r = _lake("build", "conformance", "axioms", timeout=1800)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
    r = _lake("exe", "conformance", timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    lean = {}
    for line in r.stdout.splitlines():
        tag = line.split(" ", 1)[0]
        if tag in ("gemmfp8bs", "gemmfp8bs2"):
            _, blocks, fmt, sx = line.split(" ", 3)
            key = (tag, int(blocks), fmt)
        elif tag == "gemmfp8bsloop":
            _, blocks, sx = line.split(" ", 2)
            key = (tag, int(blocks))
        elif tag.startswith("attn"):
            _, name, sx = line.split(" ", 2)
            key = (tag, name)
        else:
            raise AssertionError(f"unexpected conformance line: {line[:80]}")
        assert key not in lean, f"duplicate conformance record: {key}"
        lean[key] = sx

    checked = 0
    # the block-scale fp8 class: the spec's output at (0, 0) and at (3, 129) node for node, and the kernel's promotion loop
    # against the engine's per-block traces folded by the block digit
    for KB, fmt, sx0, sx1 in lean_cases.fp8bs_cases():
        assert lean[("gemmfp8bs", KB, fmt)] == sx0, ("e4m3_bs", KB, fmt)
        assert lean[("gemmfp8bs2", KB, fmt)] == sx1, ("e4m3_bs (3, 129)", KB, fmt)
        checked += 2
    for KB, sx in lean_cases.fp8bs_loop_cases():
        assert lean[("gemmfp8bsloop", KB)] == sx, ("e4m3_bs loop", KB)
        checked += 1
    for name, *_, sx in lean_cases.attn_cases():
        assert lean[("attn", name)] == sx, name
        checked += 1
    for name, sx2, sxe in lean_cases.attn_lse_cases():
        assert lean[("attnlse2", name)] == sx2, name
        assert lean[("attnlseE", name)] == sxe, name
        checked += 2
    for name, sx, sx2, sxe in lean_cases.attn_sink_cases():
        assert lean[("attnsink", name)] == sx, name
        assert lean[("attnsinklse2", name)] == sx2, name
        assert lean[("attnsinklseE", name)] == sxe, name
        checked += 3
    # the explicit-key-set attention class (custom masks)
    for name, *_, sx in lean_cases.attn_mask_cases():
        assert lean[("attnmask", name)] == sx, name
        checked += 1
    for name, *_, sx in lean_cases.attn_range_cases():
        assert lean[("attnr", name)] == sx, name
        checked += 1
    assert checked == len(lean) >= 80


@needs_lake
def test_axioms_policy():
    r = _lake("exe", "axioms", timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "0 with sorry, 0 violations" in r.stdout, r.stdout
    from flashinfer.batch_invariant.quantization import lean_cases as quant_lean_cases

    # the generated cases' theorems, the hand-written modules' and the quantizer's (its own generator: the 4over6
    # error-term lists)
    n_decided = (
        len(lean_cases.DECIDED_THEOREMS)
        + len(lean_cases.MODULE_DECIDED_THEOREMS)
        + len(quant_lean_cases.decided_theorems())
    )
    assert f"{n_decided} named table theorems" in r.stdout, r.stdout
