import BIKernels.MoEW4a16
import BIKernels.MoEW4a16Cases
/-! `lake exe moew4a16conformance`: print the Lean model's terms for the generated W4A16 MoE cases and the size of the
record space. The Python test (`tests/batch_invariant/test_moe_w4a16_lean.py`, the Lean tier) compares the strings with
the Python spec's S-expressions (`flashinfer/fused_moe/batch_invariant/spec_w4a16.py` through `mterm.sexpr`). -/
open BIK BIK.MoE

def main : IO Unit := do
  for (name, t) in moeW4a16Cases do
    IO.println s!"moew4a16 {name} {t.sexpr}"
  IO.println s!"moew4a16swapspace {moeW4a16SwapSpace.length}"
