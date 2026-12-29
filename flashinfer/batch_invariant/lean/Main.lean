-- Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
import BIKernels.Export
import BIKernels.Cases
/-! `lake exe conformance`: print the Lean model's terms for the generated cases. The Python test
(`tests/batch_invariant/test_lean.py`, the Lean tier) compares these strings with the Python spec's / engine's
S-expressions. -/
open BIK BIK.GEMM

def main : IO Unit := do
  -- the block-scale fp8 class: the output at (0, 0) and at (3, 129) (the second weight scale block) per (blocks, format);
  -- the kernel's promotion loop at sampled block counts
  for (KB, fmt) in gemmFp8BsOutCases do
    IO.println s!"gemmfp8bs {KB} {fmt} {(outputKblock fmt ⟨0⟩ ⟨0⟩ KB).sexpr}"
    IO.println s!"gemmfp8bs2 {KB} {fmt} {(outputKblock fmt ⟨3⟩ ⟨129⟩ KB).sexpr}"
  for KB in gemmFp8BsLoopCases do
    IO.println s!"gemmfp8bsloop {KB} {(promoteLoop ⟨0⟩ ⟨0⟩ 3 KB).sexpr}"
  for (name, P) in attnCases do
    IO.println s!"attn {name} {(Attn.output P).sexpr}"
  for (name, P) in attnLseCases do
    IO.println s!"attnlse2 {name} {Attn.lse2 P}"
    IO.println s!"attnlseE {name} {Attn.lseE P}"
  for (name, P) in attnSinkCases do
    IO.println s!"attnsink {name} {(Attn.outputSink P).sexpr}"
    IO.println s!"attnsinklse2 {name} {Attn.lse2Sink P}"
    IO.println s!"attnsinklseE {name} {Attn.lseESink P}"
  -- the explicit-key-set attention class (custom masks)
  for (name, P) in attnMaskCases do
    IO.println s!"attnmask {name} {(Attn.maskOutput P).sexpr}"
  for (name, P) in attnRangesCases do
    IO.println s!"attnr {name} {(AttnR.output P).sexpr}"
