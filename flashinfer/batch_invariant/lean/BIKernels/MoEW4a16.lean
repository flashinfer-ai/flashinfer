-- Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
import BIKernels.GEMM
import BIKernels.GEMMConfig
import BIKernels.MoE

/-! # The W4A16 MoE classes `moe.w4a16.<act>` (`flashinfer/fused_moe/batch_invariant/spec_w4a16.py`)

MXFP4 expert weights (e2m1 codes, one UE8M0 scale per 32 elements of a row) against bf16 activations. The decode of a
stored weight element, `mul.rn.bf16(bf16(e2m1(c)), 2^(s - 127))`, is exact for every scale byte up to 252 (bf16 carries
the UE8M0 exponent's 8 bits and bias, e2m1 one mantissa bit), so the class is the bf16 MoE class (`BIKernels.MoE`) on the
decoded weights: a grouped row is the bf16 class's grouped row (`MoE.groupedRow`: the dense `GEMM.kfold` of `mma16` steps
from +0) on the decoded weight column, GEMM1 is the bf16 classes' chain on its accumulators (`MoE.gluT` / `MoE.actElemT`:
the declared sequences, no SFU step) and GEMM2 the plain conversion. The decode is a parameter `dec` of the statements (a
function of the stored column alone: its codes and scales); that it is exact is a numerical fact the tests check value by
value (`tests/cpu/moe/test_batch_invariant_w4a16_spec.py` for the reference decode, the in-kernel decode tests of
`tests/moe/test_unified_moe_batch_invariant_w4a16.py` on the part they run on), not a Lean statement. The model fixes
the specification; that the kernel computes it is the tested hardware hypothesis, as for the other classes.

The kernel (`fused_moe/batch_invariant/blocks/swap_w4a16.py`) stages K in 128- or 256-element k-steps (8 or 16 `mma16`
steps per stage) and holds the decoded tile in the tensor memory: both are placements (`stage_width_irrelevant`), as is the
record (`w4SwapOK`: the bf16 swapped record's form at the 128-row weight tile, token tiles 8 .. 128). The generated
`MoEW4a16Cases.lean` couples the chains and the record space to the Python specification. -/

namespace BIK.MoEW4a16
open BIK.MoE

/-- A stored expert weight column of the class: its e2m1 codes and UE8M0 scales (opaque, addressed like the dense data). -/
structure W4Col where
  id : Nat
  deriving DecidableEq, Repr

/-! ## The grouped GEMMs: the bf16 class's grouped row on the decoded weights -/

/-- The W4A16 grouped kernel's result for an expanded row: the dense bf16 fold of the token row and the decoded weight
column `dec w`; the placement (the expert segment, the load, the position) is erased, as for the bf16 class. -/
def groupedRowW4 (dec : W4Col → GEMM.ColData) (_grouping : Nat → Nat × Nat) (_load : Nat → Nat) (_pos : Nat → Nat)
    (a : GEMM.RowData) (w : W4Col) (steps : Nat) : GEMM.GTerm :=
  GEMM.kfold a (dec w) steps

/-- **The class is the bf16 class on the decoded weights**: every grouped row is the bf16 class's grouped row with the
decoded column, under every placement. -/
theorem grouped_is_bf16_on_decoded (dec : W4Col → GEMM.ColData) (g : Nat → Nat × Nat) (l p : Nat → Nat)
    (a : GEMM.RowData) (w : W4Col) (steps : Nat) :
    groupedRowW4 dec g l p a w steps = groupedRow g l p a (dec w) steps := rfl

/-- **R4: grouped == standalone**: the dense bf16 class `kfold` on the decoded column. -/
theorem grouped_eq_dense (dec : W4Col → GEMM.ColData) (g : Nat → Nat × Nat) (l p : Nat → Nat)
    (a : GEMM.RowData) (w : W4Col) (steps : Nat) :
    groupedRowW4 dec g l p a w steps = GEMM.kfold a (dec w) steps := rfl

/-- **Expert-load, grouping and position independence (R2)**. -/
theorem grouped_placement_irrelevant (dec : W4Col → GEMM.ColData) (g₁ g₂ : Nat → Nat × Nat) (l₁ l₂ p₁ p₂ : Nat → Nat)
    (a : GEMM.RowData) (w : W4Col) (steps : Nat) :
    groupedRowW4 dec g₁ l₁ p₁ a w steps = groupedRowW4 dec g₂ l₂ p₂ a w steps := rfl

/-- **The k-step is a placement**: a 256-element stage (16 `mma16` steps, the narrow token tiles) and a 128-element stage
(8 steps) give the same tile for the same K (`nblk` 256-element stages are `2 nblk` 128-element ones), from any carried
accumulator, under any two records and stage counts. -/
theorem stage_width_irrelevant (c₁ c₂ : GEMM.Config) (S₁ S₂ : Nat) (p q : GEMM.GTerm) (a : GEMM.RowData)
    (b : GEMM.ColData) (nblk : Nat) :
    GEMM.tileResult c₁ S₁ p a b 16 nblk = GEMM.tileResult c₂ S₂ q a b 8 (2 * nblk) := by
  rw [GEMM.tileResult_eq_kfold, GEMM.tileResult_eq_kfold]
  rw [show 2 * nblk * 8 = nblk * 16 by omega]

/-! ## The chains: the bf16 classes' terms -/

/-- GEMM1 of the class for a gated activation: the bf16 classes' chain on the accumulators. -/
def gemm1T (act : GAct) (g u : MTerm) : MTerm := gluT act g u

/-- GEMM1 for an ungated activation. -/
def gemm1UngatedT (act : UAct) (x : MTerm) : MTerm := actElemT act x

/-- GEMM2: the plain conversion of the accumulator (the dense bf16 class's output conversion). -/
def gemm2T (acc : MTerm) : MTerm := .cvt "bf16" acc

theorem gemm1_is_bf16_chain (act : GAct) (g u : MTerm) : gemm1T act g u = gluT act g u := rfl
theorem gemm1_silu_is_swiglu (g u : MTerm) : gemm1T .silu g u = swigluT g u := rfl
theorem gemm1_ungated_is_bf16_chain (act : UAct) (x : MTerm) : gemm1UngatedT act x = actElemT act x := rfl
theorem gemm1_relu2_is_relu2 (x : MTerm) : gemm1UngatedT .relu2 x = relu2T x := rfl

/-! ## The record space -/

/-- A W4A16 record (mirror of `blocks/swap_w4a16.is_w4a16_record`): the swapped 1-CTA record at the 128-row weight tile
(one weight row per transform thread) and a token tile of 8 / 16 / 32 / 64 / 128, no cluster, swizzle 1, no
in-cluster split, no in-CTA chunk fold. -/
def w4SwapOK (cfg : GEMM.Config) : Bool :=
  cfg.swapAb && cfg.tm == 128 &&
  (cfg.tn == 8 || cfg.tn == 16 || cfg.tn == 32 || cfg.tn == 64 || cfg.tn == 128) &&
  cfg.clusterM == 1 && cfg.clusterN == 1 && !cfg.twoCta && cfg.swizzle == 1 && cfg.clusterK == 1 && !cfg.ctaChunks

/-- The bf16 swapped records at the 128-row weight tile are W4A16 records: the class's space extends theirs by the wide
token tiles. -/
theorem bf16_swapped_128_are_w4 : (swappedSpace.filter (fun c => c.tm == 128)).all w4SwapOK = true := by decide

/-- A W4A16 record is never a dense record (the swapped flag). -/
theorem w4_not_dense (cfg : GEMM.Config) (h : w4SwapOK cfg = true) : GEMM.ConfigOK cfg = false := by
  cases hs : cfg.swapAb with
  | false => simp [w4SwapOK, hs] at h
  | true => simp [GEMM.ConfigOK, hs]

/-- No 192-token record (nor 256: neither is a record of the W4A16 body). -/
theorem w4_no_192 (cfg : GEMM.Config) (h : cfg.tn = 192) : w4SwapOK cfg = false := by
  simp [w4SwapOK, h]

theorem w4_no_256 (cfg : GEMM.Config) (h : cfg.tn = 256) : w4SwapOK cfg = false := by
  simp [w4SwapOK, h]

end BIK.MoEW4a16
