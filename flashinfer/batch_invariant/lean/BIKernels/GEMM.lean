/-!
# Shared K folds and block-scale fp8 GEMM

Attention uses the bf16 fold for its scores. Grouped MoE uses the same fold for bf16 and
decoded W4A16 weights, and separate fp8, MXFP8 and mixed MX folds for the corresponding MMA
instructions. Each fold applies an opaque hardware primitive in increasing K order.

FlashInfer's `gemm_fp8_nt_groupwise` uses `kblock128`. Each block starts a fresh fp8 fold,
then the epilogue combines the block partials with their scales in order. The launch model
below proves batch invariance for this per-row computation. `GEMMConfig` models its tiled
implementation and the configurations shared with grouped MoE.
-/
namespace BIK.GEMM

/-- A row of A (its data, opaque) and a column of B (opaque), addressed by K-step. -/
structure RowData where
  id : Nat
  deriving DecidableEq, Repr

structure ColData where
  id : Nat
  deriving DecidableEq, Repr

/-- Each MMA term reads the slices of row `a` and column `b` at step `t`, including the scale
slices for MX operands. The MXFP8 and mixed MX steps have distinct constructors for each
instruction width and operand format. Block-scale fp8 instead reads the row and column-block
scales explicitly and promotes each partial with a fused multiply-add. -/
inductive GTerm where
  | zero
  | mma16 (acc : GTerm) (a : RowData) (t : Nat) (b : ColData)
  | mma32 (acc : GTerm) (a : RowData) (t : Nat) (b : ColData)
  | mma32mx (acc : GTerm) (a : RowData) (t : Nat) (b : ColData)
  | mma64mx8 (acc : GTerm) (a : RowData) (t : Nat) (b : ColData)
  | mma32mxw48 (acc : GTerm) (a : RowData) (t : Nat) (b : ColData)
  | mma64mxw48 (acc : GTerm) (a : RowData) (t : Nat) (b : ColData)
  | mul (x y : GTerm)
  | fma (x y acc : GTerm)
  | cvt (fmt : String) (x : GTerm)
  | sfaBlk (a : RowData) (kb : Nat)
  | sfbBlk (b : ColData) (kb : Nat)
  | sfbBlk32 (b : ColData) (kb : Nat)
  deriving DecidableEq, Repr

/-- Fold the K-steps `t0, t0+1, ..., t0+n-1` in ascending order onto `acc`. -/
def foldSteps (a : RowData) (b : ColData) (acc : GTerm) (t0 : Nat) : Nat → GTerm
  | 0 => acc
  | n+1 => GTerm.mma16 (foldSteps a b acc t0 n) a (t0 + n) b

/-- Class `kfold`: `steps` K-steps from +0. -/
def kfold (a : RowData) (b : ColData) (steps : Nat) : GTerm :=
  foldSteps a b .zero 0 steps

/-- A K-step: the opaque primitive of a class (`mma16` for bf16, `mma32` for the fp8 formats). -/
abbrev KStep := GTerm → RowData → Nat → ColData → GTerm

def foldStepsG (step : KStep) (a : RowData) (b : ColData) (acc : GTerm) (t0 : Nat) : Nat → GTerm
  | 0 => acc
  | n+1 => step (foldStepsG step a b acc t0 n) a (t0 + n) b

def kfoldG (step : KStep) (a : RowData) (b : ColData) (steps : Nat) : GTerm :=
  foldStepsG step a b .zero 0 steps

def kfold32 (a : RowData) (b : ColData) (steps : Nat) : GTerm := kfoldG GTerm.mma32 a b steps

/-! ## The block-scale fp8 class `gemm.e4m3.kblock128` (`in_fmt = "e4m3_bs"`, `spec.reduction_blockscale`)

The same `mma32` step, folded in blocks: each 128-element K block is `stepsPerBlock` opaque steps from +0
(`blockPartial32`), and the partials are folded in block order from +0 with `fma (blockScale kb) (blockPartial32 kb) acc`
-- one correctly rounded multiply for the product of the two fp32 block scales (leaves the fold reads: the row's scale and
the column block's), one fused multiply-add per block. The chain is the conversion alone (`outputElem`). The kernel
implements this fold in `promoteLoop` in `GEMMConfig.lean`. -/

/-- `BLOCK_K / 32`: the opaque steps of one 128-element block (one fp8 smem stage of the body). -/
def stepsPerBlock : Nat := 4

/-- The partial of block `kb`: its `stepsPerBlock` steps, ascending, from +0. -/
def blockPartial32 (a : RowData) (b : ColData) (kb : Nat) : GTerm :=
  foldStepsG GTerm.mma32 a b .zero (kb * stepsPerBlock) stepsPerBlock

/-- `mul.rn(s_a[m, kb], s_b[n / 128, kb])`: the block's scale, one product. -/
def blockScale (a : RowData) (b : ColData) (kb : Nat) : GTerm := .mul (.sfaBlk a kb) (.sfbBlk b kb)

/-- Fold the first `n` block partials in block order onto `acc`: `acc' = fma(scale_kb, P_kb, acc)`. -/
def foldBlocks (a : RowData) (b : ColData) (acc : GTerm) : Nat → GTerm
  | 0 => acc
  | n+1 => GTerm.fma (blockScale a b n) (blockPartial32 a b n) (foldBlocks a b acc n)

/-- Class `gemm.e4m3.kblock128`: `KB = K / 128` blocks from +0. -/
def kblock128 (a : RowData) (b : ColData) (KB : Nat) : GTerm := foldBlocks a b .zero KB

/-- Promoting a block with its scales gives a different term from a plain fp8 or bf16 fold. -/
theorem kblock128_ne_kfold32 (a : RowData) (b : ColData) : kblock128 a b 1 ≠ kfold32 a b stepsPerBlock := by
  simp [kblock128, foldBlocks, kfold32, kfoldG, foldStepsG, stepsPerBlock]

theorem kblock128_ne_kfold (a : RowData) (b : ColData) : kblock128 a b 1 ≠ kfold a b stepsPerBlock := by
  simp [kblock128, foldBlocks, kfold, foldSteps, stepsPerBlock]

/-- Each additional block contributes a distinct promotion step. -/
theorem kblock128_depends_on_blocks (a : RowData) (b : ColData) : kblock128 a b 1 ≠ kblock128 a b 2 := by
  simp [kblock128, foldBlocks]

/-! ## MXFP8 and mixed MX folds for grouped MoE -/

def kfoldMX8 (a : RowData) (b : ColData) (steps : Nat) : GTerm := kfoldG GTerm.mma32mx a b steps
def kfoldMX8K64 (a : RowData) (b : ColData) (steps : Nat) : GTerm := kfoldG GTerm.mma64mx8 a b steps
def kfoldMXW48 (a : RowData) (b : ColData) (steps : Nat) : GTerm := kfoldG GTerm.mma32mxw48 a b steps
def kfoldMXW48K64 (a : RowData) (b : ColData) (steps : Nat) : GTerm := kfoldG GTerm.mma64mxw48 a b steps

theorem kfoldMX8K64_ne_kfoldMX8 (a : RowData) (b : ColData) : kfoldMX8K64 a b 1 ≠ kfoldMX8 a b 2 := by
  simp [kfoldMX8K64, kfoldMX8, kfoldG, foldStepsG]

theorem kfoldMXW48_ne_kfoldMX8 (a : RowData) (b : ColData) : kfoldMXW48 a b 1 ≠ kfoldMX8 a b 1 := by
  simp [kfoldMXW48, kfoldMX8, kfoldG, foldStepsG]

theorem kfoldMXW48K64_ne_kfoldMXW48 (a : RowData) (b : ColData) : kfoldMXW48K64 a b 1 ≠ kfoldMXW48 a b 2 := by
  simp [kfoldMXW48K64, kfoldMXW48, kfoldG, foldStepsG]

theorem kfoldMXW48K64_ne_kfoldMX8K64 (a : RowData) (b : ColData) : kfoldMXW48K64 a b 1 ≠ kfoldMX8K64 a b 1 := by
  simp [kfoldMXW48K64, kfoldMX8K64, kfoldG, foldStepsG]

/-! ## Semantics: any interpretation of the primitives -/

structure Prims (α : Type) where
  zero : α
  mma16 : α → RowData → Nat → ColData → α
  mma32 : α → RowData → Nat → ColData → α
  mma32mx : α → RowData → Nat → ColData → α
  mma64mx8 : α → RowData → Nat → ColData → α
  mma32mxw48 : α → RowData → Nat → ColData → α
  mma64mxw48 : α → RowData → Nat → ColData → α
  mul : α → α → α
  fma : α → α → α → α
  cvt : String → α → α
  sfaBlk : RowData → Nat → α
  sfbBlk : ColData → Nat → α
  sfbBlk32 : ColData → Nat → α

variable {α : Type}

def eval (P : Prims α) : GTerm → α
  | .zero => P.zero
  | .mma16 acc a t b => P.mma16 (eval P acc) a t b
  | .mma32 acc a t b => P.mma32 (eval P acc) a t b
  | .mma32mx acc a t b => P.mma32mx (eval P acc) a t b
  | .mma64mx8 acc a t b => P.mma64mx8 (eval P acc) a t b
  | .mma32mxw48 acc a t b => P.mma32mxw48 (eval P acc) a t b
  | .mma64mxw48 acc a t b => P.mma64mxw48 (eval P acc) a t b
  | .mul x y => P.mul (eval P x) (eval P y)
  | .fma x y acc => P.fma (eval P x) (eval P y) (eval P acc)
  | .cvt f x => P.cvt f (eval P x)
  | .sfaBlk a kb => P.sfaBlk a kb
  | .sfbBlk b kb => P.sfbBlk b kb
  | .sfbBlk32 b kb => P.sfbBlk32 b kb

/-- **R1 determinism** at the semantic level: evaluation is a function; two executions of the same term under the
same interpretation agree. -/
theorem determinism (P : Prims α) (t : GTerm) : eval P t = eval P t := rfl

/-- The shared mainloop zero-fills the K tail. If a zero-filled step preserves the accumulator,
padding leaves the evaluated bf16 fold unchanged. -/
theorem fold_pad (P : Prims α) (a : RowData) (b : ColData) (steps pad : Nat)
    (hz : ∀ (acc : α) (t : Nat), steps ≤ t → P.mma16 acc a t b = acc) :
    eval P (foldSteps a b .zero 0 (steps + pad)) = eval P (foldSteps a b .zero 0 steps) := by
  induction pad with
  | zero => rfl
  | succ p ih =>
      show eval P (GTerm.mma16 (foldSteps a b .zero 0 (steps + p)) a (0 + (steps + p)) b) = _
      simp only [eval, ih]
      exact hz _ _ (by omega)

/-- The same padding argument for a grouped kernel with an arbitrary MMA step. -/
theorem fold_padG (P : Prims α) (step : KStep) (pstep : α → RowData → Nat → ColData → α)
    (hstep : ∀ (acc : GTerm) (a : RowData) (t : Nat) (b : ColData), eval P (step acc a t b) = pstep (eval P acc) a t b)
    (a : RowData) (b : ColData) (steps pad : Nat)
    (hz : ∀ (acc : α) (t : Nat), steps ≤ t → pstep acc a t b = acc) :
    eval P (kfoldG step a b (steps + pad)) = eval P (kfoldG step a b steps) := by
  unfold kfoldG
  induction pad with
  | zero => rfl
  | succ p ih =>
      show eval P (step (foldStepsG step a b .zero 0 (steps + p)) a (0 + (steps + p)) b) = _
      rw [hstep, ih]
      exact hz _ _ (by omega)

/-- Block-scale fp8 applies all scaling inside the fold, leaving a single output conversion. -/
def outputElem (fmt : String) (acc : GTerm) : GTerm := .cvt fmt acc

def outputKblock (fmt : String) (a : RowData) (b : ColData) (KB : Nat) : GTerm :=
  outputElem fmt (kblock128 a b KB)

/-! ## The batched launch: R2 in all its forms -/

/-- The per-row kernel is a function of the row's data and the weight; the launch applies it to every row. There is
no batch parameter inside `kernelRow`: that is the property. -/
def kernelRow (cls : RowData → ColData → GTerm) (row : RowData) (b : ColData) : GTerm := cls row b

def launch (M : Nat) (rows : Fin M → RowData) (cls : RowData → ColData → GTerm) (b : ColData) (r : Fin M) : GTerm :=
  kernelRow cls (rows r) b

/-- **Batch invariance**: equal rows give equal outputs whatever the batch size, position, or other rows. -/
theorem batch_invariance (cls : RowData → ColData → GTerm) (b : ColData) {M₁ M₂ : Nat}
    (rows₁ : Fin M₁ → RowData) (rows₂ : Fin M₂ → RowData) (r₁ : Fin M₁) (r₂ : Fin M₂)
    (h : rows₁ r₁ = rows₂ r₂) : launch M₁ rows₁ cls b r₁ = launch M₂ rows₂ cls b r₂ := by
  simp only [launch, kernelRow, h]

/-- **Permutation invariance**: permuting the rows permutes the outputs row-wise. -/
theorem permutation_invariance (cls : RowData → ColData → GTerm) (b : ColData) {M : Nat}
    (rows : Fin M → RowData) (σ : Fin M → Fin M) (r : Fin M) :
    launch M (rows ∘ σ) cls b r = launch M rows cls b (σ r) := rfl

/-- **Sub-batch invariance**: any selection of `k` rows reproduces exactly those rows' outputs. -/
theorem subbatch_invariance (cls : RowData → ColData → GTerm) (b : ColData) {M k : Nat}
    (rows : Fin M → RowData) (sel : Fin k → Fin M) (i : Fin k) :
    launch k (rows ∘ sel) cls b i = launch M rows cls b (sel i) := rfl

/-- The block-scale class is a launch of a per-row function too (its scales are the row's and the column block's:
`kblock128` reads `a` and `b` alone), so `batch_invariance`, `permutation_invariance` and `subbatch_invariance` apply to
it unchanged. -/
theorem kblock_launch_is_per_row (KB : Nat) (M : Nat) (rows : Fin M → RowData) (b : ColData) (r : Fin M) :
    launch M rows (fun a b => kblock128 a b KB) b r = kblock128 (rows r) b KB := rfl

/-! ## NVFP4 instruction selection for grouped MoE

`MoENvfp4.expertClassesK128` chooses the instruction width for each expert weight using
`schedule.fp4_class_for`. The choice depends only on the weight shape. -/

def chunksForStep (step N K : Nat) : Nat :=
  if (N + 31) / 32 ≥ 256 then 1 else
  let budget := K / (16 * N)
  let rec go (C fuel : Nat) : Nat :=
    match fuel with
    | 0 => C
    | f+1 => if C * 2 ≤ min budget 128 ∧ K % (step * C * 2) = 0 ∧ K / (C * 2) ≥ 256 then go (C * 2) f else C
  go 1 8

def chunksForFp4K128 (N K : Nat) : Nat := chunksForStep 128 N K

def fp4ClassK128 (N K : Nat) : Bool := chunksForFp4K128 N K == 1

end BIK.GEMM
