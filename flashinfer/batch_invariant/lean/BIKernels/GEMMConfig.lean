import BIKernels.GEMM

/-!
# Configuration invariance for grouped GEMM and block-scale fp8 GEMM

The grouped MoE proofs use the configuration record and tile models below to compare a grouped
placement with the corresponding K fold. The generated MXFP8 and mixed MX configuration tables
provide the reference spaces for the grouped kernels' membership checks. The native block-scale
fp8 kernel uses its own promotion loop (`promoteLoop`) and configuration predicate (`ConfigOKFp8BS`).

The model resets the accumulator on each tile. Tile ownership, visiting order and pipeline stage
count do not affect the sequence of K steps. This assumes that the selected hardware variants of
an MMA step compute the same per-element function, including when the operands are exchanged.
-/
namespace BIK.GEMM

/-- Matches `Knobs.lean()` in `flashinfer/gemm/batch_invariant/generator.py`. The configuration
predicates also check the split and swapped-tile fields when comparing grouped and dense records. -/
structure Config where
  tm : Nat
  tn : Nat
  clusterM : Nat
  clusterN : Nat
  twoCta : Bool
  rasterM : Bool
  swizzle : Nat
  ctaChunks : Bool
  clusterK : Nat
  swapAb : Bool
  deriving DecidableEq, Repr

/-- The in-CTA chunk fold's knob constraint (mirror of the `cta_chunks` clause of `Knobs.well_formed`): a dense record
(no in-cluster split, no swapped tile, no B-reuse tile) whose TMEM running sum fits next to the accumulator stages, tile N
at most `maxTn` (`generator.CTA_CHUNKS_MAX_TN`: 256, or 192 for the sm_100 block-scaled class under the 512-column
budget with the scale-factor columns). -/
def CtaChunksOK (maxTn : Nat) (c : Config) : Bool :=
  !c.ctaChunks || (c.clusterK == 1 && !c.swapAb && c.tm != 512 && c.tn ≤ maxTn)

/-- The kernel body's static knob constraints (mirror of `Knobs.well_formed` and of the decode tiles `knob_product`
prunes, `generator.PRUNED_DENSE`): tile M 64/128 for 1-CTA, 128/256 for 2-CTA MMA; tile N 32..256 step 32, or the
decode tiles 16 (both CTA groups but the 256-row 2-CTA pair) and 8 (the 64-row 1-CTA tile); power-of-two cluster
dims, at most 16 CTAs, even cluster M with 2-CTA MMA and swizzle 1/2/4/8. -/
def ConfigOK (c : Config) : Bool :=
  (if c.twoCta then c.tm == 128 || c.tm == 256 else c.tm == 64 || c.tm == 128) &&
  ((32 ≤ c.tn && c.tn ≤ 256 && c.tn % 32 == 0) || (c.tn == 16 && !(c.twoCta && c.tm == 256)) || (c.tn == 8 && !c.twoCta && c.tm == 64)) &&
  (c.clusterM == 1 || c.clusterM == 2 || c.clusterM == 4 || c.clusterM == 8 || c.clusterM == 16) &&
  (c.clusterN == 1 || c.clusterN == 2 || c.clusterN == 4 || c.clusterN == 8 || c.clusterN == 16) &&
  (c.clusterM * c.clusterN ≤ 16) && (!c.twoCta || c.clusterM % 2 == 0) &&
  (c.swizzle == 1 || c.swizzle == 2 || c.swizzle == 4 || c.swizzle == 8) && (c.clusterK == 1) && (!c.swapAb) &&
  CtaChunksOK 256 c

/-- The block-scaled classes' knob constraints (mirror of `Knobs.well_formed` for the MXFP8 formats): power-of-two cluster
dims of at most 4 (a scale-factor tile multicasts to at most 4 CTAs), at most 16 CTAs, even cluster M with 2-CTA MMA,
swizzle 1/2/4/8; MMA M 128 (1-CTA) / 256 (2-CTA) -- the scale-factor atom spans 128 rows -- or, where `breuse`, the
512-row B-reuse tiler on the 2-CTA instruction (two instructions per K step on the tile's halves sharing one B fragment,
dense records only); tile N 64 / 128 / 192 / 256, or for the swapped decode record (`swapAb`: no N cluster, no in-cluster
split) the narrow token tiles 8 / 16 / 32 on the 1-CTA instruction or, where `wideSwap` (the UE8M0 formats), the 64-wide one
on either; the in-cluster split `clusterK` 2 / 4 on a 1-CTA (1, 1) cluster with tile N at most 128 / 64 (the mailbox); the
in-CTA chunk fold under `maxTn`. The generated `gemm_*_space_ok` theorems check every emitted record against it. -/
def ConfigOKBlockScaled (breuse wideSwap : Bool) (maxTn : Nat) (c : Config) : Bool :=
  (c.clusterM == 1 || c.clusterM == 2 || c.clusterM == 4) && (c.clusterN == 1 || c.clusterN == 2 || c.clusterN == 4) &&
  (c.clusterM * c.clusterN ≤ 16) && (!c.twoCta || c.clusterM % 2 == 0) &&
  (c.swizzle == 1 || c.swizzle == 2 || c.swizzle == 4 || c.swizzle == 8) &&
  ((if c.twoCta then c.tm == 256 else c.tm == 128) || (breuse && c.tm == 512 && c.twoCta && !c.swapAb && c.clusterK == 1)) &&
  (c.clusterK == 1 || c.clusterK == 2 || c.clusterK == 4) &&
  (if c.swapAb then
      c.clusterN == 1 && c.clusterK == 1 && (((c.tn == 8 || c.tn == 16 || c.tn == 32) && !c.twoCta) || (wideSwap && c.tn == 64))
    else (c.tn == 64 || c.tn == 128 || c.tn == 192 || c.tn == 256)) &&
  (c.clusterK == 1 || (c.clusterM == 1 && c.clusterN == 1 && !c.twoCta && c.tn ≤ (if c.clusterK == 4 then 64 else 128))) &&
  CtaChunksOK maxTn c

/-- `gemm.mxfp8.*` (the sm_100 / sm_103 instruction): no B-reuse, the in-CTA chunk fold up to tile N 192. -/
def ConfigOKMx8 (c : Config) : Bool := ConfigOKBlockScaled false true 192 c

/-- `gemm.mxfp8.*64` (the sm_107 instruction): the B-reuse records, the in-CTA chunk fold at every tile N. -/
def ConfigOKMx8K64 (c : Config) : Bool := ConfigOKBlockScaled true true 256 c

/-- Grouped NVFP4 uses narrow token tiles. Grouped MXFP4 also admits the 64-wide tile. -/
def ConfigOKNvfp4 (c : Config) : Bool := ConfigOKBlockScaled false false 192 c
def ConfigOKMx4 (c : Config) : Bool := ConfigOKBlockScaled false true 192 c

/-- The mixed MX classes (e2m1 weights against e4m3 activations, UE8M0 scales per 32 on both): the sm_100 class on the
MXFP8 class's records (the 64-wide swapped token tile, the in-CTA chunk fold up to tile N 192), the sm_107 class with
the B-reuse records and the in-CTA chunk fold at every tile N. -/
def ConfigOKMxW48 (c : Config) : Bool := ConfigOKBlockScaled false true 192 c
def ConfigOKMxW48K64 (c : Config) : Bool := ConfigOKBlockScaled true true 256 c

/-- The block-scale fp8 class's knob constraints (mirror of `Knobs.well_formed("e4m3_bs")`): a 128-row CTA tile (MMA M 128
1-CTA / 256 2-CTA), tile N 16 / 32 / 64 / 128 / 256 with the 16-wide tile on the 1-CTA instruction only,
the dense classes' cluster / raster / swizzle constraints, and no in-cluster
split, swapped tile or in-CTA chunk fold (the class has no split variant). The generated `gemm_fp8bs_space_ok` checks every
emitted record against it. -/
def ConfigOKFp8BS (c : Config) : Bool :=
  (if c.twoCta then c.tm == 256 else c.tm == 128) &&
  (c.tn == 16 || c.tn == 32 || c.tn == 64 || c.tn == 128 || c.tn == 256) && (32 ≤ c.tn || !c.twoCta) &&
  (c.clusterM == 1 || c.clusterM == 2 || c.clusterM == 4 || c.clusterM == 8 || c.clusterM == 16) &&
  (c.clusterN == 1 || c.clusterN == 2 || c.clusterN == 4 || c.clusterN == 8 || c.clusterN == 16) &&
  (c.clusterM * c.clusterN ≤ 16) && (!c.twoCta || c.clusterM % 2 == 0) &&
  (c.swizzle == 1 || c.swizzle == 2 || c.swizzle == 4 || c.swizzle == 8) && (c.clusterK == 1) && (!c.swapAb) && (!c.ctaChunks)

/-- `foldSteps` splits anywhere: `m + n` steps from `t0` are `m` steps, then `n` from `t0 + m`. -/
theorem foldSteps_add (a : RowData) (b : ColData) (acc : GTerm) (t0 m n : Nat) :
    foldSteps a b acc t0 (m + n) = foldSteps a b (foldSteps a b acc t0 m) (t0 + m) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    show foldSteps a b acc t0 (m + n + 1) = _
    simp [foldSteps, ih, Nat.add_assoc]

/-- The mainloop: `nblk` K-blocks of `kb` steps; block `blk` goes through smem stage `blk % S`. The stage is a buffer
index only. The loop consumes blocks in ascending order and steps in ascending order within each block. -/
def kblockLoop (a : RowData) (b : ColData) (kb S : Nat) (acc : GTerm) : Nat → GTerm
  | 0 => acc
  | blk+1 =>
    let _stage := blk % S
    foldSteps a b (kblockLoop a b kb S acc blk) (blk * kb) kb

theorem kblockLoop_eq_foldSteps (a : RowData) (b : ColData) (kb S : Nat) (acc : GTerm) (nblk : Nat) :
    kblockLoop a b kb S acc nblk = foldSteps a b acc 0 (nblk * kb) := by
  induction nblk with
  | zero => rw [Nat.zero_mul]; rfl
  | succ n ih =>
    simp only [kblockLoop, ih]
    rw [Nat.add_mul, Nat.one_mul, foldSteps_add, Nat.zero_add]

/-- **k-block pipeline = the class**, for every stage count and block size. -/
theorem kblockLoop_eq_kfold (a : RowData) (b : ColData) (kb S nblk : Nat) :
    kblockLoop a b kb S .zero nblk = kfold a b (nblk * kb) := by
  unfold kfold; exact kblockLoop_eq_foldSteps a b kb S .zero nblk

/-- `foldStepsG` splits anywhere, at any step. -/
theorem foldStepsG_add (step : KStep) (a : RowData) (b : ColData) (acc : GTerm) (t0 m n : Nat) :
    foldStepsG step a b acc t0 (m + n) = foldStepsG step a b (foldStepsG step a b acc t0 m) (t0 + m) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    show foldStepsG step a b acc t0 (m + n + 1) = _
    simp [foldStepsG, ih, Nat.add_assoc]

/-- The same loop for a grouped GEMM with an arbitrary opaque K step. -/
def kblockLoopG (step : KStep) (a : RowData) (b : ColData) (kb S : Nat) (acc : GTerm) : Nat → GTerm
  | 0 => acc
  | blk+1 =>
    let _stage := blk % S
    foldStepsG step a b (kblockLoopG step a b kb S acc blk) (blk * kb) kb

theorem kblockLoopG_eq_foldStepsG (step : KStep) (a : RowData) (b : ColData) (kb S : Nat) (acc : GTerm) (nblk : Nat) :
    kblockLoopG step a b kb S acc nblk = foldStepsG step a b acc 0 (nblk * kb) := by
  induction nblk with
  | zero => rw [Nat.zero_mul]; rfl
  | succ n ih =>
    simp only [kblockLoopG, ih]
    rw [Nat.add_mul, Nat.one_mul, foldStepsG_add, Nat.zero_add]

theorem kblockLoopG_eq_kfoldG (step : KStep) (a : RowData) (b : ColData) (kb S nblk : Nat) :
    kblockLoopG step a b kb S .zero nblk = kfoldG step a b (nblk * kb) := by
  unfold kfoldG; exact kblockLoopG_eq_foldStepsG step a b kb S .zero nblk

/-- One output tile under `cfg`: the owning CTA (a function of the config) runs the k-block loop from a reset
accumulator. `prev` is whatever that CTA's accumulator held from the previous tile of its persistent schedule. -/
def tileResult (cfg : Config) (S : Nat) (_prev : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) : GTerm :=
  let _owner := (cfg.tm, cfg.tn, cfg.clusterM, cfg.clusterN, cfg.twoCta, cfg.rasterM, cfg.swizzle, cfg.clusterK, cfg.swapAb)
  kblockLoop a b kb S .zero nblk

/-- **Accumulator reset**: the persistent schedule leaves no trace in a tile's result. -/
theorem tileResult_reset (cfg : Config) (S : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResult cfg S p a b kb nblk = tileResult cfg S q a b kb nblk := rfl

/-- Every tile result is the class term. -/
theorem tileResult_eq_kfold (cfg : Config) (S : Nat) (p : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResult cfg S p a b kb nblk = kfold a b (nblk * kb) := by
  unfold tileResult; exact kblockLoop_eq_kfold a b kb S nblk

/-- **Config invariance (R3) of the tiled GEMM.** Any two configurations, any two stage counts, any carried
accumulators: the same per-element term, hence (by `eval`) the same bits under any interpretation of `mma16` -- which
is where the hardware hypothesis enters: the instruction variants of both configurations must have the same
interpretation. -/
theorem config_invariance (c₁ c₂ : Config) (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResult c₁ S₁ p a b kb nblk = tileResult c₂ S₂ q a b kb nblk := by
  rw [tileResult_eq_kfold, tileResult_eq_kfold]

/-- The grouped MoE proofs instantiate this theorem on their configuration spaces. -/
theorem space_invariant (space : List Config) :
    ∀ c₁ ∈ space, ∀ c₂ ∈ space, ∀ (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat),
      tileResult c₁ S₁ p a b kb nblk = tileResult c₂ S₂ q a b kb nblk :=
  fun c₁ _ c₂ _ S₁ S₂ p q a b kb nblk => config_invariance c₁ c₂ S₁ S₂ p q a b kb nblk

/-! ## Grouped fp8 and MX tiles

`tileResultG` models the per-element accumulator before the MoE epilogue. Each format
instantiates it with its own MMA step. -/

def tileResultG (step : KStep) (cfg : Config) (S : Nat) (_prev : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) : GTerm :=
  let _owner := (cfg.tm, cfg.tn, cfg.clusterM, cfg.clusterN, cfg.twoCta, cfg.rasterM, cfg.swizzle, cfg.clusterK, cfg.swapAb)
  kblockLoopG step a b kb S .zero nblk

theorem tileResultG_eq_kfoldG (step : KStep) (cfg : Config) (S : Nat) (p : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResultG step cfg S p a b kb nblk = kfoldG step a b (nblk * kb) := by
  unfold tileResultG; exact kblockLoopG_eq_kfoldG step a b kb S nblk

theorem config_invarianceG (step : KStep) (c₁ c₂ : Config) (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResultG step c₁ S₁ p a b kb nblk = tileResultG step c₂ S₂ q a b kb nblk := by
  rw [tileResultG_eq_kfoldG, tileResultG_eq_kfoldG]

def tileResult32 (cfg : Config) (S : Nat) (prev : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) : GTerm :=
  tileResultG GTerm.mma32 cfg S prev a b kb nblk

theorem tileResult32_eq_kfold32 (cfg : Config) (S : Nat) (p : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResult32 cfg S p a b kb nblk = kfold32 a b (nblk * kb) := tileResultG_eq_kfoldG GTerm.mma32 cfg S p a b kb nblk

theorem config_invariance32 (c₁ c₂ : Config) (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResult32 c₁ S₁ p a b kb nblk = tileResult32 c₂ S₂ q a b kb nblk := config_invarianceG GTerm.mma32 c₁ c₂ S₁ S₂ p q a b kb nblk

theorem space_invariant32 (space : List Config) :
    ∀ c₁ ∈ space, ∀ c₂ ∈ space, ∀ (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat),
      tileResult32 c₁ S₁ p a b kb nblk = tileResult32 c₂ S₂ q a b kb nblk :=
  fun c₁ _ c₂ _ S₁ S₂ p q a b kb nblk => config_invariance32 c₁ c₂ S₁ S₂ p q a b kb nblk

def tileResultMX8 (cfg : Config) (S : Nat) (prev : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) : GTerm :=
  tileResultG GTerm.mma32mx cfg S prev a b kb nblk

theorem tileResultMX8_eq_kfoldMX8 (cfg : Config) (S : Nat) (p : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResultMX8 cfg S p a b kb nblk = kfoldMX8 a b (nblk * kb) := tileResultG_eq_kfoldG GTerm.mma32mx cfg S p a b kb nblk

theorem config_invarianceMX8 (c₁ c₂ : Config) (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResultMX8 c₁ S₁ p a b kb nblk = tileResultMX8 c₂ S₂ q a b kb nblk :=
  config_invarianceG GTerm.mma32mx c₁ c₂ S₁ S₂ p q a b kb nblk

theorem space_invariantMX8 (space : List Config) :
    ∀ c₁ ∈ space, ∀ c₂ ∈ space, ∀ (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat),
      tileResultMX8 c₁ S₁ p a b kb nblk = tileResultMX8 c₂ S₂ q a b kb nblk :=
  fun c₁ _ c₂ _ S₁ S₂ p q a b kb nblk => config_invarianceMX8 c₁ c₂ S₁ S₂ p q a b kb nblk

def tileResultMX8K64 (cfg : Config) (S : Nat) (prev : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) : GTerm :=
  tileResultG GTerm.mma64mx8 cfg S prev a b kb nblk

theorem tileResultMX8K64_eq_kfoldMX8K64 (cfg : Config) (S : Nat) (p : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResultMX8K64 cfg S p a b kb nblk = kfoldMX8K64 a b (nblk * kb) :=
  tileResultG_eq_kfoldG GTerm.mma64mx8 cfg S p a b kb nblk

theorem config_invarianceMX8K64 (c₁ c₂ : Config) (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResultMX8K64 c₁ S₁ p a b kb nblk = tileResultMX8K64 c₂ S₂ q a b kb nblk :=
  config_invarianceG GTerm.mma64mx8 c₁ c₂ S₁ S₂ p q a b kb nblk

theorem space_invariantMX8K64 (space : List Config) :
    ∀ c₁ ∈ space, ∀ c₂ ∈ space, ∀ (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat),
      tileResultMX8K64 c₁ S₁ p a b kb nblk = tileResultMX8K64 c₂ S₂ q a b kb nblk :=
  fun c₁ _ c₂ _ S₁ S₂ p q a b kb nblk => config_invarianceMX8K64 c₁ c₂ S₁ S₂ p q a b kb nblk

/-- The mixed classes' tile model: the same statements at the mixed steps. -/
def tileResultMXW48 (cfg : Config) (S : Nat) (prev : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) : GTerm :=
  tileResultG GTerm.mma32mxw48 cfg S prev a b kb nblk

theorem tileResultMXW48_eq_kfoldMXW48 (cfg : Config) (S : Nat) (p : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResultMXW48 cfg S p a b kb nblk = kfoldMXW48 a b (nblk * kb) := tileResultG_eq_kfoldG GTerm.mma32mxw48 cfg S p a b kb nblk

theorem config_invarianceMXW48 (c₁ c₂ : Config) (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResultMXW48 c₁ S₁ p a b kb nblk = tileResultMXW48 c₂ S₂ q a b kb nblk :=
  config_invarianceG GTerm.mma32mxw48 c₁ c₂ S₁ S₂ p q a b kb nblk

theorem space_invariantMXW48 (space : List Config) :
    ∀ c₁ ∈ space, ∀ c₂ ∈ space, ∀ (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat),
      tileResultMXW48 c₁ S₁ p a b kb nblk = tileResultMXW48 c₂ S₂ q a b kb nblk :=
  fun c₁ _ c₂ _ S₁ S₂ p q a b kb nblk => config_invarianceMXW48 c₁ c₂ S₁ S₂ p q a b kb nblk

def tileResultMXW48K64 (cfg : Config) (S : Nat) (prev : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) : GTerm :=
  tileResultG GTerm.mma64mxw48 cfg S prev a b kb nblk

theorem tileResultMXW48K64_eq_kfoldMXW48K64 (cfg : Config) (S : Nat) (p : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResultMXW48K64 cfg S p a b kb nblk = kfoldMXW48K64 a b (nblk * kb) := tileResultG_eq_kfoldG GTerm.mma64mxw48 cfg S p a b kb nblk

theorem config_invarianceMXW48K64 (c₁ c₂ : Config) (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat) :
    tileResultMXW48K64 c₁ S₁ p a b kb nblk = tileResultMXW48K64 c₂ S₂ q a b kb nblk :=
  config_invarianceG GTerm.mma64mxw48 c₁ c₂ S₁ S₂ p q a b kb nblk

theorem space_invariantMXW48K64 (space : List Config) :
    ∀ c₁ ∈ space, ∀ c₂ ∈ space, ∀ (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (kb nblk : Nat),
      tileResultMXW48K64 c₁ S₁ p a b kb nblk = tileResultMXW48K64 c₂ S₂ q a b kb nblk :=
  fun c₁ _ c₂ _ S₁ S₂ p q a b kb nblk => config_invarianceMXW48K64 c₁ c₂ S₁ S₂ p q a b kb nblk

/-! ## The block-scale fp8 tile (`gemm.e4m3.kblock128`, `gemm/batch_invariant/blocks/blockscale_fp8.py`)

The MMA warp runs the dense lowering's one-stage fold
(`stepsPerBlock` steps from a reset accumulator; accumulator stage `kb % S`) for block `kb`, and the epilogue warps fold
the completed partial into their running sum with `fma(blockScale kb, P_kb, sum)` from +0, blocks ascending
(`promoteLoop`). `promoteLoop_eq_kblock128` shows the loop is the class for every stage count and block count, and the
tile model erases the configuration as for the other classes (which tile a CTA owns never enters the term). The generated
`gemmfp8bsloop*` cases conform the loop to the Python engine's per-block traces assembled by the block digit. The
assumption that the MMA variants agree for each block partial is separate from the promotion proof. -/

/-- The kernel's block loop: block `kb` through accumulator stage `kb % S`, its partial folded into the running sum. -/
def promoteLoop (a : RowData) (b : ColData) (S : Nat) : Nat → GTerm
  | 0 => .zero
  | kb+1 =>
    let _stage := kb % S
    GTerm.fma (blockScale a b kb) (foldStepsG GTerm.mma32 a b .zero (kb * stepsPerBlock) stepsPerBlock) (promoteLoop a b S kb)

/-- **The promotion loop computes the class**, for every stage count and block count. -/
theorem promoteLoop_eq_kblock128 (a : RowData) (b : ColData) (S KB : Nat) : promoteLoop a b S KB = kblock128 a b KB := by
  unfold kblock128
  induction KB with
  | zero => rfl
  | succ n ih => simp only [promoteLoop, foldBlocks, blockPartial32, ih]

def tileResultKB (cfg : Config) (S : Nat) (_prev : GTerm) (a : RowData) (b : ColData) (KB : Nat) : GTerm :=
  let _owner := (cfg.tm, cfg.tn, cfg.clusterM, cfg.clusterN, cfg.twoCta, cfg.rasterM, cfg.swizzle)
  promoteLoop a b S KB

theorem tileResultKB_reset (cfg : Config) (S : Nat) (p q : GTerm) (a : RowData) (b : ColData) (KB : Nat) :
    tileResultKB cfg S p a b KB = tileResultKB cfg S q a b KB := rfl

theorem tileResultKB_eq_kblock128 (cfg : Config) (S : Nat) (p : GTerm) (a : RowData) (b : ColData) (KB : Nat) :
    tileResultKB cfg S p a b KB = kblock128 a b KB := by
  unfold tileResultKB; exact promoteLoop_eq_kblock128 a b S KB

/-- **Config invariance (R3) of the block-scale class**: any two configurations, stage counts and carried accumulators give
the same per-element term; the hardware hypothesis is that the `kind::f8f6f4` variants of the space are one per-element
function (A2). -/
theorem config_invarianceKB (c₁ c₂ : Config) (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (KB : Nat) :
    tileResultKB c₁ S₁ p a b KB = tileResultKB c₂ S₂ q a b KB := by
  rw [tileResultKB_eq_kblock128, tileResultKB_eq_kblock128]

theorem space_invariantKB (space : List Config) :
    ∀ c₁ ∈ space, ∀ c₂ ∈ space, ∀ (S₁ S₂ : Nat) (p q : GTerm) (a : RowData) (b : ColData) (KB : Nat),
      tileResultKB c₁ S₁ p a b KB = tileResultKB c₂ S₂ q a b KB :=
  fun c₁ _ c₂ _ S₁ S₂ p q a b KB => config_invarianceKB c₁ c₂ S₁ S₂ p q a b KB

/-- Through the chain (the conversion alone): the output element of a tile is the class's output. -/
theorem tileOutputKB_eq_outputKblock (fmt : String) (cfg : Config) (S : Nat) (p : GTerm) (a : RowData) (b : ColData) (KB : Nat) :
    outputElem fmt (tileResultKB cfg S p a b KB) = outputKblock fmt a b KB := by
  unfold outputKblock; rw [tileResultKB_eq_kblock128]

theorem outputKB_config_invariance (fmt : String) (c₁ c₂ : Config) (S₁ S₂ : Nat) (p q : GTerm)
    (a : RowData) (b : ColData) (KB : Nat) :
    outputElem fmt (tileResultKB c₁ S₁ p a b KB) = outputElem fmt (tileResultKB c₂ S₂ q a b KB) := by
  rw [config_invarianceKB c₁ c₂ S₁ S₂ p q a b KB]

theorem config_invarianceKB_bits {α : Type} (P : Prims α) (c₁ c₂ : Config) (S₁ S₂ : Nat) (p q : GTerm)
    (a : RowData) (b : ColData) (KB : Nat) :
    eval P (tileResultKB c₁ S₁ p a b KB) = eval P (tileResultKB c₂ S₂ q a b KB) := by
  rw [config_invarianceKB c₁ c₂ S₁ S₂ p q a b KB]

/-- A tile of the block-scale class is never a tile of the per-tensor fp8 class, whatever the configurations and stage
counts. -/
theorem tileResultKB_ne_kfold32 (cfg : Config) (S : Nat) (p : GTerm) (a : RowData) (b : ColData) :
    tileResultKB cfg S p a b 1 ≠ kfold32 a b stepsPerBlock := by
  rw [tileResultKB_eq_kblock128]; exact kblock128_ne_kfold32 a b

end BIK.GEMM
