-- Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
import BIKernels.GEMM
import BIKernels.Export

/-!
# Paged-KV attention: the classes `attention.bf16` / `attention.e4m3kv` / `attention.e5m2kv` / `attention.nvfp4kv` /
`attention.e4m3kv_th` / `attention.e5m2kv_th` (per head dim and mask mode) and the batch-invariance guarantees

Mirrors `flashinfer/attention/batch_invariant/spec.py`. The model is per logical row: the row's identity (its query token and
head, hence its own K / V) is the leaf index of every score and value term, so rows of different KV heads or requests are
different terms even when their values coincide, and the theorems quantify over every row. The mask mode is a class dimension:
a causal row at position `p` sees the keys `[lo, p + 1)` (`lo` from the optional window), a non-causal row sees every key of
its request, `[0, kvLen)`; the dataflow below is the same for both and only the visible set differs. Per logical row `(p, h)`
and output column `d` the dataflow is

* the score of key `k`: the GEMM's `kfold` over `D` (opaque `mma16` steps, `GEMM.kfold`);
* a **tile step** on the state `(m, l, O)`: row maximum (pairwise `fmax` tree over the tile's visible
  keys), `alpha = ex2(add(mul(m, c), mul(m', nc)))`, `p_k = ex2(fma(s_k, c, mul(m', nc)))` (masked
  keys absent), row sum (pairwise `add` tree), `l' = fma(l, alpha, r)`, `O' = mma`-fold of the
  bf16 `P` slices with `V` from `mul(O, alpha)` (one opaque `mma16` per 16 keys);
* a **chunk**: the tile steps of its present tiles, ascending, from the init `(-inf, +0, +0)`;
* the **row**: the present chunks merged in index order from the init state (`merge`);
* the epilogue `cvt_bf16(add(mul(O, div(1, l)), +0))`;
* the LSE member, a second output of the row's final `(m, l)`: `add(mul(m, c), lg2(l))` in base 2, its `mul` by
  `fp32(ln 2)` in base e (`lg2` opaque, like `ex2`);
* attention sinks, the member of a call with sinks: one more merge of the row's final `(m, l)` with a virtual key of the
  head's sink logit and zero value (`sinkMerge`), after the last chunk merge and before the epilogue, whose normaliser
  becomes `mul(a, div(1, l'))`; the LSE member is then `add(m', lg2(l'))`.

Both members are functions of the row's final state, so they exist in both mask modes: under the non-causal class a row's LSE
and its sink step read the fold over `[0, kvLen)` and depend on the request's key count, the head and the row's own query alone.
They exist for every KV cache format below as well. The per-tensor key scale is inside `c` and the token-head key scales
inside the scores, so the LSE is that of the scaled scores and the sink logit meets the scaled maximum; no value scale
enters `(m, l)` (`lse_free_of_value_scales`), and with sinks the per-tensor value scale follows the sink's normaliser
(`epilogueSink`). The members of a low-bit class are their own terms (`lse_depends_on_kv`, `sink_depends_on_kv`).

The fp8-KV classes (`Params.kv = "e4m3"` / `"e5m2"`; `""` is the bf16 class) are the same dataflow over an fp8 cache: every K
and V leaf is the cache value widened to bf16 exactly (`(widen <fmt> leaf)`), the key scale is inside the host constant `c`
(`c = fp32(sm_scale * k_scale * log2 e)`, a leaf of the term either way) and the epilogue multiplies the normalised row by
the value scale once before the rounding: `cvt_bf16(add(mul(mul(O, div(1, l)), v_scale), +0))`. Different leaves and a
different chain: different terms (`output_depends_on_kv`, `output_depends_on_kv_fmt`), hence different classes. The NVFP4-KV
class (`Params.kv = "nvfp4"`) has the leaves `(dq4 values block_scale)`: the e2m1 values of a slice times their e4m3 block scale
(one per 16 elements along the head dim: one score K-step, or block `d / 16` of a V column), exact in bf16, and the same chain.

The token-head-scale classes (`Params.kv = "e4m3th"` / `"e5m2th"`) take an fp8 cache with one binary32 scale per (token, KV
head) for K and one for V. The K and V leaves are the fp8-KV classes' exact widenings; each scale enters once per key: the
score of key `k` is `mul(s_k, sfk k)` (`scaledScore`) and the tile step -- maximum, `alpha`, probabilities, row sum -- runs
on the scaled scores; the PV operand of a visible key is `cvt_bf16(mul(p_k, sfv k))` (`scaledProb`) while the row sum keeps
the unscaled `p_k`; a masked key's operand is `+0` and its scales do not appear in the term (`masked_scales_absent`); the
epilogue is the bf16 class's. Different terms from the per-tensor fp8 classes, from each other and from the bf16 class
(`output_depends_on_kv_th`, `output_depends_on_kv_th_fmt`, `output_depends_on_kv_th_bf16`).

Tile and chunk boundaries are absolute multiples of `T` and `C`, functions of `D` only: the term of
a token depends on its position `p` and the window (causal) or its request's key count (non-causal), and on the head, never
on the batch, the page table (paged or ragged KV) or the configuration. What is modelled: the per-row dataflow, the split kernel's
workspace and fixup, the launch model (prefill batch / decode batch -> per-row terms). What is not, and
is covered by the hardware tests: the plumbing (TMA, TMEM, barriers), the instruction semantics (`mma16`,
`ex2`), and the null steps (a kernel's identity steps on rows whose tile has no visible key, exact
up to the sign of an exact-zero accumulator, erased by the epilogue's `add +0`).

The S-expression printer reproduces `term.sexpr` textually; `Cases.lean` (generated) checks
the Python spec's terms node for node by `native_decide`.
-/
namespace BIK.Attn
open BIK.GEMM

/-- Dataflow terms of the attention class. `score row k steps` is the GEMM `kfold` of `steps`
`mma16` K-steps (printed through `GTerm.sexpr`); `mma acc pslice vt d` is one PV K-step, its bf16 P
slice carried as the printed list of its 16 probability terms (the slice is opaque to the fold).
Commutative nodes print their operands sorted, as the Python printer does. -/
inductive ATerm where
  | const (c : String)
  | sym (s : String)
  | score (kv : String) (row k steps : Nat)
  | add (a b : ATerm)
  | mul (a b : ATerm)
  | fma (a b c : ATerm)
  | div (a b : ATerm)
  | fmax (a b : ATerm)
  | ex2 (a : ATerm)
  | cvt (fmt : String) (a : ATerm)
  | mma (acc : ATerm) (pslice : String) (kv : String) (vt d : Nat)
  | sfk (k : Nat)
  | sfv (k : Nat)
  deriving DecidableEq, Repr, Inhabited

/-- The K (B) slice leaf of score step `t` of key `k`: the fp8 key widened exactly (`(widen <fmt> (b t k))`), or the NVFP4
key's e2m1 values times their block scale of block `t` (`(dq4 (b t k) (sfb t k))`), as `term.sexpr` prints them. -/
def kLeaf (kv : String) (t k : Nat) : String :=
  if kv == "nvfp4" then s!"(dq4 (b {t} {k}) (sfb {t} {k}))" else s!"(widen {kv} (b {t} {k}))"

/-- The score fold of the low-bit-KV classes: the GEMM's `kfold` (`steps` `mma16` K-steps from +0) whose B (key) slice of every
step is the dequantized low-bit key (`kLeaf`). -/
def scoreW (kv : String) (row k : Nat) : Nat → String
  | 0 => "(const 0.0)"
  | n+1 => s!"(mma16 {scoreW kv row k n} (ab (a {row} {n}) {kLeaf kv n k}))"

/-- The V slice leaf of one PV step: the cache's bf16 values (`kv = ""`), the fp8 values widened exactly, or the NVFP4 values
times the keys' block scales of block `d / 16`. -/
def vLeaf (kv : String) (vt d : Nat) : String :=
  if kv == "" then s!"(op:v_slice {vt} {d})"
  else if kv == "nvfp4" then s!"(dq4 (op:v_slice {vt} {d}) (sfv {vt} {d / 16}))"
  else s!"(widen {kv} (op:v_slice {vt} {d}))"

/-- The fp8 format of a token-head-scale class (`"e4m3th"` / `"e5m2th"`); `none` for every other class. -/
def thBase (kv : String) : Option String :=
  if kv == "e4m3th" then some "e4m3" else if kv == "e5m2th" then some "e5m2" else none

/-- The format of a class's K / V leaves: the token-head-scale classes read their cache as the fp8-KV classes do. -/
def leafFmt (kv : String) : String := (thBase kv).getD kv

def ATerm.sexpr : ATerm → String
  | .const c => s!"(const {c})"
  | .sym s => s!"(sym {s})"
  | .score kv row k steps => if kv == "" then (kfold ⟨row⟩ ⟨k⟩ steps).sexpr else scoreW kv row k steps
  | .add a b => let (p, q) := sortPair a.sexpr b.sexpr; s!"(add {p} {q})"
  | .mul a b => let (p, q) := sortPair a.sexpr b.sexpr; s!"(mul {p} {q})"
  | .fma a b c => let (p, q) := sortPair a.sexpr b.sexpr; s!"(fma {p} {q} {c.sexpr})"
  | .div a b => s!"(div {a.sexpr} {b.sexpr})"
  | .fmax a b => let (p, q) := sortPair a.sexpr b.sexpr; s!"(fmax {p} {q})"
  | .ex2 a => s!"(ex2 {a.sexpr})"
  | .cvt f a => s!"(cvt {f} {a.sexpr})"
  | .mma acc ps kv vt d => s!"(mma16 {acc.sexpr} (op:pv_kslice (op:p_slice{ps}) {vLeaf kv vt d}))"
  | .sfk k => s!"(sfk {k})"
  | .sfv k => s!"(sfvt {k})"

/-- `spec.scaled_score`: the token-head-scale classes' score of key `k`, one `mul` of the fold by the key's scale. -/
def scaledScore (s : ATerm) (k : Nat) : ATerm := .mul s (.sfk k)

/-- `spec.scaled_prob`: the token-head-scale classes' PV operand of key `k`, the probability times the key's value scale and
then the operand's rounding to bf16. -/
def scaledProb (p : ATerm) (k : Nat) : ATerm := .cvt "bf16" (.mul p (.sfv k))

/-! ## Pairwise trees over the key digit (`canon._pairwise`: adjacent pairs, low index first,
absent leaves dropped) -/

def oComb (f : ATerm → ATerm → ATerm) : Option ATerm → Option ATerm → Option ATerm
  | none, b => b
  | some a, none => some a
  | some a, some b => some (f a b)

def pairUp (f : ATerm → ATerm → ATerm) : List (Option ATerm) → List (Option ATerm)
  | a :: b :: rest => oComb f a b :: pairUp f rest
  | l => l

/-- The tree over `2^n` leaves: `n` rounds of adjacent pairing. -/
def ptree (f : ATerm → ATerm → ATerm) : Nat → List (Option ATerm) → Option ATerm
  | 0, xs => xs.headD none
  | n+1, xs => ptree f n (pairUp f xs)

/-! ## The row, its tiles and chunks -/

/-- The fixed data of one logical row's dataflow: head dim as `steps = D/16`, tile `T = 2^tbits`,
chunk `C`, the row's position `p`, FlashInfer's `window_left` (negative = none), the row id of the Q
leaves, the output column `d`, the mask mode: `causal = true` gives the visible keys `[lo, p + 1)`,
`causal = false` gives `[0, kvLen)` (every key of the request; `p` and `win` do not enter), and the KV cache format `kv`
(`""` the bf16 class, `"e4m3"` / `"e5m2"` the fp8-KV classes, `"nvfp4"` the NVFP4-KV class, `"e4m3th"` / `"e5m2th"` the
token-head-scale classes). -/
structure Params where
  steps : Nat
  tbits : Nat
  C : Nat
  p : Nat
  win : Int
  row : Nat
  d : Nat
  causal : Bool
  kvLen : Nat
  kv : String

/-! The geometry of a row (visible keys, present tiles, present chunks) as functions of its visible range `[lo, L)`, which is
a function of `(causal, p, win, kvLen)` alone: the page table, the batch and the configuration do not enter. -/

def loOf (p : Nat) (win : Int) : Nat := if win < 0 then 0 else ((p : Int) - win).toNat

/-- The first visible key: the window's start under the causal class, `0` under the non-causal one. -/
def loMode (causal : Bool) (p : Nat) (win : Int) : Nat := if causal then loOf p win else 0

/-- One past the last visible key: `p + 1` under the causal class, the request's `kvLen` under the non-causal one. -/
def LMode (causal : Bool) (p kvLen : Nat) : Nat := if causal then p + 1 else kvLen

theorem LMode_true (p k : Nat) : LMode true p k = p + 1 := rfl
theorem LMode_false (p k : Nat) : LMode false p k = k := rfl
theorem loMode_true (p : Nat) (win : Int) : loMode true p win = loOf p win := rfl
theorem loMode_false (p : Nat) (win : Int) : loMode false p win = 0 := rfl

def visibleR (lo L k : Nat) : Bool := decide (lo ≤ k ∧ k < L)

/-- The causal keys of position `p` under the window `win`: `[loOf p win, p + 1)`. -/
def visibleG (p : Nat) (win : Int) : Nat → Bool := visibleR (loOf p win) (p + 1)

def tilePresentR (tbits lo L t : Nat) : Bool :=
  (List.range (2 ^ tbits)).any (fun i => visibleR lo L (t * 2 ^ tbits + i))

def tilesOfChunkR (tbits C lo L j : Nat) : List Nat :=
  ((List.range (C / 2 ^ tbits)).map (fun i => j * (C / 2 ^ tbits) + i)).filter (tilePresentR tbits lo L)

def presentChunksR (tbits C lo L : Nat) : List Nat :=
  (List.range ((L + C - 1) / C)).filter (fun j => !(tilesOfChunkR tbits C lo L j).isEmpty)

/-- What the dataflow reads of a row: its fixed dims, its visible range, its identity and its KV cache format. The mask mode and the request
metadata reach the term only through `lo` and `L` (`Params.core`). -/
structure Core where
  steps : Nat
  tbits : Nat
  C : Nat
  lo : Nat
  L : Nat
  row : Nat
  d : Nat
  kv : String

def Params.lo (P : Params) : Nat := loMode P.causal P.p P.win
def Params.L (P : Params) : Nat := LMode P.causal P.p P.kvLen
def Params.core (P : Params) : Core := ⟨P.steps, P.tbits, P.C, P.lo, P.L, P.row, P.d, P.kv⟩

def Core.T (G : Core) : Nat := 2 ^ G.tbits
def Core.visible (G : Core) (k : Nat) : Bool := visibleR G.lo G.L k
def Core.tilesOfChunk (G : Core) (j : Nat) : List Nat := tilesOfChunkR G.tbits G.C G.lo G.L j
def Core.presentChunks (G : Core) : List Nat := presentChunksR G.tbits G.C G.lo G.L

def Params.T (P : Params) : Nat := P.core.T
def Params.visible (P : Params) (k : Nat) : Bool := P.core.visible k
def Params.tilesOfChunk (P : Params) (j : Nat) : List Nat := P.core.tilesOfChunk j
def Params.presentChunks (P : Params) : List Nat := P.core.presentChunks

structure State where
  m : ATerm
  l : ATerm
  o : ATerm
  deriving DecidableEq, Repr, Inhabited

def c : ATerm := .sym "c"
def nc : ATerm := .sym "nc"
def initState : State := ⟨.const "-inf", .const "0.0", .const "0.0"⟩

/-- `spec.alpha_term`: `ex2(add(mul(m_old, c), mul(m_new, nc)))`. -/
def alphaTerm (mOld mNew : ATerm) : ATerm := .ex2 (.add (.mul mOld c) (.mul mNew nc))

/-- The PV fold of one tile from `o0`: one opaque step per 16 keys, the slice's bf16 probabilities
printed into the step (the Python term carries them as the `p_slice` operands). -/
def pvFold (kv : String) (o0 : ATerm) (pbf : List ATerm) (vt0 d : Nat) : ATerm :=
  let n := pbf.length / 16
  (List.range n).foldl (fun acc j =>
    let slice := (pbf.drop (16 * j)).take 16
    .mma acc (String.join (slice.map (fun q => " " ++ q.sexpr))) kv (vt0 + j) d) o0

/-- `spec.tile_step` on a present tile `t` of a row whose visible keys are `vis`: the one tile step of every attention
class, written once over the visible set (the causal and the non-causal rows give `visibleR lo L`, the explicit-key-set rows
their own key bits, the ranged rows of `AttentionRanges.lean` the causal keys united with their range) and the KV cache
format `kv`. The token-head-scale classes scale every visible key's score before the statistics and every visible key's
probability before the operand's rounding; a masked key has no score and the operand `+0`, so its scales are absent. -/
def tileStepV (kv : String) (steps tbits row d : Nat) (vis : Nat → Bool) (st : State) (t : Nat) : State :=
  let T := 2 ^ tbits
  let th := (thBase kv).isSome
  let fmt := leafFmt kv
  let scores : List (Option ATerm) :=
    (List.range T).map (fun i =>
      if vis (t * T + i) then
        let s := ATerm.score fmt row (t * T + i) steps
        some (if th then scaledScore s (t * T + i) else s)
      else none)
  let mT := (ptree ATerm.fmax tbits scores).getD (.const "-inf")
  let mNew := ATerm.fmax st.m mT
  let alpha := alphaTerm st.m mNew
  let nms := ATerm.mul mNew nc
  let probs : List (Option ATerm) := scores.map (fun s => s.map (fun s => .ex2 (.fma s c nms)))
  let rT := (ptree ATerm.add tbits probs).getD (.const "0.0")
  let lNew := ATerm.fma st.l alpha rT
  let pbf := (List.range T).map (fun i =>
    match probs.getD i none with
    | some q => if th then scaledProb q (t * T + i) else ATerm.cvt "bf16" q
    | none => ATerm.cvt "bf16" (.const "0.0"))
  let oNew := pvFold fmt (.mul st.o alpha) pbf (t * (T / 16)) d
  ⟨mNew, lNew, oNew⟩

/-- `spec.tile_step` on a present tile `t` of a row whose visible keys are a range `[lo, L)` (the causal and the non-causal
class). -/
def tileStep (P : Core) (st : State) (t : Nat) : State := tileStepV P.kv P.steps P.tbits P.row P.d P.visible st t

/-- `spec.merge`: the running state `a` with the finished chunk `b`. -/
def merge (a b : State) : State :=
  let m := ATerm.fmax a.m b.m
  let nms := ATerm.mul m nc
  let a1 := ATerm.ex2 (.add (.mul a.m c) nms)
  let a2 := ATerm.ex2 (.add (.mul b.m c) nms)
  ⟨m, .fma b.l a2 (.mul a.l a1), .fma b.o a2 (.mul a.o a1)⟩

/-- The per-chunk fold: the present tiles of chunk `j`, ascending, from the init state. -/
def chunkState (P : Core) (j : Nat) : State := (P.tilesOfChunk j).foldl (tileStep P) initState

/-- The fused (one-CTA) path: present chunks merged in index order from the init state. -/
def fused (P : Core) : State := P.presentChunks.foldl (fun acc j => merge acc (chunkState P j)) initState

/-- `spec.output_elem`: the bf16 class's chain (also the token-head-scale classes': their scales enter inside the tile
step), or the per-tensor-scale classes' with one `mul` by the value scale before the `add +0` and the rounding. -/
def epilogue (kv : String) (st : State) : ATerm :=
  let o := ATerm.mul st.o (.div (.const "1.0") st.l)
  let o := if kv == "" || (thBase kv).isSome then o else ATerm.mul o (.sym "v_scale")
  .cvt "bf16" (.add o (.const "0.0"))

def outputCore (P : Core) : ATerm := epilogue P.kv (fused P)

/-- The term of one output element of a row: the dataflow over the row's visible range. -/
def output (P : Params) : ATerm := outputCore P.core

/-- Under the causal class the request's key count does not reach the term (only the position and the window do). -/
theorem causal_output_ignores_kvLen (P : Params) (h : P.causal = true) (k : Nat) :
    output { P with kvLen := k } = output P := by
  simp [output, Params.core, Params.L, Params.lo, LMode, loMode, h]

/-- Under the non-causal class the position and the window do not reach the term (only the request's key count does). -/
theorem noncausal_output_ignores_position (P : Params) (h : P.causal = false) (p : Nat) (win : Int) :
    output { P with p := p, win := win } = output P := by
  simp [output, Params.core, Params.L, Params.lo, LMode, loMode, h]

/-! ## The LSE member (`spec.lse_term`) -/

/-- `lse2 = add(mul(m, c), lg2(l))` as `term.sexpr` prints it (`lg2` is the opaque primitive `(op:lg2 l)`; the commutative
`add` sorts its operands). -/
def lse2Sexpr (st : State) : String :=
  let (p, q) := sortPair (ATerm.mul st.m c).sexpr s!"(op:lg2 {st.l.sexpr})"
  s!"(add {p} {q})"

/-- `fp32(ln 2)` as the Python printer spells the constant. -/
def ln2Const : String := "(const 0.6931471824645996)"

/-- `lse_e = mul(lse2, LN2)`. -/
def lseESexpr (st : State) : String :=
  let (p, q) := sortPair (lse2Sexpr st) ln2Const
  s!"(mul {p} {q})"

def lse2 (P : Params) : String := lse2Sexpr (fused P.core)
def lseE (P : Params) : String := lseESexpr (fused P.core)

/-! ## One `(m, l)` for every output column and the LSE

The statistics of the fold never read the output column: `tileStep` forms `m'` and `l'` from the scores (functions of
`steps`, `T`, the visible range, `row`) and the previous `(m, l)`, and `merge` forms them from the two states' `(m, l)`. So the
output columns of a row and its LSE are normalised by one pair whatever the column, the LSE is the same string for every
column's parameters, and `output` -- which has no LSE parameter -- is the same term whether or not the LSE is requested. -/

/-- A row's dataflow data, and its parameters, with another output column. -/
def Core.withD (G : Core) (d : Nat) : Core := { G with d := d }
def Params.withD (P : Params) (d : Nat) : Params := { P with d := d }

theorem Params.withD_core (P : Params) (d : Nat) : (P.withD d).core = P.core.withD d := rfl

theorem tileStep_ml (G : Core) (d : Nat) (st st' : State) (hm : st.m = st'.m) (hl : st.l = st'.l) (t : Nat) :
    (tileStep (G.withD d) st t).m = (tileStep G st' t).m ∧ (tileStep (G.withD d) st t).l = (tileStep G st' t).l := by
  simp only [tileStep, tileStepV, Core.withD, Core.visible, hm, hl, and_self]

theorem tiles_ml (G : Core) (d : Nat) (ts : List Nat) (st st' : State) (hm : st.m = st'.m) (hl : st.l = st'.l) :
    (ts.foldl (tileStep (G.withD d)) st).m = (ts.foldl (tileStep G) st').m ∧
    (ts.foldl (tileStep (G.withD d)) st).l = (ts.foldl (tileStep G) st').l := by
  induction ts generalizing st st' with
  | nil => exact ⟨hm, hl⟩
  | cons t ts ih =>
    simp only [List.foldl]
    have h := tileStep_ml G d st st' hm hl t
    exact ih _ _ h.1 h.2

theorem chunkState_ml (G : Core) (d j : Nat) :
    (chunkState (G.withD d) j).m = (chunkState G j).m ∧ (chunkState (G.withD d) j).l = (chunkState G j).l := by
  unfold chunkState
  have ht : (G.withD d).tilesOfChunk j = G.tilesOfChunk j := rfl
  rw [ht]
  exact tiles_ml G d _ initState initState rfl rfl

theorem merge_ml (a a' b b' : State) (ham : a.m = a'.m) (hal : a.l = a'.l) (hbm : b.m = b'.m) (hbl : b.l = b'.l) :
    (merge a b).m = (merge a' b').m ∧ (merge a b).l = (merge a' b').l := by
  simp only [merge, ham, hal, hbm, hbl, and_self]

theorem chunks_ml (G : Core) (d : Nat) (js : List Nat) (acc acc' : State) (hm : acc.m = acc'.m) (hl : acc.l = acc'.l) :
    (js.foldl (fun a j => merge a (chunkState (G.withD d) j)) acc).m = (js.foldl (fun a j => merge a (chunkState G j)) acc').m ∧
    (js.foldl (fun a j => merge a (chunkState (G.withD d) j)) acc).l = (js.foldl (fun a j => merge a (chunkState G j)) acc').l := by
  induction js generalizing acc acc' with
  | nil => exact ⟨hm, hl⟩
  | cons j js ih =>
    simp only [List.foldl]
    have hc := chunkState_ml G d j
    have h := merge_ml acc acc' (chunkState (G.withD d) j) (chunkState G j) hm hl hc.1 hc.2
    exact ih _ _ h.1 h.2

theorem coreStats_independent_of_column (G : Core) (d : Nat) :
    (fused (G.withD d)).m = (fused G).m ∧ (fused (G.withD d)).l = (fused G).l := by
  unfold fused
  have hc : (G.withD d).presentChunks = G.presentChunks := rfl
  rw [hc]
  exact chunks_ml G d _ initState initState rfl rfl

/-- **One pair `(m, l)` for the whole row**, in both mask modes: the final statistics do not depend on the output column. -/
theorem stats_independent_of_column (P : Params) (d : Nat) :
    (fused (P.withD d).core).m = (fused P.core).m ∧ (fused (P.withD d).core).l = (fused P.core).l := by
  rw [Params.withD_core]
  exact coreStats_independent_of_column P.core d

/-- The LSE member of every column's parameters is the same string: it reads the row's one `(m, l)`. -/
theorem lse_independent_of_column (P : Params) (d : Nat) : lse2 (P.withD d) = lse2 P := by
  unfold lse2 lse2Sexpr
  rw [(stats_independent_of_column P d).1, (stats_independent_of_column P d).2]

theorem lseE_independent_of_column (P : Params) (d : Nat) : lseE (P.withD d) = lseE P := by
  unfold lseE lseESexpr lse2Sexpr
  rw [(stats_independent_of_column P d).1, (stats_independent_of_column P d).2]

/-- Under the causal class the request's key count does not reach the LSE (only the position and the window do). -/
theorem causal_lse_ignores_kvLen (P : Params) (h : P.causal = true) (k : Nat) :
    lse2 { P with kvLen := k } = lse2 P ∧ lseE { P with kvLen := k } = lseE P := by
  simp [lse2, lseE, Params.core, Params.L, Params.lo, LMode, loMode, h]

/-- Under the non-causal class the position and the window do not reach the LSE: every query row of a request reads the
same visible keys, so its LSE depends on the request's key count, its head and its own query (the row identity) alone. -/
theorem noncausal_lse_ignores_position (P : Params) (h : P.causal = false) (p : Nat) (win : Int) :
    lse2 { P with p := p, win := win } = lse2 P ∧ lseE { P with p := p, win := win } = lseE P := by
  simp [lse2, lseE, Params.core, Params.L, Params.lo, LMode, loMode, h]

/-- The LSE of the init state: `mul(-inf, c)` and `lg2(+0)`, both `-inf` on the device for the class's `c > 0`. No row of
either class is empty (the planner requires `kv_len >= q_len` under the causal class and a key for every request with
query tokens under the non-causal one), so this is the term's value at the fold's start only. -/
theorem lse_init : lse2Sexpr initState = "(add (mul (const -inf) (sym c)) (op:lg2 (const 0.0)))" := by decide

/-! ## Attention sinks (`spec.sink_merge`)

A call with sinks appends, per head, one virtual key to the softmax denominator: logit `sink` (natural-log units of the
scaled score, so `mul(sink, fp32(log2 e))` in the fold's base-2 units; the scale `c` is not applied to it), value zero. It
is one step on the row's FINAL state, after the chunk fold: `ms = mul(m, c)`, `s2 = mul(sink, LOG2E)`,
`m' = fmax(ms, s2)`, `nm = mul(m', -1)`, `a = ex2(add(ms, nm))`, `b = ex2(add(s2, nm))`, `l' = fma(l, a, b)`. The tile
steps, the chunk states and the chunk merges are those of the class without sinks: `sinkMerge` is applied to the row's
final state (`fused P.core`) and to nothing else, whatever the mask mode: under the non-causal class the sink joins the
request's keys `[0, kvLen)`. -/

def sink : ATerm := .sym "sink"
/-- `fp32(log2 e)` as the Python printer spells the constant. -/
def log2e : ATerm := .const "1.4426950216293335"

/-- The row's statistics after the sink step: the maximum over the keys and the sink in scaled base-2 units, the sum
relative to it, and the rescale `a` of the keys' accumulator. -/
structure SinkState where
  m : ATerm
  l : ATerm
  a : ATerm
  deriving DecidableEq, Repr, Inhabited

/-- `spec.sink_merge`. -/
def sinkMerge (st : State) : SinkState :=
  let ms := ATerm.mul st.m c
  let s2 := ATerm.mul sink log2e
  let m := ATerm.fmax ms s2
  let nm := ATerm.mul m (.const "-1.0")
  let a := ATerm.ex2 (.add ms nm)
  let b := ATerm.ex2 (.add s2 nm)
  ⟨m, .fma st.l a b, a⟩

/-- `spec.output_elem_sink`: the epilogue with the normaliser `mul(a, div(1, l'))` in the place of `div(1, l)`; the
per-tensor-scale classes multiply by the value scale after it, as `epilogue` does after `div(1, l)` (the sink has no value:
the scale multiplies the keys' sum alone). -/
def epilogueSink (kv : String) (st : State) : ATerm :=
  let sk := sinkMerge st
  let o := ATerm.mul st.o (.mul sk.a (.div (.const "1.0") sk.l))
  let o := if kv == "" || (thBase kv).isSome then o else ATerm.mul o (.sym "v_scale")
  .cvt "bf16" (.add o (.const "0.0"))

def outputSink (P : Params) : ATerm := epilogueSink P.kv (fused P.core)

/-- `spec.lse_term_sink`: `add(m', lg2(l'))`; `m'` is in scaled units already. -/
def lse2SinkSexpr (st : State) : String :=
  let sk := sinkMerge st
  let (p, q) := sortPair sk.m.sexpr s!"(op:lg2 {sk.l.sexpr})"
  s!"(add {p} {q})"

def lseESinkSexpr (st : State) : String :=
  let (p, q) := sortPair (lse2SinkSexpr st) ln2Const
  s!"(mul {p} {q})"

def lse2Sink (P : Params) : String := lse2SinkSexpr (fused P.core)
def lseESink (P : Params) : String := lseESinkSexpr (fused P.core)

/-- The sink step reads the row's `(m, l)` alone. -/
theorem sinkMerge_ml (st st' : State) (hm : st.m = st'.m) (hl : st.l = st'.l) : sinkMerge st = sinkMerge st' := by
  simp only [sinkMerge, hm, hl]

/-- **One sink step per row**: every output column of a row is normalised by the same merged statistics. -/
theorem sinkStats_independent_of_column (P : Params) (d : Nat) :
    sinkMerge (fused (P.withD d).core) = sinkMerge (fused P.core) :=
  sinkMerge_ml _ _ (stats_independent_of_column P d).1 (stats_independent_of_column P d).2

theorem lseSink_independent_of_column (P : Params) (d : Nat) :
    lse2Sink (P.withD d) = lse2Sink P ∧ lseESink (P.withD d) = lseESink P := by
  unfold lse2Sink lseESink lseESinkSexpr lse2SinkSexpr
  rw [sinkStats_independent_of_column P d]
  exact ⟨rfl, rfl⟩

/-- The member without sinks is the term it was: its epilogue reads the fold's state and no sink. -/
theorem output_without_sinks (P : Params) : output P = epilogue P.kv (fused P.core) := rfl

/-- The sink step is taken on the fold's final state, the one the class without sinks normalises. -/
theorem outputSink_of_final_state (P : Params) : outputSink P = epilogueSink P.kv (fused P.core) := rfl

/-- **The sink member is another class**: the same row with and without the step is a different term (a toy row, decided). -/
theorem output_depends_on_sink :
    outputSink ⟨1, 2, 8, 9, -1, 0, 0, true, 10, ""⟩ ≠ output ⟨1, 2, 8, 9, -1, 0, 0, true, 10, ""⟩ := by native_decide

/-- The same under the non-causal class (the row of `output_depends_on_mode`). -/
theorem output_depends_on_sink_noncausal :
    outputSink ⟨1, 2, 8, 9, -1, 0, 0, false, 12, ""⟩ ≠ output ⟨1, 2, 8, 9, -1, 0, 0, false, 12, ""⟩ := by native_decide

/-- Under the causal class the request's key count does not reach the sink member. -/
theorem causal_sink_ignores_kvLen (P : Params) (h : P.causal = true) (k : Nat) :
    outputSink { P with kvLen := k } = outputSink P ∧ lse2Sink { P with kvLen := k } = lse2Sink P ∧
    lseESink { P with kvLen := k } = lseESink P := by
  simp [outputSink, lse2Sink, lseESink, Params.core, Params.L, Params.lo, LMode, loMode, h]

/-- Under the non-causal class the position and the window do not reach the sink member: the sink joins the request's key
set, the same for every query row of the request. -/
theorem noncausal_sink_ignores_position (P : Params) (h : P.causal = false) (p : Nat) (win : Int) :
    outputSink { P with p := p, win := win } = outputSink P ∧ lse2Sink { P with p := p, win := win } = lse2Sink P ∧
    lseESink { P with p := p, win := win } = lseESink P := by
  simp [outputSink, lse2Sink, lseESink, Params.core, Params.L, Params.lo, LMode, loMode, h]

/-- **The members of the two classes are different terms**: the LSE and the sink member of the token at position 9 of a
request with 12 keys under the causal and the non-causal class (toy rows, decided), hence their own receipts per mode. -/
theorem lse_depends_on_mode :
    lse2 ⟨1, 2, 8, 9, -1, 0, 0, true, 12, ""⟩ ≠ lse2 ⟨1, 2, 8, 9, -1, 0, 0, false, 12, ""⟩ := by native_decide

theorem sink_depends_on_mode :
    outputSink ⟨1, 2, 8, 9, -1, 0, 0, true, 12, ""⟩ ≠ outputSink ⟨1, 2, 8, 9, -1, 0, 0, false, 12, ""⟩ ∧
    lse2Sink ⟨1, 2, 8, 9, -1, 0, 0, true, 12, ""⟩ ≠ lse2Sink ⟨1, 2, 8, 9, -1, 0, 0, false, 12, ""⟩ := by native_decide

/-- The sink step at the fold's init state: a row without keys would hold the sink alone (`mul(-inf, c) = -inf` for the
class's `c > 0`, so `m' = s2`, `a = ex2(-inf) = +0`, `b = ex2(+0) = 1`, `l' = 1` on the device). -/
theorem sinkMerge_init :
    (sinkMerge initState).m = ATerm.fmax (.mul (.const "-inf") c) (.mul sink log2e) ∧
    (sinkMerge initState).l = ATerm.fma (.const "0.0") (sinkMerge initState).a
      (.ex2 (.add (.mul sink log2e) (.mul (sinkMerge initState).m (.const "-1.0")))) := ⟨rfl, rfl⟩

/-! ## The split kernel: one chunk per CTA, an index-addressed workspace, the fixup fold -/

/-- Slot `j` of the workspace holds chunk `j`'s state, whatever CTA `σ` computed it on. -/
def workspace (P : Params) (_σ : Nat → Nat) (j : Nat) : State := chunkState P.core j

/-- The fixup merges the present slots in index order from the init state (`fixup.py`; the in-kernel
fold by the last-arriving CTA is the same fold). -/
def fixup (ws : Nat → State) (js : List Nat) : State := js.foldl (fun acc j => merge acc (ws j)) initState

def splitKernel (P : Params) (σ : Nat → Nat) : ATerm := epilogue P.kv (fixup (workspace P σ) P.presentChunks)

/-- **The split kernel computes the fused class**, for every assignment of chunks to CTAs (and hence
for every unit kind, ring depth and grid the planner may choose). -/
theorem splitKernel_eq_fused (P : Params) (σ : Nat → Nat) : splitKernel P σ = output P := rfl

theorem splitKernel_assignment_irrelevant (P : Params) (σ τ : Nat → Nat) : splitKernel P σ = splitKernel P τ := rfl

/-- The split kernel's LSE: the member of the state the fixup folds (the fixup kernel and the in-kernel fold alike). -/
def splitLse2 (P : Params) (σ : Nat → Nat) : String := lse2Sexpr (fixup (workspace P σ) P.presentChunks)
def splitLseE (P : Params) (σ : Nat → Nat) : String := lseESexpr (fixup (workspace P σ) P.presentChunks)

/-- **The split kernel's LSE is the fused one**, for every assignment of chunks to CTAs. -/
theorem splitLse_eq_fused (P : Params) (σ : Nat → Nat) : splitLse2 P σ = lse2 P ∧ splitLseE P σ = lseE P := ⟨rfl, rfl⟩

/-- The split kernel under sinks: the partial rows carry no sink (`workspace` holds the chunk states of the class without
sinks); the fold that completes the row takes the step once. -/
def splitKernelSink (P : Params) (σ : Nat → Nat) : ATerm := epilogueSink P.kv (fixup (workspace P σ) P.presentChunks)
def splitLse2Sink (P : Params) (σ : Nat → Nat) : String := lse2SinkSexpr (fixup (workspace P σ) P.presentChunks)
def splitLseESink (P : Params) (σ : Nat → Nat) : String := lseESinkSexpr (fixup (workspace P σ) P.presentChunks)

/-- **The sink step does not depend on where the row is completed**: the split kernel (the fixup kernel or the in-kernel
fold) computes the fused unit's sink member, output and LSE, for every assignment of chunks to CTAs. -/
theorem splitKernelSink_eq_fused (P : Params) (σ : Nat → Nat) : splitKernelSink P σ = outputSink P := rfl

theorem splitLseSink_eq_fused (P : Params) (σ : Nat → Nat) :
    splitLse2Sink P σ = lse2Sink P ∧ splitLseESink P σ = lseESink P := ⟨rfl, rfl⟩

/-- A sink merged into a chunk's partial instead would be another term: the step is not a chunk merge that could be
taken early (stated on symbolic states, decided). -/
theorem sink_not_in_partials :
    let a : State := ⟨.sym "ma", .sym "la", .sym "oa"⟩
    let b : State := ⟨.sym "mb", .sym "lb", .sym "ob"⟩
    (sinkMerge (merge a b)).l ≠ (merge ⟨(sinkMerge a).m, (sinkMerge a).l, a.o⟩ b).l := by decide

/-- The merge is not associative as a dataflow: a CTA may hold exactly one chunk or all of them. A
unit covering a proper prefix merged with a later state would compute a different term. -/
theorem merge_not_assoc :
    let a : State := ⟨.sym "ma", .sym "la", .sym "oa"⟩
    let b : State := ⟨.sym "mb", .sym "lb", .sym "ob"⟩
    let d : State := ⟨.sym "md", .sym "ld", .sym "od"⟩
    merge (merge a b) d ≠ merge a (merge b d) := by decide

/-! ## The launch model: R1, R2 and R4 -/

/-- A row of a launch: the token's absolute position, its request's key count, its head, and the fixed class data. -/
structure Row where
  p : Nat
  kvLen : Nat
  h : Nat
  row : Nat
  deriving DecidableEq, Repr

/-- The term of a row under the class of mask mode `causal` and KV cache format `kv`. -/
def rowOutput (causal : Bool) (steps tbits C : Nat) (win : Int) (d : Nat) (kv : String) (r : Row) : ATerm :=
  output ⟨steps, tbits, C, r.p, win, r.row, d, causal, r.kvLen, kv⟩

/-- A prefill request: `q_len` tokens whose last one sits at position `kv_len - 1`; token `i` is at
`kv_len - q_len + i` (bottom-right causal). -/
def prefillRow (kv_len q_len i h row : Nat) : Row := ⟨kv_len - q_len + i, kv_len, h, row⟩

/-- A decode step for a request with `kv_len` keys: the single token at position `kv_len - 1`. -/
def decodeRow (kv_len h row : Nat) : Row := ⟨kv_len - 1, kv_len, h, row⟩

/-- **Prefill == decode (R4), causal class.** The token at position `p` has the same term whether it is row `i` of
a prefill request (`kv_len = p + 1 + (q_len - 1 - i)`) or the decode step of a request with
`p + 1` keys: the request's key count does not reach the causal term. The paged and the ragged KV layouts hand the
kernel the same keys at the same positions, so they are the same rows of this model. -/
theorem prefill_decode_agree (steps tbits C : Nat) (win : Int) (d : Nat) (kv : String) (kv_len q_len i h row : Nat)
    (hi : i < q_len) (hq : q_len ≤ kv_len) :
    rowOutput true steps tbits C win d kv (prefillRow kv_len q_len i h row)
      = rowOutput true steps tbits C win d kv (decodeRow (kv_len - q_len + i + 1) h row) := by
  unfold rowOutput prefillRow decodeRow
  simp [output, Params.core, Params.L, Params.lo, LMode, loMode]

/-- **Prefill == multi-token decode (R4), non-causal class.** Every token of a request with `kv_len` keys has the same term
whichever token of whichever query length it is (its position does not reach the non-causal term), so a prefill row and the
rows of a multi-token decode step of the same request agree. -/
theorem prefill_decode_agree_noncausal (steps tbits C : Nat) (win : Int) (d : Nat) (kv : String) (kv_len q_len q_len' i j h row : Nat) :
    rowOutput false steps tbits C win d kv (prefillRow kv_len q_len i h row)
      = rowOutput false steps tbits C win d kv (prefillRow kv_len q_len' j h row) := by
  unfold rowOutput prefillRow
  simp [output, Params.core, Params.L, Params.lo, LMode, loMode]

/-- The LSE member of a launch row under the class of mask mode `causal` and KV cache format `kv` (base 2; the base-e member is its `mul` by the
constant). -/
def rowLse (causal : Bool) (steps tbits C : Nat) (win : Int) (kv : String) (r : Row) : String :=
  lse2 ⟨steps, tbits, C, r.p, win, r.row, 0, causal, r.kvLen, kv⟩

/-- **Prefill == decode for the LSE (R4), causal class**, as for the output. -/
theorem lse_prefill_decode_agree (steps tbits C : Nat) (win : Int) (kv : String) (kv_len q_len i h row : Nat)
    (_hi : i < q_len) (_hq : q_len ≤ kv_len) :
    rowLse true steps tbits C win kv (prefillRow kv_len q_len i h row)
      = rowLse true steps tbits C win kv (decodeRow (kv_len - q_len + i + 1) h row) := by
  unfold rowLse prefillRow decodeRow
  simp [lse2, Params.core, Params.L, Params.lo, LMode, loMode]

/-- **Prefill == multi-token decode for the LSE (R4), non-causal class**: every token of a request with `kv_len` keys has
the LSE of its own query over the same key set, whichever token of whichever query length it is. -/
theorem lse_prefill_decode_agree_noncausal (steps tbits C : Nat) (win : Int) (kv : String) (kv_len q_len q_len' i j h row : Nat) :
    rowLse false steps tbits C win kv (prefillRow kv_len q_len i h row)
      = rowLse false steps tbits C win kv (prefillRow kv_len q_len' j h row) := by
  unfold rowLse prefillRow
  simp [lse2, Params.core, Params.L, Params.lo, LMode, loMode]

/-- **Batch invariance of the LSE (R2)**: equal rows give equal LSE terms whatever the batch (both classes). -/
theorem lse_batch_invariance (causal : Bool) (steps tbits C : Nat) (win : Int) (kv : String) {M₁ M₂ : Nat}
    (rows₁ : Fin M₁ → Row) (rows₂ : Fin M₂ → Row) (r₁ : Fin M₁) (r₂ : Fin M₂) (h : rows₁ r₁ = rows₂ r₂) :
    rowLse causal steps tbits C win kv (rows₁ r₁) = rowLse causal steps tbits C win kv (rows₂ r₂) := by
  rw [h]

/-- The sink member of a launch row under the class of mask mode `causal`: its output and its base-2 LSE. The row's head
selects the sink value; in the term it is the leaf `sink`, like the row's own Q / K / V leaves. -/
def rowOutputSink (causal : Bool) (steps tbits C : Nat) (win : Int) (d : Nat) (kv : String) (r : Row) : ATerm :=
  outputSink ⟨steps, tbits, C, r.p, win, r.row, d, causal, r.kvLen, kv⟩
def rowLseSink (causal : Bool) (steps tbits C : Nat) (win : Int) (kv : String) (r : Row) : String :=
  lse2Sink ⟨steps, tbits, C, r.p, win, r.row, 0, causal, r.kvLen, kv⟩

/-- **Prefill == decode with sinks (R4), causal class**, output and LSE. -/
theorem sink_prefill_decode_agree (steps tbits C : Nat) (win : Int) (d : Nat) (kv : String) (kv_len q_len i h row : Nat)
    (_hi : i < q_len) (_hq : q_len ≤ kv_len) :
    rowOutputSink true steps tbits C win d kv (prefillRow kv_len q_len i h row)
      = rowOutputSink true steps tbits C win d kv (decodeRow (kv_len - q_len + i + 1) h row) ∧
    rowLseSink true steps tbits C win kv (prefillRow kv_len q_len i h row)
      = rowLseSink true steps tbits C win kv (decodeRow (kv_len - q_len + i + 1) h row) := by
  unfold rowOutputSink rowLseSink prefillRow decodeRow
  simp [outputSink, lse2Sink, Params.core, Params.L, Params.lo, LMode, loMode]

/-- **Prefill == multi-token decode with sinks (R4), non-causal class**, output and LSE. -/
theorem sink_prefill_decode_agree_noncausal (steps tbits C : Nat) (win : Int) (d : Nat) (kv : String)
    (kv_len q_len q_len' i j h row : Nat) :
    rowOutputSink false steps tbits C win d kv (prefillRow kv_len q_len i h row)
      = rowOutputSink false steps tbits C win d kv (prefillRow kv_len q_len' j h row) ∧
    rowLseSink false steps tbits C win kv (prefillRow kv_len q_len i h row)
      = rowLseSink false steps tbits C win kv (prefillRow kv_len q_len' j h row) := by
  unfold rowOutputSink rowLseSink prefillRow
  simp [outputSink, lse2Sink, Params.core, Params.L, Params.lo, LMode, loMode]

/-- **Batch invariance with sinks (R2)**: equal rows give equal outputs and LSEs whatever the batch (both classes). -/
theorem sink_batch_invariance (causal : Bool) (steps tbits C : Nat) (win : Int) (d : Nat) (kv : String) {M₁ M₂ : Nat}
    (rows₁ : Fin M₁ → Row) (rows₂ : Fin M₂ → Row) (r₁ : Fin M₁) (r₂ : Fin M₂) (h : rows₁ r₁ = rows₂ r₂) :
    rowOutputSink causal steps tbits C win d kv (rows₁ r₁) = rowOutputSink causal steps tbits C win d kv (rows₂ r₂) ∧
    rowLseSink causal steps tbits C win kv (rows₁ r₁) = rowLseSink causal steps tbits C win kv (rows₂ r₂) := by
  rw [h]
  exact ⟨rfl, rfl⟩

/-- The launch applies the per-row term to every row; there is no batch parameter inside. -/
def launch (causal : Bool) (M : Nat) (rows : Fin M → Row) (steps tbits C : Nat) (win : Int) (d : Nat) (kv : String) (r : Fin M) : ATerm :=
  rowOutput causal steps tbits C win d kv (rows r)

/-- **Determinism (R1)**: the same inputs give the same term (both classes). -/
theorem determinism (causal : Bool) (M : Nat) (rows : Fin M → Row) (steps tbits C : Nat) (win : Int) (d : Nat) (kv : String) (r : Fin M) :
    launch causal M rows steps tbits C win d kv r = launch causal M rows steps tbits C win d kv r := rfl

/-- **Batch invariance (R2)**: equal rows give equal outputs whatever the batch size, position or
neighbours (both classes). -/
theorem batch_invariance (causal : Bool) (steps tbits C : Nat) (win : Int) (d : Nat) (kv : String) {M₁ M₂ : Nat}
    (rows₁ : Fin M₁ → Row) (rows₂ : Fin M₂ → Row) (r₁ : Fin M₁) (r₂ : Fin M₂) (h : rows₁ r₁ = rows₂ r₂) :
    launch causal M₁ rows₁ steps tbits C win d kv r₁ = launch causal M₂ rows₂ steps tbits C win d kv r₂ := by
  simp only [launch, h]

/-- **Permutation invariance**: permuting the rows permutes the outputs row-wise (both classes). -/
theorem permutation_invariance (causal : Bool) (steps tbits C : Nat) (win : Int) (d : Nat) (kv : String) {M : Nat} (rows : Fin M → Row) (σ : Fin M → Fin M) (r : Fin M) :
    launch causal M (rows ∘ σ) steps tbits C win d kv r = launch causal M rows steps tbits C win d kv (σ r) := rfl

/-- **Sub-batch invariance**: any selection of rows reproduces exactly those rows' outputs (both classes). -/
theorem subbatch_invariance (causal : Bool) (steps tbits C : Nat) (win : Int) (d : Nat) (kv : String) {M k : Nat} (rows : Fin M → Row) (sel : Fin k → Fin M) (i : Fin k) :
    launch causal k (rows ∘ sel) steps tbits C win d kv i = launch causal M rows steps tbits C win d kv (sel i) := rfl

/-- **The chunk length must not depend on the batch or the request's total length**: the same
position under `C` and `2C` is a different term (stated on a concrete toy row, decided). -/
theorem output_depends_on_C :
    output ⟨1, 2, 8, 9, -1, 0, 0, true, 10, ""⟩ ≠ output ⟨1, 2, 16, 9, -1, 0, 0, true, 10, ""⟩ := by native_decide

/-- **One class per head dim**: the same position under `D = 128` (8 MMA K-steps per score) and `D = 256` (16 steps) is a
different term (the score fold differs; everything else -- `T`, `C`, the folds, the merge, the epilogue -- is shared). Stated
on a concrete toy row, decided. The classes at D = 64 / 128 / 256 are therefore three fingerprints. -/
theorem output_depends_on_D :
    output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, ""⟩ ≠ output ⟨16, 2, 8, 9, -1, 0, 0, true, 10, ""⟩ := by native_decide

theorem output_depends_on_D_64 :
    output ⟨4, 2, 8, 9, -1, 0, 0, true, 10, ""⟩ ≠ output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, ""⟩ := by native_decide

/-- **The mask mode is a class dimension**: the token at position 9 of a request with 12 keys sees the keys `0..9` under the
causal class and `0..11` under the non-causal one -- a different term (stated on a concrete toy row, decided), hence a
different fingerprint per head dim. -/
theorem output_depends_on_mode :
    output ⟨1, 2, 8, 9, -1, 0, 0, true, 12, ""⟩ ≠ output ⟨1, 2, 8, 9, -1, 0, 0, false, 12, ""⟩ := by native_decide

/-- **One class per KV format**: the same position over a bf16 cache and over an e4m3 cache is a different term (the widened
leaves and the scaled epilogue), and the two fp8 formats are different terms from each other (the leaves name the format: an
e4m3 and an e5m2 byte of equal bits are different values). Stated on a concrete toy row, decided. -/
theorem output_depends_on_kv :
    output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, ""⟩ ≠ output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3"⟩ := by native_decide

theorem output_depends_on_kv_fmt :
    output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3"⟩ ≠ output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e5m2"⟩ := by native_decide

theorem output_depends_on_kv_nvfp4 :
    output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "nvfp4"⟩ ≠ output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3"⟩ := by native_decide

/-- **The token-head-scale classes are their own classes**: over the same fp8 bytes, the per-key scaled scores and scaled
PV operands under the bf16 epilogue are a different term from the per-tensor class's (one constant, one scaled epilogue);
the two fp8 formats differ; and the term differs from the bf16 class's. Stated on the printed terms of a concrete toy row,
decided. -/
theorem output_depends_on_kv_th :
    (output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3th"⟩).sexpr ≠ (output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3"⟩).sexpr := by native_decide

theorem output_depends_on_kv_th_fmt :
    (output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3th"⟩).sexpr ≠ (output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e5m2th"⟩).sexpr := by native_decide

theorem output_depends_on_kv_th_bf16 :
    (output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3th"⟩).sexpr ≠ (output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, ""⟩).sexpr := by native_decide

/-- **The scales of masked keys are not in the term**: a toy row at position 20 with a window of 3 sees keys 17..20 of the
16-key tile 16..31; its printed term names the key scales and the value scales of exactly those four keys. The other
twelve keys of the tile, which a kernel reads with the tile, appear without a scale: a masked key's scale cannot reach the
row. Decided. -/
theorem masked_scales_absent :
    let sx := (output ⟨1, 4, 32, 20, 3, 0, 0, true, 21, "e4m3th"⟩).sexpr
    ((List.range 32).filter (fun k => (sx.splitOn s!"(sfk {k})").length > 1)) = [17, 18, 19, 20]
      ∧ ((List.range 32).filter (fun k => (sx.splitOn s!"(sfvt {k})").length > 1)) = [17, 18, 19, 20] := by native_decide

/-- **The mask mode is a class dimension of every KV format**, and the scales of a non-causal row are its request's: the
token at position 9 of a request with 12 keys has a different term under the two modes of the fp8-KV class, and a non-causal
token-head-scale row of a request with 20 keys names the scales of the keys `0..19` whatever its position -- the keys past
the request's length, which share its last tile, appear without a scale. Decided. -/
theorem output_depends_on_mode_kv :
    output ⟨1, 2, 8, 9, -1, 0, 0, true, 12, "e4m3"⟩ ≠ output ⟨1, 2, 8, 9, -1, 0, 0, false, 12, "e4m3"⟩ := by native_decide

theorem noncausal_scales_are_the_requests :
    let sx := (output ⟨1, 4, 32, 5, -1, 0, 0, false, 20, "e4m3th"⟩).sexpr
    ((List.range 32).filter (fun k => (sx.splitOn s!"(sfk {k})").length > 1)) = List.range 20
      ∧ ((List.range 32).filter (fun k => (sx.splitOn s!"(sfvt {k})").length > 1)) = List.range 20 := by native_decide

/-- **The LSE and sink members of a low-bit-KV class are its own**: over the same row, the LSE of the fp8-KV class (the
widened leaves; the key scale inside `c`) and of the token-head-scale class (the scaled scores) differ from the bf16
class's and from each other, and so do the sink members' outputs. Stated on the printed terms of a concrete toy row,
decided: one receipt per member and cache format. -/
theorem lse_depends_on_kv :
    lse2 ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3"⟩ ≠ lse2 ⟨8, 2, 8, 9, -1, 0, 0, true, 10, ""⟩
      ∧ lse2 ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3th"⟩ ≠ lse2 ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3"⟩
      ∧ lse2 ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "nvfp4"⟩ ≠ lse2 ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3"⟩ := by native_decide

theorem sink_depends_on_kv :
    (outputSink ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3"⟩).sexpr ≠ (outputSink ⟨8, 2, 8, 9, -1, 0, 0, true, 10, ""⟩).sexpr
      ∧ (outputSink ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3th"⟩).sexpr ≠ (outputSink ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3"⟩).sexpr
      ∧ (outputSink ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3"⟩).sexpr ≠ (output ⟨8, 2, 8, 9, -1, 0, 0, true, 10, "e4m3"⟩).sexpr := by native_decide

/-- **No value scale reaches the LSE**: the LSE of a per-tensor-scale row, with and without sinks and in either mask mode,
does not name `v_scale` (its output does, once); the LSE of a token-head-scale row names the key scales of its visible keys
and no value scale (its output names both). The value scales multiply what is summed into `O`, never `(m, l)`. Stated on
the printed terms of toy rows, decided. -/
theorem lse_free_of_value_scales :
    let has (sx pat : String) : Bool := (sx.splitOn pat).length > 1
    let pt : Params := ⟨1, 4, 32, 20, 3, 0, 0, true, 21, "e4m3"⟩
    let ptn : Params := ⟨1, 4, 32, 5, -1, 0, 0, false, 20, "nvfp4"⟩
    let th : Params := ⟨1, 4, 32, 20, 3, 0, 0, true, 21, "e4m3th"⟩
    let thn : Params := ⟨1, 4, 32, 5, -1, 0, 0, false, 20, "e5m2th"⟩
    ([lse2 pt, lseE pt, lse2Sink pt, lseESink pt, lse2 ptn, lse2Sink ptn].all (fun sx => !has sx "v_scale"))
      ∧ ([(output pt).sexpr, (outputSink pt).sexpr, (output ptn).sexpr, (outputSink ptn).sexpr].all
          (fun sx => (sx.splitOn "(sym v_scale)").length = 2))
      ∧ ([lse2 th, lseE th, lse2Sink th, lseESink th, lse2 thn, lse2Sink thn].all
          (fun sx => has sx "(sfk " && !has sx "(sfvt "))
      ∧ ([(output th).sexpr, (outputSink th).sexpr, (output thn).sexpr, (outputSink thn).sexpr].all
          (fun sx => has sx "(sfk " && has sx "(sfvt " && !has sx "v_scale")) := by native_decide

/-- The visible keys, the tiles and the chunks of a row depend on `(causal, p, win, kvLen, T, C)` only: the page
table, the batch and the configuration do not appear. -/
theorem boundaries_absolute (P Q : Params) (hp : P.p = Q.p) (hw : P.win = Q.win) (hT : P.tbits = Q.tbits) (hC : P.C = Q.C)
    (hm : P.causal = Q.causal) (hk : P.kvLen = Q.kvLen) :
    P.presentChunks = Q.presentChunks := by
  simp only [Params.presentChunks, Params.core, Core.presentChunks, Params.lo, Params.L, hp, hw, hT, hC, hm, hk]

theorem tiles_absolute (P Q : Params) (j : Nat) (hp : P.p = Q.p) (hw : P.win = Q.win) (hT : P.tbits = Q.tbits) (hC : P.C = Q.C)
    (hm : P.causal = Q.causal) (hk : P.kvLen = Q.kvLen) :
    P.tilesOfChunk j = Q.tilesOfChunk j := by
  simp only [Params.tilesOfChunk, Params.core, Core.tilesOfChunk, Params.lo, Params.L, hp, hw, hT, hC, hm, hk]

/-! ## The kernel's configuration space

The body's knobs choose placements: the smem ring depth, the number of softmax warpgroups, the planner's unit kind
(`policy`: 0 auto, 1 split, 2 fused), where the split groups' chunk fold runs (`merge`) and which kernel body a batch of
small units takes (`small`). In the model a configuration selects at most WHICH kernel formula a row goes through -- the
fused fold or the split kernel (under some chunk-to-CTA assignment σ) -- and both are the class term; nothing else a knob
decides appears in the term. The generated `Cases.lean` emits the enumerated space per head dim (`attnSpaceD<D>`), checks
every record against the static constraints below (`ConfigOKD`), counts them, and instantiates `space_invariant` on it.
Mirrors `AttnConfig.well_formed(D)` of `attention/batch_invariant/engine.py`. -/

/-- The knob record (`AttnConfig.lean()`): ring depth, unit-kind policy, softmax warpgroups, where a split group's chunk fold
runs (`merge`: 0 auto, 1 the fixup kernel, 2 in-kernel by the unit that completes the group) and the small-unit body (`small`:
0 the row body's replicated rows, 1 the Swaps-AB kernel). The fold is the same `fixup` in chunk order wherever it runs:
`splitKernel_eq_fused` holds for any assignment, so the merge placement never reaches the term. -/
structure Config where
  kvSlots : Nat
  policy : Nat
  softmaxWgs : Nat
  merge : Nat
  small : Nat
  deriving DecidableEq, Repr

/-- The knob constraints at head dim `D`: a KV ring slot is `128 x D` bf16 and the ring holds 128 KB of K/V at every head dim,
so `kvSlots * D ≤ 512` (2..8 slots at D = 64, 2..4 at D = 128, exactly 2 at D = 256); the other knobs do not depend on `D`. -/
def ConfigOKD (D : Nat) (c : Config) : Bool :=
  (2 ≤ c.kvSlots && c.kvSlots * D ≤ 512) && c.policy ≤ 2 && (c.softmaxWgs == 1 || c.softmaxWgs == 2) && c.merge ≤ 2 && c.small ≤ 1

/-- The knob constraints of the low-bit-KV classes' kernels -- the fp8-KV, NVFP4-KV and token-head-scale classes
(`AttnConfig.well_formed(D, lowbit=True)`): the row body with one
softmax warpgroup (the conversion stage runs on the warps the second warpgroup would take) and the replicated-row placement
for small units (the Swaps-AB body has no conversion stage); the ring and the planner knobs as for the bf16 class. -/
def ConfigOKLowbit (D : Nat) (c : Config) : Bool :=
  ConfigOKD D c && c.softmaxWgs == 1 && c.small == 0

/-- A row's output under a configuration: the fused fold when the planner keeps all chunks in one unit (policy 2, or policy 0
when its SM-count rule `fusedAuto` says so), the split kernel under the assignment `σ` otherwise. Ring depth, warpgroups
and the small-unit body are absent: they never reach the term. -/
def kernel (b : Config) (fusedAuto : Bool) (P : Params) (σ : Nat → Nat) : ATerm :=
  if b.policy == 2 || (b.policy == 0 && fusedAuto) then output P else splitKernel P σ

theorem kernel_eq_output (b : Config) (f : Bool) (P : Params) (σ : Nat → Nat) : kernel b f P σ = output P := by
  unfold kernel
  split <;> rfl

/-- **Configuration invariance (R3)**: every configuration, every planner decision and every chunk-to-CTA assignment
computes the class term. -/
theorem config_invariance (b₁ b₂ : Config) (f₁ f₂ : Bool) (P : Params) (σ τ : Nat → Nat) :
    kernel b₁ f₁ P σ = kernel b₂ f₂ P τ := by
  rw [kernel_eq_output, kernel_eq_output]

/-- A row's output under a configuration in a call with sinks: the fused fold or the split kernel, then the one sink step. -/
def kernelSink (b : Config) (fusedAuto : Bool) (P : Params) (σ : Nat → Nat) : ATerm :=
  if b.policy == 2 || (b.policy == 0 && fusedAuto) then outputSink P else splitKernelSink P σ

/-- **Configuration invariance with sinks (R3)**. -/
theorem sink_config_invariance (b₁ b₂ : Config) (f₁ f₂ : Bool) (P : Params) (σ τ : Nat → Nat) :
    kernelSink b₁ f₁ P σ = kernelSink b₂ f₂ P τ := by
  have h : ∀ (b : Config) (f : Bool) (ρ : Nat → Nat), kernelSink b f P ρ = outputSink P := by
    intro b f ρ
    unfold kernelSink
    split <;> rfl
  rw [h, h]

theorem space_invariant (space : List Config) :
    ∀ b₁ ∈ space, ∀ b₂ ∈ space, ∀ (f₁ f₂ : Bool) (P : Params) (σ τ : Nat → Nat), kernel b₁ f₁ P σ = kernel b₂ f₂ P τ :=
  fun b₁ _ b₂ _ f₁ f₂ P σ τ => config_invariance b₁ b₂ f₁ f₂ P σ τ

/-! ## Rows stated by their visible set: the one formulation behind every mask mode

What a row sees is the only thing in which the attention classes differ (`spec.MASK_MODES`): the causal keys of its position,
every key of its request (non-causal), the causal keys united with a key range, or an explicit key set. The dataflow reads the row's visible set alone -- the tile step `tileStepV`,
the per-chunk fold, the merge and the epilogue below take `vis` and one bound `L` past the last key the row may see -- so it is
stated ONCE here, and every class is an instance of it: `Params.toV` (causal: `vis k = lo ≤ k ∧ k < p + 1`; non-causal:
`vis k = k < kvLen`, `noncausal_toV`), `MParams.toV` (explicit key set),
`AttnR.Params.toV` (`AttentionRanges.lean`: causal keys united with a range). A key outside the set is an absent leaf; a tile
or a chunk without a visible key is dropped; a row without one outputs `cvt_bf16(+0)` (`spec.output_elem_or_zero`: a declared
rule; the kernels take it from the row's own `l`). The theorems that hold for every way of stating the set -- split kernel ==
fused, configuration invariance, the launch model's batch / permutation / sub-batch invariance and row locality -- are proved
here once; the instances only say which set a row has. Two rows with the same visible set have the same term whatever mode
stated it (`vOutput` is a function of the `VParams`), which is how a causal-range key set is the causal row, an all-ones key
set and a whole-request key range are the non-causal row, and a `causal ∪ [a, b)` key set is the ranged row. -/

/-- One logical row by its visible set: head dim as `steps = D/16`, tile `T = 2^tbits`, chunk `C`, the predicate `vis` over
the absolute key index and `L`, one past the last key the row may see (the chunks `[0, ⌈L / C⌉)` are the candidates), the row
id of the Q leaves, the output column `d`. -/
structure VParams where
  steps : Nat
  tbits : Nat
  C : Nat
  L : Nat
  vis : Nat → Bool
  row : Nat
  d : Nat

def tilePresentV (tbits : Nat) (vis : Nat → Bool) (t : Nat) : Bool :=
  (List.range (2 ^ tbits)).any (fun i => vis (t * 2 ^ tbits + i))

def tilesOfChunkV (tbits C : Nat) (vis : Nat → Bool) (j : Nat) : List Nat :=
  ((List.range (C / 2 ^ tbits)).map (fun i => j * (C / 2 ^ tbits) + i)).filter (tilePresentV tbits vis)

def presentChunksV (tbits C L : Nat) (vis : Nat → Bool) : List Nat :=
  (List.range ((L + C - 1) / C)).filter (fun j => !(tilesOfChunkV tbits C vis j).isEmpty)

def VParams.tilesOfChunk (P : VParams) (j : Nat) : List Nat := tilesOfChunkV P.tbits P.C P.vis j
def VParams.presentChunks (P : VParams) : List Nat := presentChunksV P.tbits P.C P.L P.vis

/-- The per-chunk fold: the present tiles of chunk `j`, ascending, from the init state. -/
def vChunkState (P : VParams) (j : Nat) : State :=
  (P.tilesOfChunk j).foldl (tileStepV "" P.steps P.tbits P.row P.d P.vis) initState

/-- The fused path: present chunks merged in index order from the init state. -/
def vFused (P : VParams) : State := P.presentChunks.foldl (fun acc j => merge acc (vChunkState P j)) initState

/-- The term of a row with a visible key. -/
def vTerm (P : VParams) : ATerm := epilogue "" (vFused P)

/-- The output of a row without a visible key. -/
def zeroOut : ATerm := .cvt "bf16" (.const "0.0")

/-- `AttentionSpec.output` of a row stated by its visible set. -/
def vOutput (P : VParams) : ATerm := if P.presentChunks.isEmpty then zeroOut else vTerm P

/-- The split kernel: every chunk's state in its workspace slot whatever CTA `σ` computed it on, the present slots folded in
index order. ONE rule for which slots are present, for every mask mode whose keys are data: a slot is present when its state
is not the init state (the row had a visible key in the chunk) -- the list `presentChunks`, and the rule the fused path's
merge follows. -/
def vSplitKernel (P : VParams) (_σ : Nat → Nat) : ATerm :=
  if P.presentChunks.isEmpty then zeroOut else epilogue "" (fixup (fun j => vChunkState P j) P.presentChunks)

theorem vSplitKernel_eq_fused (P : VParams) (σ : Nat → Nat) : vSplitKernel P σ = vOutput P := rfl

/-- A row without a present chunk outputs `+0`. -/
theorem v_empty_row (P : VParams) (h : P.presentChunks = []) : vOutput P = zeroOut := by
  simp [vOutput, h]

/-- A row with a present chunk has the plain term: the `+0` rule is inert for it. -/
theorem vOutput_eq_term (P : VParams) (h : P.presentChunks ≠ []) : vOutput P = vTerm P := by
  simp [vOutput, h]

/-- A row's output under a configuration, as `kernel` for the causal class. -/
def vKernel (b : Config) (fusedAuto : Bool) (P : VParams) (σ : Nat → Nat) : ATerm :=
  if b.policy == 2 || (b.policy == 0 && fusedAuto) then vOutput P else vSplitKernel P σ

/-- **Configuration invariance (R3)**, for every way of stating the visible set. -/
theorem v_config_invariance (b₁ b₂ : Config) (f₁ f₂ : Bool) (P : VParams) (σ τ : Nat → Nat) :
    vKernel b₁ f₁ P σ = vKernel b₂ f₂ P τ := by
  unfold vKernel
  split <;> split <;> rfl

/-- A row whose visible keys are a range `[lo, L)` as a visible-set row. -/
def Core.toV (G : Core) : VParams := ⟨G.steps, G.tbits, G.C, G.L, visibleR G.lo G.L, G.row, G.d⟩

/-- The causal or non-causal row as a visible-set row. -/
def Params.toV (P : Params) : VParams := P.core.toV

/-- **The causal and the non-causal bf16 class are the visible-set formulation at their key ranges**: the same term, by
definition. The visible-set formulation is stated for the bf16 cache (`kv = ""`): the classes whose keys are data have no
low-bit member. -/
theorem range_row_is_visible_set_row (P : Params) (hkv : P.kv = "") : output P = vTerm P.toV := by
  cases P
  simp only at hkv
  subst hkv
  rfl

/-- The causal row's visible set: the causal keys of its position, up to `p + 1`. -/
theorem causal_toV (P : Params) (h : P.causal = true) :
    P.toV = ⟨P.steps, P.tbits, P.C, P.p + 1, visibleG P.p P.win, P.row, P.d⟩ := by
  simp [Params.toV, Core.toV, Params.core, Params.L, Params.lo, LMode, loMode, h, visibleG]

/-- **The non-causal row is the visible-set row with `vis k = k < kvLen`**: every key of its request, whatever its position. -/
theorem noncausal_toV (P : Params) (h : P.causal = false) :
    P.toV = ⟨P.steps, P.tbits, P.C, P.kvLen, fun k => decide (k < P.kvLen), P.row, P.d⟩ := by
  have hv : visibleR 0 P.kvLen = fun k => decide (k < P.kvLen) := by
    funext k
    simp [visibleR]
  simp [Params.toV, Core.toV, Params.core, Params.L, Params.lo, LMode, loMode, h, hv]

theorem noncausal_row_is_visible_set_row (P : Params) (hkv : P.kv = "") (h : P.causal = false) :
    output P = vTerm ⟨P.steps, P.tbits, P.C, P.kvLen, fun k => decide (k < P.kvLen), P.row, P.d⟩ := by
  rw [← noncausal_toV P h]
  exact range_row_is_visible_set_row P hkv

/-! ### The launch model, once for every per-row term

A launch applies a per-row term `out` to every row; a row's data (`α`: its position, its key set, its range, its head, its
identity) is all that enters. The causal and the non-causal class's `launch` above is this at `rowOutput`; the two classes whose keys are data
instantiate it below and in `AttentionRanges.lean`. -/

def launchOf {α : Type} (out : α → ATerm) (M : Nat) (rows : Fin M → α) (r : Fin M) : ATerm := out (rows r)

/-- **Batch invariance (R2)**: equal rows give equal outputs whatever the batch size, the row's place or its neighbours. -/
theorem launchOf_batch_invariance {α : Type} (out : α → ATerm) {M₁ M₂ : Nat}
    (rows₁ : Fin M₁ → α) (rows₂ : Fin M₂ → α) (r₁ : Fin M₁) (r₂ : Fin M₂) (h : rows₁ r₁ = rows₂ r₂) :
    launchOf out M₁ rows₁ r₁ = launchOf out M₂ rows₂ r₂ := by
  simp only [launchOf, h]

/-- **Row locality**: two launches that agree on row `r` agree on its output, whatever the data of every other row. -/
theorem launchOf_row_locality {α : Type} (out : α → ATerm) {M : Nat} (rows rows' : Fin M → α) (r : Fin M)
    (h : rows r = rows' r) : launchOf out M rows r = launchOf out M rows' r :=
  launchOf_batch_invariance out rows rows' r r h

theorem launchOf_permutation_invariance {α : Type} (out : α → ATerm) {M : Nat} (rows : Fin M → α) (σ : Fin M → Fin M)
    (r : Fin M) : launchOf out M (rows ∘ σ) r = launchOf out M rows (σ r) := rfl

theorem launchOf_subbatch_invariance {α : Type} (out : α → ATerm) {M k : Nat} (rows : Fin M → α) (sel : Fin k → Fin M)
    (i : Fin k) : launchOf out k (rows ∘ sel) i = launchOf out M rows (sel i) := rfl

/-- The causal and the non-causal launch are the launch model at their per-row term. -/
theorem launch_is_launchOf (causal : Bool) (M : Nat) (rows : Fin M → Row) (steps tbits C : Nat) (win : Int) (d : Nat)
    (kv : String) (r : Fin M) :
    launch causal M rows steps tbits C win d kv r = launchOf (rowOutput causal steps tbits C win d kv) M rows r := rfl

/-! ## The explicit-key-set class (custom masks): `attention.bf16.mask`

A row's visible keys are DATA: a list of key bits over its request's keys `[0, keys.length)` (FlashInfer's `custom_mask` row,
ANDed with the window by the wrapper). The class is the visible-set formulation at that list (`MParams.toV`): the term is a
function of the row's own key set; no other row's set, and nothing of the batch, appears in `maskOutput`. -/

/-- The fixed data of one row of the explicit-key-set class: head dim as `steps = D/16`, tile `T = 2^tbits`, chunk `C`, the
row's key bits over `[0, keys.length)`, the row id of the Q leaves, the output column `d`. -/
structure MParams where
  steps : Nat
  tbits : Nat
  C : Nat
  keys : List Bool
  row : Nat
  d : Nat

def MParams.T (P : MParams) : Nat := 2 ^ P.tbits
def MParams.visible (P : MParams) (k : Nat) : Bool := P.keys.getD k false
/-- The key-set row as a visible-set row. -/
def MParams.toV (P : MParams) : VParams := ⟨P.steps, P.tbits, P.C, P.keys.length, P.visible, P.row, P.d⟩
def MParams.presentChunks (P : MParams) : List Nat := P.toV.presentChunks

/-- `AttentionSpec.output` of a row with an explicit key set. -/
def maskOutput (P : MParams) : ATerm := vOutput P.toV

/-- The split kernel of the class (`vSplitKernel`). -/
def mSplitKernel (P : MParams) (σ : Nat → Nat) : ATerm := vSplitKernel P.toV σ

theorem mSplitKernel_eq_fused (P : MParams) (σ : Nat → Nat) : mSplitKernel P σ = maskOutput P := rfl

/-- A row without a present chunk outputs `+0`. -/
theorem mask_empty_row (P : MParams) (h : P.presentChunks = []) : maskOutput P = zeroOut := v_empty_row P.toV h

/-- A row of a launch of the class: its own key bits, its head, its row id. -/
structure MRow where
  keys : List Bool
  h : Nat
  row : Nat
  deriving DecidableEq, Repr

def mRowOutput (steps tbits C d : Nat) (r : MRow) : ATerm := maskOutput ⟨steps, tbits, C, r.keys, r.row, d⟩

/-- The launch applies the per-row term to every row: each row brings its own key set, there is no batch parameter inside. -/
def mLaunch (M : Nat) (rows : Fin M → MRow) (steps tbits C d : Nat) (r : Fin M) : ATerm :=
  launchOf (mRowOutput steps tbits C d) M rows r

/-- **Batch invariance (R2)** with per-row key sets (`launchOf_batch_invariance`). -/
theorem mask_batch_invariance (steps tbits C d : Nat) {M₁ M₂ : Nat}
    (rows₁ : Fin M₁ → MRow) (rows₂ : Fin M₂ → MRow) (r₁ : Fin M₁) (r₂ : Fin M₂) (h : rows₁ r₁ = rows₂ r₂) :
    mLaunch M₁ rows₁ steps tbits C d r₁ = mLaunch M₂ rows₂ steps tbits C d r₂ :=
  launchOf_batch_invariance _ rows₁ rows₂ r₁ r₂ h

/-- **A row's output depends on its own key set alone** (`launchOf_row_locality`). -/
theorem mask_row_locality (steps tbits C d : Nat) {M : Nat} (rows rows' : Fin M → MRow) (r : Fin M) (h : rows r = rows' r) :
    mLaunch M rows steps tbits C d r = mLaunch M rows' steps tbits C d r :=
  launchOf_row_locality _ rows rows' r h

theorem mask_permutation_invariance (steps tbits C d : Nat) {M : Nat} (rows : Fin M → MRow) (σ : Fin M → Fin M) (r : Fin M) :
    mLaunch M (rows ∘ σ) steps tbits C d r = mLaunch M rows steps tbits C d (σ r) := rfl

theorem mask_subbatch_invariance (steps tbits C d : Nat) {M k : Nat} (rows : Fin M → MRow) (sel : Fin k → Fin M) (i : Fin k) :
    mLaunch k (rows ∘ sel) steps tbits C d i = mLaunch M rows steps tbits C d (sel i) := rfl

/-- The key bits of a causal range over a request of `kvLen` keys: the mask row that reproduces the causal row at position
`p` with window `win`. The generated cases decide `maskOutput` of it equal to the causal `output` on the toy rows. -/
def causalKeys (kvLen p : Nat) (win : Int) : List Bool := (List.range kvLen).map (visibleG p win)

/-- The wrapper's AND of the window into a mask row: token `i` of `qLen` keeps key `k` when `kvLen - qLen + i - win ≤ k`
(the regular kernels' rule, also for more query tokens than keys); a negative `win` is no window. -/
def windowKeys (keys : List Bool) (qLen i : Nat) (win : Int) : List Bool :=
  if win < 0 then keys
  else (List.range keys.length).map
    (fun k => keys.getD k false && decide ((keys.length : Int) - (qLen : Int) + (i : Int) - win ≤ (k : Int)))

/-- A row's output under a configuration (`vKernel`). -/
def mKernel (b : Config) (fusedAuto : Bool) (P : MParams) (σ : Nat → Nat) : ATerm := vKernel b fusedAuto P.toV σ

/-- **Configuration invariance (R3)** of the explicit-key-set class (`v_config_invariance`). -/
theorem mask_config_invariance (b₁ b₂ : Config) (f₁ f₂ : Bool) (P : MParams) (σ τ : Nat → Nat) :
    mKernel b₁ f₁ P σ = mKernel b₂ f₂ P τ := v_config_invariance b₁ b₂ f₁ f₂ P.toV σ τ

/-! ### A key set equal to a row's visible set is that row

The explicit-key-set class contains the other classes as functions: the key-set row whose bits are a row's visible set over
`[0, L)` IS that row as a visible-set row, so it has its term. Stated once for any visible set that is empty from `L` on; the
causal row and the non-causal row (here) and the ranged row (`AttnR.key_set_row_of_range_row`) are its uses. The generated cases decide the same
equalities over longer requests (key bits past the row's last visible key). -/

/-- The key-set row with the visible set of `V` over `[0, V.L)`. -/
def MParams.ofV (V : VParams) : MParams := ⟨V.steps, V.tbits, V.C, (List.range V.L).map V.vis, V.row, V.d⟩

theorem getD_map_range (f : Nat → Bool) (L k : Nat) (hout : ∀ k, L ≤ k → f k = false) :
    ((List.range L).map f).getD k false = f k := by
  by_cases hk : k < L
  · simp [List.getD_eq_getElem?_getD, hk]
  · have h := hout k (by omega)
    have hn : (List.range L)[k]? = none := List.getElem?_eq_none (by simp; omega)
    simp [List.getD_eq_getElem?_getD, hn, h]

theorem ofV_toV (V : VParams) (hout : ∀ k, V.L ≤ k → V.vis k = false) : (MParams.ofV V).toV = V := by
  have hv : (MParams.ofV V).visible = V.vis := by
    funext k
    exact getD_map_range V.vis V.L k hout
  cases V
  simp_all [MParams.ofV, MParams.toV]

/-- **A key set equal to a row's visible set gives that row's term.** -/
theorem key_set_row_of_visible_set (V : VParams) (hout : ∀ k, V.L ≤ k → V.vis k = false) (hne : V.presentChunks ≠ []) :
    maskOutput (MParams.ofV V) = vTerm V := by
  unfold maskOutput
  rw [ofV_toV V hout]
  exact vOutput_eq_term V hne

/-- **A key set equal to a row's key range is that row**, under both position-derived modes: the mask row
`causalKeys (p + 1) p win` gives the causal class's term (and hence its bits and the decode step's), the mask row of every
key of the request the non-causal class's. -/
theorem key_set_row_of_causal_row (P : Params) (hkv : P.kv = "") (hne : P.presentChunks ≠ []) :
    maskOutput (MParams.ofV P.toV) = output P := by
  rw [range_row_is_visible_set_row P hkv]
  apply key_set_row_of_visible_set P.toV _ hne
  intro k hk
  have hk' : P.L ≤ k := hk
  have : ¬ (P.lo ≤ k ∧ k < P.L) := by omega
  simp [Params.toV, Core.toV, Params.core, visibleR, this]

/-- The all-ones mask row over a request of `kvLen` keys. -/
def allKeys (kvLen : Nat) : List Bool := List.replicate kvLen true

theorem map_range_all_visible (n : Nat) : (List.range n).map (visibleR 0 n) = allKeys n := by
  apply List.ext_getElem
  · simp [allKeys]
  · intro i h₁ h₂
    have hi : i < n := by simpa using h₁
    simp [allKeys, visibleR, hi]

/-- **An all-ones key set is the non-causal row**: the mask row that shows a token every key of its request gives the
non-causal class's term, whatever the token's position (the same visible set, so the same term and the same bits). -/
theorem all_keys_row_is_noncausal_row (P : Params) (hkv : P.kv = "") (h : P.causal = false) (hne : P.presentChunks ≠ []) :
    maskOutput ⟨P.steps, P.tbits, P.C, allKeys P.kvLen, P.row, P.d⟩ = output P := by
  have e : (⟨P.steps, P.tbits, P.C, allKeys P.kvLen, P.row, P.d⟩ : MParams) = MParams.ofV P.toV := by
    simp [MParams.ofV, Params.toV, Core.toV, Params.core, Params.L, Params.lo, LMode, loMode, h, map_range_all_visible]
  rw [e]
  exact key_set_row_of_causal_row P hkv hne

/-- **The key set reaches the term**: two key sets differing in one key are different terms (a toy row, decided), so the
class is a function of the mask and one receipt covers it only because the mask is an input, as the position is. -/
theorem mask_output_depends_on_keys :
    maskOutput ⟨4, 4, 32, [true, false, true, true], 0, 0⟩ ≠ maskOutput ⟨4, 4, 32, [true, true, true, true], 0, 0⟩ := by
  native_decide

end BIK.Attn
