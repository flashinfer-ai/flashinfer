-- Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
import Lean
import BIKernels
/-! `lake exe axioms`: the enforced axiom policy of the library.

Every declaration of the `BIKernels.*` modules is checked:

* `sorryAx` anywhere fails the build;
* a theorem may depend on Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`) and on nothing else,
  except the named theorems in `decidedTheorems` below, which are decided by `native_decide` and therefore depend on
  `Lean.ofReduceBool` as well: the axiom that `Lean.reduceBool c = true` implies `c = true`, i.e. it trusts the
  compiled evaluator (Lean's code generator and interpreter) for the evaluation of these closed Boolean terms. Every
  other generated conformance case (`BIKernels.Cases.*`) uses kernel `decide` and needs no such trust.

The claim the policy enforces is therefore "Lean's standard axioms, plus `Lean.ofReduceBool` for the named
exhaustive table checks", never "standard axioms only". -/
open Lean

def standardAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]
def decidedAxiom : Name := ``Lean.ofReduceBool
/-- The named `native_decide` theorems: the exhaustive checks over the generators' configuration spaces and the GEMM
dispatcher's picks (hundreds of records, beyond what kernel `decide` evaluates in reasonable time), the attention spec, LSE and sink cases
(terms of tens of kilobytes), the attention class-separation theorems, the explicit-key-set attention cases
(`BIKernels.Cases.AttentionMask`: the spec terms and the equalities with the causal and the non-causal rows of the same visible
set), the ranged attention class's spec cases, toy-row theorems and key-set equalities (`BIKernels.Cases.AttentionRanges`)
and the NVFP4 4over6 error-term lists (16 strings of up to 7 KB per theorem: the kernel took more than an hour on them). -/
def decidedTheorems : List Name :=
  [``BIK.gemm_space_ok, ``BIK.gemm_space_c4_ok, ``BIK.gemm_space_c4_cta_twins, ``BIK.gemm_dispatch_in_space,
   ``BIK.gemm_fp8_space_ok, ``BIK.gemm_fp8_space_c4_ok, ``BIK.gemm_fp8_space_c4_cta_twins, ``BIK.gemm_fp8_dispatch_in_space,
   ``BIK.gemm_fp8bs_space_ok, ``BIK.gemm_fp8bs_dispatch_in_space,
   ``BIK.gemm_mx8_space_ok, ``BIK.gemm_mx8_space_c4_ok, ``BIK.gemm_mx8_space_c4_cta_twins, ``BIK.gemm_mx8_dispatch_in_space,
   ``BIK.gemm_mx8_space_decode_ok, ``BIK.gemm_mx8_space_c2_ok,
   ``BIK.gemm_mx8k64_space_ok, ``BIK.gemm_mx8k64_space_c4_ok, ``BIK.gemm_mx8k64_space_c4_cta_twins, ``BIK.gemm_mx8k64_dispatch_in_space,
   ``BIK.gemm_mx8k64_space_decode_ok, ``BIK.gemm_mx8k64_space_c2_ok,
   ``BIK.gemm_nvfp4_space_ok, ``BIK.gemm_nvfp4_space_c4_ok, ``BIK.gemm_nvfp4_space_c4_cta_twins, ``BIK.gemm_nvfp4_dispatch_in_space,
   ``BIK.gemm_nvfp4_space_decode_ok, ``BIK.gemm_nvfp4_space_c2_ok,
   ``BIK.gemm_nvfp4k128_space_ok, ``BIK.gemm_nvfp4k128_space_c4_ok, ``BIK.gemm_nvfp4k128_space_c4_cta_twins, ``BIK.gemm_nvfp4k128_dispatch_in_space,
   ``BIK.gemm_nvfp4k128_space_decode_ok, ``BIK.gemm_nvfp4k128_space_c2_ok,
   ``BIK.gemm_mx4_space_ok, ``BIK.gemm_mx4_space_c4_ok, ``BIK.gemm_mx4_space_c4_cta_twins, ``BIK.gemm_mx4_dispatch_in_space,
   ``BIK.gemm_mx4_space_decode_ok, ``BIK.gemm_mx4_space_c2_ok,
   ``BIK.gemm_mx4k128_space_ok, ``BIK.gemm_mx4k128_space_c4_ok, ``BIK.gemm_mx4k128_space_c4_cta_twins, ``BIK.gemm_mx4k128_dispatch_in_space,
   ``BIK.gemm_mx4k128_space_decode_ok, ``BIK.gemm_mx4k128_space_c2_ok,
   ``BIK.gemm_mxw48_space_ok, ``BIK.gemm_mxw48_space_c4_ok, ``BIK.gemm_mxw48_space_c4_cta_twins, ``BIK.gemm_mxw48_dispatch_in_space,
   ``BIK.gemm_mxw48_space_decode_ok, ``BIK.gemm_mxw48_space_c2_ok,
   ``BIK.gemm_mxw48k64_space_ok, ``BIK.gemm_mxw48k64_space_c4_ok, ``BIK.gemm_mxw48k64_space_c4_cta_twins, ``BIK.gemm_mxw48k64_dispatch_in_space,
   ``BIK.gemm_mxw48k64_space_decode_ok, ``BIK.gemm_mxw48k64_space_c2_ok,
   ``BIK.attn_a0_spec, ``BIK.attn_a1_spec, ``BIK.attn_a2_spec, ``BIK.attn_a3_spec, ``BIK.attn_a4_spec, ``BIK.attn_a5_spec, ``BIK.attn_a6_spec, ``BIK.attn_a7_spec, ``BIK.attn_a8_spec, ``BIK.attn_a9_spec, ``BIK.attn_a10_spec, ``BIK.attn_a11_spec, ``BIK.attn_a12_spec, ``BIK.attn_a13_spec, ``BIK.attn_a14_spec, ``BIK.attn_a15_spec, ``BIK.attn_a16_spec, ``BIK.attn_a17_spec, ``BIK.attn_a18_spec, ``BIK.attn_a19_spec, ``BIK.attn_a20_spec, ``BIK.attn_a21_spec, ``BIK.attn_a22_spec, ``BIK.attn_a23_spec, ``BIK.attn_a24_spec, ``BIK.attn_a25_spec, ``BIK.attn_a2_lse2, ``BIK.attn_a2_lseE, ``BIK.attn_a3_lse2, ``BIK.attn_a3_lseE, ``BIK.attn_a5_lse2, ``BIK.attn_a5_lseE, ``BIK.attn_a7_lse2, ``BIK.attn_a7_lseE, ``BIK.attn_a8_lse2, ``BIK.attn_a8_lseE, ``BIK.attn_a10_lse2, ``BIK.attn_a10_lseE, ``BIK.attn_a11_lse2, ``BIK.attn_a11_lseE, ``BIK.attn_a12_lse2, ``BIK.attn_a12_lseE, ``BIK.attn_a15_lse2, ``BIK.attn_a15_lseE, ``BIK.attn_a18_lse2, ``BIK.attn_a18_lseE, ``BIK.attn_a21_lse2, ``BIK.attn_a21_lseE, ``BIK.attn_a22_lse2, ``BIK.attn_a22_lseE, ``BIK.attn_a23_lse2, ``BIK.attn_a23_lseE, ``BIK.attn_a24_lse2, ``BIK.attn_a24_lseE, ``BIK.attn_a25_lse2, ``BIK.attn_a25_lseE, ``BIK.attn_a2_sink, ``BIK.attn_a2_sink_lse2, ``BIK.attn_a2_sink_lseE, ``BIK.attn_a3_sink, ``BIK.attn_a3_sink_lse2, ``BIK.attn_a3_sink_lseE, ``BIK.attn_a5_sink, ``BIK.attn_a5_sink_lse2, ``BIK.attn_a5_sink_lseE, ``BIK.attn_a7_sink, ``BIK.attn_a7_sink_lse2, ``BIK.attn_a7_sink_lseE, ``BIK.attn_a8_sink, ``BIK.attn_a8_sink_lse2, ``BIK.attn_a8_sink_lseE, ``BIK.attn_a10_sink, ``BIK.attn_a10_sink_lse2, ``BIK.attn_a10_sink_lseE, ``BIK.attn_a11_sink, ``BIK.attn_a11_sink_lse2, ``BIK.attn_a11_sink_lseE, ``BIK.attn_a12_sink, ``BIK.attn_a12_sink_lse2, ``BIK.attn_a12_sink_lseE, ``BIK.attn_a15_sink, ``BIK.attn_a15_sink_lse2, ``BIK.attn_a15_sink_lseE, ``BIK.attn_a18_sink, ``BIK.attn_a18_sink_lse2, ``BIK.attn_a18_sink_lseE, ``BIK.attn_a21_sink, ``BIK.attn_a21_sink_lse2, ``BIK.attn_a21_sink_lseE, ``BIK.attn_a22_sink, ``BIK.attn_a22_sink_lse2, ``BIK.attn_a22_sink_lseE, ``BIK.attn_a23_sink, ``BIK.attn_a23_sink_lse2, ``BIK.attn_a23_sink_lseE, ``BIK.attn_a24_sink, ``BIK.attn_a24_sink_lse2, ``BIK.attn_a24_sink_lseE, ``BIK.attn_a25_sink, ``BIK.attn_a25_sink_lse2, ``BIK.attn_a25_sink_lseE, ``BIK.attn_space_d64_size, ``BIK.attn_space_d64_ok, ``BIK.attn_space_d128_size, ``BIK.attn_space_d128_ok, ``BIK.attn_space_d256_size, ``BIK.attn_space_d256_ok, ``BIK.Attn.output_depends_on_C, ``BIK.Attn.output_depends_on_D, ``BIK.Attn.output_depends_on_D_64, ``BIK.Attn.output_depends_on_mode, ``BIK.Attn.output_depends_on_sink, ``BIK.Attn.output_depends_on_sink_noncausal, ``BIK.Attn.lse_depends_on_mode, ``BIK.Attn.sink_depends_on_mode,
   ``BIK.attn_space_lowbit_d64_size, ``BIK.attn_space_lowbit_d64_ok, ``BIK.attn_space_lowbit_d128_size, ``BIK.attn_space_lowbit_d128_ok, ``BIK.attn_space_lowbit_d256_size, ``BIK.attn_space_lowbit_d256_ok,
   ``BIK.Attn.output_depends_on_kv, ``BIK.Attn.output_depends_on_kv_fmt, ``BIK.Attn.output_depends_on_kv_nvfp4, ``BIK.Attn.output_depends_on_kv_th, ``BIK.Attn.output_depends_on_kv_th_fmt, ``BIK.Attn.output_depends_on_kv_th_bf16, ``BIK.Attn.masked_scales_absent, ``BIK.Attn.output_depends_on_mode_kv, ``BIK.Attn.noncausal_scales_are_the_requests,
   ``BIK.Attn.lse_depends_on_kv, ``BIK.Attn.sink_depends_on_kv, ``BIK.Attn.lse_free_of_value_scales,
   ``BIK.Attn.mask_output_depends_on_keys, ``BIK.attnm_m0_spec, ``BIK.attnm_m1_spec, ``BIK.attnm_m2_spec, ``BIK.attnm_m3_spec, ``BIK.attnm_m4_spec, ``BIK.attnm_m5_spec, ``BIK.attnm_m6_spec, ``BIK.attnm_m7_spec, ``BIK.attnm_a0_causal, ``BIK.attnm_a1_causal, ``BIK.attnm_a2_causal, ``BIK.attnm_a3_causal, ``BIK.attnm_a4_causal, ``BIK.attnm_a5_causal, ``BIK.attnm_a6_causal, ``BIK.attnm_a7_causal, ``BIK.attnm_a8_causal, ``BIK.attnm_a9_causal, ``BIK.attnm_a10_noncausal, ``BIK.attnm_a11_noncausal, ``BIK.attnm_a12_noncausal, ``BIK.attnm_a13_noncausal,
   ``BIK.attnr_r0_spec, ``BIK.attnr_r1_spec, ``BIK.attnr_r2_spec, ``BIK.attnr_r3_spec, ``BIK.attnr_r4_spec, ``BIK.attnr_r5_spec, ``BIK.attnr_r6_spec, ``BIK.attnr_r0_keyset, ``BIK.attnr_r1_keyset, ``BIK.attnr_r2_keyset, ``BIK.attnr_r3_keyset, ``BIK.attnr_r4_keyset, ``BIK.attnr_r5_keyset, ``BIK.attnr_r6_keyset, ``BIK.AttnR.output_depends_on_range, ``BIK.AttnR.range_around_position_is_causal_at_end,
   ``BIK.q46_16_nvfp4_quant_4over6_mae_t4, ``BIK.q46_16_nvfp4_quant_4over6_mae_t6, ``BIK.q46_16_nvfp4_quant_4over6_mse_t4, ``BIK.q46_16_nvfp4_quant_4over6_mse_t6,
   ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mae_e448_t4, ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mae_e448_t6, ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mae_e256_t4, ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mae_e256_t6,
   ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mse_e448_t4, ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mse_e448_t6, ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mse_e256_t4, ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mse_e256_t6,
   ``BIK.q46_48_nvfp4_quant_4over6_mae_t4, ``BIK.q46_48_nvfp4_quant_4over6_mae_t6, ``BIK.q46_48_nvfp4_quant_4over6_mse_t4, ``BIK.q46_48_nvfp4_quant_4over6_mse_t6,
   ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mae_e448_t4, ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mae_e448_t6, ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mae_e256_t4, ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mae_e256_t6,
   ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mse_e448_t4, ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mse_e448_t6, ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mse_e256_t4, ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mse_e256_t6]
def moduleOf (env : Environment) (n : Name) : Option Name :=
  match env.getModuleIdxFor? n with
  | some idx => env.header.moduleNames[idx.toNat]?
  | none => none

def isOurs (m : Option Name) : Bool :=
  match m with
  | some m => m.toString.startsWith "BIKernels"
  | none => false

/-- Compiler-generated auxiliaries (`_cstage1` / `_cstage2` stages carrying `lcProof` / `lcUnreachable`, `_spec_n`
specialisations, `_elambda_n` closures, the `_auxLemma.n` helpers `native_decide` emits for a decided theorem, the
`_private` prefix of derived instances) are not proofs: every user theorem they belong to is checked by its own name. -/
def isGenerated (n : Name) : Bool :=
  n.components.any fun c => c.toString.startsWith "_"

def main : IO UInt32 := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `BIKernels }] {} 0
  let mut failures : Array String := #[]
  let mut checked := 0
  let mut decided := 0
  let mut sorries := 0
  for (n, _) in env.constants.toList do
    let m := moduleOf env n
    unless isOurs m do continue
    if isGenerated n then continue
    let (_, st) := ((CollectAxioms.collect n).run env).run {}
    checked := checked + 1
    if st.axioms.contains ``sorryAx then
      sorries := sorries + 1
      failures := failures.push s!"{n}: depends on sorryAx"
    let allowDecided := decidedTheorems.contains n
    if st.axioms.contains decidedAxiom then decided := decided + 1
    for a in st.axioms do
      if a == ``sorryAx then continue
      if standardAxioms.contains a then continue
      if a == decidedAxiom && allowDecided then continue
      failures := failures.push s!"{n}: axiom {a} is outside the policy (module {m.getD .anonymous})"
  IO.println s!"axioms check: {checked} user declarations of BIKernels.*, {decided} named table theorems decided by native_decide (Lean.ofReduceBool), {sorries} with sorry, {failures.size} violations"
  for f in failures do
    IO.eprintln s!"  VIOLATION {f}"
  return (if failures.isEmpty then 0 else 1)
