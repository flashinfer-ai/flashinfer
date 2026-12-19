import Lake
open Lake DSL

-- The kernel decides the generated conformance theorems by evaluating `String` equalities of several KB (a list of
-- characters: the recursion is as deep as the string); the default 8 MB thread stack overflows near 6.4 KB, and the
-- build runs `lean` with a 64 MB thread stack (an argument outside the trace: it changes no build result). The generated
-- cases keep every decided string under a few KB (the NVFP4 4over6 error chains are pinned term by term: their whole strings
-- reach 260 KB, which no thread stack the kernel's recursion could use would hold).
package bikernels where
  weakLeanArgs := #["--tstack=65536"]

@[default_target]
lean_lib BIKernels

lean_exe conformance where
  root := `Main

lean_exe quantconformance where
  root := `QuantMain

lean_exe samplingconformance where
  root := `SamplingMain

lean_exe megamoeconformance where
  root := `MegaMoEMain

lean_exe nvfp4megamoeconformance where
  root := `NVFP4MegaMoEMain

lean_exe mxfp4megamoeconformance where
  root := `MXFP4MegaMoEMain

lean_exe mxfp8megamoeconformance where
  root := `MXFP8MegaMoEMain

lean_exe gdnconformance where
  root := `GdnMain

lean_exe kdaconformance where
  root := `KdaMain

lean_exe mlasparseconformance where
  root := `MlaSparseMain

lean_exe axioms where
  root := `Axioms
  supportInterpreter := true

lean_exe moeconformance where
  root := `MoEMain

lean_exe fp8bsconformance where
  root := `Fp8BsMain

lean_exe moemxfp8conformance where
  root := `MoEMxfp8Main

lean_exe numericalmegamoeconformance where
  root := `NumericalMegaMoEMain

lean_exe a16megamoeconformance where
  root := `A16MegaMoEMain

lean_exe moenvfp4conformance where
  root := `MoENvfp4Main

lean_exe moemxfp4conformance where
  root := `MoEMxfp4Main

lean_exe moemxfp4w8aconformance where
  root := `MoEMxfp4w8aMain

lean_exe moew4a16conformance where
  root := `MoEW4a16Main
