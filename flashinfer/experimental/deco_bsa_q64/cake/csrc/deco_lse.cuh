// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef FLASHINFER_DECO_RETURN_LSE

#define DECO_LSE_KERNEL_PARAM , float* lse
#define DECO_LSE_TENSOR_PARAM , TensorView a_lse
#define DECO_LSE_KERNEL_ARG , &v_lse
#define DECO_LSE_TENSOR_ARG(REF)                          \
  check_dtype(a_lse, DLDataType{kDLFloat, 32, 1}, "lse"); \
  check_contiguous(a_lse, "lse");                         \
  check_same_device(a_lse, REF, "lse", "q4");             \
  void* v_lse = DataPtr(a_lse);

#define DECO_LSE_OPEN(OUTPUT, SEQ, HEADS, TILE, HEAD, BATCH)     \
  "{\n"                                                          \
  ".reg .pred lse_leader, lse_row0, lse_row1;\n"                 \
  ".reg .b32 lse_tid, lse_quad, lse_row, lse_second, lse_seq;\n" \
  ".reg .b32 lse_heads, lse_bh, lse_limit, lse_tiles;\n"         \
  ".reg .b64 lse_ptr, lse_delta, lse_meta;\n"                    \
  ".reg .f32 lse_result0, lse_result1, lse_peak, lse_other;\n"   \
  "mov.u32 lse_tid, %%tid.x;\n"                                  \
  "and.b32 lse_quad, lse_tid, 3;\n"                              \
  "setp.eq.u32 lse_leader, lse_quad, 0;\n"                       \
  "@!lse_leader bra DECO_LSE_DONE;\n"                            \
  "ld.param.b32 lse_seq, [" #SEQ                                 \
  "];\n"                                                         \
  "ld.param.b32 lse_heads, [" #HEADS                             \
  "];\n"                                                         \
  "ld.param.b64 lse_ptr, [" #OUTPUT                              \
  "];\n"                                                         \
  "mad.lo.u32 lse_bh, " #BATCH ", lse_heads, " #HEAD             \
  ";\n"                                                          \
  "shr.u32 lse_row, lse_tid, 5;\n"                               \
  "shl.b32 lse_row, lse_row, 4;\n"                               \
  "bfe.u32 lse_quad, lse_tid, 2, 3;\n"                           \
  "add.u32 lse_row, lse_row, lse_quad;\n"                        \
  "mad.lo.u32 lse_row, " #TILE                                   \
  ", 64, lse_row;\n"                                             \
  "add.u32 lse_second, lse_row, 8;\n"                            \
  "mul.wide.u32 lse_delta, lse_bh, lse_seq;\n"                   \
  "cvt.u64.u32 lse_meta, lse_row;\n"                             \
  "add.u64 lse_delta, lse_delta, lse_meta;\n"                    \
  "shl.b64 lse_delta, lse_delta, 2;\n"                           \
  "add.u64 lse_ptr, lse_ptr, lse_delta;\n"

#define DECO_LSE_BASE(RESULT, ANCHOR, SUM)     \
  "lg2.approx.f32 " #RESULT ", " #SUM          \
  ";\n"                                        \
  "add.f32 " #RESULT ", " #RESULT ", " #ANCHOR \
  ";\n"                                        \
  "sub.f32 " #RESULT ", " #RESULT ", 0f40800000;\n"

#define DECO_LSE_SINK(RESULT, SINK)             \
  "max.f32 lse_peak, " #RESULT ", " #SINK       \
  ";\n"                                         \
  "min.f32 lse_other, " #RESULT ", " #SINK      \
  ";\n"                                         \
  "sub.f32 lse_other, lse_other, lse_peak;\n"   \
  "ex2.approx.ftz.f32 lse_other, lse_other;\n"  \
  "add.f32 lse_other, lse_other, 0f3F800000;\n" \
  "lg2.approx.f32 lse_other, lse_other;\n"      \
  "add.f32 " #RESULT ", lse_peak, lse_other;\n"

#define DECO_LSE_CLOSE                                   \
  "min.u32 lse_limit, lse_limit, lse_seq;\n"             \
  "setp.lt.u32 lse_row0, lse_row, lse_limit;\n"          \
  "setp.lt.u32 lse_row1, lse_second, lse_limit;\n"       \
  "mul.f32 lse_result0, lse_result0, 0f3F317218;\n"      \
  "mul.f32 lse_result1, lse_result1, 0f3F317218;\n"      \
  "@lse_row0 st.global.f32 [lse_ptr], lse_result0;\n"    \
  "@lse_row1 st.global.f32 [lse_ptr+32], lse_result1;\n" \
  "DECO_LSE_DONE:\n"                                     \
  "}\n"

#define DECO_MHA_LSE(OUT, SQ, H, TILE, HEAD, B, VALID, SINK, A0, A1, L0, L1)   \
  DECO_LSE_OPEN(OUT, SQ, H, TILE, HEAD, B)                                     \
  "ld.param.b32 lse_limit, [" #VALID "];\n" DECO_LSE_BASE(lse_result0, A0, L0) \
      DECO_LSE_BASE(lse_result1, A1, L1) DECO_LSE_SINK(lse_result0, SINK)      \
          DECO_LSE_SINK(lse_result1, SINK) DECO_LSE_CLOSE

#define DECO_GQA_LSE(OUT, SQ, H, TILE, HEAD, B, Q_SIZES, L0, L1)       \
  DECO_LSE_OPEN(OUT, SQ, H, TILE, HEAD, B)                             \
  "ld.param.b64 lse_meta, [" #Q_SIZES                                  \
  "];\n"                                                               \
  "shr.u32 lse_tiles, lse_seq, 6;\n"                                   \
  "mad.lo.u32 lse_limit, " #B ", lse_tiles, " #TILE                    \
  ";\n"                                                                \
  "mul.wide.u32 lse_delta, lse_limit, 4;\n"                            \
  "add.u64 lse_meta, lse_meta, lse_delta;\n"                           \
  "ld.global.b32 lse_limit, [lse_meta];\n"                             \
  "mad.lo.u32 lse_limit, " #TILE                                       \
  ", 64, lse_limit;\n" DECO_LSE_BASE(lse_result0, gqa_lse_anchor0, L0) \
      DECO_LSE_BASE(lse_result1, gqa_lse_anchor1, L1) DECO_LSE_CLOSE

#define DECO_GQA_LSE_ANCHORS ".reg .f32 gqa_lse_anchor0, gqa_lse_anchor1;\n"
#define DECO_GQA_SAVE_ANCHOR(ROW, REG) "mov.b32 gqa_lse_anchor" #ROW ", " #REG ";\n"

#else

#define DECO_LSE_KERNEL_PARAM
#define DECO_LSE_TENSOR_PARAM
#define DECO_LSE_KERNEL_ARG
#define DECO_LSE_TENSOR_ARG(REF)
#define DECO_MHA_LSE(...)
#define DECO_GQA_LSE(...)
#define DECO_GQA_LSE_ANCHORS
#define DECO_GQA_SAVE_ANCHOR(ROW, REG)

#endif
