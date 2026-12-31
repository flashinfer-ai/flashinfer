# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compiled host wrapper for the separate conv -> GDP path.

One TVM-FFI call checks every tensor of both kernels (dtype, shape, strides, alignment, device) before launching
either kernel on the current torch stream. The wrapper derives the conv's pointer arguments and the GDP's intermediate
tensors (q, v, log_alpha, beta) from the input tensors and one workspace. `ab` is passed only to be checked; the conv
reads the gate logits through x at ab_offset.

The wrapper launches the conv's and the GDP's own kernel objects, with the same arguments and SASS as their separate
builds.

Workspace layout (workspace_layout): q [B, T, H, 128] FP16 as the conv's q_buf [B, H, T, 128], v [B, T, H, 3, 64] FP16
as v_buf [B, H, T, 192], log_alpha [B, T, H] FP32, beta [B, T, H, 3] FP32, each region at a 256-B aligned offset. The
FP8 path (kq_fp8) stores q as E4M3 codes (1 B per element) and appends q_scale [B, T, H] FP32 as the conv's [B, H, T]
row scales.

B is a run-time value (out.shape[0]): the regions' offsets and extents are computed from it at each launch, so one build
serves every B whose kernels' compile keys (the conv's, the GDP's batch plan, the norm's) agree."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float16, Float32, Int32, Int64

from .conv_math import DK, DV, NU

WORKSPACE_ALIGN = 256


def _align_workspace_bytes(nbytes):
    return -(-nbytes // WORKSPACE_ALIGN) * WORKSPACE_ALIGN


def region_bytes(tokens, heads, kq_fp8=False):
    """Bytes per request of q, v, log_alpha and beta (kq_fp8: and q_scale) (the workspace regions, before
    alignment)."""
    sizes = (tokens * heads * DK * (1 if kq_fp8 else 2), tokens * heads * NU * DV * 2, tokens * heads * 4,
             tokens * heads * NU * 4)
    return sizes + ((tokens * heads * 4,) if kq_fp8 else ())


def workspace_layout(batch_size, tokens, heads, kq_fp8=False):
    """Byte offsets of q, v, log_alpha and beta (kq_fp8: and q_scale) in the separate pair's workspace, and its total
    size in bytes."""
    sizes = tuple(batch_size * n for n in region_bytes(tokens, heads, kq_fp8))
    offsets, total = [], 0
    for size in sizes:
        offsets.append(total)
        total += _align_workspace_bytes(size)
    return tuple(offsets), total


class SeparatePair:
    """conv_kernel (conv.RingConvKernel) then gdp_kernel (gdp.GdpReplayKernel) for T tokens, H heads (B: run-time,
    out.shape[0]); gate_vec: the conv's gate-prep form (a_log / dt_bias 8-B aligned vectors, else 4-B words)."""

    def __init__(self, conv_kernel, gdp_kernel, tokens, heads, gate_vec, norm_kernel=None, kq_fp8=False):
        self.conv_kernel, self.gdp_kernel = conv_kernel, gdp_kernel
        # gated norm: in the GDP's epilogue (gdp_kernel built with gated_norm_eps; it takes norm_z / norm_w), or
        # norm_kernel (gated_norm.GatedNormKernel) launched after the GDP (the "standalone" placement), or neither.
        self.norm_kernel = norm_kernel
        self.tokens, self.heads = tokens, heads
        self.gate_vec = bool(gate_vec)
        # kq_fp8: E4M3 Q / K (the FP8 path): the workspace's q holds codes, q_scale their row scales.
        self.kq_fp8 = bool(kq_fp8)

    def _conv_work_table(self, work_table, ptr):
        """the conv's work-table pointer (the "rec" form only), else None."""
        if self.conv_kernel.work_table:
            return ptr(work_table, Int32)
        return None

    def _region_offsets(self, batch_size):
        """workspace_layout's region offsets (bytes, Int64) for the run-time batch_size (host side of the launch)."""
        offsets, total = [], Int64(0)
        for size in region_bytes(self.tokens, self.heads, self.kq_fp8):
            offsets.append(total)
            total = total + ((Int64(batch_size) * size + (WORKSPACE_ALIGN - 1)) & Int64(-WORKSPACE_ALIGN))
        return offsets

    def _region(self, workspace, offset, dtype, shape, stride):
        ptr = cute.make_ptr(dtype, workspace.iterator.toint() + offset, cute.AddressSpace.gmem, assumed_align=16)
        return cute.make_tensor(ptr, cute.make_layout(shape, stride=stride))

    @cute.jit
    def __call__(self, x, ab, conv_weight, conv_state, k_ring, state_indices, conv_state_indices, ring_start, hist_len,
                 valid_len, bank_words, gate_params, workspace, state, out, diagnostic_u, u_ring, g_ring, seed,
                 scale: Float32, items: Int32, heads: Int32, x_pitch: Int32, l2_prefetch_ahead: Int32, ab_offset: Int32,
                 gate_prep_ctas: Int32, flush_min: Int32, stream, norm_z=None, norm_w=None):
        self._launch(x, ab, conv_weight, conv_state, k_ring, state_indices, conv_state_indices, ring_start, hist_len,
                     valid_len, bank_words, gate_params, workspace, state, out, diagnostic_u, u_ring, g_ring, seed,
                     scale, items, heads, x_pitch, l2_prefetch_ahead, ab_offset, gate_prep_ctas, flush_min, stream,
                     norm_z, norm_w)

    @cute.jit
    def _launch(self, x, ab, conv_weight, conv_state, k_ring, state_indices, conv_state_indices, ring_start, hist_len,
                valid_len, bank_words, gate_params, workspace, state, out, diagnostic_u, u_ring, g_ring, seed,
                scale: Float32, items: Int32, heads: Int32, x_pitch: Int32, l2_prefetch_ahead: Int32, ab_offset: Int32,
                gate_prep_ctas: Int32, flush_min: Int32, stream, norm_z=None, norm_w=None, state_scale=None,
                k_scale=None, u_scale=None, work_table=None):
        """__call__'s body; the FP8 path (Fp8PairEntry) also passes the row-scale tensors and the work table."""
        B, T, H = out.shape[0], self.tokens, self.heads
        offsets = self._region_offsets(B)
        q = self._region(workspace, offsets[0], cutlass.Uint8 if self.kq_fp8 else Float16, (B, T, H, DK),
                         (H * T * DK, DK, T * DK, 1))
        v = self._region(workspace, offsets[1], Float16, (B, T, H, NU, DV),
                         (H * T * NU * DV, NU * DV, T * NU * DV, DV, 1))
        log_alpha = self._region(workspace, offsets[2], Float32, (B, T, H), (T * H, H, 1))
        beta = self._region(workspace, offsets[3], Float32, (B, T, H, NU), (T * H * NU, H * NU, NU, 1))

        def ptr(t, dtype, align=16, offset=0):
            return cute.make_ptr(dtype, t.iterator.toint() + offset, cute.AddressSpace.gmem, assumed_align=align)

        # gate_params: FP32 [2, H] = (A_log; dt_bias), so dt_bias starts at byte offset 4 H.
        gate_align = 8 if cutlass.const_expr(self.gate_vec) else 4
        if cutlass.const_expr(self.kq_fp8):
            # The FP8 path: E4M3 Q / K codes (q region, k_ring: uint8) with their row scales (q_scale region [B, T, H]
            # = the conv's [B, H, T]; the k_scale pool tensor).
            q_scale = self._region(workspace, offsets[4], Float32, (B, T, H), (H * T, 1, T))
            self.conv_kernel._launch(ptr(x, Int32), ptr(conv_weight, Int32), ptr(conv_state, Int32), ptr(q, Int32),
                                     ptr(k_ring, Int32), ptr(v, Float16), ptr(state_indices, Int32),
                                     ptr(conv_state_indices, Int32), ptr(ring_start, Int32), ptr(hist_len, Int32),
                                     ptr(valid_len, Int32), ptr(bank_words, Int32), scale, items, heads, x_pitch,
                                     l2_prefetch_ahead, ab_offset, ptr(gate_params, Float32, gate_align),
                                     ptr(gate_params, Float32, gate_align, 4 * H), ptr(log_alpha, Float32),
                                     ptr(beta, Float32),
                                     gate_prep_ctas, stream, ptr(k_scale, Float32), ptr(q_scale, Float32), None,
                                     self._conv_work_table(work_table, ptr))
        else:
            self.conv_kernel(ptr(x, Int32), ptr(conv_weight, Int32), ptr(conv_state, Int32), ptr(q, Float16),
                             ptr(k_ring, Float16), ptr(v, Float16), ptr(state_indices, Int32),
                             ptr(conv_state_indices, Int32), ptr(ring_start, Int32), ptr(hist_len, Int32),
                             ptr(valid_len, Int32), ptr(bank_words, Int32), scale, items, heads, x_pitch,
                             l2_prefetch_ahead, ab_offset, ptr(gate_params, Float32, gate_align),
                             ptr(gate_params, Float32, gate_align, 4 * H), ptr(log_alpha, Float32), ptr(beta, Float32),
                             gate_prep_ctas, stream)
        # The GDP's `ring_start` argument takes bank_words: the op passes ring_bank there on banked rings and ring_start
        # itself on canonical rings, where the GDP reads ring_start as its ring cursor (on banked rings it reads the
        # bank word).
        if cutlass.const_expr(state_scale is not None):
            # The FP8 path: the GDP also takes the row scales (state, k_ring, q: the codes' uint8 views).
            if cutlass.const_expr(self.norm_kernel is None):
                self.gdp_kernel._launch(q, v, log_alpha, beta, state, state_indices, out, diagnostic_u, k_ring, u_ring,
                                        g_ring, hist_len, bank_words, valid_len, seed, flush_min, stream, norm_z,
                                        norm_w, state_scale, k_scale, q_scale, u_scale, work_table)
            else:
                self.gdp_kernel._launch(q, v, log_alpha, beta, state, state_indices, out, diagnostic_u, k_ring, u_ring,
                                        g_ring, hist_len, bank_words, valid_len, seed, flush_min, stream, None, None,
                                        state_scale, k_scale, q_scale, u_scale, work_table)
                self.norm_kernel(out, norm_z, norm_w, valid_len, state_indices, stream)
        elif cutlass.const_expr(self.norm_kernel is None):
            self.gdp_kernel(q, v, log_alpha, beta, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring,
                            hist_len, bank_words, valid_len, seed, flush_min, stream, norm_z, norm_w)
        else:
            self.gdp_kernel(q, v, log_alpha, beta, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring,
                            hist_len, bank_words, valid_len, seed, flush_min, stream)
            self.norm_kernel(out, norm_z, norm_w, valid_len, state_indices, stream)



class Fp8PairEntry:
    """The compiled entry point of an FP8 SeparatePair (kq_fp8, float8_e4m3fn state): __call__ is SeparatePair's plus
    the trailing row-scale tensors and the work table. A class of its own, so SeparatePair.__call__ (the 16-bit
    builds' entry point, also the one a FlashInfer disk-cache entry records) keeps its parameters."""

    def __init__(self, pair):
        self.pair = pair

    @cute.jit
    def __call__(self, x, ab, conv_weight, conv_state, k_ring, state_indices, conv_state_indices, ring_start, hist_len,
                 valid_len, bank_words, gate_params, workspace, state, out, diagnostic_u, u_ring, g_ring, seed,
                 scale: Float32, items: Int32, heads: Int32, x_pitch: Int32, l2_prefetch_ahead: Int32, ab_offset: Int32,
                 gate_prep_ctas: Int32, flush_min: Int32, stream, norm_z=None, norm_w=None, state_scale=None,
                 k_scale=None, u_scale=None, work_table=None):
        self.pair._launch(x, ab, conv_weight, conv_state, k_ring, state_indices, conv_state_indices, ring_start,
                          hist_len, valid_len, bank_words, gate_params, workspace, state, out, diagnostic_u, u_ring,
                          g_ring, seed, scale, items, heads, x_pitch, l2_prefetch_ahead, ab_offset, gate_prep_ctas,
                          flush_min, stream, norm_z, norm_w, state_scale, k_scale, u_scale, work_table)

_COMPILED = {}      # (conv key, GDP key, tensor and norm layouts, gate_vec, norm key) -> compiled SeparatePair
PAIR_POOL_ARGS = (3, 4, 13, 16, 17)     # conv_state, k_ring, state, u_ring, g_ring in SeparatePair's tensors
PAIR_BATCH_ARGS = (5, 6, 7, 8, 9, 10, 14, 15)     # the [B, ...] tensors (state_indices .. bank_words, out, diagnostic_u)
PAIR_ROW_ARGS = (0, 1)                  # the [B*T, ...] tensors: x, ab (and the norm's z)
WORKSPACE_ARG = 12
GATE_PARAMS_ARG = 11                    # gate_params in SeparatePair's tensors


def pair_view_dims(norm_count):
    """host.run_time_views dims of SeparatePair's tensors plus the norm's (z, weight) when norm_count is 2: the pool
    slot counts, B, B*T and the workspace size run-time."""
    dims = [None] * (19 + norm_count)
    for i in PAIR_POOL_ARGS:
        dims[i] = "pool"
    for i in PAIR_BATCH_ARGS:
        dims[i] = "B"
    for i in PAIR_ROW_ARGS + ((19,) if norm_count else ()):
        dims[i] = "rows"
    dims[WORKSPACE_ARG] = "workspace"
    return dims


def prepare_pair(conv_key, conv_kernel, gdp_key, gdp_kernel, tensors, tokens, heads, gate_vec, arch,
                 norm=(), norm_key=None, norm_kernel=None, state_scale=None, k_scale=None, u_scale=None,
                 work_table=None):
    """The compiled SeparatePair (TVM-FFI, env stream) for these kernels and tensors (SeparatePair.__call__ order;
    compiled on first use). gate_params (tensors[GATE_PARAMS_ARG]) is assumed 8-B aligned with gate_vec, else 4-B;
    every other tensor 16-B. norm: the gated norm's (z, weight), passed last (after flush_min) to the epilogue norm
    or, with norm_kernel (its compile key norm_key), to the standalone norm kernel. The workspace must hold
    workspace_layout(B, T, H)'s total (the op checks it). state_scale (float8_e4m3fn state, whose codes tensors[13] is
    the uint8 view): the FP32 [pool, H, 64] row scales, a pool tensor passed after the norm's tensors ((None, None)
    when off; gdp.fp8_tail), then (the FP8 path's E4M3 K / Q; tensors[4] the K-ring codes' uint8 view) k_scale, the
    FP32 [pool, H, R, 3] K-row scales, and (the E4M3 U ring; tensors[16] its codes' uint8 view) u_scale, the FP32
    [pool, H, R, 3] U-row scales; then the work table (static layout) when given.
    The Float32 argument after the tensors is the conv's run-time `scale`: the attention scale on the 16-bit path; on
    the FP8 q_full path (conv.kq_q_full_range) q_code_mul, exactly 1.0 (conv.conv_q_code_mul), and the returned
    function is then a host.QCodeMulChecked that raises ValueError on any other value (.fn: unchecked)."""
    from .conv import kq_q_full_range
    from .host import QCodeMulChecked, compile_ffi, env_stream, layout_key, run_time_views
    # Every shape, stride and dtype, except the run-time extents (host.run_time_views): the pool tensors' slot count, B
    # (dim 0 of the [B, ...] and [B*T, ...] tensors) and the workspace size. The kernels' keys carry the B-derived
    # choices (the conv's configuration, the GDP's batch plan, the standalone norm's lanes).
    dims = pair_view_dims(len(norm))
    if state_scale is not None:
        # FP8: B static (the GDP's FP8 build compiles grid_ctas in, gdp.prepare_gdp); only the pool slot counts are
        # run-time.
        dims = ["pool" if d == "pool" else None for d in dims]
    key = (conv_key, gdp_key, tuple(layout_key(t, dims[i] is not None) + (t.dtype,)
                                    for i, t in enumerate(tuple(tensors) + tuple(norm))), bool(gate_vec), norm_key) \
        + (() if state_scale is None else (layout_key(state_scale, True), layout_key(k_scale, True),
                                           layout_key(u_scale, True))) \
        + (() if work_table is None else (("work_table", layout_key(work_table)),))
    if key not in _COMPILED:
        aligns = [16] * len(dims)
        aligns[GATE_PARAMS_ARG] = 8 if gate_vec else 4
        views = run_time_views(tuple(tensors) + tuple(norm), dims, aligns)
        fp8_views = ()
        if state_scale is not None:
            # The FP8 tail (gdp.fp8_tail): (None, None) for an absent norm, the three pool scale tensors, the work table.
            fp8_views = ((None, None) if not norm else ()) + tuple(
                run_time_views((state_scale, k_scale, u_scale), ("pool",) * 3)) + (
                () if work_table is None else tuple(run_time_views((work_table,), (None,))))
        pair = SeparatePair(conv_kernel, gdp_kernel, tokens, heads, gate_vec, norm_kernel,
                            kq_fp8=state_scale is not None)
        # Placeholder scalars (run-time arguments; their values are not compiled in): scale, the 6 Int32 scalars
        # (items .. gate_prep_ctas), flush_min.
        scalars = (Float32(0.0), *(Int32(0) for _ in range(6)), Int32(9))
        if state_scale is None:
            _COMPILED[key] = compile_ffi(pair, arch, *views[:len(tensors)], *scalars, env_stream(),
                                         *views[len(tensors):], cache_key=("pair", key))
        else:
            # FP8: Fp8PairEntry (the trailing scale / work-table parameters; op._scale_tail passes them all).
            _COMPILED[key] = compile_ffi(Fp8PairEntry(pair), arch, *views[:len(tensors)], *scalars, env_stream(),
                                         *views[len(tensors):], *fp8_views, cache_key=("pair", key))
    if state_scale is not None and kq_q_full_range():
        return QCodeMulChecked(_COMPILED[key], len(tensors))    # q_code_mul (after the tensors) == 1.0
    return _COMPILED[key]
