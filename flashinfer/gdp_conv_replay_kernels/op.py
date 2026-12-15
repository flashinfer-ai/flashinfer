# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`gdp_conv_replay`: one speculative-decode step of a gated delta product (GDP) layer's conv + recurrence, after
in_proj, under the replay contract (see the function docstring)."""
from __future__ import annotations

import math
import os
import weakref

import torch

from . import conv as _conv
from . import fused as _fused
from . import gdp as _gdp
from . import pair as _pair
from .conv import prepare_conv
from .conv_math import C_HEAD, DK, DV, NU, SILU_MODES
from .dispatch import CONV_STATE_ROWS, select_kernels
from .fused import prepare_fused
from .gdp import prepare_gdp
from .gdp_stages import DEFAULT_FLUSH_MIN, STATE_DTYPES, min_ring_slots
from .gated_norm import PLACEMENTS, GatedRmsNormKernel, lanes_for_rows, standalone_kernel
from .host import (check_conv_inputs, check_gated_norm, check_gdp_tensors, compile_arch, compile_ffi, env_stream,
                   check_g_clamp, finite_float, is_aligned_strided, merge_banks, norm_call_args, one_slot_dense,
                   stochastic_rounding_enabled)
from .pair import prepare_pair, workspace_layout

__all__ = ["gdp_conv_replay", "gated_rmsnorm", "conv_state_rows", "hist_slots", "ring_start_modulus", "workspace_bytes",
           "HIST_LAYOUTS", "DEFAULT_HIST_LAYOUT"]

HIST_LAYOUTS = ("banked", "canonical")          # the accepted hist_layout values
DEFAULT_HIST_LAYOUT = "banked"
# GDP_CONV_REPLAY_VALIDATE=1: every call takes the full path (all host checks, the dispatch, the compile-cache lookup)
# instead of the cached launcher of an already validated call form (_Launcher). Debugging aid; the default fast path
# skips no check that guards memory or results (_Launcher). Read at import; tests may set VALIDATE directly.
VALIDATE = os.environ.get("GDP_CONV_REPLAY_VALIDATE", "0") == "1"
_LAUNCHERS = {}         # route key (_route_key) -> _Launcher of the last validated call of that form
# id(k_hist) -> _banked_hists' result for one set of banked history buffers (_banked_hists)
_MERGED = {}
_PLAIN = (bool, int, float, str, type(None), type)     # option types a launcher may be cached for


def _hist_layout(name):
    """The layout name; ValueError for an unknown one."""
    if name not in HIST_LAYOUTS:
        raise ValueError(f"hist_layout: one of {HIST_LAYOUTS}")
    return name


def hist_slots(tokens: int, hist_layout: str = DEFAULT_HIST_LAYOUT) -> int:
    """The minimum history-buffer slot count for steps of up to `tokens` (T) tokens, the size of the buffers' slot
    dimension. A step flushes iff hist_len >= flush_min (<= 9), so hist_len <= 8 + T at step start. The maximum the op
    accepts is hist_slots(8, hist_layout) (banked S 16, canonical R 24), what the largest T and flush_min need: buffers
    sized for T8 serve every T.
    canonical: R = 8 + 2T slots per (pool slot, head) (T8 24, T4 16, T1 10), k_hist [pool, H, R, 3, 128]: the P history
    slots and the T appended ones are distinct.
    banked: S = 8 + T slots per bank (T8 16, T4 12, T1 9), k_hist [pool, H, 2, S, 3, 128]: two banks of S.
    History buffers shared by steps of different T: allocate for the largest T (the layout does not depend on T).
    ValueError for tokens outside 1..8 or an unknown layout."""
    hist_layout = _hist_layout(hist_layout)
    if not 1 <= int(tokens) <= 8:
        raise ValueError("tokens 1..8")
    slots = min_ring_slots(int(tokens), hist_layout)
    return slots // 2 if hist_layout == "banked" else slots


def ring_start_modulus(hist_slots: int, conv_rows: int, hist_layout: str = DEFAULT_HIST_LAYOUT) -> int:
    """The modulus M the caller wraps `ring_start` at, from the allocated history slots (the buffers' slot dimension,
    as hist_slots gives it: canonical R = k_hist.shape[2], banked S = k_hist.shape[3]) and conv-state rows R_c
    (conv_state.shape[1]): canonical lcm(R, R_c) (ring_start serves both: history slot ring_start mod R, conv row
    ring_start mod R_c); banked R_c (ring_start positions the conv state only; S is not used).
    Wrapping at a multiple of every ring size the layout reduces it by keeps it continuous. Depends on the allocations,
    not on T. ValueError for an unknown layout."""
    hist_layout = _hist_layout(hist_layout)
    return int(conv_rows) if hist_layout == "banked" else math.lcm(int(hist_slots), int(conv_rows))


# The history buffers' shapes per layout (error messages).
_HIST_SHAPES = {"canonical": "[pool, H, R, 3, 128] / [pool, H, R, 3, 64] / [pool, H, R]",
                "banked": "[pool, H, 2, S, 3, 128] / [pool, H, 2, S, 3, 64] / [pool, H, 2, S]"}


def _banked_hists(k_hist, u_hist, g_hist):
    """The banked history buffers k_hist / u_hist / g_hist [pool, H, 2, S, 3, 128] / [pool, H, 2, S, 3, 64] /
    [pool, H, 2, S] as the kernels' [pool, H, R = 2 S, ...] views (host.merge_banks); ValueError for another rank, a
    bank dimension other than 2 or banks that are not adjacent. Every other check runs on the views.
    The views of the last call on a set of buffers are kept (_MERGED, about 5 us of eager host time per call): reused
    while the call passes the same three tensor objects at the same data pointers, dropped when k_hist is freed. A
    buffer whose shape or strides are changed in place (resize_, as_strided_) is not detected: pass a new tensor."""
    entry = _MERGED.get(id(k_hist))
    if entry is not None and entry[0]() is k_hist and entry[1]() is u_hist and entry[2]() is g_hist \
            and entry[3] == (k_hist.data_ptr(), u_hist.data_ptr(), g_hist.data_ptr()):
        return entry[4]
    hists = (k_hist, u_hist, g_hist)
    tensors = isinstance(k_hist, torch.Tensor) and isinstance(u_hist, torch.Tensor) and isinstance(g_hist, torch.Tensor)
    if not tensors or (k_hist.dim(), u_hist.dim(), g_hist.dim()) != (6, 6, 4):
        got = ", ".join(str(tuple(t.shape)) if isinstance(t, torch.Tensor) else type(t).__name__ for t in hists)
        raise ValueError(f"hist_layout='banked': k_hist / u_hist / g_hist must be {_HIST_SHAPES['banked']} "
                         f"(two banks of S slots), got {got}")
    merged = merge_banks(k_hist), merge_banks(u_hist), merge_banks(g_hist)
    if any(t is None for t in merged):
        raise ValueError(f"hist_layout='banked': k_hist / u_hist / g_hist must be {_HIST_SHAPES['banked']} with "
                         "adjacent banks (dim 2 of size 2, its stride = S x the slot stride), got "
                         + ", ".join(f"{tuple(t.shape)} stride {tuple(t.stride())}" for t in hists))
    key = id(k_hist)
    _MERGED[key] = (weakref.ref(k_hist, lambda _, key=key: _MERGED.pop(key, None)), weakref.ref(u_hist),
                    weakref.ref(g_hist), (k_hist.data_ptr(), u_hist.data_ptr(), g_hist.data_ptr()), merged)
    return merged


def _clear_launchers():
    """Tests only: forget the cached launchers. A launcher holds its compiled functions, so code that changes a kernel's
    compile-time behaviour in place (a patched kernel class attribute with the compile cache cleared in place) calls
    this before and after; a replaced compile-cache dict or select_kernels is detected by the launcher itself. Also
    forgets the banked buffers' cached views (_MERGED)."""
    _LAUNCHERS.clear()
    _MERGED.clear()


MAX_CONV_ROWS = CONV_STATE_ROWS[8]      # the largest conv-state ring R_c the op accepts (12)


def conv_state_rows(tokens: int) -> int:
    """Conv-state ring rows R_c to allocate for drafts of `tokens` (T) tokens: 4 at T1-2, 8 at T3-6, 12 at T7-8, the
    sizes the dispatch tables were tuned with. Any R_c from T + 2 up to the maximum 12 (conv_state_rows(8)) works: the
    conv position ring_start + hist_len + 3 is reduced mod R_c in-kernel, and ring_start wraps at
    ring_start_modulus(R, R_c), a multiple of R_c, so it stays continuous across flushes. A conv-state pool shared by
    steps of different T needs R_c >= T + 2 for the largest T: allocate max(conv_state_rows(T)) over those T (12, the
    T8 size, covers every T). ValueError for tokens outside 1..8."""
    if int(tokens) not in CONV_STATE_ROWS:
        raise ValueError("tokens 1..8")
    return CONV_STATE_ROWS[int(tokens)]


_RMSNORM_COMPILED = {}      # (capability, heads, strides, eps, pdl, lanes) -> compiled GatedRmsNormKernel


def gated_rmsnorm(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor | None = None,
                  enable_pdl: bool = False) -> torch.Tensor:
    """The gated RMSNorm per 64-wide head, as gdp_conv_replay's gated_norm computes it (the standalone placement's
    kernel and arithmetic, so the same bytes), for rows outside the op, e.g. after prefill:

        y = silu(z) x,   out = RN_bf16(y / sqrt(mean(y^2) + eps) weight)   per (row, head) over 64 values

    x, z: BF16 [rows, heads, 64] (or [rows, 64 * heads]) on the current CUDA device, unit stride over the 64 * heads
    values, 16-B aligned base and row stride (z may be the gate columns of the in_proj output). weight: BF16
    [64 * heads], contiguous, 16-B aligned. eps: a float >= 0, applied in FP32 (compiled in). out: like x, allocated
    contiguous if None; it may be x itself, but must not otherwise overlap x, z or weight, and its rows must not overlap
    each other. rows * heads < 2^28. enable_pdl (default False,
    opt-in): launch with programmatic dependent launch (the kernel reads nothing before it waits for its
    predecessor). Compiles on first use per head count, row strides, eps and enable_pdl (rows is a run-time extent;
    two lane layouts by size). Returns out."""
    shape = tuple(x.shape)
    if x.dim() == 3 and shape[2] == 64 and shape[1] > 0:
        heads = shape[1]
    elif x.dim() == 2 and shape[1] % 64 == 0 and shape[1] > 0:
        heads = shape[1] // 64
    else:
        raise ValueError("gated_rmsnorm x must be BF16 [rows, heads, 64] or [rows, 64 * heads] with heads >= 1")
    rows = shape[0]
    if rows * heads >= 1 << 28:
        raise ValueError("gated_rmsnorm: rows * heads must be < 2^28")
    flat = lambda t: t if t.dim() == 2 else t.flatten(1)  # noqa: E731

    def ok(t):
        return (isinstance(t, torch.Tensor) and t.dtype == torch.bfloat16 and t.device == x.device
                and tuple(t.shape) in ((rows, 64 * heads), (rows, heads, 64))
                and (t.dim() == 2 or t.stride(1) == 64) and is_aligned_strided(t))

    if x.device.type != "cuda" or x.device.index != torch.cuda.current_device():
        raise ValueError("gated_rmsnorm x must be on the current CUDA device")
    if out is None:
        out = torch.empty(shape, dtype=torch.bfloat16, device=x.device)
    for name, t in (("x", x), ("z", z), ("out", out)):
        if not ok(t):
            raise ValueError(f"gated_rmsnorm {name} must be a BF16 [{rows}, {heads}, 64] (or [{rows}, {64 * heads}]) "
                             "tensor on x's device with unit stride over each row's values and a 16-B aligned base and "
                             "row stride")
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (64 * heads,) \
            or not weight.is_contiguous() or weight.data_ptr() % 16 or weight.device != x.device:
        raise ValueError(f"gated_rmsnorm weight must be a contiguous, 16-B aligned BF16 [{64 * heads}] tensor on x's "
                         "device")
    eps = finite_float(eps)
    if eps is None or eps < 0.0:
        raise ValueError("gated_rmsnorm eps must be a finite float >= 0")
    if rows == 0:
        return out
    tensors = (flat(x), flat(z), weight, flat(out))
    capability = torch.cuda.get_device_capability(x.device)
    lanes = lanes_for_rows(rows * heads)
    strides = tuple(t.stride(0) for t in (tensors[0], tensors[1], tensors[3]))
    key = (capability, heads, strides, eps, bool(enable_pdl), lanes)
    fn = _RMSNORM_COMPILED.get(key)
    if fn is None:
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_tensor
        n = cute.sym_int32()
        views = [make_fake_tensor(cutlass.BFloat16, (n, 64 * heads), (stride, 1), assumed_align=16)
                 for stride in strides]
        views.insert(2, make_fake_compact_tensor(cutlass.BFloat16, (64 * heads,), assumed_align=16))
        fn = _RMSNORM_COMPILED[key] = compile_ffi(GatedRmsNormKernel(heads, eps, bool(enable_pdl), lanes),
                                                  compile_arch(capability), *views, env_stream(),
                                                  cache_key=("gated_rmsnorm", key))
    fn(*tensors)
    return out


def workspace_bytes(tokens: int, batch_size: int, heads: int) -> int:
    """Bytes of the optional `workspace` of a step of T tokens, B requests and H heads: the separate pair's
    intermediates (q, v, gate values; pair.workspace_layout). A larger workspace also works; the fused kernel uses
    none. A caller's workspace must be 128-B aligned; workspace_bytes is a multiple of 256, so workspaces carved back to
    back from an aligned buffer stay aligned."""
    if not 1 <= int(tokens) <= 8:
        raise ValueError("tokens 1..8")
    return workspace_layout(int(batch_size), int(tokens), int(heads))[1]


def _check_call(x, ab, conv_weight, conv_state, conv_state_indices, state, state_indices, out, diagnostic_u, k_hist,
                u_hist, g_hist, hist_len, ring_start, valid_len, seed, hist_bank, *, flush_min, tokens, heads):
    """The host checks every path shares, run before anything is claimed or launched: the conv inputs, the replay
    state, history buffers and metadata (any state dtype; the dtype picks the path), 16-B aligned metadata and logits
    (every kernel loads them through 16-B aligned pointers), and x on the current CUDA device (the kernels launch on the
    current device's stream and their compile caches are per architecture, not per device)."""
    batch_size = state_indices.shape[0]
    check_conv_inputs(x, conv_weight, conv_state, tokens, heads)
    check_gdp_tensors(batch_size, heads, state, state_indices, out, diagnostic_u, k_hist, u_hist, g_hist, hist_len,
                      ring_start, valid_len, seed, flush_min=flush_min, tokens=tokens, write_diagnostic_fp32_u=False,
                      state_dtypes=STATE_DTYPES)
    if conv_state_indices.dtype != torch.int32 or tuple(conv_state_indices.shape) != (batch_size,) \
            or not conv_state_indices.is_contiguous() or conv_state_indices.device != x.device:
        raise ValueError("conv_state_indices must be a contiguous int32 [B] tensor on x's device")
    metadata = (state_indices, conv_state_indices, ring_start, hist_len, valid_len, seed) + (
        () if hist_bank is None else (hist_bank,))
    if any(t.data_ptr() % 16 for t in metadata) or ab.data_ptr() % 16 or out.data_ptr() % 16:
        raise ValueError("state_indices, conv_state_indices, ring_start, hist_len, valid_len, seed, hist_bank, ab and "
                         "out must be 16-B aligned")
    if x.device.index != torch.cuda.current_device():
        raise ValueError(f"x is on {x.device}, the current CUDA device is {torch.cuda.current_device()}: call under "
                         "torch.cuda.device(x.device)")


def _unused_diagnostic_u(batch_size, tokens, heads, device):
    # The kernels' diagnostic FP32 copy of the step's U rows (write_diagnostic_fp32_u=False never writes it): a
    # zero-stride view of one word.
    return torch.empty(1, dtype=torch.float32, device=device).as_strided((batch_size, tokens, heads, NU, DV),
                                                                         (0,) * 5)


def _workspace_views(workspace, batch_size, tokens, heads):
    """The separate pair's intermediates in `workspace` (pair.workspace_layout), as the conv writes them: q_buf
    [B, H, T, 128] and v_buf [B, H, T, 192] FP16, log_alpha [B, T, H] and beta [B, T, H, 3] FP32."""
    (q_at, v_at, la_at, beta_at), _ = workspace_layout(batch_size, tokens, heads)

    def region(at, dtype, shape):
        count = math.prod(shape)
        return workspace[at:at + count * dtype.itemsize].view(dtype).view(shape)

    return (region(q_at, torch.float16, (batch_size, heads, tokens, DK)),
            region(v_at, torch.float16, (batch_size, heads, tokens, NU * DV)),
            region(la_at, torch.float32, (batch_size, tokens, heads)),
            region(beta_at, torch.float32, (batch_size, tokens, heads, NU)))


def _workspace_ok(workspace, need, device):
    """A caller workspace: contiguous 128-B aligned uint8 [>= need] on `device` (the fused kernel uses none, but every
    path accepts the same arguments). 128 B: release_qv discards the Q / V rows' L2 lines (GdpStages._release_line),
    which must not hold another item's rows; the regions start at 256-B multiples (pair.WORKSPACE_ALIGN). The op's own
    workspace comes from the torch caching allocator (512-B aligned blocks)."""
    return (workspace.dtype == torch.uint8 and workspace.dim() == 1 and workspace.stride(0) == 1
            and workspace.shape[0] >= need and workspace.device == device and workspace.data_ptr() % 128 == 0)


# _route_key's first option (flush_min): the entries from here on are the call's options.
_ROUTE_OPTIONS_START = 8


def _route_key(x, gate_params, state, k_hist, conv_state, state_indices, flush_min, stochastic_rounding, out,
               zero_inactive_out, fused, silu, pdl, hist_layout, hist_bank, null_block_id, workspace, gated_norm,
               gated_norm_placement, launch_dependents, g_clamp):
    """The cheap part of a call's form that picks its launcher: T, B, H, device, state dtype, the history and conv-state
    shapes without the slot count (a run-time extent of the compiled code: a pool may be reallocated with another slot
    count) and every option. Tensor strides, dtypes and the other shapes are checked by the launcher (_Launcher)."""
    return (x.shape, x.stride(), x.device, state_indices.shape, gate_params.shape, state.dtype, k_hist.shape[1:],
            conv_state.shape[1:], flush_min, stochastic_rounding, out is None, zero_inactive_out, fused, silu, pdl,
            hist_layout, hist_bank is None, workspace is None, null_block_id, type(null_block_id),
            gated_norm is None, None if gated_norm is None else len(gated_norm),
            None if gated_norm is None else gated_norm[2], None if gated_norm is None else type(gated_norm[2]),
            gated_norm_placement, launch_dependents, type(launch_dependents), g_clamp, type(g_clamp))


class _Launcher:
    """The launch of one validated call form (the last call through the full path with that _route_key), reused while
    a later call provably has the same form, so it repeats none of the full path's work: checks, dispatch, compile-key
    build, cache lookup, views. Every check of the full path still holds for the reused launch:

    - One compiled TVM-FFI function per call: the fused kernel, or the separate pair (pair.SeparatePair: conv, then
      GDP, from one host function). It checks each tensor's dtype, shape, strides, alignment and device (one device
      for all) against the layouts the full path validated, before anything launches; a mismatch raises ValueError /
      TypeError there and the call falls back to the full path, which raises the op's own error or validates and
      compiles the new form. Those checks accept unsigned for signed integer dtypes, so the metadata dtypes are
      compared here; they skip the stride of a size-1 dimension, which addresses nothing (e.g. ab's row stride at
      B * T = 1, where the full path still requires x's).
    - Checked here: x on the current CUDA device, ab a view of x's allocation at a valid offset, ending within x's row
      pitch (separate: the validated offset, which the conv reads through x; the pair's compiled checks cover ab's own
      layout), the call's history layout (the route key's; checked again here), the gate-parameter alignment that
      picked the conv's gate-prep form, the workspace dtype and 128-B alignment, and that the compile cache
      (fused._COMPILED / pair._COMPILED) and the op's select_kernels were not replaced (tests). Scalars are in the route
      key.
    One launcher per route key: calls that alternate two valid layouts of one route (e.g. two state pools with different
    slot strides) take the full path each time (correct, not fast)."""

    __slots__ = ("fused", "select", "caches", "diagnostic_u", "last", "out_shape", "ab_min", "ab_diff", "ab_bytes",
                 "fn", "ints", "workspace_bytes", "gate_vec", "vec_shape", "int_dtypes", "hist_layout")

    def launch(self, x, ab, conv_weight, conv_state, conv_state_indices, gate_params, state, k_hist, u_hist, g_hist,
               state_indices, ring_start, hist_len, valid_len, seed, scale, flush_min, out, hist_layout, hist_bank,
               workspace, gated_norm):
        """Launch with this call's tensors; returns out, or None when the call must take the full path instead.
        gated_norm: its z and weight are checked by the compiled function (dtype, shape, strides, alignment, device)
        like every other tensor; eps and the tuple's form are in the route key."""
        norm = norm_call_args(gated_norm)
        # int32 / int64 metadata exactly (the compiled checks also accept uint32 / uint64)
        if select_kernels is not self.select or self.hist_layout != hist_layout \
                or x.device.index != torch.cuda.current_device() \
                or ab.untyped_storage().data_ptr() != x.untyped_storage().data_ptr() \
                or self.int_dtypes != (conv_state_indices.dtype, state_indices.dtype, ring_start.dtype, hist_len.dtype,
                                       valid_len.dtype, seed.dtype) + (() if hist_bank is None else (hist_bank.dtype,)):
            return None
        ab_diff = ab.data_ptr() - x.data_ptr()
        bank = ring_start if hist_bank is None else hist_bank
        if self.fused:
            if _fused._COMPILED is not self.caches or ab_diff < self.ab_min or ab_diff & 1 \
                    or ab_diff + self.ab_bytes > 2 * x.stride(0) or (
                    workspace is not None and not _workspace_ok(workspace, self.workspace_bytes, x.device)):
                return None
            if out is None:
                out = torch.empty(self.out_shape, dtype=torch.bfloat16, device=x.device)
            try:
                self.fn(x, conv_weight, conv_state, conv_state_indices, bank, ab, gate_params, state, state_indices,
                        out, self.diagnostic_u, k_hist, u_hist, g_hist, hist_len, ring_start, valid_len, seed,
                        float(scale), int(flush_min), *norm)
            except (ValueError, TypeError):     # the compiled argument checks (nothing launched)
                return None
            _fused.LAST_LAUNCH.update(self.last[0])
            return out
        if _pair._COMPILED is not self.caches or ab_diff != self.ab_diff \
                or ab_diff + self.ab_bytes > 2 * x.stride(0) \
                or (self.vec_shape and not gate_params.data_ptr() & 7) != self.gate_vec:
            return None
        if workspace is None:
            workspace = torch.empty(self.workspace_bytes, dtype=torch.uint8, device=x.device)
        elif workspace.dtype != torch.uint8 or workspace.dim() != 1 or workspace.data_ptr() & 127:
            return None     # (the compiled checks accept int8 and a 16-B aligned base; release_qv needs 128 B)
        elif workspace.shape[0] != self.workspace_bytes:
            workspace = workspace[:self.workspace_bytes]
        if out is None:
            out = torch.empty(self.out_shape, dtype=torch.bfloat16, device=x.device)
        try:
            self.fn(x, ab, conv_weight, conv_state, k_hist, state_indices, conv_state_indices, ring_start, hist_len,
                    valid_len, bank, gate_params, workspace, state, out, self.diagnostic_u, u_hist, g_hist, seed,
                    float(scale), *self.ints, int(flush_min), *norm)
        except (ValueError, TypeError):         # the compiled argument checks (nothing launched)
            return None
        _conv.LAST_LAUNCH.update(self.last[0])
        _gdp.LAST_LAUNCH.update(self.last[1])
        return out


def gdp_conv_replay(
    x: torch.Tensor,
    ab: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    gate_params: torch.Tensor,
    state: torch.Tensor,
    k_hist: torch.Tensor,
    u_hist: torch.Tensor,
    g_hist: torch.Tensor,
    state_indices: torch.Tensor,
    ring_start: torch.Tensor,
    hist_len: torch.Tensor,
    valid_len: torch.Tensor,
    seed: torch.Tensor,
    *,
    scale: float,
    flush_min: int = DEFAULT_FLUSH_MIN,
    stochastic_rounding: str | None = "shared_value",
    out: torch.Tensor | None = None,
    zero_inactive_out: bool = False,
    fused: bool | None = None,
    silu: str = "tanh",
    pdl: bool = False,
    hist_layout: str = DEFAULT_HIST_LAYOUT,
    hist_bank: torch.Tensor | None = None,
    null_block_id: int = -1,
    workspace: torch.Tensor | None = None,
    gated_norm: tuple | None = None,
    gated_norm_placement: str | None = None,
    launch_dependents: bool = False,
    g_clamp: float | None = None,
) -> torch.Tensor:
    """One speculative-decode step of a gated delta product (GDP) layer after in_proj: the causal conv of the step's
    draft tokens, then the GDP replay recurrence on each request's checkpoint and history buffers.

    B requests, H heads, T tokens per request (1 <= T <= 8, read from the shapes; each T compiles its own kernels).
    For request r and head h, with P = hist_len[r] and n = valid_len[r]:

    1. Conv (width 4, no bias, SiLU) of the n new tokens against the 3 previous conv inputs in conv_state. K (3 x 128
       per token) and Q (128) are L2-normalized in FP32 and Q is multiplied by `scale`; V (3 x 64) is not normalized.
    2. Gates from the raw logits: beta = sigmoid(b), log_alpha = -exp(A_log) softplus(a + dt_bias), then
       log_alpha = max(log_alpha, -g_clamp) if g_clamp is given.
    3. Replay: the state at token P - 1 is rebuilt from the checkpoint state[slot] and the P history entries, then the
       n tokens run. out[r, t, h] is the query readout of token t.
    4. The n tokens' conv inputs go into conv_state and their K, U and g into the history buffers. If P >= flush_min
       (a flush), the history is first folded into the checkpoint and the new entries start a new history.

    The kernels leave ring_start, hist_len and hist_bank unchanged. After all GDP layers and their kernels for the step
    have finished, the caller updates these trackers once, using the accepted counts c (c >= 1 on every active
    request) and M = ring_start_modulus(R, R_c, hist_layout):

        flush = hist_len >= flush_min
        ring_start = where(flush, (ring_start + hist_len) % M, ring_start)
        hist_bank = hist_bank ^ flush                       # banked only
        hist_len = where(flush, 0, hist_len) + c

    The op picks a fused conv + GDP kernel or a conv -> GDP kernel pair, and their compile-time options, by T, B * H,
    H and the GPU; every choice takes the same arguments and leaves the same memory contents, except that a separate
    conv at 4 channels per thread or the fused register conv can round some K / Q values 1 ulp differently (README,
    "Paths"). The package README
    ("Contract") describes the history slot math, the first step after prefill, the state dtypes, the dispatch and the
    numerics.

    Parameters
    ----------
    x : torch.Tensor
        BF16 [B*T, >= 704*H] view of the in_proj output at the conv channels: unit column stride, 16-B aligned base
        and row stride; row r*T + t is token t of request r. Channels in householder-major order V [3, H, 64] |
        K [3, H, 128] | Q [H, 128]: V channel (u H + h) 64 + d and K channel 192 H + (u H + h) 128 + d for update u.
    ab : torch.Tensor
        BF16 [B*T, 4*H] view of the same in_proj rows (same allocation and row stride, after x's 704*H channels and
        within the row pitch): the gate logits b [3, H] (update u, head h at column u*H + h), then a [H].
    conv_weight : torch.Tensor
        BF16 [704*H, 4], channels as in x; column 0 multiplies the oldest tap.
    conv_state : torch.Tensor
        BF16 [lines, R_c, 704*H] token-major conv-input ring, a pool tensor, updated in place. R_c: minimum T + 2
        (`conv_state_rows(T)`), maximum 12 (`conv_state_rows(8)`). Row q mod R_c holds the conv input of token
        position q; the step's token t is position ring_start + hist_len + 3 + t, its taps are positions ring_start +
        hist_len + 0..2.
    conv_state_indices : torch.Tensor
        int32 [B], the conv_state line of each request. Not read for padding rows.
    gate_params : torch.Tensor
        FP32 [2, H], contiguous: row 0 A_log, row 1 dt_bias.
    state : torch.Tensor
        FP16, BF16 or FP32 [pool, H, 64, 128] (V x K) checkpoint, a pool tensor, folded in place on flush steps. FP32
        runs the conv -> GDP pair only.
    k_hist, u_hist, g_hist : torch.Tensor
        The history buffers, pool tensors appended in place: FP16 normalized K, FP16 U and FP32 cumulative log decay.
        They need no initialization. canonical: [pool, H, R, 3, 128], [pool, H, R, 3, 64] and [pool, H, R], R slots
        per (pool slot, head). banked: [pool, H, 2, S, 3, 128], [pool, H, 2, S, 3, 64] and [pool, H, 2, S], two banks
        of S slots, adjacent (bank stride = S x the slot stride, as in a [.., 2, S, ..] allocation or any view of
        one). R or S: minimum `hist_slots(T, hist_layout)`, maximum `hist_slots(8, hist_layout)` (S 16, R 24), so
        buffers sized for T8 serve every T. A tensor of the other layout's rank raises ValueError.
    state_indices : torch.Tensor
        int32 [B], the pool slot of each request. A value <= null_block_id marks a padding row: nothing is read or
        written for it.
    ring_start, hist_len, valid_len : torch.Tensor
        int32 [B] per-request trackers. ring_start marks history entry 0: the conv ring uses it modulo R_c, and the
        canonical history buffer modulo R. The caller wraps it at `ring_start_modulus` (R_c banked, lcm(R, R_c)
        canonical), so advancing it across a flush preserves both ring positions. Ranges: ring_start in [0, M),
        hist_len P (canonical 0 <= P <= min(16, R - T), banked 0 <= P <= min(16, S)) and the step's live tokens n
        (1 <= n <= T on active rows). All zero (with hist_bank 0) for a new request.
    seed : torch.Tensor
        int64 [1] device tensor holding a fresh random value every step (e.g. torch.randint on the device, before graph
        replay) for stochastic rounding; only the low 32 bits are read. Ignored without stochastic rounding and with
        an FP32 state.
    scale : float
        The Q scale, usually 128 ** -0.5.
    flush_min : int, default 9
        History length at which a step flushes: 1 <= flush_min <= 9 and flush_min + T - 1 <= 16.
    stochastic_rounding : {"shared_value", None, "none"}, default "shared_value"
        Rounding of the checkpoint fold from FP32 to FP16 / BF16. "shared_value": stochastic, with the step's 32-bit
        seed value shared by every element (the even key of a pair takes its low half-word, the odd key the high one).
        None / "none": round to nearest. An FP32 state is never rounded.
    out : torch.Tensor, optional
        Contiguous, 16-B aligned BF16 [B, T, H, 64] output on x's device; allocated per call if None.
    zero_inactive_out : bool, default False
        True: the out rows of tokens t >= valid_len and of padding rows are stored as +0. False: they are unspecified.
    fused : bool, optional
        None: the dispatch's choice. True: the fused kernel. False: the conv -> GDP pair.
    silu : {"tanh", "ex2rcp"}, default "tanh"
        The SiLU form, a numerics choice the dispatch never changes. "tanh": z (0.5 + 0.5 tanh(z / 2)) with one
        tanh.approx.f32, within about 1 FP16 ulp of exact SiLU for typical activations and exactly 0 for z <= -16.
        "ex2rcp": z / (1 + 2^(-z log2 e)) with ex2.approx and rcp.approx.
    pdl : bool, default False
        Opt-in: launch the op's first kernel with programmatic dependent launch, as a PDL dependent of the caller's
        kernel launched just before it (normally in_proj). The op then waits (griddepcontrol.wait) only before it reads
        the in_proj outputs (x, ab, z); every other input must be complete before the op's PDL predecessor starts
        (Notes, PDL contract). Launch in_proj and the op back to back on one stream, with nothing blocking between
        them, so the op's prologue overlaps the GEMM's tail. False: the first kernel starts after its predecessor
        completes, with no ordering requirement beyond stream order. Either way the op's own kernels are chained
        with PDL (conv -> GDP, and -> the standalone gated norm): each waits before it reads the previous one's
        output.
    hist_layout : {"banked", "canonical"}, default "banked"
        The history-buffer layout, which the buffers' rank must match (above). Both store the same values, in different
        slots. A set of history buffers has one layout: every call on those buffers (this op and
        gdp_conv_replay_materialize) passes the same one.
    hist_bank : torch.Tensor, optional
        banked: int32 [B], contiguous, each request's bank (0 or 1), flipped by the caller on flush steps.
        canonical: None.
    null_block_id : int, default -1
        Rows whose state_indices value is <= null_block_id are padding (-1: the negative values; 0: also slot 0).
        Compiled in.
    workspace : torch.Tensor, optional
        Contiguous, 128-B aligned uint8 [>= `workspace_bytes(T, B, H)`] scratch for the conv -> GDP pair's
        intermediates; allocated per call if None. workspace_bytes is a multiple of 256, so workspaces carved back to
        back from an aligned buffer stay aligned. Contents are scratch (on multi-wave launches the GDP drops the Q / V
        lines from L2 without write-back). In use until the step's kernels finish on the stream: calls that may run
        concurrently need their own.
    gated_norm : tuple, optional
        (z, weight, eps): out holds the gated RMSNorm of the GDP output instead, per (token, head) over its 64 values
        o: y = silu(z) o, out = RN_bf16(y / sqrt(mean(y^2) + eps) weight) (gate before the norm, one group per
        head). z: BF16 [B*T, 64*H], unit column stride, 16-B aligned base and row stride; weight: contiguous BF16
        [64*H]; eps: float >= 0, applied in FP32, compiled in.
    gated_norm_placement : {"epilogue_lanes", "epilogue_smem_rows", "standalone"}, optional
        Testing and tuning only: force where the norm runs (same bytes). None: the dispatch's placement.
    launch_dependents : bool, default False
        With pdl=True: the op's last kernel triggers its PDL dependents early, so a next kernel launched with PDL (e.g.
        out_proj) runs its prologue under the op's tail. The dependent's griddepcontrol.wait still waits for the op to
        finish. Compiled in.
    g_clamp : float, optional
        The model's decay clamp c > 0: log_alpha = max(log_alpha, -c) in FP32 after every gate computation (as
        g.clamp_min(-c)). c must be in FP32's normal range (>= 2^-126). Compiled in; None emits no clamp.

    Returns
    -------
    torch.Tensor
        out, BF16 [B, T, H, 64]. Rows t < valid_len of active requests hold the query readouts (or their gated norm);
        the other rows are +0 with zero_inactive_out, else unspecified.

    Raises
    ------
    ValueError
        A failed host check: shapes, dtypes, strides, alignment, device, history-buffer and conv-state sizes, history
        layout or an option value. Nothing is launched and nothing changes.
    TypeError
        stochastic_rounding not a str or None, or g_clamp not None or a number.
    NotImplementedError
        fused=True with an FP32 state.

    Notes
    -----
    - sm_100a / sm_103a only. Fixed sizes: K / Q 128, V 64, 3 Householder updates per token, conv width 4, T <= 8.
    - H must be even: the in_proj row of 772*H BF16 values needs a 16-B row stride. For an odd H, pad the in_proj
      output row to 772*H + 4 values.
    - Pool tensors (conv_state, state, k_hist, u_hist, g_hist) may be strided views: each slot's block dense in the
      shape above, any slot stride that is a multiple of 16 B and at least the block, 16-B aligned base. The slot count
      is a run-time extent; strides and inner sizes are compiled in.
    - Device-resident metadata is not checked (that would need a host sync): out-of-range indices, ring_start, hist_len,
      hist_bank or valid_len values are undefined behaviour. The kernels compute conv positions (ring_start + hist_len
      + 3 + t) in int32: M + 32 fits in int32 (M <= 276 at the allowed R and R_c).
    - out and workspace must not overlap any other argument.
    - PDL contract (pdl=True, opt-in): the op may start, and read its other inputs, while its PDL predecessor (the
      kernel launched just before it on the stream, normally in_proj) still runs. Complete before that predecessor
      starts: all metadata (state_indices, conv_state_indices, ring_start, hist_len, valid_len, hist_bank, seed), the
      pools (state, k_hist, u_hist, g_hist, conv_state) and the weights (conv_weight, gate_params, the gated norm's
      weight). The op waits (griddepcontrol.wait) only for the in_proj outputs: x, ab, and z with gated_norm. A
      predecessor that writes any of the former is outside this contract unless pdl=False (the default) or those writes
      are synchronized before the op; the op does not detect a violation and may read stale values.
    - Kernels compile on first use per shape and option set: warm up before CUDA graph capture. The calls are
      graph-capturable and do not synchronize.
    """
    # banked: the [pool, H, 2, S, ...] history buffers as the kernels' [pool, H, 2 S, ...] views (no copy); a failed
    # shape check is raised by the full path, in its order of checks
    bank_error = None
    if hist_layout == "banked":
        try:
            k_hist, u_hist, g_hist = _banked_hists(k_hist, u_hist, g_hist)
        except ValueError as error:
            bank_error = error
    try:
        route = _route_key(x, gate_params, state, k_hist, conv_state, state_indices, flush_min, stochastic_rounding,
                           out, zero_inactive_out, fused, silu, pdl, hist_layout, hist_bank, null_block_id, workspace,
                           gated_norm, gated_norm_placement, launch_dependents, g_clamp)
        hash(route)
    except Exception:       # noqa: BLE001 (not tensors / malformed or unhashable options: the full path raises)
        route = None
    # a failed bank check skips the cache: rank-5 histories can match a banked route (same shape and strides as the
    # bank-merged view), and the full path raises for them
    launcher = None if VALIDATE or bank_error is not None else _LAUNCHERS.get(route)
    if launcher is not None:
        result = launcher.launch(x, ab, conv_weight, conv_state, conv_state_indices, gate_params, state, k_hist, u_hist,
                                 g_hist, state_indices, ring_start, hist_len, valid_len, seed, scale, flush_min, out,
                                 hist_layout, hist_bank, workspace, gated_norm)
        if result is not None:
            return result
    # The full path: every host check, the dispatch, the compile-cache lookup (and the compile of a new form).
    # stochastic_rounding is validated for every state dtype (an FP32 state then ignores it).
    stochastic = stochastic_rounding_enabled(stochastic_rounding)
    clamp = check_g_clamp(g_clamp)
    # A single-slot pool is compiled with the dense slot stride (host.one_slot_dense).
    conv_state, state, k_hist, u_hist, g_hist = (one_slot_dense(t) for t in (conv_state, state, k_hist, u_hist, g_hist))
    batch_size = state_indices.shape[0]
    heads = gate_params.shape[-1]
    if batch_size == 0:
        raise ValueError("empty batch")
    if x.dim() != 2 or x.shape[0] % batch_size:
        raise ValueError("x must be [B*T, >= 704*H]")
    tokens = x.shape[0] // batch_size
    if not 1 <= tokens <= 8:
        raise ValueError("T must be 1..8 (x has B*T rows)")
    # Odd H, ahead of check_conv_inputs' generic alignment message: the unpadded in_proj row is 8-B misaligned.
    if heads % 2 and (x.stride(0) * x.element_size()) % 16:
        raise ValueError(f"H = {heads} GDP heads per rank is odd: H per rank must be even. The in_proj row of 772*H "
                         "BF16 values is not 16-B aligned for an odd H, and the fused kernel's TMA loads of x need a "
                         "16-B row stride. Workaround: pad the in_proj output row to 772*H + 4 values (four zero "
                         "weight rows appended to in_proj, or a GEMM output buffer with a padded row stride; x and ab "
                         "keep the same slices).")
    if silu not in SILU_MODES:
        raise ValueError(f"silu: one of {SILU_MODES}")
    if tuple(gate_params.shape) != (2, heads) or gate_params.dtype != torch.float32 or not gate_params.is_contiguous() \
            or gate_params.device != x.device:
        raise ValueError("gate_params must be contiguous FP32 [2, H] = (A_log; dt_bias) on x's device")
    if ab.dim() != 2 or tuple(ab.shape) != (batch_size * tokens, (NU + 1) * heads) or ab.dtype != torch.bfloat16 \
            or ab.stride(1) != 1 or ab.stride(0) != x.stride(0):
        raise ValueError("ab must be a BF16 [B*T, 4*H] view of the in_proj rows of x (same row stride)")
    # Same allocation first: pointer arithmetic alone can pass for an unrelated buffer that happens to sit after x.
    if ab.device != x.device or ab.untyped_storage().data_ptr() != x.untyped_storage().data_ptr():
        raise ValueError("ab must be a view of the same in_proj allocation as x")
    ab_offset = (ab.data_ptr() - x.data_ptr()) // x.element_size()
    if ab_offset < C_HEAD * heads or ab_offset + (NU + 1) * heads > x.stride(0) \
            or (ab.data_ptr() - x.data_ptr()) % x.element_size():
        raise ValueError("ab must lie in x's in_proj rows after the 704*H conv channels, within the row pitch")
    hist_layout = _hist_layout(hist_layout)
    banked = hist_layout == "banked"
    if bank_error is not None:
        raise bank_error
    if not banked and (k_hist.dim(), u_hist.dim(), g_hist.dim()) != (5, 5, 3):        # (banked: _banked_hists)
        raise ValueError(f"hist_layout='canonical': k_hist / u_hist / g_hist must be {_HIST_SHAPES['canonical']}, got "
                         f"{tuple(k_hist.shape)}, {tuple(u_hist.shape)}, {tuple(g_hist.shape)} (banked buffers "
                         f"{_HIST_SHAPES['banked']} take hist_layout='banked')")
    # k_hist.shape[2]: the kernels' R (banked: the two banks' 2 S)
    need, slots = hist_slots(tokens, hist_layout), k_hist.shape[2] // 2 if banked else k_hist.shape[2]
    top = hist_slots(8, hist_layout)        # the maximum: what T8 and flush_min 9 need
    if not need <= slots <= top:
        raise ValueError("k_hist / u_hist / g_hist: " + (f"S = {slots} slots per bank" if banked else
                                                         f"R = {slots} slots")
                         + f", need >= hist_slots(T={tokens}, {hist_layout!r}) = {need} and <= the maximum "
                         + f"hist_slots(8, {hist_layout!r}) = {top}")
    if conv_state.dim() != 3 or not tokens + 2 <= conv_state.shape[1] <= MAX_CONV_ROWS:
        raise ValueError(f"conv_state: R_c rows >= T + 2 = {tokens + 2} and <= the maximum conv_state_rows(8) = "
                         f"{MAX_CONV_ROWS} needed")
    if banked:
        if hist_bank is None or hist_bank.dtype != torch.int32 or tuple(hist_bank.shape) != (batch_size,) \
                or not hist_bank.is_contiguous() or hist_bank.device != x.device:
            raise ValueError("hist_layout='banked': hist_bank must be a contiguous int32 [B] tensor on x's device")
    elif hist_bank is not None:
        raise ValueError("hist_bank is for hist_layout='banked' only")
    # canonical: ring_start < lcm(R, R_c); the kernels reduce it mod R (compile-time, only when R_c does not divide R)
    modulus = None if banked else ring_start_modulus(slots, conv_state.shape[1], "canonical")
    if fused not in (None, False, True):
        raise ValueError("fused: None, False or True")
    if isinstance(null_block_id, bool) or not isinstance(null_block_id, int) or null_block_id < -1:
        raise ValueError("null_block_id: an int >= -1")
    if state.dtype == torch.float32:
        if fused:
            raise NotImplementedError(f"fused={fused!r}: a float32 state runs the separate conv -> GDP pair only "
                                      "(fused=None or False)")
        fused = False
    if out is None:
        out = torch.empty((batch_size, tokens, heads, DV), dtype=torch.bfloat16, device=x.device)
    diagnostic_u = _unused_diagnostic_u(batch_size, tokens, heads, x.device)
    need = workspace_layout(batch_size, tokens, heads)[1]
    if workspace is not None and not _workspace_ok(workspace, need, x.device):
        raise ValueError(f"workspace must be a contiguous 128-B aligned uint8 tensor of >= workspace_bytes(T, B, H) = "
                         f"{need} bytes on x's device")
    _check_call(x, ab, conv_weight, conv_state, conv_state_indices, state, state_indices, out, diagnostic_u, k_hist,
                u_hist, g_hist, hist_len, ring_start, valid_len, seed, hist_bank, flush_min=flush_min, tokens=tokens,
                heads=heads)
    norm = ()
    if gated_norm is not None:
        norm, eps = check_gated_norm(gated_norm, batch_size * tokens, heads, x.device)
        gated_norm = (norm[0], norm[1], eps)
    if gated_norm_placement is not None and (gated_norm is None or gated_norm_placement not in PLACEMENTS):
        raise ValueError(f"gated_norm_placement: None or one of {PLACEMENTS}, with gated_norm")
    if not isinstance(launch_dependents, bool):
        raise ValueError("launch_dependents: a bool")
    # Every host check has passed: nothing below raises ValueError.
    # silu is the caller's: the plan depends on T, B, H and the layout only, and every kernel runs the given form.
    launch_plan = select_kernels(tokens, batch_size, heads, x.device, fused=fused, hist_layout=hist_layout,
                                 gated_norm=None if gated_norm is None else gated_norm_placement or True)
    placement = launch_plan.gated_norm
    norm_args = {}
    if placement is not None:
        norm_args = dict(gated_norm=gated_norm) if placement == "standalone" else dict(
            gated_norm=gated_norm, gated_norm_impl=placement)
    # Canonical launches take no banked arguments, which keeps their compile keys free of the banked options.
    # (The kernel-level entries keep their own argument names: ring_layout / ring_bank, k_ring / u_ring / g_ring.)
    banked_args = dict(ring_layout=hist_layout, ring_bank=hist_bank) if banked else {}
    # Likewise null_block_id: passed (and in the compile keys) only when it is not the default -1.
    null_args = dict(null_block_id=null_block_id) if null_block_id != -1 else {}
    # Launchers are kept only for calls whose options are plain Python values (a NumPy scalar or 0-d tensor option goes
    # through the full path every call): their route key then equals exactly the calls the full path treats alike.
    cacheable = route is not None and all(type(v) in _PLAIN for v in route[_ROUTE_OPTIONS_START:])
    metadata_words = (conv_state_indices, state_indices, ring_start, hist_len, valid_len, seed) + (
        () if hist_bank is None else (hist_bank,))
    launcher = _Launcher()
    launcher.select = select_kernels
    launcher.hist_layout = hist_layout
    launcher.fused = launch_plan.fused
    launcher.diagnostic_u = diagnostic_u
    launcher.out_shape = tuple(out.shape)
    launcher.int_dtypes = tuple(t.dtype for t in metadata_words)
    launcher.ab_bytes = 2 * (NU + 1) * heads     # ab's BF16 width: it must end within x's row pitch
    if launch_plan.fused:
        fn, tensors = prepare_fused(
            x, conv_weight, conv_state, conv_state_indices, state, state_indices, out, diagnostic_u, k_hist, u_hist,
            g_hist, hist_len, ring_start, valid_len, seed, gates=(ab, gate_params), flush_min=flush_min,
            stochastic_rounding=stochastic, write_diagnostic_fp32_u=False, pdl=pdl, zero_inactive_out=zero_inactive_out,
            knobs=dict(launch_plan.knobs), ring_start_modulus=modulus, silu=silu, **banked_args, **null_args,
            **norm_args, **(dict(gated_norm_placement="standalone") if placement == "standalone" else {}),
            launch_dependents=launch_dependents, g_clamp=clamp)
        fn(*tensors, float(scale), int(flush_min), *norm_call_args(gated_norm))
        launcher.fn, launcher.caches, launcher.ab_min = fn, _fused._COMPILED, 2 * C_HEAD * heads
        launcher.workspace_bytes = need
        launcher.last = (dict(_fused.LAST_LAUNCH),)
        if cacheable:
            _LAUNCHERS[route] = launcher
        return out
    # The separate pair: the conv's and the GDP's checks and kernels (prepare_*), one compiled host function launching
    # both (pair.SeparatePair) with the intermediates in the workspace. `pdl` is the conv's own launch (as a PDL
    # dependent of the caller's kernel, waiting before its x loads); the chaining between the op's kernels (the conv
    # triggers at entry, the GDP and the standalone norm launch as PDL dependents and wait before reading the
    # previous kernel's output) is always on.
    ws = (torch.empty(need, dtype=torch.uint8, device=x.device) if workspace is None else workspace[:need])
    q_buf, v_buf, log_alpha, beta = _workspace_views(ws, batch_size, tokens, heads)
    bank = hist_bank if banked else ring_start  # the kernels' bank words (canonical: ring_start, unread)
    conv_key, conv_kernel, conv_args = prepare_conv(
        x, conv_weight, conv_state, q_buf, k_hist, v_buf, state_indices, conv_state_indices, ring_start, hist_len,
        valid_len, scale=scale, tokens=tokens, pdl_wait=pdl, trigger="entry", a_log=gate_params[0],
        dt_bias=gate_params[1], log_alpha=log_alpha, beta=beta, ab_offset=ab_offset, silu=silu, **launch_plan.conv,
        **(dict(banked_args, flush_min=flush_min) if banked else {}), **null_args, g_clamp=clamp, kernel_only=True)
    gdp_key, gdp_kernel, _ = prepare_gdp(
        q_buf.permute(0, 2, 1, 3), v_buf.view(batch_size, heads, tokens, NU, DV).permute(0, 2, 1, 3, 4), log_alpha,
        beta, state, state_indices, out, diagnostic_u, k_hist, u_hist, g_hist, hist_len, bank, valid_len, seed,
        flush_min=flush_min, stochastic_rounding=stochastic, write_diagnostic_fp32_u=False, pdl=True,
        ring_start_modulus=modulus, **launch_plan.gdp, **null_args, **(dict(ring_layout=hist_layout) if banked else {}),
        **(norm_args if placement not in (None, "standalone") else {}),
        launch_dependents=(launch_dependents and pdl) or placement == "standalone", release_qv=True, kernel_only=True)
    vec_shape = heads % 2 == 0 and ab_offset % 2 == 0
    gate_vec = _conv.use_gate_prep_vec(heads, ab_offset, gate_params[0].data_ptr(), gate_params[1].data_ptr())
    tensors = (x, ab, conv_weight, conv_state, k_hist, state_indices, conv_state_indices, ring_start, hist_len,
               valid_len, bank, gate_params, ws, state, out, diagnostic_u, u_hist, g_hist, seed)
    norm_key = norm_kernel = None
    if placement == "standalone":
        norm_key, norm_kernel = standalone_kernel(tokens, heads, gated_norm[2], null_block_id, True,
                                                  launch_dependents and pdl, batch_size * tokens * heads)
    fn = prepare_pair(conv_key, conv_kernel, gdp_key, gdp_kernel, tensors, batch_size, tokens, heads, gate_vec,
                      compile_arch(torch.cuda.get_device_capability(x.device)), norm, norm_key, norm_kernel)
    ints = (*conv_args[_conv.CONV_INTS_ARGS], conv_args[_conv.CONV_GATE_PREP_CTAS_ARG])
    fn(*tensors, float(scale), *ints, int(flush_min), *norm_call_args(gated_norm))
    launcher.fn, launcher.caches, launcher.ints = fn, _pair._COMPILED, ints
    launcher.ab_diff = ab_offset * x.element_size()
    launcher.vec_shape, launcher.gate_vec, launcher.workspace_bytes = vec_shape, gate_vec, need
    launcher.last = (dict(_conv.LAST_LAUNCH), dict(_gdp.LAST_LAUNCH))
    if cacheable:
        _LAUNCHERS[route] = launcher
    return out
