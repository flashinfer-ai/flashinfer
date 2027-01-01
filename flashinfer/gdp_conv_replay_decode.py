# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaProduct (GDP) speculative-decode replay: the conv + recurrence step after in_proj.

``gdp_conv_replay`` runs one decode step of a GDP layer after its in_proj GEMM: the causal conv of the step's draft
tokens (gates computed from the raw in_proj logits), then the replay recurrence on each request's checkpoint and
history buffers. It picks a fused conv + GDP kernel or a conv -> GDP pair (PDL) by T, B * H and the GPU. Its docstring
is the full contract. ``hist_slots``, ``conv_state_rows`` and ``ring_start_modulus`` size the caller's history buffers
and conv state; ``workspace_bytes`` sizes the optional ``workspace`` of the conv -> GDP pair. With
``gated_norm=(z, weight, eps)`` the op also applies the layer's gated RMSNorm to its output;
``gdp_gated_rmsnorm`` applies the same norm (same kernel and bytes) to rows outside the op, e.g. after prefill.

``gdp_conv_replay_materialize`` is the prefix-caching counterpart (like ``flashinfer.mamba.replayssm_materialize`` for
Mamba-2): it replays a request's checkpoint through its first m history entries into another pool slot and copies the
corresponding conv window there, for all layers in one call. Its pointer / stride tables come from
``gdp_conv_replay_materialize_tables``.

The functions here are thin wrappers; the kernels (CuTe DSL, sm_100a / sm_103a) live in
``flashinfer/gdp_conv_replay_kernels/`` (see its ``README.md`` and ``KERNELS.md``).
"""

from typing import List, Optional, Tuple

import torch

from .api_logging import flashinfer_api
from .gdp_conv_replay_kernels import fp8_state as _fp8_state
from .gdp_conv_replay_kernels import materialize as _materialize
from .gdp_conv_replay_kernels import op as _op
from .gdp_conv_replay_kernels.materialize import (
    MaterializeScaleTables,
    MaterializeTables,
)
from .gdp_conv_replay_kernels.op import DEFAULT_HIST_LAYOUT, HIST_LAYOUTS
from .trace.templates.gdp import gdp_conv_replay_trace, gdp_gated_rmsnorm_trace

_DEFAULT_FLUSH_MIN = _op.DEFAULT_FLUSH_MIN


@flashinfer_api(trace=gdp_conv_replay_trace)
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
    rand_seed: Optional[torch.Tensor] = None,
    *,
    scale: float,
    flush_min: int = _DEFAULT_FLUSH_MIN,
    stochastic_rounding: Optional[str] = None,
    out: Optional[torch.Tensor] = None,
    zero_inactive_out: bool = False,
    fused: Optional[bool] = None,
    silu: str = "tanh",
    enable_pdl: bool = False,
    hist_layout: str = DEFAULT_HIST_LAYOUT,
    hist_bank: Optional[torch.Tensor] = None,
    null_block_id: int = -1,
    workspace: Optional[torch.Tensor] = None,
    gated_norm: Optional[tuple] = None,
    gated_norm_placement: Optional[str] = None,
    launch_dependents: bool = False,
    lower_bound: Optional[float] = None,
    state_scale: Optional[torch.Tensor] = None,
    u_scale: Optional[torch.Tensor] = None,
    fp8_scale_fit: str = "lsq",
) -> torch.Tensor:
    """One speculative-decode step of a gated delta product (GDP) layer after in_proj: the causal conv of the step's
    draft tokens, then the GDP replay recurrence on each request's checkpoint and history buffers.

    B requests, H heads, T tokens per request (1 <= T <= 8, read from the shapes; each T compiles its own kernels).
    For request r and head h, with P = hist_len[r] and n = valid_len[r]:

    1. Conv (width 4, no bias, SiLU) of the n new tokens against the 3 previous conv inputs in conv_state. K (3 x 128
       per token) and Q (128) are L2-normalized in FP32 and Q is multiplied by `scale`; V (3 x 64) is not normalized.
    2. Gates from the raw logits: beta = sigmoid(b), log_alpha = -exp(A_log) softplus(a + dt_bias), then
       log_alpha = max(log_alpha, lower_bound) if lower_bound is given.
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
        int32 [B], the conv_state line of each request, distinct across the live (non-padding) rows. Not read for
        padding rows.
    gate_params : torch.Tensor
        FP32 [2, H], contiguous: row 0 A_log, row 1 dt_bias.
    state : torch.Tensor
        FP16, BF16, FP32 or float8_e4m3fn [pool, H, 64, 128] (V x K) checkpoint, a pool tensor, folded in place on
        flush steps. FP32 runs the conv -> GDP pair only; float8_e4m3fn runs both paths (see state_scale).
    k_hist, u_hist, g_hist : torch.Tensor
        The history buffers, pool tensors appended in place: FP16 normalized K, FP16 U and FP32 cumulative log decay
        (float8_e4m3fn state: E4M3 K and U codes, U with u_scale).
        They need no initialization. canonical: [pool, H, R, 3, 128], [pool, H, R, 3, 64] and [pool, H, R], R slots
        per (pool slot, head). banked: [pool, H, 2, S, 3, 128], [pool, H, 2, S, 3, 64] and [pool, H, 2, S], two banks
        of S slots, adjacent (bank stride = S x the slot stride, as in a [.., 2, S, ..] allocation or any view of
        one). R or S: minimum `hist_slots(T, hist_layout)`, maximum `hist_slots(8, hist_layout)` (S 16, R 24), so
        buffers sized for T8 serve every T. A tensor of the other layout's rank raises ValueError.
    state_indices : torch.Tensor
        int32 [B], the pool slot of each request, distinct across the live rows (two live rows on one slot race on its
        checkpoint and history buffers: undefined results). A value <= null_block_id marks a padding row: nothing is
        read or written for it.
    ring_start, hist_len, valid_len : torch.Tensor
        int32 [B] per-request trackers. ring_start marks history entry 0: the conv ring uses it modulo R_c, and the
        canonical history buffer modulo R. The caller wraps it at `ring_start_modulus` (R_c banked, lcm(R, R_c)
        canonical), so advancing it across a flush preserves both ring positions. Ranges: ring_start in [0, M),
        hist_len P (canonical 0 <= P <= min(16, R - T), banked 0 <= P <= min(16, S)) and the step's live tokens n
        (1 <= n <= T on active rows). All zero (with hist_bank 0) for a new request.
    rand_seed : torch.Tensor, optional
        Stochastic rounding of an FP16 / BF16 / float8_e4m3fn checkpoint fold: an int64 [1] device tensor holding a
        fresh random value every step; only the low 32 bits are read. Under CUDA graphs, allocate it once before capture
        and refill it in place before each replay (rand_seed.copy_(torch.randint(0, 2**32, (1,), ...))): a graph reads
        the address it captured. None (default): the fold rounds to nearest. Recommended with an FP16 / BF16 state:
        stochastic rounding keeps a long decode's many checkpoint folds unbiased in expectation, where round to nearest
        can accumulate a systematic error. Ignored with an FP32 state
        and with stochastic_rounding="none".
    scale : float
        The Q scale, usually 128 ** -0.5.
    flush_min : int, default 9
        History length at which a step flushes: an int (not a bool), 1 <= flush_min <= 9 and flush_min + T - 1 <= 16.
    stochastic_rounding : {None, "shared_value", "none"}, default None
        The rounding mode of the checkpoint fold from FP32 to FP16 / BF16 / E4M3. None: follow rand_seed ("shared_value"
        with a rand_seed, round to nearest without one). "shared_value": stochastic, with the step's 32-bit rand_seed
        value shared by every element (FP16 / BF16: the even key of a pair takes its low half-word, the odd key the high
        one; E4M3: see state_scale); requires rand_seed with an FP16 / BF16 / float8_e4m3fn state (ValueError
        otherwise). "none": round to nearest, rand_seed ignored. An FP32 state is never rounded. Compiled in (the
        effective mode).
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
    enable_pdl : bool, default False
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
        Contiguous, 128-B aligned uint8 [>= `workspace_bytes(T, B, H, state.dtype)`] scratch for the conv -> GDP pair's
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
        With enable_pdl=True: the op's last kernel triggers its PDL dependents early, so a next kernel launched with
        PDL (e.g. out_proj) runs its prologue under the op's tail. The dependent's griddepcontrol.wait still waits for
        the op to finish. Compiled in.
    lower_bound : float, optional
        Lower bound L of the log decay, as cake_gated_delta_product_mtp's lower_bound: log_alpha = max(log_alpha, L)
        in FP32 after every gate computation (as g.clamp_min(L); a model's decay clamp c is L = -c). A negative float
        with -L in FP32's normal range (>= 2^-126). None (default) or -inf: no bound. Compiled in (unlike
        cake_gated_delta_product_mtp, where it is a kernel argument).
    state_scale : torch.Tensor, optional
        float8_e4m3fn state only (required there, rejected otherwise): FP32 [pool, H, 64] row scales, a slot-dense pool
        tensor: state value = state_scale[row] x code. On flush the fold is quantized per dv row (128 keys):
        r = 448 / max(amax, 448 * 2^-117), code = E4M3(value r) (stochastic with stochastic_rounding "shared_value":
        the step's 32-bit rand_seed value shared by every element; RN otherwise), scale = (1 / r) sum y q / sum q^2
        (the least-squares fit; fp8_scale_fit selects the fit). The FP8 path also stores K, Q and U as E4M3:
        k_hist and u_hist are float8_e4m3fn codes, U with u_scale. K / Q rows sit on one constant grid (code =
        RNE_e4m3(448 x the L2-normalized row), row scale 1/448, so K takes no scale tensor); Q's codes do not carry
        the attention scale, which the GDP applies as the compile-time constant fl32(fl32(scale) fl32(1/448)), so
        each distinct scale compiles its own kernels; |scale| <= 1.
        fused=True runs the FP8 fused kernel, False the conv -> GDP pair, None the family of the FP8 dispatch table
        (dispatch.FP8_GATED_NORM_TABLE, per T, head bucket and B * H items; with gated_norm=None the norm-on row
        without the norm); both paths keep one history / state contract, so calls with different `fused` may share
        a pool.
    u_scale : torch.Tensor, optional
        float8_e4m3fn state only (required there, rejected otherwise): FP32 row scales of the U history rows (one per
        64-value U row), a 16-B aligned slot-dense pool tensor shaped as u_hist without the last dimension
        ([pool, H, R, 3] canonical, [pool, H, 2, S, 3] banked).
    fp8_scale_fit : {"lsq", "norm"}, default "lsq"
        float8_e4m3fn state only (ignored otherwise; compiled in): the fit of the flushed rows' state_scale. "lsq":
        scale = (1/r) sum y q / sum q^2, the least-squares fit of the decode scale (minimizes ||x - scale q||, q the
        row's codes). "norm": scale = (1/r) sqrt(sum y^2 / sum q^2), the decoded row keeps the row's L2 norm
        (||scale q|| = ||x||; its decoded rows are slightly larger than the lsq fit's). Either way the scale is 1/r when
        every code of the row is 0, and the codes are the same.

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
        stochastic_rounding not a str or None, lower_bound not None or a number, or flush_min not an int.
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
    - Device-resident metadata is not checked by default (that would need a host sync): out-of-range indices,
      ring_start, hist_len, hist_bank or valid_len values, and live rows that share a state_indices or
      conv_state_indices slot, are undefined behaviour. The kernels compute conv positions (ring_start + hist_len
      + 3 + t) in int32: M + 32 fits in int32 (M <= 276 at the allowed R and R_c).
    - out and workspace must not overlap any other argument.
    - GDP_CONV_REPLAY_VALIDATE=1 (environment, read at import; a debugging aid) sends every call through the full host
      checks and adds checks that copy the metadata to the host (one sync per call): state_indices of live rows
      < pool and conv_state_indices < conv_state lines (>= 0), the trackers' ranges (above; hist_bank 0 / 1), distinct
      live slots in each, and out / workspace byte ranges (first to last byte, the gaps of strided views included)
      disjoint from every other argument. A failure raises ValueError before any launch. Not for CUDA graph capture:
      the host copies are illegal while a stream captures.
    - PDL contract (enable_pdl=True, opt-in): the op may start, and read its other inputs, while its PDL predecessor
      (the kernel launched just before it on the stream, normally in_proj) still runs. Complete before that
      predecessor starts: all metadata (state_indices, conv_state_indices, ring_start, hist_len, valid_len, hist_bank,
      rand_seed), the pools (state, k_hist, u_hist, g_hist, conv_state) and the weights (conv_weight, gate_params, the
      gated norm's weight). The op waits (griddepcontrol.wait) only for the in_proj outputs: x, ab, and z with
      gated_norm. A predecessor that writes any of the former is outside this contract unless enable_pdl=False (the
      default) or those writes are synchronized before the op; the op does not detect a violation and may read stale
      values.
    - Kernels compile on first use. A call compiles a new variant when anything compiled in differs from every earlier
      call's: T; H; the dispatch row that B * H falls in at this T, H and GPU (fused or separate pair, tuning knobs,
      gated-norm placement); the choices the host derives from B * H (CLC or one item per CTA, the pre-wait loads,
      EVICT_FIRST, the z L2 prefetch, the unified staging, 64-bit row offsets, the separate conv's configuration, the
      standalone norm's lanes, with a float8_e4m3fn state the path order's form and table capacity; KERNELS.md, "Batch
      plan"); and the other parameters (history layout, dtypes, strides and inner sizes, options; with a float8_e4m3fn
      state also `scale`). B is a run-time value of the compiled code with every state dtype (the grid, the item loops,
      the extents of the [B, ...] / [B*T, ...] tensors), so the kernels compile per build plan, not per B. Different B,
      H and T therefore can compile different variants: warm up at every batch size and shape you will call or capture,
      before CUDA graph capture; a warm-up at one B does not cover other batch sizes in general. The calls are
      graph-capturable and do not synchronize.
    - Inside FlashInfer the kernels go to FlashInfer's CuTe DSL disk cache, so a later process loads them, and with
      FLASHINFER_DISABLE_JIT=1 a call whose kernels are not cached raises MissingJITCacheError (unless
      FLASHINFER_CUTE_DSL_DISABLE_CACHE=1 is also set, which compiles them in process); every state dtype alike.
    - Host cost of an eager call (B200): about 120 / 210 us (fused / separate pair; float8_e4m3fn state about
      190 / 330 us) for the first call of a form (options, shapes, strides, dtypes, device; with a float8_e4m3fn
      state also `scale`), plus compilation on first use; later calls of the same form about 10-17 us through a
      cached launcher (the scale tensors are passed on every call). Replayed CUDA graphs have no per-call host cost.
    """
    return _op.gdp_conv_replay(
        x,
        ab,
        conv_weight,
        conv_state,
        conv_state_indices,
        gate_params,
        state,
        k_hist,
        u_hist,
        g_hist,
        state_indices,
        ring_start,
        hist_len,
        valid_len,
        rand_seed,
        scale=scale,
        flush_min=flush_min,
        stochastic_rounding=stochastic_rounding,
        out=out,
        zero_inactive_out=zero_inactive_out,
        fused=fused,
        silu=silu,
        enable_pdl=enable_pdl,
        hist_layout=hist_layout,
        hist_bank=hist_bank,
        null_block_id=null_block_id,
        workspace=workspace,
        gated_norm=gated_norm,
        gated_norm_placement=gated_norm_placement,
        launch_dependents=launch_dependents,
        lower_bound=lower_bound,
        state_scale=state_scale,
        u_scale=u_scale,
        fp8_scale_fit=fp8_scale_fit,
    )


@flashinfer_api(trace=gdp_gated_rmsnorm_trace)
def gdp_gated_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: Optional[torch.Tensor] = None,
    enable_pdl: bool = False,
) -> torch.Tensor:
    r"""The gated RMSNorm per 64-wide head, as ``gdp_conv_replay``'s ``gated_norm`` computes it, for rows outside the
    op (e.g. after prefill). It runs the op's standalone-placement kernel and arithmetic, so it gives the same bytes:

        y = silu(z) x,   out = RN_bf16(y / sqrt(mean(y^2) + eps) weight)   per (row, head) over 64 values

    Parameters
    ----------
    x : torch.Tensor
        BF16 [rows, heads, 64] (or [rows, 64 * heads]) on the current CUDA device: unit stride over the 64 * heads
        values, 16-B aligned base and row stride. rows * heads < 2^28, heads < 2^25.
    z : torch.Tensor
        The gate, shaped and aligned like x (it may be the gate columns of the in_proj output).
    weight : torch.Tensor
        BF16 [64 * heads], contiguous, 16-B aligned.
    eps : float
        >= 0, applied in FP32, compiled in.
    out : torch.Tensor, optional
        Like x; allocated contiguous if None. It may be x itself, but must not otherwise overlap x, z or weight, and
        its rows must not overlap each other.
    enable_pdl : bool, default False
        Opt-in: launch with programmatic dependent launch (the kernel reads nothing before it waits for its
        predecessor).

    Returns
    -------
    torch.Tensor
        out.

    Raises
    ------
    ValueError
        A shape, dtype, stride, alignment, device or eps check failed, or the GPU is not sm_100a / sm_103a (compute
        capability 10.0 / 10.3).

    Notes
    -----
    sm_100a / sm_103a only. Compiles on first use per head count, row strides, eps, enable_pdl and lane layout (rows
    is a run-time extent; rows * heads >= 98304 selects 4 lanes per head, fewer rows 8): before CUDA graph capture,
    warm up every combination of these you will call, with a row count on each side of 98304 / heads if your row
    counts span it.
    """
    return _op.gdp_gated_rmsnorm(x, z, weight, eps, out=out, enable_pdl=enable_pdl)


@flashinfer_api
def hist_slots(tokens: int, hist_layout: str = DEFAULT_HIST_LAYOUT) -> int:
    """K / U / g history-buffer slots to allocate per (pool slot, head) for steps of up to ``tokens`` (T) tokens.

    Parameters
    ----------
    tokens : int
        T, 1..8.
    hist_layout : {"banked", "canonical"}, default "banked"
        The history-buffer slot layout.

    Returns
    -------
    int
        The minimum size of the buffers' slot dimension. A step flushes iff hist_len >= flush_min (<= 9), so
        hist_len <= 8 + T at step start. The maximum ``gdp_conv_replay`` accepts is ``hist_slots(8, hist_layout)``
        (banked S 16, canonical R 24), what the largest T and flush_min need: buffers sized for T8 serve every T. canonical: R = 8 + 2T slots (T8 24, T4 16, T1 10),
        ``k_hist`` [pool, H, R, 3, 128]: the P history slots and the T appended ones distinct. banked: S = 8 + T slots
        per bank (T8 16, T4 12, T1 9), ``k_hist`` [pool, H, 2, S, 3, 128]: two banks of S. History buffers shared by
        steps of different T: allocate for the largest T (the layout does not depend on T).

    Raises
    ------
    ValueError
        tokens outside 1..8 or an unknown layout.
    """
    return _op.hist_slots(tokens, hist_layout)


@flashinfer_api
def conv_state_rows(tokens: int) -> int:
    """Conv-state ring rows R_c to allocate for drafts of ``tokens`` (T) tokens.

    Parameters
    ----------
    tokens : int
        T, 1..8.

    Returns
    -------
    int
        4 at T1-2, 8 at T3-6, 12 at T7-8, the sizes the dispatch tables were tuned with. Any R_c from T + 2 up to the
        maximum 12 (``conv_state_rows(8)``) works: the conv position is reduced mod R_c in-kernel, and ring_start
        wraps at ``ring_start_modulus``, a multiple of R_c. A conv-state pool shared by steps of different T needs
        R_c >= T + 2 for the largest T (12, the T8 size, covers every T).

    Raises
    ------
    ValueError
        tokens outside 1..8.
    """
    return _op.conv_state_rows(tokens)


@flashinfer_api
def ring_start_modulus(
    hist_slots: int, conv_rows: int, hist_layout: str = DEFAULT_HIST_LAYOUT
) -> int:
    """The modulus M the caller wraps ``ring_start`` at.

    Parameters
    ----------
    hist_slots : int
        The allocated history slots, as ``hist_slots`` gives them: canonical R = ``k_hist.shape[2]``, banked S =
        ``k_hist.shape[3]`` (not used).
    conv_rows : int
        The allocated conv-state rows R_c (``conv_state.shape[1]``).
    hist_layout : {"banked", "canonical"}, default "banked"
        The history-buffer slot layout.

    Returns
    -------
    int
        canonical: lcm(R, R_c) (ring_start serves both: history slot ring_start mod R, conv row ring_start mod
        R_c). banked: R_c (ring_start positions the conv state only). Wrapping at a multiple of every ring size the
        layout reduces it by keeps it continuous. It depends on the allocations, not on T.

    Raises
    ------
    ValueError
        An unknown layout.
    """
    return _op.ring_start_modulus(hist_slots, conv_rows, hist_layout)


@flashinfer_api
def workspace_bytes(
    tokens: int, batch_size: int, heads: int, state_dtype: torch.dtype = torch.float16
) -> int:
    """Bytes of the optional ``workspace`` of ``gdp_conv_replay``.

    Parameters
    ----------
    tokens : int
        T, 1..8.
    batch_size : int
        B, the requests of the step.
    heads : int
        H, the GDP heads.
    state_dtype : torch.dtype, default torch.float16
        The checkpoint dtype of the calls: torch.float16, torch.bfloat16 and torch.float32 take the same size,
        torch.float8_e4m3fn the FP8 path's intermediates (E4M3 Q codes and their scales); another dtype raises
        ValueError.

    Returns
    -------
    int
        The size of the conv -> GDP pair's intermediates (q, v, gate values). A larger workspace also works; the fused
        kernel uses none. A caller's workspace must be 128-B aligned; workspace_bytes is a multiple of 256, so
        workspaces carved back to back from an aligned buffer stay aligned.

    Raises
    ------
    ValueError
        tokens outside 1..8.
    """
    return _op.workspace_bytes(tokens, batch_size, heads, state_dtype)


@flashinfer_api
def gdp_conv_replay_materialize_tables(
    states: List[torch.Tensor],
    k_hists: List[torch.Tensor],
    u_hists: List[torch.Tensor],
    g_hists: List[torch.Tensor],
    conv_states: List[torch.Tensor],
) -> MaterializeTables:
    """The per-layer pointer / stride tables of ``gdp_conv_replay_materialize``.

    Every list holds one tensor per layer (L layers), the pool tensors ``gdp_conv_replay`` takes. Every layer must have
    the same H, history layout and slot count (at most S 16 / R 24), R_c (at most 12) and state dtype, and slot-dense
    pools; the history layout follows
    from the buffers' rank (banked buffers have the bank dimension, their banks adjacent). Build the tables once at load time: they hold the
    tensors' addresses, so the tensors must stay allocated (and not move) while the tables are used.

    Parameters
    ----------
    states : list of torch.Tensor
        [pool, H, 64, 128] FP16 / BF16 / FP32 checkpoints, or float8_e4m3fn codes (their scales go to
        ``gdp_conv_replay_materialize_scale_tables``).
    k_hists : list of torch.Tensor
        FP16 K history buffers (float8_e4m3fn codes with an FP8 state): [pool, H, 2, S, 3, 128] banked,
        [pool, H, R, 3, 128] canonical.
    u_hists : list of torch.Tensor
        FP16 U history buffers (float8_e4m3fn codes with an FP8 state): [pool, H, 2, S, 3, 64] banked,
        [pool, H, R, 3, 64] canonical.
    g_hists : list of torch.Tensor
        FP32 g history buffers: [pool, H, 2, S] banked, [pool, H, R] canonical.
    conv_states : list of torch.Tensor
        [lines, R_c, 704 H] BF16.

    Returns
    -------
    MaterializeTables
        int64 [L] base addresses and slot strides (elements) of each pool, in ``gdp_conv_replay_materialize``'s
        argument order.

    Raises
    ------
    ValueError
        A layer count, shape, dtype, device or layout mismatch.
    """
    return _materialize.gdp_conv_replay_materialize_tables(
        states, k_hists, u_hists, g_hists, conv_states
    )


@flashinfer_api
def gdp_conv_replay_materialize_scale_tables(
    state_scales: List[torch.Tensor],
    u_scales: List[torch.Tensor],
    *,
    states: Optional[List[torch.Tensor]] = None,
    u_hists: Optional[List[torch.Tensor]] = None,
) -> MaterializeScaleTables:
    """The scale tables of ``gdp_conv_replay_materialize`` for a float8_e4m3fn state.

    Every list holds one tensor per layer, the ``state_scale`` / ``u_scale`` tensors ``gdp_conv_replay`` takes, in the
    layer order of ``gdp_conv_replay_materialize_tables``: slot-dense pools with 16-B aligned bases, every layer the
    same H and slot count, on one CUDA device. Their pool sizes, H and slot counts must be those of the layers' state
    and history buffers; pass the layers' ``states`` and ``u_hists`` to have them checked. Build the tables once at
    load time, as the other tables.

    Parameters
    ----------
    state_scales : list of torch.Tensor
        FP32 [pool, H, 64], one scale per dv row of each checkpoint.
    u_scales : list of torch.Tensor
        FP32 [pool, H, 2, S, 3] banked (adjacent banks), [pool, H, R, 3] canonical, one scale per U row.
    states : list of torch.Tensor, optional
        The layers' float8_e4m3fn [pool, H, 64, 128] checkpoints, the list given to
        ``gdp_conv_replay_materialize_tables``. With ``u_hists`` (both or neither), each ``state_scale`` must be
        [pool, H, 64] for its layer's state, on the state's device.
    u_hists : list of torch.Tensor, optional
        The layers' float8_e4m3fn U history buffers. Each ``u_scale`` must have its layer's u_hist shape without the
        last dimension.

    Returns
    -------
    MaterializeScaleTables
        int64 [L] base addresses and slot strides (elements), named as ``gdp_conv_replay_materialize``'s keyword
        arguments: pass them as ``**scale_tables._asdict()``.

    Raises
    ------
    ValueError
        A layer count, shape, dtype, device or layout mismatch.
    """
    return _materialize.gdp_conv_replay_materialize_scale_tables(
        state_scales, u_scales, states=states, u_hists=u_hists
    )


@flashinfer_api
def gdp_conv_replay_materialize(
    state_ptrs: torch.Tensor,
    state_slot_strides: torch.Tensor,
    k_hist_ptrs: torch.Tensor,
    k_hist_slot_strides: torch.Tensor,
    u_hist_ptrs: torch.Tensor,
    u_hist_slot_strides: torch.Tensor,
    g_hist_ptrs: torch.Tensor,
    g_hist_slot_strides: torch.Tensor,
    conv_state_ptrs: torch.Tensor,
    conv_state_slot_strides: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    ring_start: torch.Tensor,
    replay_prefix_len: torch.Tensor,
    active_request_indices: torch.Tensor,
    num_active: Optional[torch.Tensor] = None,
    *,
    num_heads: int,
    hist_slots: int,
    conv_rows: int,
    state_dtype: torch.dtype = torch.float16,
    hist_layout: str = "banked",
    hist_bank: Optional[torch.Tensor] = None,
    null_block_id: int = -1,
    rand_seed: Optional[torch.Tensor] = None,
    stochastic_rounding: Optional[str] = None,
    max_ctas: Optional[int] = None,
    state_scale_ptrs: Optional[torch.Tensor] = None,
    state_scale_slot_strides: Optional[torch.Tensor] = None,
    u_scale_ptrs: Optional[torch.Tensor] = None,
    u_scale_slot_strides: Optional[torch.Tensor] = None,
    fp8_scale_fit: str = "lsq",
) -> None:
    """Materialize GDP replay states for prefix caching.

    The ``gdp_conv_replay`` counterpart of ``flashinfer.mamba.replayssm_materialize`` (Mamba-2) and
    ``gdn_prefix_materialize`` (GDN). For every request b selected by ``active_request_indices``, every layer l and head
    h, it publishes into pool slot ``dst_slots[l, b]`` of the layer's pools:

    - the state after the first m = ``replay_prefix_len[b]`` history entries of source slot ``src_slots[l, b]``: its
      checkpoint replayed through those entries, S_m = exp(g[m-1]) S_0 + sum_{s<m} exp(g[m-1] - g[s]) U_s^T K_s
      ([64, 128] = V x K, as stored; the decode flush's fold with m entries);
    - the conv window: the conv inputs of the 3 positions before that point, copied from the source's conv ring into
      rows 0..2 of the destination conv line (``gdp_conv_replay``'s "fresh after prefill" form).

    A request that then starts from the destination with all-zero trackers (ring_start = hist_len = hist_bank = 0)
    continues exactly there. Sources are only read; trackers are not touched.

    Parameters
    ----------
    state_ptrs, state_slot_strides : torch.Tensor
        int64 [L]: base address and slot (dim-0) stride in elements of each layer's checkpoint [pool, H, 64, 128]
        (FP16 / BF16 / FP32, or float8_e4m3fn codes). ``gdp_conv_replay_materialize_tables`` builds every table.
    k_hist_ptrs, k_hist_slot_strides : torch.Tensor
        int64 [L], the K history buffers FP16 [pool, H, R, 3, 128] (banked: [pool, H, 2, S, 3, 128]); float8_e4m3fn
        codes with an FP8 state.
    u_hist_ptrs, u_hist_slot_strides : torch.Tensor
        int64 [L], the U history buffers FP16 [pool, H, R, 3, 64] (banked: [pool, H, 2, S, 3, 64]); float8_e4m3fn
        codes with an FP8 state.
    g_hist_ptrs, g_hist_slot_strides : torch.Tensor
        int64 [L], the g history buffers FP32 [pool, H, R] (banked: [pool, H, 2, S]).
    conv_state_ptrs, conv_state_slot_strides : torch.Tensor
        int64 [L], the conv states [lines, R_c, 704 H] BF16. All layers share H, the slot count, R_c and the state
        dtype; 16-B aligned bases and strides; the tables themselves contiguous.
    src_slots, dst_slots : torch.Tensor
        CUDA int32 [L, B], contiguous: source and destination pool slot per layer and request. Each id is both the
        pool slot and the conv-state line, so callers must keep a request's state slot and conv line equal
        (``gdp_conv_replay``'s ``state_indices`` == ``conv_state_indices`` for that request, as vLLM and TensorRT-LLM
        do). With independently indexed pools the published state and conv window would come from different requests
        (not checked).
    ring_start : torch.Tensor
        CUDA int32 [B]: the request's ``ring_start`` tracker after the step's tracker commit (Mamba-2's ring_start);
        it marks history entry 0. canonical: history entry j at slot
        (ring_start + j) mod R, and the same cursor positions the conv ring (rows mod R_c), so it is the unreduced
        tracker in [0, M), M = ``ring_start_modulus(R, R_c, "canonical")``. banked: it positions the conv ring only;
        history entry j is in bank hist_bank, slot j.
    replay_prefix_len : torch.Tensor
        CUDA int32 [B]: m, 0 <= m <= the source's hist_len (<= 16). 0 copies the checkpoint exactly.
    active_request_indices : torch.Tensor
        CUDA int32 [B]: the selected request indices (each < B, each once, any order), then -1 entries.
    num_active : torch.Tensor, optional
        CUDA int32 [1]: the number of selected entries (at least the live ones; clamped to B). Given: the walk covers the
        first num_active entries and skips -1 entries. None: the walk ends at the first -1. A call with num_active = 0
        (or, without num_active, a leading -1) costs one launch whose CTAs exit at once; a positive num_active walks its
        entries, holes included.
    num_heads : int
        H, compiled in.
    hist_slots : int
        The history buffers' slot count, as ``hist_slots`` gives it: canonical R = ``k_hist.shape[2]``, banked S =
        ``k_hist.shape[3]`` (slots per bank), at most ``hist_slots(8, hist_layout)`` (S 16, R 24); compiled in.
    conv_rows : int
        R_c, at most 12 (``conv_state_rows(8)``); compiled in.
    state_dtype : torch.dtype, default torch.float16
        The checkpoint dtype: float16, bfloat16, float32 or float8_e4m3fn.
    hist_layout : {"banked", "canonical"}, default "banked"
        The source history buffers' layout: the one every ``gdp_conv_replay`` call on them passes.
    hist_bank : torch.Tensor, optional
        banked only: CUDA int32 [B], the request's post-commit bank word.
    null_block_id : int, default -1
        A (request, layer) with src or dst <= null_block_id is skipped (>= -1; e.g. 0 for a framework that pads with
        block id 0).
    rand_seed : torch.Tensor, optional
        CUDA int64 [1] with a fresh value per call (e.g. the step's ``gdp_conv_replay`` rand_seed): the published
        FP16 / BF16 state is rounded stochastically, with one 32-bit value shared by every element (only the low 32
        bits are read). None (default): round to nearest. Recommended with an FP16 / BF16 / FP8 state (FP8: the
        decode flush's 16-bit noise per code from that value).
    stochastic_rounding : {None, "shared_value", "none"}, default None
        The rounding mode, with ``gdp_conv_replay``'s names and modes: None follows ``rand_seed`` ("shared_value"
        with one, round to nearest without); "shared_value" requires ``rand_seed`` with an FP16 / BF16 / FP8 state
        (ValueError otherwise); "none" rounds to nearest. An FP32 state is never rounded.
    max_ctas : int, optional
        The grid; default one CTA per SM, which runs 3 items at a time. Any grid computes every selected item; a grid
        above the SM count runs one item per CTA (up to 4 CTAs per SM).
    state_scale_ptrs, state_scale_slot_strides, u_scale_ptrs, u_scale_slot_strides : torch.Tensor, optional
        float8_e4m3fn state only, and required there: int64 [L] tables of the ``state_scale`` and ``u_scale`` pools
        from ``gdp_conv_replay_materialize_scale_tables`` (pass ``**scale_tables._asdict()``). The published state is
        E4M3 codes and ``state_scale``, the op's format.
    fp8_scale_fit : {"lsq", "norm"}, default "lsq"
        float8_e4m3fn state: the row scale fit, the ``fp8_scale_fit`` of the ``gdp_conv_replay`` calls on these
        pools; compiled in.

    Raises
    ------
    ValueError
        A failed host check or an unknown option value.
    TypeError
        stochastic_rounding not a str or None.

    Notes
    -----
    - Skipped rows (nothing written, no error): src or dst <= null_block_id, and a request with m < 0 or m > min(16, R)
      (canonical) / min(16, S) (banked). m <= the source's hist_len cannot be checked on the device and is the
      caller's contract (a larger m within those bounds publishes an unspecified state).
    - Use trackers that match the source's history buffers and checkpoint: after ``gdp_conv_replay``'s tracker commit
      (its ring_start / hist_len / hist_bank update), or before the step; never between a flush step's kernels and
      its commit. The conv window (positions ring_start + m + i, i = 0..2) must still be in the source's conv ring
      (its last R_c positions).
    - Destinations must differ from every source slot of the call and from each other, except an in-place publish
      (dst == src), valid only with m == the source's post-commit hist_len; the caller then zeroes the slot's trackers.
    - The fold runs tcgen05 MMAs of FP16 operands with FP32 accumulation and one final rounding. The published state is
      within the checkpoint-fold tolerance of the FP64 replay, but not bit-identical to the checkpoint a decode flush
      at the same position stores (another accumulation order).
    - float8_e4m3fn: the checkpoint, K (fixed grid 1/448), U (with ``u_scale``) and g are decoded exactly, folded with
      the separate decode kernels' flush arithmetic, and each dv row is re-quantized as the flush does (the op's
      ``fp8_scale_fit``, stochastic or nearest rounding). The codes equal the ones the separate decode kernels' flush
      of the same entries stores (same rand_seed) and the scales are within a few FP32 ulps; the result meets the
      FP8 numerics gates against the FP64 replay. m = 0 copies codes and scales.
    - Options are compile-time (one build per combination, including whether num_active is given); the grid does not
      depend on B, L or H. Graph capture: no host sync, no allocation; warm up (compile) before capture. Device-side
      values are not checked (out-of-range slots or bank words are undefined behaviour). L * H * B must be below 2^31
      (the kernel's int32 work counter; ValueError otherwise).
    """
    return _materialize.gdp_conv_replay_materialize(
        state_ptrs,
        state_slot_strides,
        k_hist_ptrs,
        k_hist_slot_strides,
        u_hist_ptrs,
        u_hist_slot_strides,
        g_hist_ptrs,
        g_hist_slot_strides,
        conv_state_ptrs,
        conv_state_slot_strides,
        src_slots,
        dst_slots,
        ring_start,
        replay_prefix_len,
        active_request_indices,
        num_active,
        num_heads=num_heads,
        hist_slots=hist_slots,
        conv_rows=conv_rows,
        state_dtype=state_dtype,
        hist_layout=hist_layout,
        hist_bank=hist_bank,
        null_block_id=null_block_id,
        rand_seed=rand_seed,
        stochastic_rounding=stochastic_rounding,
        max_ctas=max_ctas,
        state_scale_ptrs=state_scale_ptrs,
        state_scale_slot_strides=state_scale_slot_strides,
        u_scale_ptrs=u_scale_ptrs,
        u_scale_slot_strides=u_scale_slot_strides,
        fp8_scale_fit=fp8_scale_fit,
    )


@flashinfer_api
def gdp_conv_replay_quantize_state(
    state: torch.Tensor,
    state_out: Optional[torch.Tensor] = None,
    state_scale_out: Optional[torch.Tensor] = None,
    *,
    fp8_scale_fit: str = "lsq",
    rand_seed: Optional[torch.Tensor] = None,
    stochastic_rounding: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 16 / 32-bit GDP state into ``gdp_conv_replay``'s FP8 state format.

    The row quantizer of the op's flush on a float8_e4m3fn state, e.g. for a prefill kernel's final state written into
    an FP8 pool slot. Per dv row x of 128 keys (in FP32): den = max(max |x|, 448 x 2^-117), r = fl32(448 / den),
    y = fl32(x r), code = E4M3(y) (satfinite), scale = fl32(den / 448) x c rounded once to FP32, with the fit c
    computed in FP64 (1 when every code of the row is 0). The codes are the op's for the same FP32 rows; the op's FP32
    sums can move its scale by a few FP32 ulps.

    Parameters
    ----------
    state : torch.Tensor
        [..., 64, 128] FP16 / BF16 / FP32 (V x K, as the op stores it), any device.
    state_out : torch.Tensor, optional
        float8_e4m3fn [..., 64, 128] on the state's device that receives the codes (e.g. ``pool_state[slot]``).
    state_scale_out : torch.Tensor, optional
        FP32 [..., 64] on the state's device that receives the scales (e.g. ``pool_state_scale[slot]``).
    fp8_scale_fit : {"lsq", "norm"}, default "lsq"
        The op's ``fp8_scale_fit``: "lsq" c = sum y q / sum q^2 (least squares), "norm" c = sqrt(sum y^2 / sum q^2).
    rand_seed : torch.Tensor, optional
        int64 [1] on the state's device: stochastic rounding with the op's scheme (one 32-bit value, the seed's low 32
        bits, shared by every row). None (default): round to nearest even.
    stochastic_rounding : {None, "shared_value", "none"}, default None
        None follows ``rand_seed``; "shared_value" requires it; "none" rounds to nearest.

    Returns
    -------
    tuple of torch.Tensor
        (codes, scales): float8_e4m3fn [..., 64, 128] and FP32 [..., 64] (``state_out`` / ``state_scale_out`` when
        given); value = scale[row] x code.

    Raises
    ------
    ValueError
        A shape, dtype, device or option mismatch.

    Notes
    -----
    No host synchronization (CUDA-graph capturable). A non-finite input gives unspecified codes and scales.
    """
    return _fp8_state.gdp_conv_replay_quantize_state(
        state,
        state_out,
        state_scale_out,
        fp8_scale_fit=fp8_scale_fit,
        rand_seed=rand_seed,
        stochastic_rounding=stochastic_rounding,
    )


@flashinfer_api
def gdp_conv_replay_dequantize_state(
    state: torch.Tensor,
    state_scale: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Decode an FP8 GDP state (E4M3 codes and row scales) to FP16 / BF16 / FP32.

    For a prefill kernel that reads 16 / 32-bit states only: expand the stored FP8 state into a temporary buffer per
    call, so the pool keeps the FP8 format. Each value is scale[row] x code rounded once to ``dtype``.

    Parameters
    ----------
    state : torch.Tensor
        float8_e4m3fn [..., 64, 128] codes.
    state_scale : torch.Tensor
        FP32 [..., 64] row scales on the codes' device.
    dtype : torch.dtype, default torch.float32
        torch.float32, torch.float16 or torch.bfloat16. FP16 overflows to inf where |scale x code| > 65504.
    out : torch.Tensor, optional
        ``dtype`` [..., 64, 128] on the codes' device that receives the values.

    Returns
    -------
    torch.Tensor
        The values (``out`` when given).

    Raises
    ------
    ValueError
        A shape, dtype or device mismatch.

    Notes
    -----
    No host synchronization (CUDA-graph capturable).
    """
    return _fp8_state.gdp_conv_replay_dequantize_state(state, state_scale, dtype, out)


__all__ = [
    "gdp_conv_replay",
    "gdp_gated_rmsnorm",
    "hist_slots",
    "conv_state_rows",
    "ring_start_modulus",
    "workspace_bytes",
    "HIST_LAYOUTS",
    "DEFAULT_HIST_LAYOUT",
    "gdp_conv_replay_materialize",
    "gdp_conv_replay_materialize_tables",
    "MaterializeTables",
    "gdp_conv_replay_materialize_scale_tables",
    "MaterializeScaleTables",
    "gdp_conv_replay_quantize_state",
    "gdp_conv_replay_dequantize_state",
]
