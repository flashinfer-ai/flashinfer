# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Lazy-compile SM90 (Hopper) FP8 MegaMoE API for ``Sm90MegaMoEFp8Kernel``.

Structural mirror of the SM100 tree's ``shim/mxfp8.py``, retargeted at the
Hopper FP8 kernels (``Sm90MegaMoEFp8Kernel`` / ``Sm90MegaMoESwapABFp8Kernel``
in ``pre_unification/moe_hopper_fp8/megamoe_kernel_fp8.py``).  The construct/launch recipe
follows the drop driver's ``moe_hopper_fp8/mega_runner.py run_kernel()``.

Hopper-specific deltas vs the SM100 MXFP8 frontend:

* FP8 dequant-scale ABI: four extra fp32 launch tensors
  (``fc{1,2}_{activation,weight}_dequant_scale``) whose semantics flip with
  ``fp8_scale_mode`` (see :class:`MegaMoEHopperFp8Inputs`).
* ``fp8_scale_mode`` (``per_tensor`` legacy E8M0 wire / ``blockwise`` FP32
  scales) and ``fp8_accum_mode`` (``1xacc`` / ``2xacc``) compile knobs.
* Native (``M=64``) and swap-AB (``M in (128, 256)``) kernel geometries,
  selected by ``swap_ab``; the token padding block is the physical token tile
  (mma M native, mma N when swapped) instead of the SM100 EpilogueTokenTile.
* Opaque workspaces are passed as raw ``cute`` Uint8 POINTERS
  (``cute.runtime.make_ptr``), not tensor views: the internal combine plane
  can push ``shared_workspace`` beyond 2 GiB and the kernel partitions the
  base pointer with Int64 byte offsets.
"""

from __future__ import annotations

import dataclasses
import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Dict, Literal, Optional, Tuple  # noqa: F401

import torch

from flashinfer.moe_ep._compat import deprecated_aliases

from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.fused_comm_policy import (
    FUSED_COMM_OPTIMIZATION_VERSION,
)
from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.comm import (
    _CompiledMega,
    _compute_peer_offsets,
    bootstrap_dist,
    ensure_not_capturing,
    free_sym_tensor,
    reset_compiled_mega_workspaces,
    resolve_gate_up_clamp,
    restore_persistent_local_counters,
    save_persistent_local_counters,
    sym_zeros,
)
from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.tuner import (
    PULL_KNOB_DEFAULTS,
    validate_dispatch_pull,
)

try:
    from torch._C import _cuda_getCurrentRawStream as _raw_stream
except ImportError:  # pragma: no cover - older torch
    _raw_stream = None


def _current_stream_handle(device_index: int) -> int:
    """Raw handle of the current stream (compared, never dereferenced).

    ``torch.cuda.current_stream()`` builds a Stream object through several
    Python frames (~20 us); the launch-cache key reads it on every launch.
    """
    if _raw_stream is not None:
        return _raw_stream(device_index)
    return torch.cuda.current_stream(device_index).cuda_stream


_KIND_TO_TORCH_DTYPE = {
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}

# Legacy per-tensor E8M0 scale wire dtype (moe_nvfp4_swapab.runner_common
# Mxfp8ScaleDtype; the FP8 driver aliases it Fp8E8M0ScaleDtype).
_E8M0_SCALE_DTYPE = torch.float8_e8m0fnu

# ABI constants mirrored from common/megamoe_constants.py so this module
# imports without cutlass (megamoe_constants pulls cutlass.cutlass_dsl at
# import).  ``_ensure_mega_compiled`` re-asserts the buffer-sizing ones
# against the vendored source on first compile, so a kernel drop that moves
# them fails loudly instead of silently mis-sizing staging buffers.
_FP8_E8M0_SF_VEC_SIZE = 32  # Fp8E8M0SfVecSize: elements per E8M0 SF byte
_FP8_BLOCK_SCALE_K = 128  # Fp8BlockScaleK: elements per blockwise FP32 act scale
_FP8_FC2_ACTIVATION_SCALE_K = 128  # Fp8Fc2ActivationScaleK: h channels per scale
_FP8_WEIGHT_SCALE_BLOCK_N = 128  # Fp8WeightScaleBlockN
_FP8_WEIGHT_SCALE_BLOCK_K = 128  # Fp8WeightScaleBlockK
_FP8_DISPATCH_SCALE_ATOM_K = 128  # Fp8DispatchScaleAtomK = 4 * Fp8E8M0SfVecSize

# Kernel-geometry choices mirrored from moe_hopper_fp8/epilogue_fp8.py and
# epilogue_fp8_swapab.py (pre-checks only -- the kernel ctor re-validates and
# is authoritative).
_NONSWAP_TILE_M_CHOICES = (64,)
_NONSWAP_TILE_N_CHOICES = (128, 256)
_SWAPAB_TILE_M_CHOICES = (128, 256)
# FP8 swap-AB takes every multiple of eight through 256 (provider
# SwapABTokenTileNChoices); the shims pad the token / SF pools to the tile.
_SWAPAB_TILE_N_CHOICES = tuple(range(8, 257, 8))
# The fused MXFP4 / NVFP4 hybrid (1x64 FC2 activation blocks) keeps the
# power-of-two tiles plus N72/N80 with M=256.
_SWAPAB_HYBRID_TILE_N_CHOICES = (8, 16, 32, 64, 72, 80, 128)

# CGA shapes accepted by the drop's _validate_mma_tiler_and_cluster_shape
# (both geometries).  Cluster K must stay 1; peers only cooperate through
# scheduler grouping and TMA multicast.
_SUPPORTED_CLUSTER_SHAPES_MN = ((1, 1), (2, 1), (1, 2), (2, 2))

# Token-back placement enum mirrored from megamoe_kernel_fp8.py.
_TOKEN_BACK_MODES = ("epi_warps", "standalone_warps", "reuse_dispatch_warps")

# Drop-driver manual-mode default (heuristic_config.DEFAULT_MMA_TILER_MNK);
# swap-AB manual defaults live in moe_hopper_fp8/heuristic_config.py.
_DEFAULT_MMA_TILER_NATIVE = (64, 128, 128)


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _round_up(a: int, b: int) -> int:
    return -(-a // b) * b


def _kind_to_cutlass_dtype(kind: str):
    import cutlass

    return {
        "fp8_e4m3": cutlass.Float8E4M3FN,
        "fp8_e5m2": cutlass.Float8E5M2,
    }[kind]


@deprecated_aliases(apply_topk_in_fc1="apply_routing_weights_before_fc2")
@dataclasses.dataclass(frozen=True)
class MegaMoEHopperFp8Config:
    """Compile-time / launch-time SM90 FP8 MegaMoE configuration.

    ``intermediate`` is the post-SwiGLU width (matching the SM100 MXFP8
    config and SGLang).  The kernel's FC1 gate+up width is derived as
    ``2 * intermediate`` (= ``static_expert_shape[1]``, the drop driver's
    ``problem.intermediate``).
    """

    # FC1-output (FC2 activation) channels per blockwise scale block.  The
    # fused MXFP4 / NVFP4 x FP8 configs run this validation through a
    # blockwise proxy whose hybrid FC2 activation keeps 1x64 blocks.
    _fc2_activation_scale_k: ClassVar[int] = _FP8_FC2_ACTIVATION_SCALE_K

    rank: int
    world_size: int
    num_tokens_per_rank: int
    num_topk: int
    num_total_experts: int
    hidden: int
    intermediate: int

    kind: Literal["fp8_e4m3", "fp8_e5m2"] = "fp8_e4m3"
    fp8_scale_mode: Literal["per_tensor", "blockwise"] = "per_tensor"
    fp8_accum_mode: Literal["1xacc", "2xacc"] = "1xacc"
    swap_ab: bool = False
    # Ping-pong task-tile scheduling: two WGMMA+epilogue warpgroups alternate
    # complete task tiles (requires N=128 native / M=128 swap-AB).
    pingpong: bool = False
    mma_tiler_mnk: Tuple[int, int, int] = _DEFAULT_MMA_TILER_NATIVE
    cluster_shape_mnk: Tuple[int, int, int] = (1, 1, 1)
    use_2cta_instrs: bool = False
    load_balance_mode: Literal["static", "atomic_counter"] = "static"
    group_hint: Optional[int] = None
    # Load-aware FC1 grouping with group_hint as the fallback (grouping_policy).
    adaptive_grouping: bool = False
    force_static_sched: bool = True
    clc_bundle_size: Optional[int] = None
    num_sched_stages: Optional[int] = None
    # Drop-driver defaults (mega_runner.py __main__): flag_batch=1,
    # epi_flag_batch=(2, 4).
    flag_batch: int = 1
    epi_flag_batch: Tuple[int, int] = (2, 4)
    in_kernel_fc2_reduce: bool = False
    # Legacy alias: True maps to token_back_mode="reuse_dispatch_warps"
    # (the drop driver's Hopper default push mode), False to "epi_warps".
    token_back_by_dispatch: bool = False
    # Explicit token-back placement; overrides token_back_by_dispatch when
    # set.  See megamoe_kernel_fp8.Sm90MegaMoEFp8Kernel token_back_mode.
    token_back_mode: Optional[
        Literal["epi_warps", "standalone_warps", "reuse_dispatch_warps"]
    ] = None
    # Dispatch-side top-k dedup: each (source rank, token) crosses NVLink
    # once and is fanned out to the local expert rows.  Alias of
    # rank_dedup="dispatch" (one implementation); bit-exact with the
    # non-dedup path.
    dedup_dispatch: bool = False
    # Combine dedup: all fc2 rows of one (src_rank, src_token) group are
    # pre-reduced in fp32 on the expert rank and ONE row per contributing
    # rank crosses the wire (inbox keyed by rank instead of topk slot).
    # Requires token_back_mode="reuse_dispatch_warps" and
    # apply_routing_weights_before_fc2=True; COLLECTIVE like dedup_dispatch.
    grouped_token_back: bool = False
    # Combine wire format: "bf16" (default), or the per-32 e8m0 quantized
    # fp8 wires "32e4m3xe8m0" / "32e5m2xe8m0" (halved return bytes; the
    # receiver dequantizes to fp32 before accumulating).  Quantized formats
    # require grouped_token_back (the encoder lives in the group reduce).
    combine_format: str = "bf16"
    # Provider rank deduplication: "dispatch" sends each source
    # token once per expert rank and fans the row out to that rank's
    # experts; "both" also folds an expert rank's FC2 rows of one token into
    # one rank partial before the return (top-k weights applied in FC1), and
    # the source reduces the partials instead of the top-k rows.  Requires
    # the separate top-k reduction, E4M3 and the single-node path; "both"
    # needs reuse_dispatch_warps token-back.  rank_return_dtype selects the
    # partial's wire type; rank_combine_min_copies (3-5) the copy count from
    # which a rank folds; rank_ragged_stripe_rows (0/1/2/4) the
    # source-stripe interleave of a rank's rows; whole_token_inference
    # returns only complete tokens (balanced EP8 inference); the caller sets
    # balanced_rank_routes when routing is balanced across ranks.
    rank_dedup: str = "off"
    rank_return_dtype: str = "bf16"
    rank_combine_min_copies: int = 3
    rank_ragged_stripe_rows: int = 0
    whole_token_inference: bool = False
    balanced_rank_routes: bool = False
    # FC1 weight storage (see the backend config): "interleaved" or
    # "canonical_tma" (online TMA gate/up gather).
    fc1_weight_layout: str = "interleaved"
    # How many of the 4 dispatch warps do token-comm work at all (1/2/4):
    # prep, barrier, pull, and the reuse token-back.  The physical layout
    # stays at 4 (setmaxnreg is warpgroup-granular); warps beyond this count
    # are FULLY idle until kernel_tail, reserved for future work.
    # Output-invariant work partitioning.
    active_dispatch_warps: int = 1
    # Size the dispatch pull buffer by the active dispatch warps only (the
    # idle warps' slots otherwise cost 3 * hidden bytes of AB-stage SMEM per
    # CTA).  Output-invariant; False restores the 4-slot buffer for A/B.
    compact_pull_buffer: bool = True
    # Dispatch-pull rows in flight per active dispatch warp (1 = the serial
    # pull) and the per-pass rotation of the warp -> row assignment.
    # Output-invariant tactic fields.  A batch > 1 keeps its rows in the idle
    # slots of the 4-slot buffer (compact_pull_buffer=False) and needs
    # epi_warps token-back without dedup_dispatch / grouped_token_back, with
    # dispatch_pull_batch * active_dispatch_warps <= 4; rotation needs
    # epi_warps token-back (see tuner.validate_dispatch_pull).
    dispatch_pull_batch: int = 1
    dispatch_pull_rotate: bool = False
    # Single-warp pull ring (provider ``dispatch_pull_depth``): this many rows
    # in flight on the one active dispatch warp, retired in order (or in
    # batches with dispatch_pull_retire_batch); the auxiliary TMA brings each
    # row's SF and routing weight with it.  Depth > 1 needs deterministic
    # slots and excludes the multi-row dispatch_pull_batch above.
    dispatch_pull_depth: int = 1
    dispatch_pull_aux_tma: bool = True
    dispatch_pull_retire_batch: bool = False
    # Fraction of the occupancy-limited cluster count launched (the workload
    # policy's ``cluster_scale``).  Output-invariant.
    cluster_scale: float = 1.0
    # FC1 store offload to the empty warp (S2G + fc1_done publish leave the
    # epilogue warps).  Self-gating: active only for non-swap non-ping-pong
    # kernels with register headroom for the store server; elsewhere it
    # silently keeps the in-epilogue store.  Output-invariant.
    fc1_store_offload: bool = True
    # Early fc1_done publication (right after the tile's store drains,
    # ahead of consume_next / boundary barrier / tracker batching).
    # Implemented for every layout (swap-AB non-pp pays a pre-consume
    # drain; non-swap pp's retire already publishes early), but measured
    # net-neutral-to-negative outside the offload's domain, so default
    # OFF; the offload supersedes it where active and auto-enables it as
    # its register-fit fallback.  Output-invariant tuner knob.
    fc1_early_done_publish: bool = False
    # Fold TMA-A / TMA-B / scheduler into the idle dispatch-warpgroup slots
    # (active_dispatch_warps == 1 only) and drop the producer warpgroup.
    # Frees 128 threads + their registers; forces fc1_early_done_publish
    # since the epi_aux store-server warp no longer exists.
    fold_producer_warps: bool = True
    # Training forward: also write the raw pre-SwiGLU fc1 gate+up accumulator
    # (BF16, kernel gate/up-interleaved column order) to an expert-major pool
    # tensor with 128-row-aligned expert segments (``fc1_c`` on the frontend /
    # symm buffer).  Same contract as the Blackwell MXFP8 kernel's generate_c;
    # both layouts and both scale modes.  Off by default; the kernel store
    # path is compiled out when off.
    generate_c: bool = False
    # Tail-split pair tasks: the tail cluster block of an expert with an odd
    # CTA token-tile count becomes pair tasks (both CTAs compute the single
    # valid token tile against adjacent, non-multicast weight tiles) instead
    # of leaving one CTA idle.  Legal only with a 2-CTA token cluster and a
    # 1-CTA weight cluster: swap-AB cga (1, 2, 1) or non-swap cga (2, 1, 1).
    # Output-invariant; the heuristic table turns it on per bucket.
    tail_split_pairs: bool = False
    # Bitwise-reproducible dispatch pool: slots are assigned by (token, topk)
    # rank instead of arrival-order atomics, so the expert-major pool row
    # order (and ``fc1_c`` under generate_c) is identical on every launch.
    # The output is already reproducible without it unless the in-kernel
    # topk reduce is on, which this rejects.  Single-node only; does not
    # combine with dedup_dispatch / grouped_token_back.
    deterministic: bool = False
    # deepgemm compute graph: routing weights folded into the SwiGLU output
    # before FC1-output quantization (the driver's ref_compute_graph switch).
    # False leaves the staged FC2 terms unweighted and applies scores in the
    # standalone TopkReduce; Form B (ikr) requires True.
    apply_routing_weights_before_fc2: bool = True
    gate_up_clamp: Optional[float] = None
    enable_iket: bool = False
    # Internode (NCCL GIN rail proxy pull): ranks per NVLink domain (None =
    # one domain spanning the world) and the GIN transport switch.
    ranks_per_node: Optional[int] = None
    enable_nccl_gin: bool = False
    # Intranode inference dispatch transport ("pull" or "push"). Push uses
    # PDL-overlapped push communication + SM90 row TMA gather for low-density
    # single-node decode; internode and training always use "pull".
    dispatch_mode: Literal["pull", "push"] = "pull"
    push_compact_activation: bool = False
    push_data_pushers: int = 2
    push_sf_pushers: int = 1
    push_sm_reserve: Literal["all", "resident", "none"] = "resident"
    push_use_pdl: bool = True

    def __post_init__(self) -> None:
        if self.kind not in _KIND_TO_TORCH_DTYPE:
            raise ValueError(
                f"kind must be one of {sorted(_KIND_TO_TORCH_DTYPE)}, "
                f"got {self.kind!r}."
            )
        if self.fp8_scale_mode not in ("per_tensor", "blockwise"):
            raise ValueError(
                "fp8_scale_mode must be 'per_tensor' or 'blockwise', "
                f"got {self.fp8_scale_mode!r}."
            )
        if self.fp8_accum_mode not in ("1xacc", "2xacc"):
            raise ValueError(
                "fp8_accum_mode must be '1xacc' or '2xacc', "
                f"got {self.fp8_accum_mode!r}."
            )
        if self.world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {self.world_size}.")
        if self.rank < 0 or self.rank >= self.world_size:
            raise ValueError(
                f"rank must be in [0, world_size), got rank={self.rank}, "
                f"world_size={self.world_size}."
            )
        if self.num_tokens_per_rank <= 0:
            raise ValueError(
                f"num_tokens_per_rank must be positive, got {self.num_tokens_per_rank}."
            )
        if self.num_topk <= 0:
            raise ValueError(f"num_topk must be positive, got {self.num_topk}.")
        if self.num_total_experts % self.world_size != 0:
            raise ValueError(
                "num_total_experts must be divisible by world_size "
                f"({self.num_total_experts} % {self.world_size} != 0)."
            )
        # 64 covers the TMA 16B fp8 row alignment, the gate/up interleave
        # (Fp8GateUpInterleave = 8), and the E8M0 SF-word packing.
        # PORT NOTE: tail behaviour for hidden/intermediate that are 64- but
        # not 128-multiples has not been hardware-verified on SM90 yet; the
        # drop's functional tests use 128-multiples.
        if self.hidden % 64 != 0 or self.intermediate % 64 != 0:
            raise ValueError(
                "hidden and intermediate must be multiples of 64 "
                f"(got hidden={self.hidden}, intermediate={self.intermediate})."
            )
        if self.fp8_scale_mode == "blockwise":
            # Driver divisibility contract (mega_runner.generate_inputs):
            # hidden % Fp8BlockScaleK, gate+up % Fp8WeightScaleBlockN, and
            # downproj % {Fp8Fc2ActivationScaleK, Fp8WeightScaleBlockK}
            # collapse to hidden % 128 and intermediate % 128.
            if self.hidden % _FP8_BLOCK_SCALE_K != 0:
                raise ValueError(
                    f"blockwise FP8 requires hidden ({self.hidden}) divisible "
                    f"by {_FP8_BLOCK_SCALE_K}."
                )
            if self.intermediate % _FP8_WEIGHT_SCALE_BLOCK_K != 0:
                raise ValueError(
                    f"blockwise FP8 requires intermediate ({self.intermediate}) "
                    f"divisible by {_FP8_WEIGHT_SCALE_BLOCK_K}."
                )
        if (
            self.token_back_mode is not None
            and self.token_back_mode not in _TOKEN_BACK_MODES
        ):
            raise ValueError(
                f"token_back_mode must be one of {_TOKEN_BACK_MODES}, "
                f"got {self.token_back_mode!r}."
            )
        if self.active_dispatch_warps not in (1, 2, 4):
            raise ValueError(
                f"active_dispatch_warps must be 1, 2, or 4; got "
                f"{self.active_dispatch_warps!r}."
            )
        if self.combine_format not in ("bf16", "32e4m3xe8m0", "32e5m2xe8m0"):
            raise ValueError(
                "combine_format must be 'bf16', '32e4m3xe8m0', or "
                f"'32e5m2xe8m0'; got {self.combine_format!r}."
            )
        if self.combine_format != "bf16" and not self.grouped_token_back:
            raise ValueError(
                "a quantized combine_format requires grouped_token_back=True "
                "(the encoder lives in the grouped fc2 reduction)."
            )
        if self.grouped_token_back:
            if self.resolved_token_back_mode != "reuse_dispatch_warps":
                raise ValueError(
                    "grouped_token_back requires "
                    "token_back_mode='reuse_dispatch_warps', got "
                    f"{self.resolved_token_back_mode!r}."
                )
            if self.in_kernel_fc2_reduce:
                raise ValueError(
                    "grouped_token_back and in_kernel_fc2_reduce both "
                    "collapse the combine; enable only one."
                )
            if not self.apply_routing_weights_before_fc2:
                raise ValueError(
                    "grouped_token_back requires "
                    "apply_routing_weights_before_fc2=True "
                    "(the group pre-reduce is a plain sum)."
                )
        if self.enable_nccl_gin and (
            self.dedup_dispatch
            or self.grouped_token_back
            or self.combine_format != "bf16"
        ):
            raise ValueError(
                "the internode (NCCL GIN) path supports the plain bf16 combine "
                "only: dedup_dispatch, grouped_token_back and quantized "
                "combine formats are single-node features."
            )
        if self.in_kernel_fc2_reduce and not self.apply_routing_weights_before_fc2:
            # Kernel invariant: the Form B REDG path collapses topk before a
            # separate reducer could apply routing weights.
            raise ValueError(
                "in_kernel_fc2_reduce requires apply_routing_weights_before_fc2=True."
            )
        if self.deterministic and self.in_kernel_fc2_reduce:
            raise ValueError(
                "deterministic requires the separate TopkReduce: the in-kernel "
                "reduce adds the topk terms in arrival order."
            )
        if self.deterministic and (
            self.enable_nccl_gin or self.dedup_dispatch or self.grouped_token_back
        ):
            raise ValueError(
                "deterministic is single-node only and does not combine with "
                "dedup_dispatch / grouped_token_back."
            )
        if not self.force_static_sched:
            raise ValueError(
                "The Hopper FP8 v1 kernel only implements "
                "force_static_sched=True (dynamic CLC is future work)."
            )
        m, n, k = self.mma_tiler_mnk
        if self.use_2cta_instrs:
            raise ValueError(
                "The Hopper FP8 MegaMoE fork has no 2-CTA WGMMA path: "
                "use_2cta_instrs must be False; got "
                f"use_2cta_instrs={self.use_2cta_instrs}."
            )
        cm, cn, ck = self.cluster_shape_mnk
        if ck != 1 or (cm, cn) not in _SUPPORTED_CLUSTER_SHAPES_MN:
            raise ValueError(
                "Hopper FP8 cluster_shape_mnk (m, n) must be one of "
                f"{_SUPPORTED_CLUSTER_SHAPES_MN} with k == 1; got "
                f"cluster_shape_mnk={self.cluster_shape_mnk}."
            )
        if self.pingpong:
            # Ping-pong assigns one physical warpgroup per complete task
            # tile: one N=128 WGMMA fragment native, one M=128 fragment
            # swap-AB (kernel _setup ValueError otherwise).
            if self.swap_ab and m != 128:
                raise ValueError(
                    "swap-AB Hopper FP8 ping-pong requires mma_tiler M=128; "
                    f"got mma_tiler_mnk={self.mma_tiler_mnk}."
                )
            if not self.swap_ab and n != 128:
                raise ValueError(
                    "native Hopper FP8 ping-pong requires mma_tiler N=128; "
                    f"got mma_tiler_mnk={self.mma_tiler_mnk}."
                )
        scale_k = self._fc2_activation_scale_k
        if self.blockwise and ((m if self.swap_ab else n) // 2) % scale_k != 0:
            # The FC1 epilogue forms each FC2-activation scale block from the
            # channels of one task tile (tile N / 2 native, M / 2 swap-AB; a
            # ping-pong warpgroup owns a whole N=128 / M=128 tile).  At 1x128
            # that leaves N=256 native / M=256 swap-AB without ping-pong.
            raise ValueError(
                f"blockwise FP8 needs a multiple of {scale_k} output channels "
                "per task tile (mma_tiler N / 2 native, M / 2 swap-AB); got "
                f"mma_tiler_mnk={self.mma_tiler_mnk}, swap_ab={self.swap_ab}, "
                f"pingpong={self.pingpong}."
            )
        if self.swap_ab:
            hybrid = scale_k == 64
            n_choices = (
                _SWAPAB_HYBRID_TILE_N_CHOICES if hybrid else _SWAPAB_TILE_N_CHOICES
            )
            if m not in _SWAPAB_TILE_M_CHOICES or n not in n_choices:
                raise ValueError(
                    "swap-AB Hopper FP8 requires mma_tiler M in "
                    f"{_SWAPAB_TILE_M_CHOICES} and N in {n_choices}; "
                    f"got mma_tiler_mnk={self.mma_tiler_mnk}."
                )
            if hybrid and n in (72, 80) and m != 256:
                raise ValueError(
                    "swap-AB hybrid FP4 token tiles N72/N80 require M=256; "
                    f"got mma_tiler_mnk={self.mma_tiler_mnk}."
                )
        else:
            if m not in _NONSWAP_TILE_M_CHOICES or n not in _NONSWAP_TILE_N_CHOICES:
                raise ValueError(
                    "native (non-swap) Hopper FP8 requires mma_tiler M in "
                    f"{_NONSWAP_TILE_M_CHOICES} and N in {_NONSWAP_TILE_N_CHOICES}; "
                    f"got mma_tiler_mnk={self.mma_tiler_mnk}."
                )
        if self.blockwise and k != 128:
            raise ValueError(f"blockwise Hopper FP8 requires MMA tile K=128, got {k}.")
        if k % _FP8_DISPATCH_SCALE_ATOM_K != 0:
            raise ValueError(
                f"mma_tiler K ({k}) must be a multiple of the FP8 dispatch "
                f"scale atom K = {_FP8_DISPATCH_SCALE_ATOM_K}."
            )
        if self.load_balance_mode not in ("static", "atomic_counter"):
            raise ValueError(
                f"load_balance_mode must be 'static' or 'atomic_counter'; "
                f"got {self.load_balance_mode!r}."
            )
        if self.group_hint is not None and self.group_hint <= 0:
            raise ValueError(
                f"group_hint must be positive when set, got {self.group_hint}."
            )
        if self.tail_split_pairs:
            cm, cn = self.cluster_shape_mnk[0], self.cluster_shape_mnk[1]
            token_cluster, weight_cluster = (cn, cm) if self.swap_ab else (cm, cn)
            if token_cluster != 2 or weight_cluster != 1:
                raise ValueError(
                    "tail_split_pairs requires a token-side cluster of 2 and a "
                    "weight-side cluster of 1 (swap-AB cga (1, 2, 1) or non-swap "
                    f"cga (2, 1, 1)); got cluster_shape_mnk={self.cluster_shape_mnk} "
                    f"with swap_ab={self.swap_ab}."
                )
        if self.flag_batch < 1 or self.flag_batch > 32:
            raise ValueError(f"flag_batch must be in [1, 32], got {self.flag_batch}.")
        eb = self.epi_flag_batch
        if len(eb) != 2:
            raise ValueError(
                f"epi_flag_batch must be a (fc1, fc2) pair, got {self.epi_flag_batch}."
            )
        for leg, val in (("fc1", eb[0]), ("fc2", eb[1])):
            # The epilogue clamps into [1, 32] silently; validate instead so a
            # typo'd knob fails loudly.
            if val < 1 or val > 32:
                raise ValueError(
                    f"epi_flag_batch[{leg}] must be in [1, 32], got {val}."
                )
        if self.dispatch_pull_depth not in (1, 2, 4, 8):
            raise ValueError(
                f"dispatch_pull_depth must be 1, 2, 4 or 8; got {self.dispatch_pull_depth}."
            )
        if self.dispatch_pull_depth > 1 and (
            not self.deterministic
            or self.active_dispatch_warps != 1
            or self.dispatch_pull_batch != 1
            or self.dispatch_pull_rotate
            or self.dedup_dispatch
            or self.grouped_token_back
            or self.enable_nccl_gin
        ):
            raise ValueError(
                "dispatch_pull_depth > 1 needs deterministic=True, one active "
                "dispatch warp, no dispatch_pull_batch / dispatch_pull_rotate, "
                "no dedup_dispatch / grouped_token_back and the single-node path."
            )
        if self.dispatch_pull_retire_batch and (
            self.dispatch_pull_depth == 1 or self.flag_batch != 1
        ):
            raise ValueError(
                "dispatch_pull_retire_batch needs dispatch_pull_depth > 1 and flag_batch=1."
            )
        if self.fc1_weight_layout not in ("interleaved", "canonical_tma"):
            raise ValueError(
                "fc1_weight_layout must be 'interleaved' or 'canonical_tma'; "
                f"got {self.fc1_weight_layout!r}."
            )
        if self.rank_dedup not in ("off", "dispatch", "both"):
            raise ValueError(
                f"rank_dedup must be 'off', 'dispatch' or 'both'; got {self.rank_dedup!r}."
            )
        if self.rank_return_dtype not in ("bf16", "fp32"):
            raise ValueError(
                f"rank_return_dtype must be 'bf16' or 'fp32'; got {self.rank_return_dtype!r}."
            )
        if self.dedup_dispatch and self.rank_dedup not in ("off", "dispatch"):
            raise ValueError(
                "dedup_dispatch is rank_dedup='dispatch'; it does not combine "
                f"with rank_dedup={self.rank_dedup!r}."
            )
        if self.effective_rank_dedup != "off":
            if (
                self.in_kernel_fc2_reduce
                or self.kind != "fp8_e4m3"
                or self.enable_nccl_gin
                or self.grouped_token_back
                or self.combine_format != "bf16"
                or self.resolved_token_back_mode == "standalone_warps"
            ):
                raise ValueError(
                    "rank_dedup / dedup_dispatch need E4M3, the separate top-k "
                    "reduction, the single-node path, a BF16 combine, no "
                    "grouped_token_back and token-back in the epilogue or "
                    "dispatch warps."
                )
            if (
                self.rank_dedup == "both"
                and self.resolved_token_back_mode != "reuse_dispatch_warps"
            ):
                raise ValueError(
                    "rank_dedup='both' needs token_back_mode='reuse_dispatch_warps'."
                )
        elif self.whole_token_inference:
            raise ValueError("whole_token_inference needs rank_dedup='both'.")
        if not 0 < self.cluster_scale <= 1:
            raise ValueError(
                f"cluster_scale must be in (0, 1]; got {self.cluster_scale}."
            )
        validate_dispatch_pull(
            compact_pull_buffer=self.compact_pull_buffer,
            dispatch_pull_batch=self.dispatch_pull_batch,
            dispatch_pull_rotate=self.dispatch_pull_rotate,
            token_back_mode=self.resolved_token_back_mode,
            dedup_dispatch=self.dedup_dispatch,
            grouped_token_back=self.grouped_token_back,
            active_dispatch_warps=self.active_dispatch_warps,
        )

    @property
    def num_experts_per_rank(self) -> int:
        return self.num_total_experts // self.world_size

    @property
    def torch_ab_dtype(self) -> torch.dtype:
        return _KIND_TO_TORCH_DTYPE[self.kind]

    @property
    def fc1_out(self) -> int:
        return 2 * self.intermediate

    @property
    def blockwise(self) -> bool:
        return self.fp8_scale_mode == "blockwise"

    @property
    def effective_rank_dedup(self) -> str:
        """Kernel rank-dedup mode; ``dedup_dispatch`` is its "dispatch" alias."""
        if self.dedup_dispatch and self.rank_dedup == "off":
            return "dispatch"
        return self.rank_dedup

    @property
    def resolved_token_back_mode(self) -> str:
        """Explicit ``token_back_mode`` wins; else map the legacy bool."""
        if self.token_back_mode is not None:
            return self.token_back_mode
        return "reuse_dispatch_warps" if self.token_back_by_dispatch else "epi_warps"


@dataclasses.dataclass
class MegaMoEHopperFp8Inputs:
    """Per-rank tensors for one SM90 FP8 MegaMoE launch.

    Scale ABI (T=tokens, E=local experts, H=hidden, I=post-SwiGLU width;
    FC1 produces the gate+up width 2I) -- per kernel ``__call__`` docstring:

    ============================  ==============================  =========================
    tensor                        per_tensor                      blockwise
    ============================  ==============================  =========================
    activation_sf                 (T, round_up(ceil(H/32), 4))    (T, round_up(H/128, 4))
                                  E8M0, dispatched but unused     FP32; first H/128 cols
                                  by GEMM dequantization          feed FC1
    fc1_weight_sf                 (E, flat) swizzled E8M0         (E, 2I/128, H/128) FP32
                                  placeholder, unused             weight scales, used
    fc2_weight_sf                 (E, flat) swizzled E8M0         (E, H/128, I/128) FP32
                                  placeholder, unused             weight scales, used
    fc1_activation_dequant_scale  (1,) FP32, used by FC1          (1,) ones, unused
    fc1_weight_dequant_scale      (E,) FP32, used by FC1          (E,) ones, unused
    fc2_activation_dequant_scale  (1,) FP32, quantizes FC2 input  (1,) ones, unused
                                  and dequantizes FC2
    fc2_weight_dequant_scale      (E,) FP32, used by FC2          (E,) ones, unused
    ============================  ==============================  =========================
    """

    activation: torch.Tensor
    activation_sf: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    fc1_weight: torch.Tensor
    fc1_weight_sf: torch.Tensor
    fc1_activation_dequant_scale: torch.Tensor
    fc1_weight_dequant_scale: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_weight_sf: torch.Tensor
    fc2_activation_dequant_scale: torch.Tensor
    fc2_weight_dequant_scale: torch.Tensor
    # Single 2D (T, hidden) bf16 output; the kernel reduces top-k internally
    # (Form B REDG or the fused standalone TopkReduce tail).
    output_activation: torch.Tensor


class MegaMoEHopperFp8Frontend:
    """Lazy-compile host wrapper for ``Sm90MegaMoE(SwapAB)Fp8Kernel``."""

    def __init__(self, config: MegaMoEHopperFp8Config) -> None:
        self._config = config
        self._gate_up_clamp = config.gate_up_clamp
        self._mega_key: Optional[tuple] = None
        self._mega: Optional[_CompiledMega] = None
        # Internode: the session's NCCL GIN arena and the shared-workspace
        # slice carved from it (set by get_symm_buffer_for_hopper_fp8_mega_moe).
        self._gin_arena: Optional[Any] = None
        self._gin_shared_workspace: Optional[torch.Tensor] = None
        # Internode: the persistent local counters of the last released
        # compile (the arena's flags and NVLink phase keep counting across a
        # recompile, so the next local workspace must continue from them).
        self._gin_persistent_counters: dict = {}

    @property
    def config(self) -> MegaMoEHopperFp8Config:
        if self._gate_up_clamp == self._config.gate_up_clamp:
            return self._config
        return dataclasses.replace(self._config, gate_up_clamp=self._gate_up_clamp)

    def set_gate_up_clamp(self, clamp: Optional[float]) -> None:
        if self._gate_up_clamp == clamp:
            return
        ensure_not_capturing("set_gate_up_clamp (clamp change)")
        self._release_workspace()
        self._gate_up_clamp = clamp

    def apply_knobs(self, knobs: Optional[dict]) -> None:
        """Apply tuner knobs (see :mod:`.tuner`) to the session config.

        The dispatch-pull fields are tactic fields: a knob dict that omits
        them selects ``PULL_KNOB_DEFAULTS``, so a tactic never inherits the
        previous tactic's pull buffer, batch or rotation.

        Invalidates the compile cache when the effective config changes; the
        next ``run()``/``warmup()`` recompiles.  Used by :mod:`.autotune`.
        """
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.tuner import with_knobs

        if knobs is not None:
            knobs = {**PULL_KNOB_DEFAULTS, **knobs}
        new_config = with_knobs(self.config, knobs)
        if new_config == self._config:
            return
        ensure_not_capturing("apply_knobs (config change)")
        self._release_workspace()
        self._config = new_config

    def release(self) -> None:
        self._release_workspace()

    def warmup(
        self,
        inputs: MegaMoEHopperFp8Inputs,
        *,
        num_tokens: Optional[int] = None,
    ) -> None:
        self.prepare_launch(inputs, num_tokens=num_tokens)

    def prepare_launch(
        self,
        inputs: MegaMoEHopperFp8Inputs,
        *,
        num_tokens: Optional[int] = None,
        validated: Optional[tuple[MegaMoEHopperFp8Inputs, tuple]] = None,
    ) -> None:
        """Compile and cache complete launch arguments without launching."""

        if validated is None:
            validated = self.validate_launch(inputs, num_tokens=num_tokens)
        if validated is None:
            return None
        launch_inputs, key = validated
        mega = self._ensure_mega_compiled(inputs)
        if mega.launch_key == key:
            return None
        self._cache_launch(mega, launch_inputs, key)

    def _cache_launch(
        self,
        mega: _CompiledMega,
        launch_inputs: MegaMoEHopperFp8Inputs,
        key: tuple,
    ) -> None:
        # The executor args are built from launch_kwargs, so they go stale
        # together: drop them whenever the kwargs are rebuilt.
        mega.launch_kwargs = self._build_mega_runtime_kwargs(launch_inputs, mega)
        mega.launch_key = key
        mega.launch_output = launch_inputs.output_activation
        mega.launch_exe = None

    def validate_launch(
        self,
        inputs: MegaMoEHopperFp8Inputs,
        *,
        num_tokens: Optional[int] = None,
    ) -> Optional[tuple[MegaMoEHopperFp8Inputs, tuple]]:
        """Validate fixed inputs and build their resource-free launch key."""

        launch_inputs = self._prepare_launch_inputs(inputs, num_tokens=num_tokens)
        if launch_inputs is None:
            return None
        resolved = self._resolve_num_tokens(inputs, num_tokens)
        return launch_inputs, self._launch_cache_key(inputs, resolved)

    def run(
        self,
        inputs: MegaMoEHopperFp8Inputs,
        *,
        num_tokens: Optional[int] = None,
        sync: bool = True,
        reset_counters: bool = False,
    ) -> Optional[torch.Tensor]:
        """Launch SM90 FP8 MegaMoE and return the 2D ``(T, hidden)`` bf16 output.

        The kernel reduces the top-k combine internally (Form B REDG under
        ``in_kernel_fc2_reduce``, otherwise the fused standalone TopkReduce
        tail inside ``__call__``), so the result is always the reduced
        ``output_activation``.

        ``reset_counters=False`` (default): workspaces are allocated zeroed and
        the kernel tail-cleans its own counters/flags after every launch (the
        kernel-team drivers never host-reset), so no per-launch reset is
        needed.  Pass ``True`` only to recover after an aborted / interrupted
        launch left the workspaces dirty.

        Steady state (same session buffers, same token count, same stream) is
        a validated-once fast path: validation and cute-tensor construction
        run only when the launch cache misses.
        """
        resolved = self._resolve_num_tokens(inputs, num_tokens)
        if resolved == 0:
            return None
        key = self._launch_cache_key(inputs, resolved)
        mega = self._mega
        if mega is None or mega.compiled is None or mega.launch_key != key:
            # Slow path: full validation + (re)compile + launch-kwargs build.
            # Any config change (set_gate_up_clamp) nulls self._mega, so a
            # live cache entry always matches the config.
            launch_inputs = self._prepare_launch_inputs(inputs, num_tokens=num_tokens)
            if launch_inputs is None:
                return None
            mega = self._ensure_mega_compiled(inputs)
            self._cache_launch(mega, launch_inputs, key)
        if reset_counters:
            reset_compiled_mega_workspaces(mega)
        if self.config.in_kernel_fc2_reduce:
            # ikr accumulate-from-zero contract: output_activation is the
            # cross-rank REDG atomic-add target, so it must be zeroed before
            # every launch.  Zero the full raw buffer so stale rows beyond a
            # partial num_tokens can't leak from an earlier, larger launch.
            inputs.output_activation.zero_()
        if mega.launch_exe is None:
            mega.launch_exe = mega.compiled.generate_execution_args(
                **mega.launch_kwargs
            )
        mega.compiled.run_compiled_program(mega.launch_exe[0])
        # Zero-break capture gate: a device synchronize would abort stream
        # capture, so skip it there (the graph replays under stream semantics).
        if sync and not torch.cuda.is_current_stream_capturing():
            torch.cuda.synchronize()
        return mega.launch_output

    def make_launch_thunk(
        self,
        inputs: MegaMoEHopperFp8Inputs,
        *,
        num_tokens: Optional[int] = None,
    ) -> Callable[[], None]:
        """Zero-arg launcher with args prebuilt (compiles if needed).

        Steady-state fast path for timing loops and tuners: no per-call Python
        arg rebuild, no workspace reset (the kernel tail-cleans its own
        counters/flags), no sync.  Output lands in
        ``inputs.output_activation``.  Invalid after the compile cache is
        invalidated (clamp change) or the buffers are freed.

        With ``in_kernel_fc2_reduce`` the thunk is two stream-ordered nodes --
        ``output_activation.zero_()`` then the kernel launch (accumulate-from-
        zero contract of the REDG target); both are CUDA-graph capturable.
        """
        launch_inputs = self._prepare_launch_inputs(inputs, num_tokens=num_tokens)
        if launch_inputs is None:
            return lambda: None
        mega = self._ensure_mega_compiled(inputs)
        runtime_kwargs = self._build_mega_runtime_kwargs(launch_inputs, mega)
        compiled = mega.compiled
        # The thunk holds the adapted args, which own what exe_args points at.
        exe_args, adapted_args = compiled.generate_execution_args(**runtime_kwargs)

        if self.config.in_kernel_fc2_reduce:
            output_activation = inputs.output_activation

            def thunk() -> None:
                output_activation.zero_()
                compiled.run_compiled_program(exe_args)

        else:

            def thunk() -> None:
                compiled.run_compiled_program(exe_args)

        thunk.adapted_args = adapted_args  # type: ignore[attr-defined]
        thunk.runtime_kwargs = runtime_kwargs  # type: ignore[attr-defined]

        return thunk

    @staticmethod
    def _launch_cache_key(inputs: MegaMoEHopperFp8Inputs, num_tokens: int) -> tuple:
        # Keyed on the RAW (pre-slice) input pointers + the resolved token
        # count: _slice_inputs slices from row 0, so the sliced views keep
        # these data_ptrs and the count captures the shape.
        t = inputs
        return (
            t.activation.data_ptr(),
            t.activation_sf.data_ptr(),
            t.topk_idx.data_ptr(),
            t.topk_weights.data_ptr(),
            t.fc1_weight.data_ptr(),
            t.fc1_weight_sf.data_ptr(),
            t.fc1_activation_dequant_scale.data_ptr(),
            t.fc1_weight_dequant_scale.data_ptr(),
            t.fc2_weight.data_ptr(),
            t.fc2_weight_sf.data_ptr(),
            t.fc2_activation_dequant_scale.data_ptr(),
            t.fc2_weight_dequant_scale.data_ptr(),
            t.output_activation.data_ptr(),
            t.output_activation.shape[0],
            num_tokens,
            _current_stream_handle(t.activation.device.index),
        )

    def _mega_compile_key(self) -> tuple:
        c = self.config
        # This key describes the fully resolved constructor request after
        # cache/heuristic/explicit-knob selection. The original selector
        # (for example ``knobs=None`` versus an equivalent explicit dict) is
        # intentionally not codegen identity. Vendor-internal self-gating may
        # still make two distinct requests compile equivalently; retaining the
        # requested values here safely avoids false cache hits.
        return (
            FUSED_COMM_OPTIMIZATION_VERSION,
            c.kind,
            c.fp8_scale_mode,
            c.fp8_accum_mode,
            c.swap_ab,
            c.pingpong,
            c.world_size,
            c.rank,
            c.num_tokens_per_rank,
            c.num_topk,
            c.num_total_experts,
            c.hidden,
            c.intermediate,
            c.mma_tiler_mnk,
            c.cluster_shape_mnk,
            c.use_2cta_instrs,
            c.load_balance_mode,
            c.group_hint,
            c.adaptive_grouping,
            c.force_static_sched,
            c.clc_bundle_size,
            c.num_sched_stages,
            c.flag_batch,
            c.epi_flag_batch,
            c.in_kernel_fc2_reduce,
            c.resolved_token_back_mode,
            c.tail_split_pairs,
            c.apply_routing_weights_before_fc2,
            c.dedup_dispatch,
            c.grouped_token_back,
            c.combine_format,
            c.rank_dedup,
            c.rank_return_dtype,
            c.rank_combine_min_copies,
            c.rank_ragged_stripe_rows,
            c.whole_token_inference,
            c.balanced_rank_routes,
            c.fc1_weight_layout,
            c.active_dispatch_warps,
            c.compact_pull_buffer,
            c.dispatch_pull_batch,
            c.dispatch_pull_rotate,
            c.dispatch_pull_depth,
            c.dispatch_pull_aux_tma,
            c.dispatch_pull_retire_batch,
            c.cluster_scale,
            c.fc1_store_offload,
            c.fc1_early_done_publish,
            c.fold_producer_warps,
            c.generate_c,
            self._gate_up_clamp,
            c.enable_iket,
            c.ranks_per_node,
            c.enable_nccl_gin,
            c.deterministic,
            c.dispatch_mode,
            c.push_compact_activation,
            c.push_data_pushers,
            c.push_sf_pushers,
            c.push_sm_reserve,
            c.push_use_pdl,
        )

    @staticmethod
    def _assert_mirrored_constants() -> None:
        """Fail loudly if a kernel drop moved the mirrored ABI constants."""
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.common.megamoe_constants import (
            Fp8BlockScaleK,
            Fp8DispatchScaleAtomK,
            Fp8E8M0SfVecSize,
            Fp8Fc2ActivationScaleK,
            Fp8WeightScaleBlockK,
            Fp8WeightScaleBlockN,
        )

        mirrored = (
            ("Fp8E8M0SfVecSize", Fp8E8M0SfVecSize, _FP8_E8M0_SF_VEC_SIZE),
            ("Fp8BlockScaleK", Fp8BlockScaleK, _FP8_BLOCK_SCALE_K),
            (
                "Fp8Fc2ActivationScaleK",
                Fp8Fc2ActivationScaleK,
                _FP8_FC2_ACTIVATION_SCALE_K,
            ),
            ("Fp8WeightScaleBlockN", Fp8WeightScaleBlockN, _FP8_WEIGHT_SCALE_BLOCK_N),
            ("Fp8WeightScaleBlockK", Fp8WeightScaleBlockK, _FP8_WEIGHT_SCALE_BLOCK_K),
            (
                "Fp8DispatchScaleAtomK",
                Fp8DispatchScaleAtomK,
                _FP8_DISPATCH_SCALE_ATOM_K,
            ),
        )
        for name, source_val, mirror_val in mirrored:
            if source_val != mirror_val:
                raise RuntimeError(
                    f"kernel drop changed common.megamoe_constants.{name} "
                    f"({source_val} != mirrored {mirror_val}); update the "
                    "mirrors in shim/hopper_fp8.py and re-audit staging-buffer "
                    "shapes."
                )

    def _build_kernel(self, *, max_active_clusters: Optional[int] = None):
        """Instantiate the mega kernel object for the current config.

        Returns ``(kernel, max_active_clusters)``; no compile, no allocation
        (the internode arena sizes the shared workspace from it).
        """
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.common.megamoe_constants import (
            Fp8E8M0SfVecSize,
            SfPaddingBlock,
        )
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.megamoe_kernel_fp8 import (
            Sm90MegaMoEFp8Kernel,
            Sm90MegaMoESwapABFp8Kernel,
        )

        self._assert_mirrored_constants()

        c = self.config
        # static_expert_shape binds (experts, intermediate_gateup, hidden) at
        # codegen time and is REQUIRED by the FP8 mega kernel.
        static_expert_shape = (
            c.num_experts_per_rank,
            c.fc1_out,
            c.hidden,
        )

        cluster_size = c.cluster_shape_mnk[0] * c.cluster_shape_mnk[1]
        # Driver recipe: occupancy-aware count from the DSL, scoped to the
        # current stream so Green Context SM partitions are respected.
        if max_active_clusters is None:
            from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.comm import (
                get_stream_max_active_clusters,
            )

            max_active_clusters = get_stream_max_active_clusters(cluster_size)

        # Keep the dispatch pool and scheduler on the physical token tile: M
        # for the native layout and N after swapping A/B (driver recipe).  A
        # non-power-of-two tile must not write through the end of an expert
        # segment, and fc1_c consumers (weight-gradient GEMMs) also keep
        # 128-aligned expert segments.
        token_tile = c.mma_tiler_mnk[1] if c.swap_ab else c.mma_tiler_mnk[0]
        token_padding_block = math.lcm(128, token_tile) if c.generate_c else token_tile

        if c.dispatch_mode == "push":
            from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.hopper.workload import (
                validate_hopper_dispatch_mode,
                wave_aligned_swapab_group_hint,
            )
            from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.push_megamoe_kernel_fp8 import (
                Sm90MegaMoESwapABFp8PushKernel,
            )

            validate_hopper_dispatch_mode(
                "push", generate_c=c.generate_c, deterministic=c.deterministic
            )
            if not c.swap_ab or c.enable_nccl_gin:
                raise ValueError(
                    "dispatch_mode='push' requires intranode swap_ab inference."
                )
            eff_clusters = max(1, int(max_active_clusters * c.cluster_scale))
            if c.push_sm_reserve in ("all", "resident"):
                eff_sf_pushers = (
                    c.push_sf_pushers if c.fp8_scale_mode == "blockwise" else 0
                )
                comm_ctas = (
                    (c.world_size + 1 + eff_sf_pushers + c.push_data_pushers)
                    if c.push_sm_reserve == "all"
                    else (1 + eff_sf_pushers + c.push_data_pushers)
                )
                avail_sms = max(
                    cluster_size, max_active_clusters * cluster_size - comm_ctas
                )
                eff_clusters = min(eff_clusters, avail_sms // cluster_size)
            if c.group_hint is not None:
                group_hint = c.group_hint
            else:
                routed_per_rank = c.num_tokens_per_rank * c.num_topk
                group_hint = wave_aligned_swapab_group_hint(
                    max_active_clusters=eff_clusters,
                    intermediate_gateup=c.fc1_out,
                    tile_m=c.mma_tiler_mnk[0],
                    token_tile=c.mma_tiler_mnk[1],
                    cluster_m=c.cluster_shape_mnk[0],
                    experts_per_rank=c.num_experts_per_rank,
                    mean_tokens_per_expert=routed_per_rank / c.num_experts_per_rank,
                    routed_tokens_per_rank=routed_per_rank,
                )
            kernel = Sm90MegaMoESwapABFp8PushKernel(
                mma_tiler_mnk=c.mma_tiler_mnk,
                cluster_shape_mnk=c.cluster_shape_mnk,
                use_2cta_instrs=c.use_2cta_instrs,
                group_hint=group_hint,
                adaptive_grouping=c.adaptive_grouping,
                token_padding_block=token_padding_block,
                sf_padding_block=math.lcm(SfPaddingBlock, token_tile),
                static_expert_shape=static_expert_shape,
                ab_dtype=_kind_to_cutlass_dtype(c.kind),
                fp8_scale_mode=c.fp8_scale_mode,
                fp8_accum_mode=c.fp8_accum_mode,
                world_size=c.world_size,
                local_rank=c.rank,
                num_topk=c.num_topk,
                max_tokens_per_rank=c.num_tokens_per_rank,
                hidden=c.hidden,
                fc2_in_kernel_topk_reduce=c.in_kernel_fc2_reduce,
                apply_topk_in_fc1=c.apply_routing_weights_before_fc2,
                epi_flag_batch=c.epi_flag_batch,
                gate_up_clamp=self._gate_up_clamp,
                sf_pusher_cta_count=c.push_sf_pushers,
                data_pusher_cta_count=c.push_data_pushers,
                compact_activation=c.push_compact_activation,
                use_pdl=c.push_use_pdl,
                load_balance_mode=c.load_balance_mode,
            )
            kernel.set_fc1_weight_layout(c.fc1_weight_layout)
            return kernel, eff_clusters

        eff_clusters = max(1, int(max_active_clusters * c.cluster_scale))
        internode = c.enable_nccl_gin or (
            c.ranks_per_node is not None and c.ranks_per_node < c.world_size
        )
        group_hint = c.group_hint
        if (
            group_hint is None
            and c.swap_ab
            and not internode
            and not c.generate_c
            and not c.deterministic
            and c.fp8_scale_mode in ("blockwise", "per_tensor")
        ):
            from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.hopper.workload import (
                wave_aligned_swapab_group_hint,
            )

            routed_per_rank = c.num_tokens_per_rank * c.num_topk
            group_hint = wave_aligned_swapab_group_hint(
                max_active_clusters=eff_clusters,
                intermediate_gateup=c.fc1_out,
                tile_m=c.mma_tiler_mnk[0],
                token_tile=c.mma_tiler_mnk[1],
                cluster_m=c.cluster_shape_mnk[0],
                experts_per_rank=c.num_experts_per_rank,
                mean_tokens_per_expert=routed_per_rank / c.num_experts_per_rank,
                routed_tokens_per_rank=routed_per_rank,
            )
        elif group_hint is None:
            group_hint = max_active_clusters

        kernel_cls = Sm90MegaMoESwapABFp8Kernel if c.swap_ab else Sm90MegaMoEFp8Kernel
        kernel = kernel_cls(
            mma_tiler_mnk=c.mma_tiler_mnk,
            cluster_shape_mnk=c.cluster_shape_mnk,
            use_2cta_instrs=c.use_2cta_instrs,
            group_hint=group_hint,
            adaptive_grouping=c.adaptive_grouping,
            token_padding_block=token_padding_block,
            # The activation-SF TMA addresses token tile t of an expert as
            # (expert SF base + t * N) // N: keep each expert's SF base on the
            # token tile and the 128-row scale boundary.
            sf_padding_block=math.lcm(SfPaddingBlock, token_tile),
            load_balance_mode=c.load_balance_mode,
            static_expert_shape=static_expert_shape,
            force_static_sched=c.force_static_sched,
            clc_bundle_size=c.clc_bundle_size,
            num_sched_stages=c.num_sched_stages,
            ab_dtype=_kind_to_cutlass_dtype(c.kind),
            sf_vec_size=Fp8E8M0SfVecSize,
            fp8_scale_mode=c.fp8_scale_mode,
            fc2_activation_scale_k=_FP8_FC2_ACTIVATION_SCALE_K,
            fp8_accum_mode=c.fp8_accum_mode,
            pingpong=c.pingpong,
            world_size=c.world_size,
            local_rank=c.rank,
            num_topk=c.num_topk,
            max_tokens_per_rank=c.num_tokens_per_rank,
            hidden=c.hidden,
            fc2_in_kernel_topk_reduce=c.in_kernel_fc2_reduce,
            apply_topk_in_fc1=c.apply_routing_weights_before_fc2,
            token_back_mode=c.resolved_token_back_mode,
            epi_flag_batch=c.epi_flag_batch,
            flag_batch=c.flag_batch,
            gate_up_clamp=self._gate_up_clamp,
            grouped_token_back=c.grouped_token_back,
            combine_format=c.combine_format,
            rank_dedup=c.effective_rank_dedup,
            rank_return_dtype=c.rank_return_dtype,
            balanced_rank_routes=c.balanced_rank_routes,
            rank_combine_min_copies=c.rank_combine_min_copies,
            rank_ragged_stripe_rows=c.rank_ragged_stripe_rows,
            whole_token_inference=c.whole_token_inference,
            active_dispatch_warps=c.active_dispatch_warps,
            compact_pull_buffer=c.compact_pull_buffer,
            fc1_store_offload=c.fc1_store_offload,
            fc1_early_done_publish=c.fc1_early_done_publish,
            fold_producer_warps=c.fold_producer_warps,
            generate_c=c.generate_c,
            tail_split_pairs=c.tail_split_pairs,
            ranks_per_node=c.ranks_per_node,
            enable_nccl_gin=c.enable_nccl_gin,
            deterministic=c.deterministic,
            dispatch_pull_rows=c.dispatch_pull_batch,
            dispatch_pull_rotate=c.dispatch_pull_rotate,
            dispatch_pull_depth=c.dispatch_pull_depth,
            dispatch_pull_aux_tma=c.dispatch_pull_aux_tma,
            dispatch_pull_batch=c.dispatch_pull_retire_batch,
        )
        kernel.set_fc1_weight_layout(c.fc1_weight_layout)

        return kernel, max_active_clusters

    def _ensure_mega_compiled(self, inputs: MegaMoEHopperFp8Inputs) -> _CompiledMega:
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.comm import (
            get_stream_max_active_clusters,
        )

        c = self.config
        cluster_size = c.cluster_shape_mnk[0] * c.cluster_shape_mnk[1]
        stream_max_clusters = get_stream_max_active_clusters(cluster_size)
        key = (
            *self._mega_compile_key(),
            ("stream_max_active_clusters", stream_max_clusters),
        )
        if self._mega is not None and self._mega_key == key:
            return self._mega

        ensure_not_capturing("cute.compile + symmetric-heap allocation")
        self._release_workspace()

        import cutlass.cute as cute

        kernel, max_active_clusters = self._build_kernel(
            max_active_clusters=stream_max_clusters
        )

        local_ws_bytes, shared_ws_bytes = kernel.get_workspace_sizes()
        local_workspace = torch.zeros(
            (local_ws_bytes,),
            dtype=torch.uint8,
            device="cuda",
        )
        if c.enable_nccl_gin and self._gin_persistent_counters:
            # A recompile on the same arena: continue the launch / phase
            # counts its never-reset flags and the NVLink phase expect.
            restore_persistent_local_counters(
                kernel, local_workspace, self._gin_persistent_counters
            )
        if c.enable_nccl_gin:
            # Internode: the shared workspace is a slice of the session's
            # registered NCCL arena (pre-sized at symm-buffer creation; the
            # shared regions do not depend on the launch geometry).
            arena = self._gin_arena
            shared_workspace = self._gin_shared_workspace
            if arena is None or shared_workspace is None:
                raise RuntimeError(
                    "enable_nccl_gin sessions must be created with "
                    "get_symm_buffer_for_hopper_fp8_mega_moe(enable_nccl_gin=True)."
                )
            if shared_workspace.numel() < shared_ws_bytes:
                raise RuntimeError(
                    f"GIN arena shared workspace too small: {shared_workspace.numel()} "
                    f"< {shared_ws_bytes} bytes."
                )
        else:
            shared_workspace = sym_zeros((shared_ws_bytes,), torch.uint8)
        # Publish ownership immediately after the collective allocation. If
        # peer-offset discovery or compilation fails on one rank, the shared
        # autotuner can still release this tensor in all-rank order.
        mega = _CompiledMega(
            compiled=None,
            kernel=kernel,
            local_workspace=local_workspace,
            shared_workspace=shared_workspace,
            symmetric_base=0,
            peer_offsets_list=(),
        )
        self._mega = mega
        self._mega_key = None
        if c.enable_nccl_gin:
            symmetric_base = arena.base
            peer_offsets_list = arena.peer_offsets
        else:
            symmetric_base, peer_offsets_list = _compute_peer_offsets(
                shared_workspace,
                c.world_size,
            )

        mega.symmetric_base = symmetric_base
        mega.peer_offsets_list = tuple(peer_offsets_list)
        if c.generate_c:
            # Expert-major pool rows (kernel.pool_token_capacity already counts
            # the 128-row padding per local expert); zeroed so pad rows stay 0.
            mega.fc1_c = torch.zeros(
                (kernel.pool_token_capacity, c.fc1_out),
                dtype=torch.bfloat16,
                device="cuda",
            )
        compile_kwargs = self._build_mega_runtime_kwargs(inputs, mega)
        # cluster_scale launches a fraction of the occupancy-limited grid; the
        # default group_hint above keeps the full count (provider runner).
        # Push kernels already applied cluster_scale and SM reservation inside
        # _build_kernel().
        compile_kwargs["max_active_clusters"] = (
            max_active_clusters
            if c.dispatch_mode == "push"
            else max(1, int(max_active_clusters * self.config.cluster_scale))
        )
        if c.enable_iket:
            compile_kwargs["options"] = "iket"

        mega.compiled = cute.compile(kernel, **compile_kwargs)
        self._mega_key = key
        return mega

    @property
    def fc1_c(self) -> Optional[torch.Tensor]:
        """generate_c output: raw pre-SwiGLU fc1 gate+up of the last launch.

        ``(pool_rows, 2 * intermediate)`` BF16 in the kernel's gate/up-
        interleaved column order.  Rows are this rank's expert-major dispatch
        pool: local expert ``e`` owns rows ``[off[e], off[e] + count[e])`` with
        ``off[e] = sum(round_up(count[i], 128) for i < e)`` (``count`` = tokens
        routed to the expert from all ranks); pad rows stay zero.  Row order
        inside a segment is the dispatch arrival order.  None unless
        ``config.generate_c``; valid until the next launch.
        """
        return None if self._mega is None else self._mega.fc1_c

    def _invalidate_compile_cache(self) -> None:
        self._mega_key = None
        self._mega = None

    def _release_workspace(self) -> None:
        if self._mega is not None:
            ensure_not_capturing("workspace release (symmetric-heap free)")
            # Internode: the shared workspace belongs to the GIN arena.
            if not self._config.enable_nccl_gin:
                free_sym_tensor(self._mega.shared_workspace)
            else:
                # The arena outlives this compile: keep the counters its flags
                # are compared against for the next local workspace.
                self._gin_persistent_counters = save_persistent_local_counters(
                    self._mega
                )
        # The cache entry dies with the workspace: if a recompile fails after
        # the free, a stale (_mega, _mega_key) hit would launch against freed
        # symmetric memory.
        self._invalidate_compile_cache()

    @staticmethod
    def _resolve_num_tokens(
        inputs: MegaMoEHopperFp8Inputs,
        num_tokens: Optional[int],
    ) -> int:
        buf_tokens = inputs.activation.shape[0]
        if num_tokens is None:
            return buf_tokens
        if num_tokens < 0 or num_tokens > buf_tokens:
            raise ValueError(
                f"num_tokens must be in [0, {buf_tokens}], got {num_tokens}."
            )
        return num_tokens

    def _prepare_launch_inputs(
        self,
        inputs: MegaMoEHopperFp8Inputs,
        *,
        num_tokens: Optional[int],
    ) -> Optional[MegaMoEHopperFp8Inputs]:
        resolved = self._resolve_num_tokens(inputs, num_tokens)
        if resolved == 0:
            return None
        self._validate_inputs(inputs, num_tokens=resolved)
        buf_tokens = inputs.activation.shape[0]
        if not self.config.in_kernel_fc2_reduce and resolved < buf_tokens:
            raise ValueError(
                "Partial num_tokens is not supported when in_kernel_fc2_reduce=False "
                f"(kernel compiles for the full buffer of {buf_tokens} tokens). "
                f"Got num_tokens={resolved}."
            )
        if resolved == buf_tokens:
            return inputs
        return self._slice_inputs(inputs, resolved)

    @staticmethod
    def _slice_inputs(
        inputs: MegaMoEHopperFp8Inputs,
        num_tokens: int,
    ) -> MegaMoEHopperFp8Inputs:
        tok = slice(None, num_tokens)
        return MegaMoEHopperFp8Inputs(
            activation=inputs.activation[tok],
            activation_sf=inputs.activation_sf[tok],
            topk_idx=inputs.topk_idx[tok],
            topk_weights=inputs.topk_weights[tok],
            fc1_weight=inputs.fc1_weight,
            fc1_weight_sf=inputs.fc1_weight_sf,
            fc1_activation_dequant_scale=inputs.fc1_activation_dequant_scale,
            fc1_weight_dequant_scale=inputs.fc1_weight_dequant_scale,
            fc2_weight=inputs.fc2_weight,
            fc2_weight_sf=inputs.fc2_weight_sf,
            fc2_activation_dequant_scale=inputs.fc2_activation_dequant_scale,
            fc2_weight_dequant_scale=inputs.fc2_weight_dequant_scale,
            output_activation=inputs.output_activation[tok],
        )

    def _validate_inputs(
        self,
        inputs: MegaMoEHopperFp8Inputs,
        *,
        num_tokens: int,
    ) -> None:
        c = self.config
        ab_dtype = c.torch_ab_dtype
        buf_tokens = inputs.activation.shape[0]
        if num_tokens > buf_tokens:
            raise ValueError(
                f"num_tokens ({num_tokens}) exceeds activation buffer size "
                f"({buf_tokens})."
            )
        if num_tokens > c.num_tokens_per_rank:
            raise ValueError(
                f"num_tokens ({num_tokens}) exceeds config.num_tokens_per_rank "
                f"({c.num_tokens_per_rank})."
            )

        e = c.num_experts_per_rank

        current_device = torch.cuda.current_device()

        def _require_cuda(name: str, tensor: torch.Tensor) -> None:
            if not tensor.is_cuda:
                raise ValueError(f"{name} must be a CUDA tensor.")
            # Workspace and stream are bound to the current device; a tensor
            # from another GPU would launch with an invalid pointer.
            if tensor.device.index != current_device:
                raise ValueError(
                    f"{name} must be on the current CUDA device "
                    f"(cuda:{current_device}), got {tensor.device}."
                )

        _require_cuda("activation", inputs.activation)
        if inputs.activation.ndim != 2 or inputs.activation.shape[0] != buf_tokens:
            raise ValueError(
                f"activation must be 2-D with leading dim {buf_tokens}, "
                f"got {tuple(inputs.activation.shape)}."
            )
        if inputs.activation.shape[-1] != c.hidden:
            raise ValueError(
                f"activation last dim must equal config.hidden ({c.hidden}), "
                f"got shape {tuple(inputs.activation.shape)}."
            )
        if inputs.activation.dtype != ab_dtype:
            raise ValueError(
                f"activation must have dtype {ab_dtype}, got {inputs.activation.dtype}."
            )

        token_tensors = (
            ("activation_sf", inputs.activation_sf),
            ("topk_idx", inputs.topk_idx),
            ("topk_weights", inputs.topk_weights),
        )
        for name, tensor in token_tensors:
            _require_cuda(name, tensor)
            if tensor.shape[0] != buf_tokens:
                raise ValueError(
                    f"{name}.shape[0] ({tensor.shape[0]}) must match "
                    f"activation.shape[0] ({buf_tokens})."
                )

        _require_cuda("output_activation", inputs.output_activation)
        out_shape = tuple(inputs.output_activation.shape)
        allow_partial_output = (
            not c.in_kernel_fc2_reduce
            and not c.enable_nccl_gin
            and c.effective_rank_dedup == "off"
            and not c.whole_token_inference
        )
        if (
            allow_partial_output
            and len(out_shape) == 2
            and 0 < out_shape[0] <= buf_tokens
        ):
            # Direct output: the standalone TopkReduce grid follows
            # output_activation.shape[0], so a partial-batch caller buffer is valid.
            out_shape = (buf_tokens, out_shape[1])
        if out_shape != (buf_tokens, c.hidden):
            raise ValueError(
                "output_activation must have shape "
                f"({buf_tokens}, {c.hidden}), "
                f"got {tuple(inputs.output_activation.shape)}."
            )
        if inputs.output_activation.dtype != torch.bfloat16:
            raise ValueError(
                "output_activation must be bfloat16, got "
                f"{inputs.output_activation.dtype}."
            )
        if inputs.topk_idx.shape != (buf_tokens, c.num_topk):
            raise ValueError(
                f"topk_idx must have shape ({buf_tokens}, {c.num_topk}), "
                f"got {tuple(inputs.topk_idx.shape)}."
            )
        if inputs.topk_idx.dtype != torch.int64:
            raise ValueError(f"topk_idx must be int64, got {inputs.topk_idx.dtype}.")
        if inputs.topk_weights.shape != (buf_tokens, c.num_topk):
            raise ValueError(
                f"topk_weights must have shape ({buf_tokens}, {c.num_topk}), "
                f"got {tuple(inputs.topk_weights.shape)}."
            )
        if inputs.topk_weights.dtype != torch.float32:
            raise ValueError(
                f"topk_weights must be float32, got {inputs.topk_weights.dtype}."
            )

        if c.blockwise:
            sf_cols = c.hidden // _FP8_BLOCK_SCALE_K
            if inputs.activation_sf.dtype != torch.float32:
                raise ValueError(
                    "blockwise activation_sf must be float32, "
                    f"got {inputs.activation_sf.dtype}."
                )
        else:
            sf_cols = _ceil_div(c.hidden, _FP8_E8M0_SF_VEC_SIZE)
            if inputs.activation_sf.dtype != _E8M0_SCALE_DTYPE:
                raise ValueError(
                    f"per-tensor activation_sf must have dtype {_E8M0_SCALE_DTYPE}, "
                    f"got {inputs.activation_sf.dtype}."
                )
        # Both modes pad the K_sf storage axis to a multiple of 4 words:
        # per-tensor packs 4 E8M0 SFs per uint32 dispatch LDG.32 wire word,
        # blockwise needs a 16-byte FP32 row stride for TMA (the kernel reads
        # round_up(cols, 4) words per token either way).
        if inputs.activation_sf.shape[-1] % 4 != 0:
            raise ValueError(
                f"activation_sf.shape[-1] ({inputs.activation_sf.shape[-1]}) "
                "must be a multiple of 4."
            )
        if inputs.activation_sf.shape[-1] < sf_cols:
            raise ValueError(
                f"activation_sf.shape[-1] ({inputs.activation_sf.shape[-1]}) "
                f"must be >= {sf_cols} (hidden={c.hidden}, "
                f"fp8_scale_mode={c.fp8_scale_mode!r})."
            )

        weight_checks: Tuple[Tuple[str, torch.Tensor, Tuple[int, ...]], ...] = (
            ("fc1_weight", inputs.fc1_weight, (e, c.hidden, c.fc1_out)),
            ("fc2_weight", inputs.fc2_weight, (e, c.intermediate, c.hidden)),
        )
        for name, tensor, shape in weight_checks:
            _require_cuda(name, tensor)
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"{name} must have shape {shape}, got {tuple(tensor.shape)}."
                )
            if tensor.dtype != ab_dtype:
                raise ValueError(
                    f"{name} must have dtype {ab_dtype}, got {tensor.dtype}."
                )
            # GEMM K must be the stride-1 axis (dim 1 for both legs after the
            # driver's permute).  A plain .contiguous() tensor would silently
            # compute garbage, so reject it here instead of in the kernel.
            if tensor.stride(1) != 1:
                raise ValueError(
                    f"{name} must be K-major (stride-1 along dim 1; got "
                    f"strides {tuple(tensor.stride())}). Permute the logical "
                    "row-major weight instead of calling .contiguous()."
                )

        if c.blockwise:
            wn = _FP8_WEIGHT_SCALE_BLOCK_N
            wk = _FP8_WEIGHT_SCALE_BLOCK_K
            weight_sf_checks = (
                (
                    "fc1_weight_sf",
                    inputs.fc1_weight_sf,
                    (e, c.fc1_out // wn, c.hidden // wk),
                ),
                (
                    "fc2_weight_sf",
                    inputs.fc2_weight_sf,
                    (e, c.hidden // wn, c.intermediate // wk),
                ),
            )
            for name, tensor, shape in weight_sf_checks:
                _require_cuda(name, tensor)
                if tuple(tensor.shape) != shape:
                    raise ValueError(
                        f"blockwise {name} must have shape {shape}, "
                        f"got {tuple(tensor.shape)}."
                    )
                if tensor.dtype != torch.float32:
                    raise ValueError(
                        f"blockwise {name} must be float32, got {tensor.dtype}."
                    )
                # The launch builds this view with assumed_align=16; a
                # mid-allocation slice (e.g. global[rank]) can start off-base.
                if tensor.data_ptr() % 16 != 0:
                    raise ValueError(
                        f"{name} data_ptr must be 16-byte aligned "
                        f"(got 0x{tensor.data_ptr():x}); clone the slice."
                    )
        else:
            for name, tensor in (
                ("fc1_weight_sf", inputs.fc1_weight_sf),
                ("fc2_weight_sf", inputs.fc2_weight_sf),
            ):
                _require_cuda(name, tensor)
                if tensor.ndim != 2 or tensor.shape[0] != e or tensor.shape[1] <= 0:
                    raise ValueError(
                        f"{name} must be 2-D with shape ({e}, <swizzled_sf_cols>), "
                        f"got {tuple(tensor.shape)}."
                    )

        scale_checks = (
            (
                "fc1_activation_dequant_scale",
                inputs.fc1_activation_dequant_scale,
                (1,),
            ),
            ("fc1_weight_dequant_scale", inputs.fc1_weight_dequant_scale, (e,)),
            (
                "fc2_activation_dequant_scale",
                inputs.fc2_activation_dequant_scale,
                (1,),
            ),
            ("fc2_weight_dequant_scale", inputs.fc2_weight_dequant_scale, (e,)),
        )
        for name, tensor, shape in scale_checks:
            _require_cuda(name, tensor)
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"{name} must have shape {shape}, got {tuple(tensor.shape)}."
                )
            if tensor.dtype != torch.float32:
                raise ValueError(f"{name} must be float32, got {tensor.dtype}.")
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous.")

    @staticmethod
    def _to_cute(tensor: torch.Tensor, assumed_align: int = 16):
        import cutlass.torch as cutlass_torch

        cute_tensor = cutlass_torch.from_dlpack(tensor, assumed_align=assumed_align)
        leading_dim = cutlass_torch.get_leading_dim(tensor)
        return cute_tensor.mark_layout_dynamic(leading_dim=leading_dim)

    @staticmethod
    def _to_cute_ptr(tensor: torch.Tensor, assumed_align: int = 16):
        """Opaque Uint8 gmem base pointer for the byte workspaces.

        The internal combine plane can push shared_workspace beyond 2 GiB, so
        no tensor view is materialized (a from_dlpack view would fold the size
        into 32-bit shape/stride arithmetic); the kernel partitions the base
        with Int64 byte offsets (driver recipe).
        """
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.typing import AddressSpace

        return cute.runtime.make_ptr(
            cutlass.Uint8,
            tensor.data_ptr(),
            AddressSpace.gmem,
            assumed_align=assumed_align,
        )

    def _build_mega_runtime_kwargs(
        self,
        inputs: MegaMoEHopperFp8Inputs,
        mega: _CompiledMega,
    ) -> dict:
        import cuda.bindings.driver as cuda
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.comm.sym_buffer import (
            SymBufferHost,
        )

        c = self.config
        if inputs.activation_sf.shape[-1] % 4 != 0:
            raise ValueError(
                f"activation_sf.shape[-1] ({inputs.activation_sf.shape[-1]}) "
                "must be a multiple of 4."
            )

        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        # The offset table covers this NVLink domain only (= the world on a
        # single node); internode traffic goes through the GIN arena.
        node_ranks = c.ranks_per_node if c.enable_nccl_gin else c.world_size
        peer_rank_ptr_mapper_host = SymBufferHost(
            base_addr=mega.symmetric_base,
            offsets=tuple(mega.peer_offsets_list),
            rank_idx=c.rank % node_ranks,
            num_max_ranks=node_ranks,
        )
        gin_kwargs = {}
        if c.enable_nccl_gin:
            import cutlass

            gin_dev_comm, gin_window = self._gin_arena.kernel_handles()
            gin_kwargs = dict(
                gin_dev_comm=gin_dev_comm,
                gin_window=gin_window,
                gin_window_base=cutlass.Int64(self._gin_arena.base),
            )

        return dict(
            activation=self._to_cute(inputs.activation),
            activation_sf=self._to_cute(inputs.activation_sf),
            topk_idx=self._to_cute(inputs.topk_idx),
            topk_weights=self._to_cute(inputs.topk_weights),
            fc1_weight=self._to_cute(inputs.fc1_weight),
            fc1_weight_sf=self._to_cute(inputs.fc1_weight_sf),
            # Dequant scales ride assumed_align=4 (driver recipe): they are
            # tiny fp32 vectors that may be unpadded views.
            fc1_activation_dequant_scale=self._to_cute(
                inputs.fc1_activation_dequant_scale, assumed_align=4
            ),
            fc1_weight_dequant_scale=self._to_cute(
                inputs.fc1_weight_dequant_scale, assumed_align=4
            ),
            fc2_weight=self._to_cute(inputs.fc2_weight),
            fc2_weight_sf=self._to_cute(inputs.fc2_weight_sf),
            fc2_activation_dequant_scale=self._to_cute(
                inputs.fc2_activation_dequant_scale, assumed_align=4
            ),
            fc2_weight_dequant_scale=self._to_cute(
                inputs.fc2_weight_dequant_scale, assumed_align=4
            ),
            fc1_c=(self._to_cute(mega.fc1_c) if mega.fc1_c is not None else None),
            output_activation=self._to_cute(inputs.output_activation),
            local_workspace=self._to_cute_ptr(mega.local_workspace),
            shared_workspace=self._to_cute_ptr(mega.shared_workspace),
            peer_rank_ptr_mapper_host=peer_rank_ptr_mapper_host,
            stream=stream,
            **gin_kwargs,
        )


# ---------------------------------------------------------------------------
# High-level MegaMoE API (symm buffers + launch + dummy inputs)
# ---------------------------------------------------------------------------

# Kernel-ready weight leg: (weight, weight_sf, activation_dequant_scale,
# weight_dequant_scale).  The two dequant scales may be None ONLY in blockwise
# mode (the kernel ignores them there; unit tensors are substituted and cached
# on the symm buffer so the launch cache stays warm).
TransformedFp8Weights = Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]

HopperFp8Kind = Literal["fp8_e4m3", "fp8_e5m2"]


def _sym_zeros_byte_view_1b(
    logical_shape: Tuple[int, ...],
    target_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """fp8 / E8M0 symmetric heap via uint8 reinterpret (matches mega_runner).

    nvshmem4py doesn't natively support the 1-byte fp8/E8M0 dtypes, so the
    allocation is a uint8 byte buffer re-viewed to ``target_dtype``.  Returns
    ``(view, root_uint8_buffer)``; free the root via :func:`free_sym_tensor`.
    """
    total_bytes = 1
    for dim_size in logical_shape:
        total_bytes *= dim_size
    root = sym_zeros((total_bytes,), torch.uint8)
    view = root.view(target_dtype).reshape(logical_shape)
    return view, root


def init_dist() -> Tuple[int, int]:
    """Initialize torch.distributed + NVSHMEM (or single-rank when ``MEGA_NO_DIST=1``).

    Returns ``(rank, world_size)``.
    """
    _, rank, world_size, _ = bootstrap_dist()
    return rank, world_size


@dataclass
class MegaMoEHopperFp8SymmBuffer:
    """Symmetric-heap staging buffers for one SM90 FP8 MegaMoE session.

    Mirrors the SM100 :class:`MegaMoEMxfp8SymmBuffer`: exposes ``x``,
    ``x_sf``, ``topk_idx``, and ``topk_weights`` views sized for
    ``num_max_tokens``.  ``x_sf`` is mode-dependent:

    * ``per_tensor``: ``(T, round_up(ceil(hidden/32), 4))`` E8M0
      (``torch.float8_e8m0fnu``) legacy SF wire.
    * ``blockwise``: ``(T, round_up(hidden/128, 4))`` float32 per-token block
      scales (first ``hidden/128`` columns are live; the tail is TMA padding).

    Expert weights are **not** stored here -- pass ``transformed_l1`` /
    ``transformed_l2`` to :func:`hopper_fp8_mega_moe` each launch.
    """

    num_total_experts: int
    num_max_tokens: int
    num_topk: int
    hidden: int
    intermediate: int
    rank: int
    world_size: int
    kind: HopperFp8Kind
    fp8_scale_mode: str

    x: torch.Tensor
    x_sf: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    output_activation: torch.Tensor

    _frontend: MegaMoEHopperFp8Frontend
    _sym_roots: list[torch.Tensor] = field(default_factory=list)
    # Blockwise-mode unit dequant scales, allocated lazily and cached so the
    # launch cache keys (data_ptrs) stay stable across launches.
    _unit_scales: Dict[Tuple[str, int], torch.Tensor] = field(default_factory=dict)
    _destroyed: bool = False
    # Internode: the registered NCCL GIN arena every buffer above lives in.
    _gin_arena: Optional[Any] = None

    @property
    def fc1_c(self) -> Optional[torch.Tensor]:
        """generate_c output of the last launch (``MegaMoEHopperFp8Frontend.fc1_c``)."""
        return self._frontend.fc1_c

    def destroy(self) -> None:
        """Release symmetric-heap allocations and compiled kernel workspaces."""
        if self._destroyed:
            return
        self._frontend.release()
        for root in self._sym_roots:
            free_sym_tensor(root)
        self._sym_roots.clear()
        self._unit_scales.clear()
        if self._gin_arena is not None:
            self._gin_arena.close()
            self._gin_arena = None
        self._destroyed = True

    @property
    def num_experts_per_rank(self) -> int:
        return self.num_total_experts // self.world_size

    def _unit_scale(self, name: str, numel: int) -> torch.Tensor:
        key = (name, numel)
        cached = self._unit_scales.get(key)
        if cached is None:
            cached = torch.ones((numel,), dtype=torch.float32, device="cuda")
            self._unit_scales[key] = cached
        return cached


@deprecated_aliases(apply_topk_in_fc1="apply_routing_weights_before_fc2")
def resolve_hopper_fp8_mega_moe_config(
    num_total_experts: int,
    num_max_tokens: int,
    num_topk: int,
    hidden: int,
    intermediate: int,
    rank: int,
    world_size: int,
    *,
    kind: HopperFp8Kind = "fp8_e4m3",
    fp8_scale_mode: Literal["per_tensor", "blockwise"] = "per_tensor",
    fp8_accum_mode: Literal["1xacc", "2xacc"] = "1xacc",
    knobs: Optional[Any] = None,
    swap_ab: Optional[bool] = None,
    pingpong: Optional[bool] = None,
    mma_tiler_mnk: Optional[Tuple[int, int, int]] = None,
    cluster_shape_mnk: Optional[Tuple[int, int, int]] = None,
    gate_up_clamp: Optional[float] = None,
    activation_clamp: Optional[float] = None,
    in_kernel_fc2_reduce: bool = False,
    token_back_by_dispatch: bool = False,
    token_back_mode: Optional[
        Literal["epi_warps", "standalone_warps", "reuse_dispatch_warps"]
    ] = None,
    dedup_dispatch: bool = False,
    grouped_token_back: bool = False,
    combine_format: str = "bf16",
    rank_dedup: str = "off",
    rank_return_dtype: str = "bf16",
    rank_combine_min_copies: int = 3,
    rank_ragged_stripe_rows: int = 0,
    whole_token_inference: bool = False,
    balanced_rank_routes: bool = False,
    fc1_weight_layout: str = "interleaved",
    active_dispatch_warps: int = 1,
    compact_pull_buffer: bool = True,
    dispatch_pull_batch: Optional[int] = None,
    dispatch_pull_rotate: Optional[bool] = None,
    fc1_store_offload: bool = True,
    fc1_early_done_publish: bool = False,
    fold_producer_warps: bool = True,
    generate_c: bool = False,
    deterministic: bool = False,
    apply_routing_weights_before_fc2: bool = True,
    load_balance_mode: Literal["static", "atomic_counter"] = "static",
    # None = the heuristic table's per-bucket value (manual geometry: the
    # kernel default / FP8_TAIL_SPLIT override); an explicit bool wins.
    group_hint: Optional[int] = None,
    tail_split_pairs: Optional[bool] = None,
    clc_bundle_size: Optional[int] = None,
    num_sched_stages: Optional[int] = None,
    flag_batch: int = 1,
    epi_flag_batch: Tuple[int, int] = (2, 4),
    cluster_scale: Optional[float] = None,
    ranks_per_node: Optional[int] = None,
    enable_nccl_gin: bool = False,
    dispatch_mode: Literal["auto", "pull", "push"] = "auto",
) -> MegaMoEHopperFp8Config:
    """Resolve the complete constructor config without GPU work or allocation."""
    if hidden % 64 != 0 or intermediate % 64 != 0:
        raise ValueError(
            "MegaMoE requires hidden and intermediate to be multiples of 64."
        )
    if num_total_experts % world_size != 0:
        raise ValueError("num_total_experts must be divisible by world_size.")

    clamp = resolve_gate_up_clamp(
        gate_up_clamp=gate_up_clamp,
        activation_clamp=activation_clamp,
    )

    manual_geometry = any(
        value is not None
        for value in (swap_ab, pingpong, mma_tiler_mnk, cluster_shape_mnk)
    )
    knob_overrides: Dict[str, Any] = {}
    if manual_geometry:
        if knobs is not None:
            raise ValueError(
                "pass either explicit geometry arguments (swap_ab / pingpong "
                "/ mma_tiler_mnk / cluster_shape_mnk) or knobs=, not both."
            )
        # Match the provider defaults for unspecified geometry controls.
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.heuristic_config import (
            resolve_hopper_fp8_config,
        )

        selection = resolve_hopper_fp8_config(
            fp8_scale_mode,
            num_max_tokens,
            swap_ab=swap_ab,
            pingpong=pingpong,
            mma_tiler_mnk=mma_tiler_mnk,
            cluster_shape_mnk=cluster_shape_mnk,
            accum_mode=fp8_accum_mode,
            world_size=world_size,
            num_experts=num_total_experts,
            num_topk=num_topk,
            fc2_activation_scale_k=_FP8_FC2_ACTIVATION_SCALE_K,
        )
        launch = selection.config
        swap_ab = launch.swap_ab
        pingpong = launch.pingpong
        mma_tiler_mnk = launch.mma_tiler_mnk
        cluster_shape_mnk = launch.cluster_shape_mnk
        fp8_accum_mode = launch.accum_mode
        if tail_split_pairs is None:
            tail_split_pairs = launch.tail_split_pairs
    else:
        # knobs=None (or "auto", which starts from the same resolution and
        # re-tunes at the first compute): pure lookup — offline-tuned cache
        # entry for this session key when present, else the kernel drop's
        # token-bucket heuristic table.  An explicit knobs= dict overrides
        # both entirely; geometry knobs the dict omits keep the table value.
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.knob_cache import (
            resolve_knobs as _resolve_cached_knobs,
        )
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.tuner import (
            GEOMETRY_KNOBS,
            default_knobs,
        )

        geometry = default_knobs(
            num_max_tokens,
            fp8_scale_mode=fp8_scale_mode,
            world_size=world_size,
            num_experts=num_total_experts,
            num_topk=num_topk,
            hidden=hidden,
            intermediate=intermediate,
            generate_c=generate_c,
            deterministic=deterministic,
            ranks_per_node=ranks_per_node,
        )
        if isinstance(knobs, dict):
            resolved = dict(knobs)
        else:
            resolved, _ = _resolve_cached_knobs(
                dtype=kind,
                fp8_scale_mode=fp8_scale_mode,
                world_size=world_size,
                hidden=hidden,
                intermediate=intermediate,
                num_experts=num_total_experts,
                topk=num_topk,
                max_tokens=num_max_tokens,
                gate_up_clamp=clamp,
                generate_c=generate_c,
                deterministic=deterministic,
                ranks_per_node=ranks_per_node,
            )
        # The table row's scheduler companions (group_hint / tail_split_pairs)
        # were tuned together with its geometry: keep them only while the
        # geometry stays on the table row; a cache / dict entry that moves the
        # geometry brings its own values (or the kernel defaults).
        table_defaults = {
            "group_hint": geometry.pop("group_hint"),
            "tail_split_pairs": geometry.pop("tail_split_pairs"),
        }
        if geometry.pop("adaptive_grouping", False):
            table_defaults["adaptive_grouping"] = True
        # The workload policy's scheduling companions travel the same way.
        for name in (
            "epi_flag_batch",
            "active_dispatch_warps",
            "cluster_scale",
            "dispatch_pull_depth",
        ):
            if name in geometry:
                table_defaults[name] = geometry.pop(name)
        cached_geometry = {k: resolved[k] for k in GEOMETRY_KNOBS if k in resolved}
        if any(geometry[k] != v for k, v in cached_geometry.items()):
            table_defaults = {}
        geometry.update(cached_geometry)
        swap_ab = bool(geometry["swap_ab"])
        pingpong = bool(geometry["pingpong"])
        mma_tiler_mnk = tuple(geometry["mma_tiler_mnk"])
        cluster_shape_mnk = tuple(geometry["cluster_shape_mnk"])
        fp8_accum_mode = geometry["fp8_accum_mode"]
        knob_overrides = {
            **table_defaults,
            **{k: v for k, v in resolved.items() if k not in GEOMETRY_KNOBS},
        }
        # An explicit caller choice wins over the heuristic table's / cache's
        # per-bucket pick (token-back placement, scheduler group, tail split).
        if token_back_mode is not None or token_back_by_dispatch:
            knob_overrides.pop("token_back_mode", None)
        if group_hint is not None:
            knob_overrides.pop("group_hint", None)
        # The load-aware mode belongs to the hint it was selected with: keep it
        # only from the source that supplies the hint, never with a caller's.
        hint_source = resolved if "group_hint" in resolved else table_defaults
        if group_hint is not None or not hint_source.get("adaptive_grouping"):
            knob_overrides.pop("adaptive_grouping", None)
        if tail_split_pairs is not None:
            knob_overrides.pop("tail_split_pairs", None)
        if cluster_scale is not None:
            knob_overrides.pop("cluster_scale", None)
        # The combine wire (dedup + format) is a collective correctness
        # setting the caller passes explicitly; a cached sweep entry must not
        # silently switch it.
        knob_overrides.pop("grouped_token_back", None)
        knob_overrides.pop("combine_format", None)
        # Dispatch pull: an explicit caller value wins over the tactic's.  When
        # the caller's own layout rules out the tactic's batch or rotation
        # (dispatch-side token-back, dedup_dispatch, more dispatch warps),
        # the rest of the tactic applies with the serial, unrotated pull;
        # the pull schedule never changes outputs.
        if dispatch_pull_batch is not None:
            knob_overrides.pop("dispatch_pull_batch", None)
        if dispatch_pull_rotate is not None:
            knob_overrides.pop("dispatch_pull_rotate", None)
        if token_back_mode is not None:
            caller_dispatch_token_back = token_back_mode != "epi_warps"
        else:
            caller_dispatch_token_back = token_back_by_dispatch
        tactic_batch = knob_overrides.get("dispatch_pull_batch", 1)
        if tactic_batch > 1 and (
            caller_dispatch_token_back
            or (dedup_dispatch and "dedup_dispatch" not in resolved)
            or (
                # The tactic's own dispatch-warp count (the heuristic's
                # scheduling companion does not set the tactic's layout).
                "active_dispatch_warps" not in resolved
                and tactic_batch * active_dispatch_warps > 4
            )
        ):
            knob_overrides["dispatch_pull_batch"] = 1
        if caller_dispatch_token_back and knob_overrides.get("dispatch_pull_rotate"):
            knob_overrides["dispatch_pull_rotate"] = False
    if dispatch_pull_batch is not None and dispatch_pull_batch > 1:
        # An explicit batch keeps its rows in the 4-slot pull buffer.
        compact_pull_buffer = False
        knob_overrides.pop("compact_pull_buffer", None)

    env_dispatch_mode = (
        os.environ.get("FLASHINFER_MOE_EP_DISPATCH_MODE", "").strip().lower()
    )
    requested_dispatch_mode = (
        env_dispatch_mode
        if (dispatch_mode == "auto" and env_dispatch_mode in ("auto", "pull", "push"))
        else dispatch_mode
    )
    if requested_dispatch_mode not in ("auto", "pull", "push"):
        raise ValueError(
            f"dispatch_mode must be 'auto', 'pull', or 'push', got {requested_dispatch_mode!r}"
        )

    internode = enable_nccl_gin or (
        ranks_per_node is not None and ranks_per_node < world_size
    )
    if rank_dedup == "auto":
        rank_dedup = "off"
        if (
            not internode
            and balanced_rank_routes
            and kind == "fp8_e4m3"
            and fp8_scale_mode in ("blockwise", "per_tensor")
            and not manual_geometry
            and not isinstance(knobs, dict)
            and knobs != "auto"
            and not dedup_dispatch
            and not grouped_token_back
            and combine_format == "bf16"
            and not in_kernel_fc2_reduce
            and not token_back_by_dispatch
            and token_back_mode is None
            and knob_overrides.get("token_back_mode", "epi_warps") == "epi_warps"
            and group_hint is None
            and fold_producer_warps
            and active_dispatch_warps == 1
            and dispatch_pull_batch is None
            and generate_c == deterministic
        ):
            from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.hopper.workload import (
                workload_from_forward_context,
            )
            from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.heuristic_config import (
                select_hopper_fp8_comm_policy,
            )

            comm_wl = workload_from_forward_context(
                num_max_tokens,
                num_topk=num_topk,
                world_size=world_size,
                num_total_experts=num_total_experts,
                hidden=hidden,
                intermediate_gateup=2 * intermediate,
            )
            dev_name = (
                torch.cuda.get_device_name(torch.cuda.current_device())
                if torch.cuda.is_available()
                else ""
            )
            comm_policy = select_hopper_fp8_comm_policy(
                comm_wl,
                scale_mode=fp8_scale_mode,
                device_name=dev_name,
                automatic_rank_dedup=True,
                rank_return_dtype=rank_return_dtype,
                generate_c=generate_c,
                deterministic=deterministic,
                gate_up_clamp=clamp,
            )
            if comm_policy.rank_dedup != "off":
                rank_dedup = comm_policy.rank_dedup
            if comm_policy.token_back_mode is not None:
                token_back_mode = comm_policy.token_back_mode
                knob_overrides.pop("token_back_mode", None)

    resolved_dispatch_mode: Literal["pull", "push"] = "pull"
    push_compact_activation = False
    push_data_pushers = 1 if num_max_tokens <= 4 else (2 if num_max_tokens <= 16 else 4)
    push_sf_pushers = 1 if fp8_scale_mode == "blockwise" else 0
    push_sm_reserve: Literal["all", "resident", "none"] = (
        "all" if num_max_tokens <= 2 else "resident"
    )
    push_use_pdl = True

    if requested_dispatch_mode in ("auto", "push"):
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.hopper.workload import (
            select_hopper_fp8_push_policy,
            validate_hopper_dispatch_mode,
            workload_from_forward_context,
        )

        push_workload = workload_from_forward_context(
            num_max_tokens,
            num_topk=num_topk,
            world_size=world_size,
            num_total_experts=num_total_experts,
            hidden=hidden,
            intermediate_gateup=2 * intermediate,
        )
        push_policy = select_hopper_fp8_push_policy(
            push_workload,
            scale_mode=fp8_scale_mode,
            generate_c=generate_c,
            deterministic=deterministic,
        )
        effective_tb = (
            knob_overrides.get("token_back_mode", token_back_mode)
            if not token_back_by_dispatch
            else "reuse_dispatch_warps"
        )
        push_eligible = (
            not internode
            and not generate_c
            and not deterministic
            and not manual_geometry
            and not isinstance(knobs, dict)
            and knobs != "auto"
            and fp8_scale_mode in ("blockwise", "per_tensor")
            and not dedup_dispatch
            and not grouped_token_back
            and rank_dedup == "off"
            and combine_format == "bf16"
            and not in_kernel_fc2_reduce
            and effective_tb in (None, "epi_warps")
            and fold_producer_warps
            and active_dispatch_warps == 1
            and dispatch_pull_batch is None
            and dispatch_pull_rotate is None
        )
        if requested_dispatch_mode == "push":
            validate_hopper_dispatch_mode(
                "push", generate_c=generate_c, deterministic=deterministic
            )
            if internode:
                raise ValueError("dispatch_mode='push' is intranode-only.")
            resolved_dispatch_mode = "push"
        elif push_eligible and push_policy is not None:
            resolved_dispatch_mode = "push"

        if resolved_dispatch_mode == "push":
            if push_policy is not None and not manual_geometry:
                swap_ab = True
                pingpong = False
                mma_tiler_mnk = push_policy.mma_tiler_mnk
                cluster_shape_mnk = push_policy.cluster_shape_mnk
                tail_split_pairs = False
                push_sm_reserve = push_policy.sm_reserve
                push_data_pushers = push_policy.data_pushers
                push_sf_pushers = push_policy.sf_pushers
                knob_overrides.pop("group_hint", None)
                knob_overrides.pop("tail_split_pairs", None)
                knob_overrides.pop("adaptive_grouping", None)
                knob_overrides.pop("token_back_mode", None)
                knob_overrides.pop("dispatch_pull_depth", None)
                knob_overrides.pop("dispatch_pull_batch", None)
                knob_overrides.pop("dispatch_pull_rotate", None)
                knob_overrides.pop("dispatch_pull_aux_tma", None)
                knob_overrides.pop("dispatch_pull_retire_batch", None)
                if group_hint is None:
                    group_hint = None

    cfg = MegaMoEHopperFp8Config(
        rank=rank,
        world_size=world_size,
        num_tokens_per_rank=num_max_tokens,
        num_topk=num_topk,
        num_total_experts=num_total_experts,
        hidden=hidden,
        intermediate=intermediate,
        kind=kind,
        fp8_scale_mode=fp8_scale_mode,
        fp8_accum_mode=fp8_accum_mode,
        swap_ab=swap_ab,
        pingpong=pingpong,
        mma_tiler_mnk=mma_tiler_mnk,
        cluster_shape_mnk=cluster_shape_mnk,
        gate_up_clamp=clamp,
        in_kernel_fc2_reduce=in_kernel_fc2_reduce,
        token_back_by_dispatch=token_back_by_dispatch,
        token_back_mode=token_back_mode,
        dedup_dispatch=dedup_dispatch,
        grouped_token_back=grouped_token_back,
        combine_format=combine_format,
        rank_dedup=rank_dedup,
        rank_return_dtype=rank_return_dtype,
        rank_combine_min_copies=rank_combine_min_copies,
        rank_ragged_stripe_rows=rank_ragged_stripe_rows,
        whole_token_inference=whole_token_inference,
        balanced_rank_routes=balanced_rank_routes,
        fc1_weight_layout=fc1_weight_layout,
        active_dispatch_warps=active_dispatch_warps,
        compact_pull_buffer=compact_pull_buffer,
        dispatch_pull_batch=1,
        dispatch_pull_rotate=False,
        fc1_store_offload=fc1_store_offload,
        fc1_early_done_publish=fc1_early_done_publish,
        fold_producer_warps=fold_producer_warps,
        generate_c=generate_c,
        deterministic=deterministic,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        load_balance_mode=load_balance_mode,
        group_hint=group_hint,
        tail_split_pairs=bool(tail_split_pairs),
        clc_bundle_size=clc_bundle_size,
        num_sched_stages=num_sched_stages,
        flag_batch=flag_batch,
        epi_flag_batch=epi_flag_batch,
        cluster_scale=1.0 if cluster_scale is None else cluster_scale,
        ranks_per_node=ranks_per_node,
        enable_nccl_gin=enable_nccl_gin,
        dispatch_mode=resolved_dispatch_mode,
        push_compact_activation=push_compact_activation,
        push_data_pushers=push_data_pushers,
        push_sf_pushers=push_sf_pushers,
        push_sm_reserve=push_sm_reserve,
        push_use_pdl=push_use_pdl,
    )
    # Validate explicit pull settings together with the tactic's final layout.
    if dispatch_pull_batch is not None:
        knob_overrides["dispatch_pull_batch"] = dispatch_pull_batch
    if dispatch_pull_rotate is not None:
        knob_overrides["dispatch_pull_rotate"] = dispatch_pull_rotate
    if knob_overrides:
        # Non-geometry knobs from the cache/dict (token_back_mode,
        # load_balance_mode, flag_batch, epi_flag_batch, group_hint, ...).
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.tuner import with_knobs

        cfg = with_knobs(cfg, knob_overrides)
    return cfg


@deprecated_aliases(apply_topk_in_fc1="apply_routing_weights_before_fc2")
def get_symm_buffer_for_hopper_fp8_mega_moe(
    num_total_experts: int,
    num_max_tokens: int,
    num_topk: int,
    hidden: int,
    intermediate: int,
    rank: int,
    world_size: int,
    *,
    kind: HopperFp8Kind = "fp8_e4m3",
    fp8_scale_mode: Literal["per_tensor", "blockwise"] = "per_tensor",
    fp8_accum_mode: Literal["1xacc", "2xacc"] = "1xacc",
    # knobs=None resolves the knob cache (offline-tuned winners) and falls
    # back to the heuristic table; a dict applies those knobs directly;
    # "auto" starts from the resolved knobs and re-tunes at the first
    # compute (backend-driven collective sweep).  Mutually exclusive with
    # the explicit geometry arguments below.
    knobs: Optional[Any] = None,
    swap_ab: Optional[bool] = None,
    pingpong: Optional[bool] = None,
    mma_tiler_mnk: Optional[Tuple[int, int, int]] = None,
    cluster_shape_mnk: Optional[Tuple[int, int, int]] = None,
    gate_up_clamp: Optional[float] = None,
    activation_clamp: Optional[float] = None,
    in_kernel_fc2_reduce: bool = False,
    token_back_by_dispatch: bool = False,
    token_back_mode: Optional[
        Literal["epi_warps", "standalone_warps", "reuse_dispatch_warps"]
    ] = None,
    dedup_dispatch: bool = False,
    grouped_token_back: bool = False,
    combine_format: str = "bf16",
    rank_dedup: str = "off",
    rank_return_dtype: str = "bf16",
    rank_combine_min_copies: int = 3,
    rank_ragged_stripe_rows: int = 0,
    whole_token_inference: bool = False,
    balanced_rank_routes: bool = False,
    fc1_weight_layout: str = "interleaved",
    active_dispatch_warps: int = 1,
    compact_pull_buffer: bool = True,
    dispatch_pull_batch: Optional[int] = None,
    dispatch_pull_rotate: Optional[bool] = None,
    fc1_store_offload: bool = True,
    fc1_early_done_publish: bool = False,
    fold_producer_warps: bool = True,
    generate_c: bool = False,
    deterministic: bool = False,
    apply_routing_weights_before_fc2: bool = True,
    load_balance_mode: Literal["static", "atomic_counter"] = "static",
    group_hint: Optional[int] = None,
    tail_split_pairs: Optional[bool] = None,
    clc_bundle_size: Optional[int] = None,
    num_sched_stages: Optional[int] = None,
    flag_batch: int = 1,
    epi_flag_batch: Tuple[int, int] = (2, 4),
    cluster_scale: Optional[float] = None,
    ranks_per_node: Optional[int] = None,
    enable_nccl_gin: bool = False,
    dispatch_mode: Literal["auto", "pull", "push"] = "auto",
) -> MegaMoEHopperFp8SymmBuffer:
    """Allocate symmetric-heap inputs + combine staging for one SM90 FP8 session.

    Argument order follows the SM100 frontends (problem sizes first).  Pass
    ``rank`` / ``world_size`` from :func:`init_dist`.

    ``kind`` selects the fp8 element format (``fp8_e4m3`` or ``fp8_e5m2``).
    ``fp8_scale_mode`` picks the scale ABI (legacy per-tensor E8M0 wire vs
    blockwise FP32 scales); ``fp8_accum_mode`` picks 1x vs 2x FP8 WGMMA
    accumulation.

    Launch geometry (``swap_ab`` / ``pingpong`` / ``mma_tiler_mnk`` /
    ``cluster_shape_mnk``) follows the drop driver's token heuristics
    (``moe_hopper_fp8/heuristic_config.py``, keyed on ``fp8_scale_mode`` and
    ``num_max_tokens``) when ALL four are ``None``.  Setting any one of them
    switches to manual mode: unset knobs fall back to the drop driver's
    defaults (``swap_ab=False``, ``pingpong=False``, tiler (64, 128, 128)
    native ((64, 256, 128) blockwise) / (256, 32, 128) swap-AB / (128, 32,
    128) swap-AB ping-pong, cluster (1, 1, 1)).  Blockwise needs N=256
    native / M=256 swap-AB tiles and no ping-pong.
    ``gate_up_clamp`` sets the kernel gate-up clamp.  ``activation_clamp`` is
    a deprecated alias for ``gate_up_clamp``.
    ``intermediate`` is the post-SwiGLU width, matching the SM100 frontends
    and SGLang (the kernel's gate+up width is ``2 * intermediate``).
    ``dispatch_pull_batch`` / ``dispatch_pull_rotate`` (output-invariant)
    default to the resolved tactic's values, else the serial, unrotated pull;
    an explicit value wins, and an explicit batch > 1 uses the 4-slot pull
    buffer whatever ``compact_pull_buffer`` says.

    Expert weights are not allocated here; supply kernel-ready
    ``(weight, weight_sf, activation_dequant_scale, weight_dequant_scale)``
    tuples to :func:`hopper_fp8_mega_moe` instead.
    """
    cfg = resolve_hopper_fp8_mega_moe_config(
        num_total_experts,
        num_max_tokens,
        num_topk,
        hidden,
        intermediate,
        rank,
        world_size,
        kind=kind,
        fp8_scale_mode=fp8_scale_mode,
        fp8_accum_mode=fp8_accum_mode,
        knobs=knobs,
        swap_ab=swap_ab,
        pingpong=pingpong,
        mma_tiler_mnk=mma_tiler_mnk,
        cluster_shape_mnk=cluster_shape_mnk,
        gate_up_clamp=gate_up_clamp,
        activation_clamp=activation_clamp,
        in_kernel_fc2_reduce=in_kernel_fc2_reduce,
        token_back_by_dispatch=token_back_by_dispatch,
        token_back_mode=token_back_mode,
        dedup_dispatch=dedup_dispatch,
        grouped_token_back=grouped_token_back,
        combine_format=combine_format,
        rank_dedup=rank_dedup,
        rank_return_dtype=rank_return_dtype,
        rank_combine_min_copies=rank_combine_min_copies,
        rank_ragged_stripe_rows=rank_ragged_stripe_rows,
        whole_token_inference=whole_token_inference,
        balanced_rank_routes=balanced_rank_routes,
        fc1_weight_layout=fc1_weight_layout,
        active_dispatch_warps=active_dispatch_warps,
        compact_pull_buffer=compact_pull_buffer,
        dispatch_pull_batch=dispatch_pull_batch,
        dispatch_pull_rotate=dispatch_pull_rotate,
        fc1_store_offload=fc1_store_offload,
        fc1_early_done_publish=fc1_early_done_publish,
        fold_producer_warps=fold_producer_warps,
        generate_c=generate_c,
        deterministic=deterministic,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        load_balance_mode=load_balance_mode,
        group_hint=group_hint,
        tail_split_pairs=tail_split_pairs,
        clc_bundle_size=clc_bundle_size,
        num_sched_stages=num_sched_stages,
        flag_batch=flag_batch,
        epi_flag_batch=epi_flag_batch,
        cluster_scale=cluster_scale,
        ranks_per_node=ranks_per_node,
        enable_nccl_gin=enable_nccl_gin,
        dispatch_mode=dispatch_mode,
    )
    return _get_symm_buffer_for_hopper_fp8_mega_moe_from_resolved_config(cfg)


def _get_symm_buffer_for_hopper_fp8_mega_moe_from_resolved_config(
    cfg: MegaMoEHopperFp8Config,
) -> MegaMoEHopperFp8SymmBuffer:
    """Allocate a workspace from one already-resolved immutable config."""
    frontend = MegaMoEHopperFp8Frontend(cfg)

    data_dtype = cfg.torch_ab_dtype
    num_total_experts = cfg.num_total_experts
    num_max_tokens = cfg.num_tokens_per_rank
    num_topk = cfg.num_topk
    hidden = cfg.hidden
    intermediate = cfg.intermediate
    rank = cfg.rank
    world_size = cfg.world_size
    if cfg.enable_nccl_gin:
        return _get_internode_symm_buffer(cfg, frontend)

    sym_roots: list[torch.Tensor] = []
    x, x_root = _sym_zeros_byte_view_1b((num_max_tokens, hidden), data_dtype)
    sym_roots.append(x_root)
    if cfg.blockwise:
        # FP32 per-token block scales; storage padded to 4 words (16B TMA
        # row stride), matching the driver's sym staging.
        sf_storage_cols = _round_up(hidden // _FP8_BLOCK_SCALE_K, 4)
        x_sf = sym_zeros((num_max_tokens, sf_storage_cols), torch.float32)
        sym_roots.append(x_sf)
    else:
        # Legacy E8M0 wire: pad K_sf to a multiple of 4 SFs so dispatch_pull's
        # LDG.32 byte stride matches the host row stride; the trailing padded
        # SFs pair with fp8 data in TMA's OOB-fill-0 region.
        sf_storage_cols = _round_up(_ceil_div(hidden, _FP8_E8M0_SF_VEC_SIZE), 4)
        x_sf, x_sf_root = _sym_zeros_byte_view_1b(
            (num_max_tokens, sf_storage_cols),
            _E8M0_SCALE_DTYPE,
        )
        sym_roots.append(x_sf_root)
    topk_idx = sym_zeros((num_max_tokens, num_topk), torch.int64)
    # The kernel treats -1 as the pad-row mask; zero-filled rows would dispatch
    # as live tokens routed to expert 0. Stagers overwrite [:n] and re-fill the
    # tail, but start from the masked state so a partial first staging is safe.
    topk_idx.fill_(-1)
    sym_roots.append(topk_idx)
    topk_weights = sym_zeros((num_max_tokens, num_topk), torch.float32)
    sym_roots.append(topk_weights)
    # Single 2D (T, hidden) bf16 output; the kernel reduces top-k internally.
    # Allocated on the symmetric heap unconditionally: under
    # in_kernel_fc2_reduce it IS the cross-rank REDG atomic-add target (a
    # rank-local buffer here would be a latent crash for ikr sessions), and in
    # explicit-reduce mode a sym allocation behaves like plain CUDA memory
    # locally.
    output_activation = sym_zeros((num_max_tokens, hidden), torch.bfloat16)
    sym_roots.append(output_activation)

    return MegaMoEHopperFp8SymmBuffer(
        num_total_experts=num_total_experts,
        num_max_tokens=num_max_tokens,
        num_topk=num_topk,
        hidden=hidden,
        intermediate=intermediate,
        rank=rank,
        world_size=world_size,
        kind=cfg.kind,
        fp8_scale_mode=cfg.fp8_scale_mode,
        x=x,
        x_sf=x_sf,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        output_activation=output_activation,
        _frontend=frontend,
        _sym_roots=sym_roots,
    )


def _get_internode_symm_buffer(
    cfg: MegaMoEHopperFp8Config,
    frontend: MegaMoEHopperFp8Frontend,
) -> MegaMoEHopperFp8SymmBuffer:
    """Internode session: carve every peer-visible buffer out of one GIN arena.

    The arena is registered once (window registration is collective), so it is
    sized here for the inputs, the output and the kernel's shared workspace
    (whose regions depend only on the problem shape, not on the launch
    geometry a later knob change may pick).  NVSHMEM is never initialised.
    """
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.comm.token_comm import (
        TokenInPullTokenBackPush,
    )

    from .gin_arena import GinArena

    if cfg.ranks_per_node is None:
        raise ValueError("enable_nccl_gin requires ranks_per_node.")
    if cfg.in_kernel_fc2_reduce:
        raise NotImplementedError(
            "enable_nccl_gin requires the separate (internode) TopkReduce."
        )
    num_nodes = cfg.world_size // cfg.ranks_per_node
    t_max = cfg.num_tokens_per_rank
    hidden = cfg.hidden
    kernel, _ = frontend._build_kernel()
    _, shared_ws_bytes = kernel.get_workspace_sizes()
    if cfg.blockwise:
        sf_shape = (t_max, _round_up(hidden // _FP8_BLOCK_SCALE_K, 4))
        sf_dtype = torch.float32
    else:
        sf_shape = (t_max, _round_up(_ceil_div(hidden, _FP8_E8M0_SF_VEC_SIZE), 4))
        sf_dtype = torch.uint8
    plan = [
        ((t_max, hidden), torch.uint8),
        (sf_shape, sf_dtype),
        ((t_max, cfg.num_topk), torch.int64),
        ((t_max, cfg.num_topk), torch.float32),
        ((t_max, hidden), torch.bfloat16),
        ((shared_ws_bytes,), torch.uint8),
    ]
    capacity = sum(GinArena.padded_bytes(sh, dt) for sh, dt in plan) + 4096
    arena = GinArena(
        rank=cfg.rank,
        world_size=cfg.world_size,
        ranks_per_node=cfg.ranks_per_node,
        capacity_bytes=capacity,
        signal_count=TokenInPullTokenBackPush.internode_signal_count(num_nodes),
    )
    x = arena.alloc((t_max, hidden), torch.uint8).view(cfg.torch_ab_dtype)
    if cfg.blockwise:
        x_sf = arena.alloc(sf_shape, torch.float32)
    else:
        x_sf = arena.alloc(sf_shape, torch.uint8).view(_E8M0_SCALE_DTYPE)
    topk_idx = arena.alloc((t_max, cfg.num_topk), torch.int64)
    topk_idx.fill_(-1)
    topk_weights = arena.alloc((t_max, cfg.num_topk), torch.float32)
    output_activation = arena.alloc((t_max, hidden), torch.bfloat16)
    frontend._gin_arena = arena
    frontend._gin_shared_workspace = arena.alloc((shared_ws_bytes,), torch.uint8)
    torch.cuda.synchronize()
    return MegaMoEHopperFp8SymmBuffer(
        num_total_experts=cfg.num_total_experts,
        num_max_tokens=t_max,
        num_topk=cfg.num_topk,
        hidden=hidden,
        intermediate=cfg.intermediate,
        rank=cfg.rank,
        world_size=cfg.world_size,
        kind=cfg.kind,
        fp8_scale_mode=cfg.fp8_scale_mode,
        x=x,
        x_sf=x_sf,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        output_activation=output_activation,
        _frontend=frontend,
        _sym_roots=[],
        _gin_arena=arena,
    )


def _resolve_transformed_weights(
    symm_buffer: MegaMoEHopperFp8SymmBuffer,
    transformed: TransformedFp8Weights,
    leg: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack one weight leg, substituting cached unit scales in blockwise mode."""
    try:
        weight, weight_sf, activation_scale, weight_scale = transformed
    except (TypeError, ValueError):
        raise ValueError(
            f"transformed_{leg} must be a (weight, weight_sf, "
            "activation_dequant_scale, weight_dequant_scale) tuple; got "
            f"{type(transformed).__name__} of length "
            f"{len(transformed) if hasattr(transformed, '__len__') else '?'}."
        ) from None
    blockwise = symm_buffer._frontend.config.blockwise
    if activation_scale is None or weight_scale is None:
        if not blockwise:
            raise ValueError(
                f"transformed_{leg}: per-tensor fp8_scale_mode requires both "
                "dequant scales; only blockwise mode may pass None."
            )
        # Blockwise ignores the per-tensor scales but the kernel ABI still
        # takes them (driver passes ones); substitute stable cached units.
        if activation_scale is None:
            activation_scale = symm_buffer._unit_scale(f"{leg}_act", 1)
        if weight_scale is None:
            weight_scale = symm_buffer._unit_scale(
                f"{leg}_wgt", symm_buffer.num_experts_per_rank
            )
    return weight, weight_sf, activation_scale, weight_scale


def _build_inputs(
    symm_buffer: MegaMoEHopperFp8SymmBuffer,
    transformed_l1: TransformedFp8Weights,
    transformed_l2: TransformedFp8Weights,
) -> MegaMoEHopperFp8Inputs:
    (
        fc1_weight,
        fc1_weight_sf,
        fc1_activation_dequant_scale,
        fc1_weight_dequant_scale,
    ) = _resolve_transformed_weights(symm_buffer, transformed_l1, "l1")
    (
        fc2_weight,
        fc2_weight_sf,
        fc2_activation_dequant_scale,
        fc2_weight_dequant_scale,
    ) = _resolve_transformed_weights(symm_buffer, transformed_l2, "l2")
    return MegaMoEHopperFp8Inputs(
        activation=symm_buffer.x,
        activation_sf=symm_buffer.x_sf,
        topk_idx=symm_buffer.topk_idx,
        topk_weights=symm_buffer.topk_weights,
        fc1_weight=fc1_weight,
        fc1_weight_sf=fc1_weight_sf,
        fc1_activation_dequant_scale=fc1_activation_dequant_scale,
        fc1_weight_dequant_scale=fc1_weight_dequant_scale,
        fc2_weight=fc2_weight,
        fc2_weight_sf=fc2_weight_sf,
        fc2_activation_dequant_scale=fc2_activation_dequant_scale,
        fc2_weight_dequant_scale=fc2_weight_dequant_scale,
        output_activation=symm_buffer.output_activation,
    )


def _fp8_reducer_can_write(
    y: Optional[torch.Tensor],
    n: int,
    frontend: MegaMoEHopperFp8Frontend,
) -> bool:
    """Whether the standalone top-k reducer may store directly into ``y``."""
    c = frontend.config
    return (
        y is not None
        and n > 0
        and not c.in_kernel_fc2_reduce
        and not c.enable_nccl_gin
        and c.effective_rank_dedup == "off"
        and not c.whole_token_inference
        and y.is_cuda
        and y.device.index == torch.cuda.current_device()
        and y.is_contiguous()
        and y.data_ptr() % 16 == 0
    )


def _forget_fp8_caller_output_launch(frontend: MegaMoEHopperFp8Frontend) -> None:
    mega = frontend._mega
    if mega is not None:
        mega.launch_key = None
        mega.launch_kwargs = None
        mega.launch_output = None
        mega.launch_exe = None


def hopper_fp8_mega_moe(
    y: Optional[torch.Tensor],
    transformed_l1: TransformedFp8Weights,
    transformed_l2: TransformedFp8Weights,
    symm_buffer: MegaMoEHopperFp8SymmBuffer,
    *,
    num_tokens: Optional[int] = None,
    gate_up_clamp: Optional[float] = None,
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    sync: bool = False,
    direct_output: bool = False,
) -> Optional[torch.Tensor]:
    """Launch the fused SM90 FP8 MegaMoE kernel (dispatch + fc1 + fc2 + combine).

    Caller must stage ``symm_buffer.x`` / ``x_sf`` / routing slices before
    calling.

    ``transformed_l1`` / ``transformed_l2`` are kernel-ready
    ``(weight, weight_sf, activation_dequant_scale, weight_dequant_scale)``
    tuples:

    * ``transformed_l1 = (w13, w13_sf, fc1_activation_dequant_scale,
      fc1_weight_dequant_scale)`` -- ``w13`` is the K-major fp8 gate+up weight
      ``(E, hidden, 2 * intermediate)`` (hidden stride-1).
    * ``transformed_l2 = (w2, w2_sf, fc2_activation_dequant_scale,
      fc2_weight_dequant_scale)`` -- ``w2`` is the K-major fp8 down-proj
      weight ``(E, intermediate, hidden)`` (intermediate stride-1).

    Per-mode shapes/semantics of ``*_sf`` and the dequant scales are in the
    :class:`MegaMoEHopperFp8Inputs` docstring.  In blockwise mode the two
    dequant-scale entries may be ``None`` (unit tensors are substituted; the
    kernel ignores them).

    ``y`` receives the top-k-reduced bf16 output for ``[:num_tokens]``.
    ``gate_up_clamp`` updates the kernel clamp for this session when set.
    ``activation_clamp`` is a deprecated alias for ``gate_up_clamp``.
    ``fast_math`` is accepted for DeepGEMM API parity and has no effect here.

    ``sync=False`` (default): the kernel launch and the ``y`` copy are
    enqueued on the current stream and this function returns without a host
    sync -- ``y`` is ready under normal stream semantics (synchronize or
    stream-order before reading it on the host).  Pass ``True`` for a
    blocking call (e.g. host-side timing).
    """
    if not fast_math:
        warnings.warn(
            "fast_math=False has no effect in the CuTeDSL SM90 FP8 MegaMoE path.",
            UserWarning,
            stacklevel=2,
        )

    if symm_buffer._destroyed:
        raise RuntimeError("symm_buffer.destroy() was already called.")

    n = num_tokens if num_tokens is not None else symm_buffer.num_max_tokens
    if n < 0 or n > symm_buffer.num_max_tokens:
        raise ValueError(
            f"num_tokens must be in [0, {symm_buffer.num_max_tokens}], got {n}."
        )
    if n == 0 and symm_buffer._frontend.config.in_kernel_fc2_reduce:
        return symm_buffer.output_activation[:0] if y is None else None
    if y is not None:
        if y.shape != (n, symm_buffer.hidden):
            raise ValueError(
                f"y must be ({n}, {symm_buffer.hidden}), got {tuple(y.shape)}."
            )
        if y.dtype != torch.bfloat16:
            raise ValueError(f"y must be bfloat16, got {y.dtype}.")

    clamp = resolve_gate_up_clamp(
        gate_up_clamp=gate_up_clamp,
        activation_clamp=activation_clamp,
    )
    if clamp is not None:
        symm_buffer._frontend.set_gate_up_clamp(clamp)

    inputs = _build_inputs(symm_buffer, transformed_l1, transformed_l2)

    direct = direct_output and _fp8_reducer_can_write(y, n, symm_buffer._frontend)
    if direct:
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_launch_cache import (
            adopt_launch,
            launch_cached,
        )

        inputs.output_activation = y
        if launch_cached(symm_buffer._frontend, inputs):
            out = y
        else:
            try:
                out = symm_buffer._frontend.run(inputs, num_tokens=None, sync=False)
                adopt_launch(symm_buffer._frontend, inputs)
            finally:
                _forget_fp8_caller_output_launch(symm_buffer._frontend)
    else:
        # The kernel reduces the top-k combine internally and writes the final 2D
        # (T, hidden) output; no host-side reduction is needed.  Launch the full
        # padded buffer (topk_idx[n:] == -1 marks the pad rows) and copy the live
        # [:n] rows out -- matches the reference driver, which does not slice.
        out = symm_buffer._frontend.run(inputs, num_tokens=None, sync=False)
    if y is None:
        # Zero-copy: the caller consumes the workspace view under stream
        # ordering (valid until the next launch on this session's buffers).
        result = out[:n] if out is not None else symm_buffer.output_activation[:0]
    else:
        result = None
        if not direct and out is not None:
            y.copy_(out[:n])
    if sync and not torch.cuda.is_current_stream_capturing():
        torch.cuda.synchronize()
    return result


def hopper_fp8_mega_launch_thunk(
    transformed_l1: TransformedFp8Weights,
    transformed_l2: TransformedFp8Weights,
    symm_buffer: MegaMoEHopperFp8SymmBuffer,
) -> Callable[[], None]:
    """Prebuilt zero-arg SM90 FP8 mega launcher for steady-state timing loops.

    The returned thunk is a bare compiled-kernel launch -- args prebuilt once,
    no per-call Python, no workspace reset (the kernel tail-cleans), no sync,
    no output copy.  The reduced bf16 output lands in
    ``symm_buffer.output_activation``.  Compiles on this call if needed.
    Rebuild the thunk after clamp changes or buffer destruction.
    """
    if symm_buffer._destroyed:
        raise RuntimeError("symm_buffer.destroy() was already called.")
    inputs = _build_inputs(symm_buffer, transformed_l1, transformed_l2)
    return symm_buffer._frontend.make_launch_thunk(inputs)


def _create_dummy_weights(
    num_local_experts: int,
    hidden: int,
    intermediate: int,
    generator: torch.Generator,
    *,
    kind: HopperFp8Kind,
    fp8_scale_mode: str,
) -> Tuple[TransformedFp8Weights, TransformedFp8Weights]:
    """Random FP8 weights + per-mode scales for local smoke scripts.

    Follows the drop driver's perf-run weight assembly
    (``mega_runner.generate_inputs``): logical row-major weights permuted to
    K-major (never ``.contiguous()``), per-tensor SFs atom-swizzled via
    ``to_blocked``, blockwise scales as constant FP32 blocks.
    """
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.hopper_moe_utils import (
        create_fp8_tensor,
        make_constant_block_scale,
        make_fp8_per_tensor_dequant_scale,
    )
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_nvfp4_swapab.runner_common import (
        _stack_byte_reinterpretable_tensors,
        to_blocked,
    )

    data_dtype = _KIND_TO_TORCH_DTYPE[kind]
    fc1_out = 2 * intermediate  # gate+up width

    def _weight(shape: Tuple[int, ...]) -> torch.Tensor:
        return create_fp8_tensor(
            shape,
            data_dtype,
            perf_run=True,
            nonzero_value=0.5,
            generator=generator,
            perf_positive_only=True,
        )

    # fc1: logical (E, gate+up, hidden) permuted to (E, hidden, gate+up) with
    # hidden stride-1 (K-major); fc2: logical (E, hidden, intermediate)
    # permuted to (E, intermediate, hidden) with intermediate stride-1.
    fc1_weight = _weight((num_local_experts, fc1_out, hidden)).permute(0, 2, 1)
    fc2_weight = _weight((num_local_experts, hidden, intermediate)).permute(0, 2, 1)

    if fp8_scale_mode == "blockwise":
        fc1_weight_sf = make_constant_block_scale(
            data_dtype,
            (
                num_local_experts,
                fc1_out // _FP8_WEIGHT_SCALE_BLOCK_N,
                hidden // _FP8_WEIGHT_SCALE_BLOCK_K,
            ),
        )
        fc2_weight_sf = make_constant_block_scale(
            data_dtype,
            (
                num_local_experts,
                hidden // _FP8_WEIGHT_SCALE_BLOCK_N,
                intermediate // _FP8_WEIGHT_SCALE_BLOCK_K,
            ),
        )
        # Blockwise ignores the per-tensor dequant scales (None -> units).
        return (
            (fc1_weight, fc1_weight_sf, None, None),
            (fc2_weight, fc2_weight_sf, None, None),
        )

    # Per-tensor: unit E8M0 SF planes, atom-swizzled per expert into the flat
    # layout the TMA SFA descriptor expects (placeholder -- GEMM dequant uses
    # the per-tensor fp32 scales below).
    hidden_sf_cols = _ceil_div(hidden, _FP8_E8M0_SF_VEC_SIZE)
    intermediate_sf_cols = _ceil_div(intermediate, _FP8_E8M0_SF_VEC_SIZE)

    fc1_sf_plain = torch.ones(
        (num_local_experts, fc1_out, hidden_sf_cols),
        dtype=_E8M0_SCALE_DTYPE,
        device="cuda",
    )
    fc1_sf_swizzled = [to_blocked(fc1_sf_plain[e]) for e in range(num_local_experts)]
    fc1_weight_sf = _stack_byte_reinterpretable_tensors(fc1_sf_swizzled, dim=0).view(
        num_local_experts, fc1_sf_swizzled[0].numel()
    )

    fc2_sf_plain = torch.ones(
        (num_local_experts, hidden, intermediate_sf_cols),
        dtype=_E8M0_SCALE_DTYPE,
        device="cuda",
    )
    fc2_sf_swizzled = [to_blocked(fc2_sf_plain[e]) for e in range(num_local_experts)]
    fc2_weight_sf = _stack_byte_reinterpretable_tensors(fc2_sf_swizzled, dim=0).view(
        num_local_experts, fc2_sf_swizzled[0].numel()
    )

    # Perf-style constant per-tensor dequant scales (driver perf_run branch).
    fc1_activation_dequant_scale = make_fp8_per_tensor_dequant_scale(data_dtype, (1,))
    fc1_weight_dequant_scale = make_fp8_per_tensor_dequant_scale(
        data_dtype, (num_local_experts,)
    )
    fc2_activation_dequant_scale = make_fp8_per_tensor_dequant_scale(data_dtype, (1,))
    fc2_weight_dequant_scale = make_fp8_per_tensor_dequant_scale(
        data_dtype, (num_local_experts,)
    )

    return (
        (
            fc1_weight,
            fc1_weight_sf,
            fc1_activation_dequant_scale,
            fc1_weight_dequant_scale,
        ),
        (
            fc2_weight,
            fc2_weight_sf,
            fc2_activation_dequant_scale,
            fc2_weight_dequant_scale,
        ),
    )


def create_dummy_inputs(
    rank: int,
    world_size: int,
    num_total_experts: int,
    num_max_tokens: int,
    num_tokens: int,
    num_topk: int,
    hidden: int,
    intermediate: int,
    *,
    kind: HopperFp8Kind = "fp8_e4m3",
    fp8_scale_mode: Literal["per_tensor", "blockwise"] = "per_tensor",
    swap_ab: bool = False,
    gate_up_clamp: Optional[float] = None,
    activation_clamp: Optional[float] = None,
    seed: int = 0,
) -> tuple[
    torch.Tensor,
    TransformedFp8Weights,
    TransformedFp8Weights,
    MegaMoEHopperFp8SymmBuffer,
]:
    """Allocate symm buffer, FP8 weights, and stage activations + routing."""
    if num_tokens < 0 or num_tokens > num_max_tokens:
        raise ValueError(
            f"num_tokens must be in [0, {num_max_tokens}], got {num_tokens}."
        )

    from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.hopper_moe_utils import (
        create_fp8_tensor,
        make_constant_block_scale,
    )

    num_local_experts = num_total_experts // world_size
    clamp = resolve_gate_up_clamp(
        gate_up_clamp=gate_up_clamp,
        activation_clamp=activation_clamp,
    )

    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed + rank)

    symm_buffer = get_symm_buffer_for_hopper_fp8_mega_moe(
        num_total_experts,
        num_max_tokens,
        num_topk,
        hidden,
        intermediate,
        rank,
        world_size,
        kind=kind,
        fp8_scale_mode=fp8_scale_mode,
        swap_ab=swap_ab,
        gate_up_clamp=clamp,
    )

    transformed_l1, transformed_l2 = _create_dummy_weights(
        num_local_experts,
        hidden,
        intermediate,
        gen,
        kind=kind,
        fp8_scale_mode=fp8_scale_mode,
    )

    data_dtype = symm_buffer._frontend.config.torch_ab_dtype
    activation = create_fp8_tensor(
        (num_tokens, hidden),
        data_dtype,
        perf_run=True,
        nonzero_value=0.5,
        generator=gen,
        perf_positive_only=True,
    )

    scores = torch.randn(
        num_tokens,
        num_total_experts,
        device="cuda",
        dtype=torch.float32,
    )
    topk_weights, topk_idx = torch.topk(
        scores,
        num_topk,
        dim=-1,
        largest=True,
        sorted=False,
    )

    symm_buffer.x[:num_tokens].view(torch.uint8).copy_(
        activation.view(torch.uint8),
    )
    if fp8_scale_mode == "blockwise":
        sf_cols = hidden // _FP8_BLOCK_SCALE_K
        activation_sf = make_constant_block_scale(data_dtype, (num_tokens, sf_cols))
        symm_buffer.x_sf[:num_tokens, :sf_cols].copy_(activation_sf)
    else:
        sf_cols = _ceil_div(hidden, _FP8_E8M0_SF_VEC_SIZE)
        activation_sf = torch.ones(
            (num_tokens, sf_cols), dtype=_E8M0_SCALE_DTYPE, device="cuda"
        )
        symm_buffer.x_sf[:num_tokens, :sf_cols].view(torch.uint8).copy_(
            activation_sf.view(torch.uint8),
        )
    symm_buffer.topk_idx[:num_tokens].copy_(topk_idx.to(torch.int64))
    # Mask pad rows (and stale routes from a previous larger staging): the
    # launch covers the full buffer and relies on topk_idx[n:] == -1.
    symm_buffer.topk_idx[num_tokens:].fill_(-1)
    symm_buffer.topk_weights[:num_tokens].copy_(topk_weights.to(torch.float32))

    y = torch.empty(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    return y, transformed_l1, transformed_l2, symm_buffer


def _main() -> None:
    """Minimal torchrun smoke for the SM90 FP8 MegaMoE thin API."""
    import torch.distributed as dist

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if world_size > 1 or not bool(int(os.environ.get("MEGA_NO_DIST", "0"))):
        torch.cuda.set_device(local_rank)

    HIDDEN = 2048
    INTERMEDIATE = 1024
    NUM_TOKENS = 128
    NUM_MAX_TOKENS = 128
    NUM_TOPK = 4
    NUM_EXPERTS = 32
    GATE_UP_CLAMP = 10.0
    FP8_SCALE_MODE: Literal["per_tensor", "blockwise"] = (
        "blockwise"
        if os.environ.get("MEGA_FP8_SCALE_MODE", "per_tensor") == "blockwise"
        else "per_tensor"
    )
    SWAP_AB = bool(int(os.environ.get("MEGA_FP8_SWAP_AB", "0")))

    rank, world_size = init_dist()
    symm_buffer = None

    try:
        y, transformed_l1, transformed_l2, symm_buffer = create_dummy_inputs(
            rank,
            world_size,
            NUM_EXPERTS,
            NUM_MAX_TOKENS,
            NUM_TOKENS,
            NUM_TOPK,
            HIDDEN,
            INTERMEDIATE,
            fp8_scale_mode=FP8_SCALE_MODE,
            swap_ab=SWAP_AB,
            gate_up_clamp=GATE_UP_CLAMP,
            seed=0,
        )

        hopper_fp8_mega_moe(
            y,
            transformed_l1,
            transformed_l2,
            symm_buffer,
            num_tokens=NUM_TOKENS,
            gate_up_clamp=GATE_UP_CLAMP,
        )
        torch.cuda.synchronize()

        if rank == 0:
            print("ok")
            print("y:", y.shape, y.dtype)
    finally:
        if symm_buffer is not None:
            symm_buffer.destroy()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        no_dist = bool(int(os.environ.get("MEGA_NO_DIST", "0")))
        if not no_dist and dist.is_initialized():
            from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.comm.bootstrap import (
                finalize_dist_and_nvshmem,
            )

            finalize_dist_and_nvshmem()


if __name__ == "__main__":
    _main()
