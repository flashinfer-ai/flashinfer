"""SM90 (Hopper) pull-style FP8 mega-MoE kernel config."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class Sm90_Fp8_Fp8_Bf16_PullCutedsl_MegaMoeConfig:
    """Kernel params for ``shims.sm90.cutedsl_megamoe.hopper_fp8_mega_moe``.

    ``intermediate_size`` is the post-SwiGLU width, matching the SM100 configs
    and SGLang.  The Hopper FP8 kernel's full FC1 gate+up width is derived
    internally as ``2 * intermediate_size``.

    ``fp8_scale_mode`` selects the scale ABI:

    * ``per_tensor``: one static fp32 dequant scale per activation stream and
      one per expert weight (legacy E8M0 SF wire is dispatched but unused by
      the GEMM dequantization).
    * ``blockwise``: DeepGEMM-style fp32 block scales — per token/128-block
      for activations, per 128x128 block for weights. Requires MMA tile K=128.

    ``fc1_activation_dequant_scale`` / ``fc2_activation_dequant_scale`` are
    the per-tensor-mode static calibration scalars (dequant convention:
    ``fp32 ~= fp8_payload * scale``).  They MUST be identical on every EP rank
    — the kernel dequantizes tokens received from peers with the LOCAL rank's
    copy — so derive them from offline calibration, not per-batch amax.
    Ignored in blockwise mode (scales are derived per block at staging /
    preprocess time).

    Expert weights must be kernel-ready FP8 at launch; supply bf16
    ``MoEWeightPack`` and enable ``MegaConfig.preprocess_weights`` (default),
    or pass kernel-ready transformed weights with ``preprocess_weights=False``.

    Launch tuning is resolved through the ``knobs`` field (knob cache /
    heuristic table / explicit dict / ``"auto"`` autotune — see the field
    comment below) or, mutually exclusively, through the explicit geometry
    fields (``swap_ab`` / ``pingpong`` / ``mma_tiler_mnk`` /
    ``cluster_shape_mnk``).
    """

    intermediate_size: int
    top_k: int
    kernel_name: str = "sm90_fp8_fp8_bf16_pull_cutedsl"
    kind: Literal["fp8_e4m3", "fp8_e5m2"] = "fp8_e4m3"
    fp8_scale_mode: Literal["per_tensor", "blockwise"] = "per_tensor"
    fp8_accum_mode: Literal["1xacc", "2xacc"] = "1xacc"
    # Kernel tuning knobs (see kernel_src...pull_style_cutedsl_megakernel
    # shim/tuner.py).  None -> knob-cache lookup, else the drop's
    # token-bucket heuristic table; a dict applies those knobs; "auto" runs
    # the collective autotune sweep at the first compute (never inside a
    # serving engine — tune offline with python -m flashinfer.moe_ep.tune).
    # Mutually exclusive with the explicit geometry fields below.
    knobs: dict | str | None = None
    # Launch geometry / scheduling: leave ALL of swap_ab / pingpong /
    # mma_tiler_mnk / cluster_shape_mnk as None to use the drop driver's
    # token-bucket heuristics (keyed on fp8_scale_mode and max tokens per
    # rank); setting any one switches to manual mode with the drop driver's
    # defaults for the rest (swap_ab=False, pingpong=False, (64, 128, 128)
    # native ((64, 256, 128) blockwise) / (256, 32, 128) swap-AB / (128, 32,
    # 128) swap-AB ping-pong, cluster (1, 1, 1)).  Blockwise needs N=256
    # native / M=256 swap-AB tiles and no ping-pong.
    swap_ab: bool | None = None
    pingpong: bool | None = None
    mma_tiler_mnk: tuple[int, int, int] | None = None
    cluster_shape_mnk: tuple[int, int, int] | None = None
    # Scheduler token-tile assignment; "atomic_counter" is the drop's
    # perf-run setting (run_perf_test.sh), "static" the kernel default.
    load_balance_mode: Literal["static", "atomic_counter"] = "static"
    gate_up_clamp: float | None = None
    activation_clamp: float | None = None
    fast_math: bool = True
    enable_in_kernel_fc2_reduce: bool = False
    # Legacy alias: True maps to token_back_mode="reuse_dispatch_warps".
    token_back_by_dispatch: bool = False
    # Explicit token-back placement; overrides token_back_by_dispatch when set.
    token_back_mode: (
        Literal["epi_warps", "standalone_warps", "reuse_dispatch_warps"] | None
    ) = None
    # Wire-level top-k dedup on dispatch: a token routed to several experts on
    # the same remote rank crosses NVLink once; duplicate pool rows are
    # re-materialized locally from the carrier row (bit-exact either way).
    # COLLECTIVE: changes the route-word wire format, so it MUST match on
    # every EP rank (like the geometry knobs).
    dedup_dispatch: bool = False
    # Combine dedup: fc2 rows of one (src_rank, src_token) group are
    # pre-reduced in fp32 on the expert rank; one row per contributing rank
    # crosses the wire.  Requires token_back_mode="reuse_dispatch_warps";
    # COLLECTIVE like dedup_dispatch.
    grouped_token_back: bool = False
    # Combine wire format: "bf16" (default) or per-32 e8m0 fp8
    # ("32e4m3xe8m0" / "32e5m2xe8m0"; halved return bytes, receiver
    # dequantizes to fp32 before accumulating).  Quantized formats require
    # grouped_token_back.  COLLECTIVE.
    combine_format: Literal["bf16", "32e4m3xe8m0", "32e5m2xe8m0"] = "bf16"
    # Provider rank deduplication: "dispatch" sends each source token once
    # per expert rank; "both" also returns one rank partial per token and
    # rank (needs token_back_mode="reuse_dispatch_warps").  Excludes
    # dedup_dispatch / grouped_token_back and the in-kernel reduce.
    # COLLECTIVE.  ``balanced_rank_routes`` declares routing balanced across
    # ranks (whole-token inference relies on it).
    rank_dedup: Literal["off", "dispatch", "both"] = "off"
    rank_return_dtype: Literal["bf16", "fp32"] = "bf16"
    rank_combine_min_copies: int = 3
    rank_ragged_stripe_rows: int = 0
    whole_token_inference: bool = False
    balanced_rank_routes: bool = False
    # FC1 weight storage: "interleaved" (8-row gate/up interleave, offline)
    # or "canonical_tma" (canonical gate || up rows; the kernel's TMA
    # gathers the interleave on load).  Preprocessing and the kernel must
    # agree; output-invariant.
    fc1_weight_layout: Literal["interleaved", "canonical_tma"] = "interleaved"
    # How many of the 4 dispatch warps do token-comm work at all (1/2/4);
    # the rest stay fully idle (reserved for future in-kernel work).  The
    # physical warp layout stays at 4.  Output-invariant work partitioning
    # (rank-local -- no cross-rank agreement needed).
    active_dispatch_warps: int = 1
    # Size the dispatch pull buffer by the active dispatch warps only (the
    # idle warps' slots otherwise cost 3 x hidden bytes of AB-stage SMEM per
    # CTA).  Output-invariant; False restores the 4-slot buffer for A/B.
    # knobs="auto" ignores this field and tunes the pull buffer.
    compact_pull_buffer: bool = True
    # Dispatch-pull rows in flight per active dispatch warp and the per-pass
    # rotation of the warp -> row assignment (output-invariant tactic fields).
    # None follows the resolved tactic (knob cache / heuristic / dict), else
    # the serial, unrotated pull; an explicit value wins.  A batch > 1 uses
    # the 4-slot pull buffer (overriding compact_pull_buffer) and needs
    # epi_warps token-back without dedup_dispatch / grouped_token_back and
    # dispatch_pull_batch * active_dispatch_warps <= 4; rotation needs
    # epi_warps token-back.  Explicit values are incompatible with knobs="auto".
    dispatch_pull_batch: int | None = None
    dispatch_pull_rotate: bool | None = None
    # Empty-warp FC1 store offload (self-gating to non-swap non-ping-pong
    # with register headroom; falls back to early fc1_done publication).
    fc1_store_offload: bool = True
    fc1_early_done_publish: bool = False
    # Fold TMA-A/TMA-B/scheduler into the three idle dispatch-warpgroup slots
    # and drop the producer warpgroup (needs active_dispatch_warps == 1; no
    # epi_aux warp, so the FC1 store offload is replaced by early publish).
    fold_producer_warps: bool = True
    # Training forward: keep the raw pre-SwiGLU fc1 gate+up (BF16, expert-major
    # pool with 128-row expert segments) -- read it back from the workspace's
    # ``fc1_c`` after compute().  Default off (compiled out).
    generate_c: bool = False
    # Tail-split pair tasks for the odd tail cluster block of an expert (both
    # CTAs of a 2-CTA token cluster compute the single valid token tile
    # against adjacent weight tiles).  None follows the heuristic table's
    # per-bucket choice; True/False forces it.  Legal only with swap-AB cga
    # (1, 2, 1) or non-swap cga (2, 1, 1).  Output-invariant.
    tail_split_pairs: bool | None = None
    # Launch-order-independent dispatch slots: the expert-major pool row
    # order (and ``fc1_c``) repeats bit for bit across launches.  Rejects
    # enable_in_kernel_fc2_reduce, dedup_dispatch and grouped_token_back;
    # single-node only.
    deterministic: bool = False
    # Per-tensor static calibration scales (see class docstring).
    fc1_activation_dequant_scale: float = 1.0
    fc2_activation_dequant_scale: float = 1.0
