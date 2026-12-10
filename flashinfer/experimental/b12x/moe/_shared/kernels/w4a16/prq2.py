"""Compact PRQ2 seed and signed-scale preparation for fused BF16 MoE."""

from __future__ import annotations

import torch

from b12x._lib.prq_codec import (
    PRQ_CODECS,
    PRQ_GROUP_SIZES as SCALE_GROUPS,
    e4m3_has_nan,
    p1_default_codebook,
    p1_rows_scale_format,
    seed_bytes_error,
    weight_scale_2_error,
)

from .prepare import PreparedW4A16MoeWeights, _make_workspace


def pack_prq2_matrix(
    seeds: torch.Tensor, scales: torch.Tensor, *, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair output rows r/r+8 and retain two uint16 seeds per K16 word.

    The packed planes are uint32[E,K/16,N/16,8,2] seeds and
    uint8[E,K/G,N/16,8,2] scales. Each seed still represents eight weights.
    """
    _validate_prq2_matrix(seeds, scales, group_size=group_size)
    e, n, k8 = seeds.shape
    k = k8 * 8
    seeds = seeds.contiguous()
    if seeds.data_ptr() % 4:  # an int32 view needs a 4-byte-aligned address
        seeds = seeds.clone()
    words = seeds.view(torch.int32).permute(0, 2, 1)
    words = words.reshape(e, k // 16, n // 16, 2, 8).transpose(-2, -1).contiguous()
    metadata = scales.view(torch.uint8).permute(0, 2, 1)
    metadata = (
        metadata.reshape(e, k // group_size, n // 16, 2, 8)
        .transpose(-2, -1)
        .contiguous()
    )
    return words.reshape(-1), metadata.reshape(-1)


def _validate_prq2_matrix(seeds, scales, *, group_size, k_alignment=128, codec="p2"):
    nc = PRQ_CODECS[codec]
    if type(group_size) is not int or group_size not in SCALE_GROUPS:
        raise ValueError(f"PRQ2 scale group must be one of {SCALE_GROUPS}")
    seed_dtype = torch.int32 if codec == "p3" else torch.uint16
    if seeds.dtype != seed_dtype or seeds.ndim != 3:
        raise ValueError(f"PRQ {codec} seeds must be {seed_dtype} [E,N,seed columns]")
    e, n, cols = seeds.shape
    # Seed bytes per row -> K (P3: 3 int32 per 32 weights).
    k = cols * seeds.element_size() * 8 * nc.values_per_seed // nc.seed_bits
    if min(e, n, k) <= 0 or n % 16 or k % k_alignment:
        raise ValueError(
            f"PRQ2 requires positive dimensions, N divisible by 16 and K by {k_alignment}"
        )
    # A partial last group covers a K tail (K % G != 0, row planes only).
    if scales.dtype != torch.float8_e4m3fn or tuple(scales.shape) != (
        e,
        n,
        (k + group_size - 1) // group_size,
    ):
        raise ValueError("PRQ2 scales must be signed E4M3 [E,N,ceil(K/G)]")
    if scales.device != seeds.device:
        raise ValueError("PRQ2 seeds and scales must share one device")
    if e4m3_has_nan(scales):
        raise ValueError("PRQ2 scales must be finite")


def _expert_scale_2(scale_2: torch.Tensor | None, e: int, device) -> torch.Tensor:
    """A new float32 [E] copy of one value or one value per expert (ones if None)."""
    if scale_2 is not None:
        error = weight_scale_2_error("PRQ", scale_2, (1, e))
        if error:
            raise TypeError(error)
    # A normal tensor, also when the caller runs under inference_mode.
    with torch.inference_mode(False), torch.no_grad():
        if scale_2 is None:
            return torch.ones(e, dtype=torch.float32, device=device)
        value = scale_2.to(device).reshape(-1).expand(e).clone()
    if not bool((torch.isfinite(value) & (value > 0)).all()):
        raise ValueError("PRQ weight_scale_2 must be finite and positive")
    return value


def prepare_prq2_moe_weights(
    w13_seeds: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_seeds: torch.Tensor,
    w2_scales: torch.Tensor,
    *,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    activation: str,
    group_size: int = 128,
    w13_layout: str = "w13",
    activation_mode: str = "a16",
    w2_group_size: int | None = None,
    codec: str = "p2",
    p1_codebook: str | None = None,
    w13_weight_scale_2: torch.Tensor | None = None,
    w2_weight_scale_2: torch.Tensor | None = None,
) -> PreparedW4A16MoeWeights:
    """Prepare PRQ2 experts without expanding the weight matrices.

    ReLU2 experts use w13/w31 source order. Gated SiLU and GELU-tanh experts use
    up-first FC1 rows ``[up, gate]`` (``w13``), seeds uint8 [E,2I,H/4]. A4 keeps those rows
    in place (the W2A16 kernel rotates them); the A16 paired copy is gate-first.
    ``w2_group_size`` 64 (A4 only, with G128) gives FC2 one scale per 64 weights
    and admits I divisible by 64 (scale format prq2_r128_w2g64).
    Seeds are uint8 bytes of the little-endian seed words (P2 uint8[E,N,K/4]).
    ``codec`` "p1" (PRQ1, b12x._lib.prq_codec.P1) takes seeds uint8[E,N,K/8]
    (one seed per 16 weights, seed codebook ``p1_codebook``: dual32, lcg64 or
    knuth64; None = the default codebook, prq_codec.p1_default_codebook), A4 planes, FC1 G128 (scale format prq1_r128[_w2g64] for dual32,
    prq1_<codebook>_r128[_w2g64] otherwise) or G32/G16 (below); its planes are
    kept as int16 views.
    ``codec`` "p3" (PRQ3, b12x._lib.prq_codec.P3) takes packed 12-bit seeds
    uint8[E,N,3K/8] (pack_p3_seeds: 8 seeds in 12 bytes per 32 weights), A4
    planes, FC1 G128 (scale format prq3_r128[_w2g64]); planes stay int32 and
    are told apart from P2 by their seed columns (3K/32, not K/16).
    P2 A4 also takes G32 and G16 (P2_B32 / P2_B16, FC1 and FC2 the same G, H % 128
    == 0, I % 64 == 0): scale formats prq2_r32 / prq2_r16, A4 loop and staged
    phases only.  P1 A4 takes G32 and G16 the same way (P1_B32 / P1_B16, scale
    formats prq1_r32 / prq1_r16; A4 loop, staged phases, and the A16 route).
    A4 planes take I % 64 with every FC2 group: G128 FC2 rows with I % 128 == 64
    have a partial last group (scales [E,H,ceil(I/128)]) and run only in the fused
    W4A16 loop. H stays % 128 (it is also the FC2 N of the 128-wide A4 tiles).
    The A16 paired planes keep H/I % 128.
    ``w13_weight_scale_2`` / ``w2_weight_scale_2``: optional FP32 weight scale_2,
    ``[E]`` or one value, that become the per-expert global scales (None: 1).
    """
    if codec not in ("p1", "p2", "p3"):
        raise ValueError("PRQ W4A16 MoE supports codecs p1, p2 and p3")
    p1 = codec == "p1"
    if p1 and p1_codebook is None:
        p1_codebook = p1_default_codebook()
    if codec != "p2" and (
        activation_mode != "a4" or (group_size != 128 and group_size not in (16, 32))
    ):
        raise ValueError(
            f"PRQ codec {codec!r} MoE requires A4 planes with FC1 G128, G32 or G16"
        )
    nc = PRQ_CODECS[codec]
    gated = activation in {"silu", "gelu_tanh"}
    if (
        activation not in {"relu2", "silu", "gelu_tanh"}
        or w13_layout not in {"w13", "w31"}
        or (gated and w13_layout != "w13")
    ):
        raise ValueError(
            "PRQ2 supports ReLU2 experts with w13/w31 source order, and "
            "SiLU/GELU-tanh experts with up-first (w13) FC1 rows"
        )
    w2_group_size = group_size if w2_group_size is None else w2_group_size
    small_groups = activation_mode == "a4" and group_size in (16, 32)
    if w2_group_size != group_size and (
        (group_size, w2_group_size) != (128, 64) or activation_mode != "a4"
    ):
        raise ValueError("PRQ2 FC2 G64 requires A4 planes with FC1 G128")
    if (
        min(hidden_size, intermediate_size, num_experts) <= 0
        or hidden_size % 128
        # Gated A4 admits I % 64 (FC1 N = 2I); ReLU2 FC1 N = I needs 128-row tiles.
        or intermediate_size % (64 if activation_mode == "a4" and gated else 128)
    ):
        raise ValueError(
            "PRQ2 fused MoE requires positive geometry and H/I divisible by 128"
        )
    for seeds in (w13_seeds, w2_seeds):
        error = seed_bytes_error(f"PRQ {codec}", "[E,N,bytes]", seeds)
        if error:
            raise ValueError(error)
    if not w13_seeds.is_cuda or any(
        t.device != w13_seeds.device for t in (w13_scales, w2_seeds, w2_scales)
    ):
        raise ValueError("PRQ2 preparation requires tensors on one CUDA device")
    # Seed bytes per row: P2 K/4, P1 K/8, P3 3K/8 (whole uint16 or int32 words).
    seed_item = 4 if codec == "p3" else 2
    if intermediate_size * nc.seed_bits % (8 * seed_item * nc.values_per_seed):
        raise ValueError(f"PRQ codec {codec!r} needs whole seed words per FC2 row")
    if tuple(w13_seeds.shape) != (
        num_experts,
        (2 if gated else 1) * intermediate_size,
        nc.seed_bytes(hidden_size),
    ) or tuple(w2_seeds.shape) != (
        num_experts,
        hidden_size,
        nc.seed_bytes(intermediate_size),
    ):
        raise ValueError("PRQ2 expert projection dimensions do not match")
    word = torch.int32 if codec == "p3" else torch.uint16
    # A non-contiguous or unaligned byte tensor gets one dense, aligned copy.
    w13_seeds, w2_seeds = (
        (
            s
            if s.is_contiguous() and s.data_ptr() % seed_item == 0
            else s.clone(memory_format=torch.contiguous_format)
        ).view(word)
        for s in (w13_seeds, w2_seeds)
    )
    if activation_mode not in {"a16", "a4"}:
        raise ValueError("PRQ2 activation_mode must be a16 or a4")
    if activation_mode == "a4":
        if group_size != 128 and group_size not in (16, 32):
            raise ValueError("PRQ A4 requires G128, G32 or G16")
        _validate_prq2_matrix(w13_seeds, w13_scales, group_size=group_size, codec=codec)
        _validate_prq2_matrix(
            w2_seeds, w2_scales, group_size=w2_group_size, k_alignment=64, codec=codec
        )
        from b12x.moe.fused_moe.weights import _aligned_prq2_a4_plane

        # Contiguous offset views can still violate reinterpretation/alignment.
        # P2: int32 seed pairs [E,N,K/16]; P1: int16 seeds [E,N,K/16];
        # P3: int32 packed seed words [E,N,3K/32].
        plane_dtype = torch.int16 if p1 else torch.int32
        q13 = _aligned_prq2_a4_plane(w13_seeds).view(plane_dtype)
        q2 = _aligned_prq2_a4_plane(w2_seeds).view(plane_dtype)
        s13 = _aligned_prq2_a4_plane(w13_scales).view(torch.uint8)
        s2 = _aligned_prq2_a4_plane(w2_scales).view(torch.uint8)
    else:
        if gated:
            # A16 is P2 only, so the seeds are uint16 words here;
            # pack_prq2_matrix checks shapes and values of the reordered rows.
            scale_cols = (hidden_size + group_size - 1) // group_size
            if w13_scales.dtype != torch.float8_e4m3fn or tuple(w13_scales.shape) != (
                num_experts,
                2 * intermediate_size,
                scale_cols,
            ):
                raise ValueError("PRQ2 scales must be signed E4M3 [E,N,ceil(K/G)]")
            # The paired copy uses the kernel-native gate-first row order.
            i = intermediate_size
            seeds, scales = w13_seeds.view(torch.int16), w13_scales.view(torch.uint8)
            w13_seeds = torch.cat((seeds[:, i:], seeds[:, :i]), 1).view(torch.uint16)
            w13_scales = torch.cat((scales[:, i:], scales[:, :i]), 1).view(
                torch.float8_e4m3fn
            )
        q13, s13 = pack_prq2_matrix(w13_seeds, w13_scales, group_size=group_size)
        q2, s2 = pack_prq2_matrix(w2_seeds, w2_scales, group_size=group_size)
    device = w13_seeds.device
    return PreparedW4A16MoeWeights(
        w13=q13,
        w13_scale=s13,
        w13_global_scale=_expert_scale_2(w13_weight_scale_2, num_experts, device),
        w2=q2,
        w2_scale=s2,
        w2_global_scale=_expert_scale_2(w2_weight_scale_2, num_experts, device),
        workspace=_make_workspace(w13_seeds.device),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        is_gated=gated,
        params_dtype=torch.bfloat16,
        fc1_tile_n=64,
        fc2_tile_n=64,
        source_format="prq2",
        w13_layout="packed",
        weight_layout="prq2",
        # A4 planes stay row-major; A16 M1 reads them in place (prq2_r128).
        scale_format=(
            p1_rows_scale_format(
                p1_codebook,
                w2_group_size != 128 and not small_groups,
                group_size if small_groups else 128,
            )
            if p1
            else f"prq3_r{group_size}"
            if codec == "p3" and small_groups
            else ("prq3_r128" if w2_group_size == 128 else "prq3_r128_w2g64")
            if codec == "p3"
            else f"prq2_r{group_size}"
            if small_groups
            else ("prq2_r128" if w2_group_size == 128 else "prq2_r128_w2g64")
            if activation_mode == "a4"
            else f"prq2_g{group_size}"
        ),
    )
