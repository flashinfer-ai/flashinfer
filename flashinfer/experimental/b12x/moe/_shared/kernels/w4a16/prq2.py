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
    seed_words,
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
    if group_size == 256:
        raise ValueError("PRQ2 G256 requires row planes")
    _validate_prq2_matrix(seeds, scales, group_size=group_size)
    e, n, k8 = seeds.shape
    k = k8 * 8
    words = seed_words(seeds, torch.int32).permute(0, 2, 1)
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
    if group_size == 256 and k % group_size:
        raise ValueError("PRQ G256 requires K divisible by 256")
    # A partial last G128 group covers a K64 tail on row planes.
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
    row_planes: bool = False,
    w2_group_size: int | None = None,
    codec: str = "p2",
    p1_codebook: str | None = None,
    w13_weight_scale_2: torch.Tensor | None = None,
    w2_weight_scale_2: torch.Tensor | None = None,
) -> PreparedW4A16MoeWeights:
    """Prepare PRQ2 experts without expanding the weight matrices.

    Native rows keep the source order, including up-first gated FC1 rows.
    All codecs support this layout for A16 and A4. Gated FC2 admits K64 tails.
    Only P2 with matching groups up to G128 supports paired rows. This layout
    uses gate-first order and requires H and I divisible by 128.
    ``w13_weight_scale_2`` / ``w2_weight_scale_2``: optional FP32 weight scale_2,
    ``[E]`` or one value, that become the per-expert global scales (None: 1).
    """
    if codec not in ("p1", "p2", "p3"):
        raise ValueError("PRQ W4A16 MoE supports codecs p1, p2 and p3")
    p1 = codec == "p1"
    if p1 and p1_codebook is None:
        p1_codebook = p1_default_codebook()
    if codec != "p2" and not row_planes:
        raise ValueError(f"PRQ codec {codec!r} requires row planes")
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
    if w2_group_size != group_size and (
        (group_size, w2_group_size) != (128, 64) or not row_planes
    ):
        raise ValueError("PRQ2 FC2 G64 requires row planes with FC1 G128")
    if (
        min(hidden_size, intermediate_size, num_experts) <= 0
        or hidden_size % 128
        # Gated row packing admits I % 64 (FC1 N = 2I); ReLU2 FC1 N = I needs 128-row tiles.
        or intermediate_size % (64 if row_planes and gated else 128)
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
    w13_seeds, w2_seeds = (seed_words(s, word) for s in (w13_seeds, w2_seeds))
    if row_planes:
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
            # Paired packing is P2 only, so the seeds are uint16 words here;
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
    if not row_planes:
        scale_format = f"prq2_g{group_size}"
    elif p1:
        scale_format = p1_rows_scale_format(
            p1_codebook, w2_group_size != group_size, group_size
        )
    else:
        scale_format = f"prq{codec[1:]}_r{group_size}"
        if w2_group_size != group_size:
            scale_format += "_w2g64"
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
        scale_format=scale_format,
    )
