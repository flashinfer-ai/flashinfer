"""PRQ dense weights: seed bytes and signed E4M3 block scales, packed without dequantization."""

from dataclasses import dataclass

import torch

from b12x._lib.prq_codec import (
    e4m3_has_nan,
    p1_default_codebook,
    seed_bytes_error,
    weight_scale_2_error,
)
from b12x._lib.quant.block_codec import (
    PRQ_GROUP_SIZES,
    prq_codec_name,
    prq_scale_unit,
)

from ._iq2_xs import BlockQuantLinearWeight


@dataclass(frozen=True)
class PRQLinearWeight(BlockQuantLinearWeight):
    """BlockQuantLinearWeight of a PRQ codec, with the PRQ global scales.

    PRQ2 G128 uses the IQ2_XXS geometry with two signed E4M3 metadata bytes.
    PRQ1 (P1) G128 uses [N/B,K/256,B,32] seed tiles and the PRQ2 metadata.
    PRQ G32/G16 metadata is [K/128,N,128/G] signed E4M3 bytes.
    PRQ with K % 256 != 0 (K % 64 == 0) adds K64 tail units per B-row block
    and a partial metadata unit (see pack_prq2_weight).
    """

    codec: str = "prq2"
    # PRQ W2-s A4 prefill (b12x._lib.prq_codec.w2s_scale_table): FP32 [36] = [G, G, 0, 0, T_G]:
    # the A4 alpha with activation global 1, the table global and the 128-byte LUT; None: W1.
    w2s_alpha: torch.Tensor | None = None
    # PRQ per-tensor FP32 scale_2 [1], applied in the GEMM alpha; None: 1.
    weight_scale_2: torch.Tensor | None = None

    @property
    def global_scale_kind(self) -> str:
        if self.w2s_alpha is not None:
            return "w2s"
        return "none" if self.weight_scale_2 is None else "multiplier"


def _own_storage(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` itself when it owns exactly its storage, else a compact copy,
    so a packed plane never keeps a larger caller buffer (a checkpoint) alive."""
    if tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size():
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def pack_prq2_weight(
    seeds: torch.Tensor,
    scales: torch.Tensor,
    *,
    codec: str = "prq2",
    p1_codebook: str | None = None,
    w2s_global: torch.Tensor | None = None,
    weight_scale_2: torch.Tensor | None = None,
) -> PRQLinearWeight:
    """Retile PRQ seeds and signed E4M3 scales without dequantization.

    Seeds are uint8 bytes: PRQ2 one 16-bit seed per K8, P1 (``codec='prq1'``)
    one per K16, P3 (``codec='prq3'``) one 12-bit seed per K4 packed as uint8
    ``[N,3K/8]`` (b12x._lib.prq_codec.pack_p3_seeds(s).view(torch.uint8)). Stored rows are retiled as
    ``[N/B, K/256, B, row_bytes]`` with row_bytes 64 (P2), 32 (P1), 96 (P3).
    The scale shape ``[N, K/G]`` selects the group G of 128, 32 or 16 weights.
    G128 metadata is ``[K/256, N, 2]``; G32 and G16 metadata is
    ``[K/128, N, 128/G]`` (codec ``'<codec>_g32'`` or ``'<codec>_g16'``).
    P1 ``p1_codebook`` ("dual32", "lcg64", "knuth64"; None: dual32 or the test
    override B12X_PRQ1_PRNG) is always a codec suffix: ``'prq1_dual32'``,
    ``'prq1_g32_knuth64'``.

    K needs only K % 64 == 0. With a K tail (K % 256 != 0) every block of B
    rows stores its whole K256 blocks as above, then the tail as K64 units
    ``[K%256/64, B, row_bytes/4]``. The scales are ``[N, ceil(K/G)]`` (a
    partial last group covers the tail); the metadata stores the whole units,
    then one partial unit ``[N, ceil((K % unit) / G)]``
    (b12x._lib.quant.block_codec.prq_metadata_shape). Nothing is padded.
    """
    from ._a16 import _check_tensor
    from ._tuning import dense_storage_bytes

    if codec not in ("prq2", "prq1", "prq3"):
        raise ValueError(f"unsupported PRQ dense codec {codec!r}")
    if p1_codebook is None:
        p1_codebook = p1_default_codebook() if codec == "prq1" else "dual32"
    name = codec.upper()
    row_bytes = dense_storage_bytes(codec, 256)  # seed bytes per row and K256
    shape_text = "[N,3K/8]" if codec == "prq3" else f"[N,K/{256 // row_bytes}]"
    error = seed_bytes_error(name, shape_text, seeds)
    if error:
        raise ValueError(error)
    if seeds.device.type != "cuda":
        raise ValueError(f"{name} weights must be on CUDA")
    _check_tensor(f"{name} seeds", seeds, seeds.device, torch.uint8)
    if scales is None:
        raise ValueError(f"{name} requires signed E4M3 scales")
    _check_tensor(f"{name} scales", scales, seeds.device, torch.float8_e4m3fn)
    if seeds.ndim != 2 or min(seeds.shape) <= 0:
        raise ValueError(f"{name} seeds must have positive shape {shape_text}")
    n = seeds.shape[0]
    stored = seeds.shape[1] * seeds.element_size()  # seed bytes per row
    k = stored * 256 // row_bytes
    if stored * 256 % row_bytes or n % 8 or k % 64:
        raise ValueError(f"{name} dense weights require N8 and K64 alignment")
    group = next(
        (
            g
            for g in PRQ_GROUP_SIZES
            if scales.ndim == 2 and scales.shape == (n, (k + g - 1) // g)
        ),
        None,
    )
    if group is None:
        raise ValueError(f"{name} scales must have shape [N,K/G] for G128, G32 or G16")
    with torch.cuda.device(seeds.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"{name} weight packing must precede CUDA graph capture")
    if e4m3_has_nan(scales):
        raise ValueError(f"{name} scales must be finite")
    tile_n = 128 if n % 128 == 0 else 8
    seed_bytes = seeds.view(torch.uint8)
    bulk = k // 256 * row_bytes  # seed bytes per row in whole K256 blocks
    values = (
        seed_bytes[:, :bulk]
        .reshape(n // tile_n, tile_n, k // 256, row_bytes)
        .permute(0, 2, 1, 3)
        .reshape(n // tile_n, tile_n * bulk)
    )
    if k % 256:
        tail = (
            seed_bytes[:, bulk:]
            .reshape(n // tile_n, tile_n, k % 256 // 64, row_bytes // 4)
            .permute(0, 2, 1, 3)
            .reshape(n // tile_n, tile_n * (stored - bulk))
        )
        values = torch.cat((values, tail), dim=1)
    values = _own_storage(values.contiguous().view(n, stored))
    # A P1 name always names its codebook, dual32 too, so a later
    # B12X_PRQ1_PRNG cannot change how these bytes decode. Only names packed by
    # older builds lack the suffix (they follow the default codebook).
    p1_dual32 = codec == "prq1" and p1_codebook == "dual32"
    codec = prq_codec_name(codec, group, p1_codebook) + ("_dual32" if p1_dual32 else "")
    unit_k, unit_bytes = prq_scale_unit(codec)
    scale_bytes = scales.view(torch.uint8)
    full = k // unit_k * unit_bytes  # scale bytes per row in whole units
    metadata = (
        scale_bytes[:, :full].reshape(n, k // unit_k, unit_bytes).permute(1, 0, 2)
    )
    if k % unit_k:
        metadata = torch.cat((metadata.reshape(-1), scale_bytes[:, full:].reshape(-1)))
    metadata = _own_storage(metadata.contiguous())
    if w2s_global is not None and w2s_global.dtype != torch.float32:
        # W2-s: one FP32 global G = A_w / 2688 (b12x._lib.prq_codec.w2s_global).
        raise ValueError(f"{name} W2-s global must be float32, got {w2s_global.dtype}")
    if weight_scale_2 is not None:
        error = weight_scale_2_error(name, weight_scale_2, (1,))
        if error:
            raise TypeError(error)
        if w2s_global is not None:
            raise ValueError(f"{name} weight_scale_2 is not supported with W2-s")
    w2s_alpha = None
    # Normal tensors without autograd history, also under inference_mode.
    with torch.inference_mode(False), torch.no_grad():
        if w2s_global is not None:
            g = w2s_global.to(seeds.device).reshape(-1)
            if g.numel() != 1 or not bool((torch.isfinite(g) & (g > 0)).all()):
                raise ValueError(
                    f"{name} W2-s global must be one finite positive FP32 value"
                )
            # [G, G, 0, 0, T_G]: A4 alpha (activation global 1), table global,
            # padding (T_G at byte 16 for cp.async) and the 128-byte per-weight
            # LUT T_G[|g|] (b12x._lib.prq_codec.w2s_scale_table) as 32 FP32 words.
            from b12x._lib.prq_codec import w2s_scale_table

            table = w2s_scale_table(g.cpu()).reshape(128).view(torch.float32)
            w2s_alpha = torch.cat((g.repeat(2), g.new_zeros(2), table.to(g.device)))
        if weight_scale_2 is not None:
            weight_scale_2 = weight_scale_2.to(seeds.device).reshape(1).clone()
            if not bool((torch.isfinite(weight_scale_2) & (weight_scale_2 > 0)).all()):
                raise ValueError(f"{name} weight_scale_2 must be finite and positive")
    return PRQLinearWeight(values, metadata, k, n, codec, w2s_alpha, weight_scale_2)
