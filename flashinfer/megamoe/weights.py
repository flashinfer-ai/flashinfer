"""Offline FP4 weight preparation for SM90 MegaMoE.

Input weights are ``(packed, scales)`` in row-major ``[experts, N, K/2]``
and ``[experts, N, K/group_size]``. Packed bytes follow Marlin order: byte b in
each four-byte word stores K[b] high and K[b+4] low.
NVFP4 scales are raw unsigned E4M3 bytes per 16 elements; MXFP4 scales are
unsigned E8M0 bytes per 32 elements. L1 inputs have gate rows followed by up.

Callers convert checkpoint tensors to this format before calling the
transforms; FlashInfer does not read checkpoint layouts:

* Packing: common checkpoints (ModelOpt NVFP4, DeepSeek-V4 MXFP4) store K[2i]
  in the low nibble of byte i, which must be reordered to Marlin order.
* Scale range: the kernels decode FP4 times its scale into one E4M3 byte, so
  every product must stay inside E4M3. NVFP4 needs ``6 * scale <= 448``;
  MXFP4 needs ``2**-5 <= scale <= 2**6`` for groups with nonzero codes, because
  its decoder saturates large products and flushes subnormal ones to zero.
  MXFP4 preparation rejects out-of-range scales in groups with nonzero codes.
* Global scales: move each expert's excess into a per-expert FP32 multiplier
  (for example a power of two, which keeps the weights exact) and pass it as
  ``l1_global_scales`` / ``l2_global_scales`` at run time. L1 has one global
  per expert, so gate and up must share it.
"""

from typing import Literal, Tuple

import torch

MXFP4_TILE_ROWS = 128
MXFP4_TILE_BYTES = MXFP4_TILE_ROWS * 68
# Block-scaled FP8 (128x128 FP32 weight_scale_inv, e.g. GLM-5.3 / DeepSeek-V3):
# 16384 B swizzled FP8 tile + 128 B aligned trailer holding two FP32 scales
# ({scale_b_gate, scale_b_up} for L1 interleaved gate/up, {scale_b, scale_b} for L2).
FP8_BLOCK_TILE_BYTES = MXFP4_TILE_ROWS * 128 + 128


def _interleave_gate_up(t: torch.Tensor) -> torch.Tensor:
    e, n, *rest = t.shape
    gate, up = t[:, : n // 2], t[:, n // 2 :]
    return torch.stack(
        (gate.reshape(e, n // 16, 8, *rest), up.reshape(e, n // 16, 8, *rest)),
        dim=2,
    ).reshape(e, n, *rest)


def _braid_signs(rows: torch.Tensor) -> torch.Tensor:
    # Magnitude and sign positions are independent in the mode2 decoder.
    # Braid signs before arranging the format-specific row or tile layout.
    packed = rows[..., :64].reshape(*rows.shape[:-1], 16, 4)
    codes = torch.cat(((packed >> 4) & 15, packed & 15), dim=-1)
    signs = (codes >> 3)[..., [4, 0, 5, 1, 6, 2, 7, 3]]
    braided = (codes & 7) | (signs << 3)
    rows[..., :64] = (braided[..., 0::2] | (braided[..., 1::2] << 4)).reshape(
        *rows.shape[:-1], 64
    )
    return rows


def _validate_weights(weights, group_size):
    packed, scales = weights
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise ValueError("packed weights and raw scale bytes must have dtype uint8")
    if packed.ndim != 3 or scales.ndim != 3:
        raise ValueError("packed weights and scales must be 3-D")
    e, n, half_k = packed.shape
    k = half_k * 2
    if (
        min(e, n, k) <= 0
        or n % 128
        or k % 128
        or tuple(scales.shape) != (e, n, k // group_size)
    ):
        raise ValueError(
            "weights must contain complete N128/K128 tiles and matching scales"
        )
    if packed.device != scales.device:
        raise ValueError("weights and scales must be on the same device")
    return packed, scales


def _transform_one(weights, group_size, interleave, decode_tiles):
    packed, scales = _validate_weights(weights, group_size)
    e, n, half_k = packed.shape
    k = half_k * 2
    if interleave:
        packed, scales = _interleave_gate_up(packed), _interleave_gate_up(scales)
    rows = torch.zeros((e, n, k // 128, 80), dtype=torch.uint8, device=packed.device)
    rows[..., :64] = packed.reshape(e, n, k // 128, 64)
    rows[..., 64 : 64 + 128 // group_size] = scales.reshape(
        e, n, k // 128, 128 // group_size
    )
    rows = _braid_signs(rows)
    if not decode_tiles:
        return rows.reshape(e, n, k // 128 * 80).contiguous()
    # Chunk-major N128 tiles omit 12 padding bytes per row and keep each
    # decoder's 16-byte loads aligned. Tile index = n_tile * k_blocks + k.
    nt, kb = n // MXFP4_TILE_ROWS, k // 128
    tiled = rows.reshape(e, nt, MXFP4_TILE_ROWS, kb, 80).permute(0, 1, 3, 2, 4)
    fp4 = tiled[..., :64].reshape(e, nt, kb, MXFP4_TILE_ROWS, 4, 16)
    fp4 = fp4.permute(0, 1, 2, 4, 3, 5).reshape(e, nt * kb, MXFP4_TILE_ROWS * 64)
    sf = tiled[..., 64:68].reshape(e, nt * kb, MXFP4_TILE_ROWS * 4)
    return torch.cat((fp4, sf), dim=-1).contiguous()


def _validate_pair(l1_weights, l2_weights):
    p1, _ = l1_weights
    p2, _ = l2_weights
    if p1.ndim != 3 or p2.ndim != 3 or p1.shape[0] != p2.shape[0]:
        raise ValueError("L1 and L2 must contain the same expert count")
    if p1.shape[1] != p2.shape[2] * 4 or p1.shape[2] * 2 != p2.shape[1]:
        raise ValueError(
            "expected L1 [E, 2*intermediate, hidden/2] and L2 [E, hidden, intermediate/2]"
        )
    if p1.device != p2.device:
        raise ValueError("L1 and L2 weights must be on the same device")


def _transform(l1_weights, l2_weights, group_size, decode_tiles):
    _validate_pair(l1_weights, l2_weights)
    return (
        _transform_one(l1_weights, group_size, True, decode_tiles),
        _transform_one(l2_weights, group_size, False, decode_tiles),
    )


def transform_nvfp4_weights_for_mega_moe(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return braided NVFP4 weights for both fused and split SM90 kernels.

    Parameters
    ----------
    l1_weights : tuple[torch.Tensor, torch.Tensor]
        Packed UINT8 weights of shape ``[E, 2 * intermediate, hidden // 2]``
        in Marlin byte order and raw UINT8 E4M3 scale bytes per 16 values with
        ``6 * scale <= 448`` (see the module docs). Gate rows precede up rows.
    l2_weights : tuple[torch.Tensor, torch.Tensor]
        Packed UINT8 weights of shape ``[E, hidden, intermediate // 2]``
        in Marlin byte order and raw UINT8 E4M3 scale bytes per 16 values with
        ``6 * scale <= 448``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Contiguous L1 and L2 weight tensors in the kernel's packed layout,
        on the input device. Weight preparation runs before graph capture.
    """
    return _transform(l1_weights, l2_weights, 16, False)


def transform_mxfp4_weights_for_mega_moe(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    *,
    storage: Literal["mxfp4", "mxfp4_compact", "fp8"] = "mxfp4",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prepare MXFP4 weights for the SM90 fused kernel.

    Parameters
    ----------
    l1_weights : tuple[torch.Tensor, torch.Tensor]
        Packed UINT8 weights of shape ``[E, 2 * intermediate, hidden // 2]``
        in Marlin byte order and raw UINT8 E8M0 scale bytes per 32 values in
        ``[2**-5, 2**6]`` for groups with nonzero codes (see the module docs).
        Gate rows precede up rows.
    l2_weights : tuple[torch.Tensor, torch.Tensor]
        Packed UINT8 weights of shape ``[E, hidden, intermediate // 2]``
        in Marlin byte order and raw UINT8 E8M0 scale bytes per 32 values in
        ``[2**-5, 2**6]`` for groups with nonzero codes.
    storage : {"mxfp4", "mxfp4_compact", "fp8"}, optional
        Physical storage per N128/K128 tile: 8704 bytes for the default
        chunk-major layout, 8448 bytes for compact register-source decoding,
        or 16384 bytes for predecoded FP8. The latter two require CUDA inputs
        and a supported kernel plan; FP8 trades weight memory for less decoding.
        All layouts represent the same weights without additional quantization.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Contiguous L1 and L2 weight tensors in the kernel's packed layout,
        on the input device. Weight preparation runs before graph capture.

    Raises
    ------
    ValueError
        If the input layout, storage, device or nonzero-group scales are invalid.
    """
    if storage not in ("mxfp4", "mxfp4_compact", "fp8"):
        raise ValueError(f"unsupported MXFP4 storage: {storage}")
    _validate_pair(l1_weights, l2_weights)
    result = []
    for weights, interleave in ((l1_weights, True), (l2_weights, False)):
        packed, scales = _validate_weights(weights, 32)
        e, n, half_k = packed.shape
        nonzero = (packed.reshape(e, n, -1, 16) & 0x77).ne(0).any(dim=-1)
        if (((scales < 122) | (scales > 133)) & nonzero).any():
            raise ValueError(
                "nonzero MXFP4 groups require E8M0 scale bytes in [122, 133]"
            )
        if storage == "mxfp4":
            result.append(_transform_one(weights, 32, interleave, True))
            continue
        if not packed.is_cuda:
            raise ValueError(f"{storage} weight preparation requires CUDA inputs")
        from ..jit.megamoe import gen_megamoe_sm90_layout_module
        from ._jit import _get_jit_module

        normalized = torch.where(nonzero, scales, 127).contiguous()
        tile_bytes = 8448 if storage == "mxfp4_compact" else 16384
        output = torch.empty(
            (e, n // 128 * (half_k // 64), tile_bytes),
            dtype=torch.uint8,
            device=packed.device,
        )
        _get_jit_module(gen_megamoe_sm90_layout_module).megamoe_sm90_predecode_mxfp4(
            packed.contiguous(), normalized, output, interleave
        )
        result.append(output)
    return result[0], result[1]


def _transform_fp8_block_one(
    weight: torch.Tensor, scale_inv: torch.Tensor, interleave: bool
) -> torch.Tensor:
    """Pack FP8 E4M3 weights [E, N, K] and 128x128 FP32 scales [E, N//128, K//128]
    into 16512-byte chunk-major SM90 128B-swizzled tiles with a 128B scale trailer."""
    if weight.dtype != torch.float8_e4m3fn or scale_inv.dtype != torch.float32:
        raise ValueError(
            "FP8 block weights require float8_e4m3fn weights and float32 scales"
        )
    if weight.ndim != 3 or scale_inv.ndim != 3:
        raise ValueError("FP8 block weights and scales must be 3-D")
    e, n, k = weight.shape
    if (
        min(e, n, k) <= 0
        or n % 128
        or k % 128
        or tuple(scale_inv.shape) != (e, n // 128, k // 128)
    ):
        raise ValueError(
            "FP8 block weights must contain complete N128/K128 tiles and scales"
        )
    if weight.device != scale_inv.device:
        raise ValueError("weights and scales must be on the same device")

    w_u8 = weight.contiguous().view(torch.uint8)
    if interleave:
        if (n // 2) % 128 != 0:
            raise ValueError(
                "L1 gate/up half-width must be a multiple of 128 for FP8 block scales"
            )
        w_u8 = _interleave_gate_up(w_u8)

    nt, kb = n // 128, k // 128
    # [E, nt, kb, 128, 128] -> swizzle 16B chunks along K by (row & 7)
    tiles = w_u8.reshape(e, nt, 128, kb, 128).permute(0, 1, 3, 2, 4).contiguous()
    tiles_chunks = tiles.reshape(e, nt, kb, 16, 8, 8, 16)
    row_mod = torch.arange(8, device=weight.device)[:, None]
    dst_chunk = torch.arange(8, device=weight.device)[None, :]
    src_chunk = dst_chunk ^ row_mod
    row_idx = row_mod.expand(8, 8)
    swizzled = tiles_chunks[:, :, :, :, row_idx, src_chunk, :].reshape(
        e, nt * kb, 16384
    )

    # 128-byte aligned scale trailer: [sfb_gate, sfb_up] as float32 at bytes [0..7]
    if interleave:
        half_nt = nt // 2
        s_gate = scale_inv[:, :half_nt, :].repeat_interleave(2, dim=1)
        s_up = scale_inv[:, half_nt:, :].repeat_interleave(2, dim=1)
        s_pair = torch.stack((s_gate, s_up), dim=-1).contiguous()
    else:
        s_pair = torch.stack((scale_inv, scale_inv), dim=-1).contiguous()

    out = torch.zeros(
        (e, nt * kb, FP8_BLOCK_TILE_BYTES), dtype=torch.uint8, device=weight.device
    )
    out[:, :, :16384].copy_(swizzled)
    out[:, :, 16384:16392].copy_(s_pair.reshape(e, nt * kb, 2).view(torch.uint8))
    return out


def transform_fp8_block_weights_for_mega_moe(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prepare native FP8 E4M3 weights with 128x128 FP32 block scales (e.g. GLM-5.3,
    DeepSeek-V3) for the SM90 fused MegaMoE kernel (16512-byte chunk-major records).

    Parameters
    ----------
    l1_weights : tuple[torch.Tensor, torch.Tensor]
        ``(w13_fp8, w13_scale_inv)`` with shapes ``[E, 2 * I, H]`` (gate rows
        followed by up rows) and ``[E, 2 * I // 128, H // 128]``.
    l2_weights : tuple[torch.Tensor, torch.Tensor]
        ``(w2_fp8, w2_scale_inv)`` with shapes ``[E, H, I]`` and
        ``[E, H // 128, I // 128]``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Contiguous ``uint8`` 3-D weight records with trailing dimension 16512,
        directly usable by :func:`mxfp4_mega_moe` and :class:`MegaMoEExpertSlots`.
    """
    w1, s1 = l1_weights
    w2, s2 = l2_weights
    if w1.ndim != 3 or w2.ndim != 3 or w1.shape[0] != w2.shape[0]:
        raise ValueError("L1 and L2 must contain the same expert count")
    if w1.shape[1] != w2.shape[2] * 2 or w1.shape[2] != w2.shape[1]:
        raise ValueError(
            "expected L1 [E, 2*intermediate, hidden] and L2 [E, hidden, intermediate]"
        )
    if w1.device != w2.device:
        raise ValueError("L1 and L2 weights must be on the same device")
    return (
        _transform_fp8_block_one(w1, s1, True),
        _transform_fp8_block_one(w2, s2, False),
    )


def transform_fp8_block_weights_for_mega_moe_native(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    *,
    padded_hidden: int,
    out: Tuple[torch.Tensor, torch.Tensor] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack CUDA FP8 weights directly into final records with logical-H zero padding.

    Inputs must be contiguous CUDA tensors. Input scales may use either the
    logical K blocks or HPC's physical pad-to-four K scale width. The output
    matches the canonical PyTorch packer's record layout byte for byte when the
    canonical inputs are zero padded and the added weight scales are one.
    Optional preallocated record buffers must be 16-byte aligned and must not
    share storage with each other or with the inputs.
    Use for weight preparation outside CUDA Graph recording.
    """
    from ..jit.megamoe import gen_megamoe_sm90_fp8_block_pack_module
    from ._jit import _get_jit_module

    w1, s1 = l1_weights
    w2, s2 = l2_weights
    if w1.ndim != 3 or w2.ndim != 3 or w1.shape[0] != w2.shape[0]:
        raise ValueError("L1 and L2 weights need matching expert counts")
    experts, hidden, intermediate = w2.shape
    if w1.shape[1:] != (2 * intermediate, hidden):
        raise ValueError(
            "expected L1 [E, 2*intermediate, hidden] and L2 [E, hidden, intermediate]"
        )
    if (
        min(experts, hidden, intermediate) <= 0
        or any(dim % 128 for dim in (hidden, intermediate, padded_hidden))
        or padded_hidden < hidden
    ):
        raise ValueError(
            "positive hidden/intermediate must align to 128 and fit padded_hidden"
        )
    if not w2.is_cuda or any(
        t.device != w2.device or not t.is_contiguous() for t in (w1, s1, w2, s2)
    ):
        raise ValueError(
            "weight and scale tensors must be contiguous on the same CUDA device"
        )
    for w, s in (l1_weights, l2_weights):
        scale_k = w.shape[2] // 128
        allowed_shape = (experts, w.shape[1] // 128)
        if w.dtype != torch.float8_e4m3fn or s.dtype != torch.float32:
            raise ValueError("weights must be E4M3 and scales FP32")
        if (
            s.ndim != 3
            or s.shape[:2] != allowed_shape
            or s.shape[2]
            not in (
                scale_k,
                (scale_k + 3) // 4 * 4,
            )
        ):
            raise ValueError("scale layout must be logical blockwise or HPC padded K")

    tiles = (intermediate // 128) * (padded_hidden // 128)
    output_shapes = (
        (experts, 2 * tiles, FP8_BLOCK_TILE_BYTES),
        (experts, tiles, FP8_BLOCK_TILE_BYTES),
    )
    with torch.cuda.device(w2.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("pack FP8 weights outside CUDA Graph recording")
        if out is None:
            out = tuple(
                torch.empty(shape, dtype=torch.uint8, device=w2.device)
                for shape in output_shapes
            )
        elif len(out) != 2 or any(
            t.shape != shape
            or t.dtype != torch.uint8
            or t.device != w2.device
            or not t.is_contiguous()
            for t, shape in zip(out, output_shapes, strict=True)
        ):
            raise ValueError("out must be two contiguous UINT8 packed record buffers")
        # Both destinations must support uint4 stores before either pack starts.
        if any(t.data_ptr() % 16 for t in out):
            raise ValueError("packed record buffers must be 16-byte aligned")
        input_storage = {t.untyped_storage().data_ptr() for t in (w1, s1, w2, s2)}
        output_storage = {t.untyped_storage().data_ptr() for t in out}
        if output_storage & input_storage or len(output_storage) != 2:
            raise ValueError("packed record buffers must have independent storage")
        pack = _get_jit_module(
            gen_megamoe_sm90_fp8_block_pack_module
        ).megamoe_sm90_pack_fp8_block
        pack(w1.view(torch.uint8), s1, out[0], padded_hidden, True)
        pack(w2.view(torch.uint8), s2, out[1], padded_hidden, False)
    return out
