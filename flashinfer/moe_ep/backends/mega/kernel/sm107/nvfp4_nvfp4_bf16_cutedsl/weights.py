"""Weight transform + validation for the SM107 nvfp4 block-scaled mega kernel.

Kernel weight layout (see the drop's ``generate_inputs`` contract):

- FC1: logical ``(E, hidden, 2*intermediate)`` with hidden (the fp4 pack axis)
  stride-1 and the N axis in 16-row gate/up pair stripes; torch carries the
  packed ``(E, hidden/2, 2*intermediate)`` ``float4_e2m1fn_x2`` view.  Flat
  atom-swizzled FP8-E4M3 SF plane of
  ``round_up(2*intermediate, 128) * round_up(hidden/16, 4)`` per expert.
- FC2: logical ``(E, intermediate, hidden)`` with intermediate (packed)
  stride-1; flat SF plane of
  ``round_up(hidden, 128) * round_up(intermediate/16, 4)``.

BF16 preprocessing uses norm_const=1.0. Prequantized block scales are preserved;
any global normalization is corrected by the caller's per-expert alpha tensors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

from ......core.validation.common import MoEEpConfigError
from ......weights import MoEWeightPack, PrequantizedMoEWeights
from ..validation import validate_weight_layout
from ...weight_validation import (
    check_transformed_mega_weights_structure,
    check_transformed_weight_pair,
)

if TYPE_CHECKING:
    import torch

TransformedMegaWeights = Tuple[
    Tuple["torch.Tensor", "torch.Tensor"],
    Tuple["torch.Tensor", "torch.Tensor"],
]

__all__ = [
    "MoEWeightPack",
    "TransformedMegaWeights",
    "check_die_aware_experts",
    "place_weights_by_die",
    "placed_by_die",
    "preprocess_mega_weights",
    "validate_transformed_mega_weights",
]


def _fp4_storage_dtype() -> "torch.dtype":
    import torch

    return getattr(torch, "float4_e2m1fn_x2", torch.uint8)


def preprocess_mega_weights(
    weights: MoEWeightPack,
    *,
    intermediate_size: int,
    hidden_size: int,
) -> TransformedMegaWeights:
    """Canonical BF16 or packed NVFP4 weights -> SM107 kernel layout."""
    if isinstance(weights, PrequantizedMoEWeights):
        from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
            preprocess_prequantized_block_scaled_weights,
        )

        return preprocess_prequantized_block_scaled_weights(
            weights.w13,
            weights.w2,
            weights.w13_scale,
            weights.w2_scale,
            quant_kind="nvfp4",
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        )

    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
        preprocess_block_scaled_weights,
    )

    w13, w2 = weights.w13, weights.w2
    if w13.ndim != 3 or w2.ndim != 3:
        raise MoEEpConfigError("canonical w13 and w2 must both be 3D tensors")
    num_local_experts = w13.shape[0]
    fc1_out = 2 * intermediate_size
    if tuple(w13.shape) != (num_local_experts, fc1_out, hidden_size):
        raise MoEEpConfigError(
            f"w13 shape {tuple(w13.shape)} != "
            f"({num_local_experts}, {fc1_out}, {hidden_size})"
        )
    if tuple(w2.shape) != (num_local_experts, hidden_size, intermediate_size):
        raise MoEEpConfigError(
            f"w2 shape {tuple(w2.shape)} != "
            f"({num_local_experts}, {hidden_size}, {intermediate_size})"
        )

    return preprocess_block_scaled_weights(
        w13, w2, quant_kind="nvfp4", intermediate_size=intermediate_size
    )


def validate_transformed_mega_weights(
    transformed: TransformedMegaWeights,
    *,
    intermediate_size: int,
    hidden_size: int,
    world_size: int,
    num_experts: int,
    die_major: bool = False,
) -> None:
    """Structure/shape/dtype checks for user-supplied transformed weights.

    ``die_major``: the layout of ``die_aware="on"`` (:func:`place_weights_by_die`),
    ``2E`` entries of half the weight rows and half the scale blocks."""
    import torch

    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
        Nvfp4BlockSize,
        swizzled_flat_sf_size,
    )

    check_transformed_mega_weights_structure(transformed)
    halves = 2 if die_major else 1  # entries per expert
    entries = num_experts // world_size * halves
    fc1_rows = 2 * intermediate_size // halves
    fc2_rows = hidden_size // halves
    check_transformed_weight_pair(
        transformed[0],
        label="fc1",
        num_local_experts=entries,
        weight_dtype=_fp4_storage_dtype(),
        expected_weight_shape=(entries, hidden_size // 2, fc1_rows),
        scale_dtype=torch.float8_e4m3fn,
        expected_scale_shape=(
            entries,
            swizzled_flat_sf_size(fc1_rows, hidden_size // Nvfp4BlockSize),
        ),
    )
    check_transformed_weight_pair(
        transformed[1],
        label="fc2",
        num_local_experts=entries,
        weight_dtype=_fp4_storage_dtype(),
        expected_weight_shape=(entries, intermediate_size // 2, fc2_rows),
        scale_dtype=torch.float8_e4m3fn,
        expected_scale_shape=(
            entries,
            swizzled_flat_sf_size(fc2_rows, intermediate_size // Nvfp4BlockSize),
        ),
    )
    for weight, scale in transformed:
        validate_weight_layout(weight, scale, scale_dtype=torch.float8_e4m3fn)


def check_die_aware_experts(die_aware: str, experts: int) -> None:
    """``"expert_half"`` homes half of the ``experts`` local experts in each
    die's memory: their number must be even (``"on"`` halves every expert
    instead: any number)."""
    if die_aware == "expert_half" and experts % 2:
        raise MoEEpConfigError(
            "die_aware='expert_half' needs an even number of local experts, "
            f"got {experts}"
        )


def place_weights_by_die(
    transformed: TransformedMegaWeights, die_aware: str
) -> TransformedMegaWeights:
    """Copies of the routed (weight, scale) pairs placed for a die-aware GenPhase.

    From the standard layout: ``"expert_half"`` keeps it and homes the first half
    of the local experts in die 0's memory and the second half in die 1's;
    ``"on"`` re-lays every expert's weight rows die-major, weight ``(2E, K/2, N/2)``
    and scales ``(2E, S/2)``, entry ``half * E + e`` holding expert ``e``'s half
    (its first or second ``N / 2`` rows; the scales' 128-row blocks are outermost,
    so that half is a contiguous half of its scale bytes), half 0 in die 0's memory.
    Every tensor is one allocation whose first half of bytes is in locality
    domain 0's memory and second half in domain 1's (:func:`placed_by_die`).
    The inputs stay valid. Raises, before allocating, where the layout cannot be
    placed, and where the device's memory has no two locality domains (then
    what was placed is released at once).
    """
    import torch

    from flashinfer.locality_domain import release_deferred, split_empty

    (w1, s1), (w2, s2) = transformed
    tensors = (w1, s1, w2, s2)
    for t in tensors:
        if t.stride(0) * t.shape[0] != t.numel():
            raise MoEEpConfigError(
                f"die_aware needs dense expert-major weights, got {tuple(t.shape)} "
                f"with strides {tuple(t.stride())}"
            )
    check_die_aware_experts(die_aware, w1.shape[0])
    if die_aware == "on":
        for w in (w1, w2):
            e, k2, rows = w.shape
            if w.stride() != (rows * k2, 1, k2):
                raise MoEEpConfigError("die_aware='on' needs K-major weights")
            if rows % 256:
                raise MoEEpConfigError(
                    "die_aware='on' halves each expert's weight rows between the "
                    "dies, a whole number of 128-row scale blocks each: the rows "
                    f"must be a multiple of 256, got {rows}"
                )

    def place(t: "torch.Tensor") -> "torch.Tensor":
        n = t.numel() * t.element_size()
        buf = split_empty(n // 2, n - n // 2, t.device)
        if buf is None:
            raise MoEEpConfigError(
                "die_aware needs memory in two locality domains, which this "
                "device, driver or cuda-bindings does not provide"
            )
        if die_aware == "expert_half":
            out = buf.view(t.dtype).as_strided(t.shape, t.stride())
            out.copy_(t)
            return out
        raw = t.view(torch.uint8)
        if t.dim() == 3:  # weight (E, K/2, N), K-major: stored (E, N, K/2)
            e, k2, rows = t.shape
            src = raw.as_strided(
                (e, 2, rows // 2, k2), (rows * k2, rows // 2 * k2, k2, 1)
            )
            buf.view(2, e, rows // 2, k2).copy_(src.transpose(0, 1))
            return buf.view(t.dtype).as_strided(
                (2 * e, k2, rows // 2), (rows // 2 * k2, 1, k2)
            )
        e, size = t.shape  # scales (E, S)
        buf.view(2, e, size // 2).copy_(raw.view(e, 2, size // 2).transpose(0, 1))
        return buf.view(t.dtype).view(2 * e, size // 2)

    placed: list = []
    try:
        for t in tensors:
            placed.append(place(t))
    except Exception:
        # the tensors placed so far: dropped, so that their mappings are queued,
        # and released now (nothing else would drain this device for them)
        placed.clear()
        release_deferred(w1.device)
        raise
    p1, ps1, p2, ps2 = placed
    return (p1, ps1), (p2, ps2)


def placed_by_die(
    transformed: TransformedMegaWeights, die_aware: str, experts: int
) -> bool:
    """Whether ``transformed`` (of ``experts`` local experts) is placed as
    :func:`place_weights_by_die` places it for ``die_aware``: in that mode's
    layout (``2 * experts`` die-major entries for ``"on"``, the standard
    ``experts`` for ``"expert_half"``), every tensor one dense block of memory
    whose first half of bytes is in locality domain 0's memory and second half
    in domain 1's, read back with :func:`flashinfer.locality_domain.pointer_domain`
    on both sides of the cut (ordinary allocations read back -1). Such weights,
    e.g. another layer's ``get_transformed_weights()``, are used as they are."""
    import torch

    from flashinfer.locality_domain import pointer_domain

    entries = 2 * experts if die_aware == "on" else experts

    def placed(t) -> bool:
        if (
            not isinstance(t, torch.Tensor)
            or not t.is_cuda
            or t.dim() < 2
            or t.shape[0] != entries
        ):
            return False
        if (
            sum((d - 1) * st for d, st in zip(t.shape, t.stride(), strict=True)) + 1
            != t.numel()
        ):
            return False  # not one dense block
        n = t.numel() * t.element_size()
        p, h = t.data_ptr(), n // 2
        ends = (p, p + h - 1, p + h, p + n - 1)
        return tuple(pointer_domain(a) for a in ends) == (0, 0, 1, 1)

    try:
        (w1, s1), (w2, s2) = transformed
    except (TypeError, ValueError):
        return False
    return all(placed(t) for t in (w1, s1, w2, s2))
