"""Prepared weights for the Blackwell MXFP8 shared expert."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from flashinfer.moe_ep.config import FinalizeMode, Sm100SharedExpertConfig
from flashinfer.moe_ep.core.validation.common import MoEEpConfigError
from flashinfer.moe_ep.weights import MoEWeightPack, PrequantizedMoEWeights


@dataclass(frozen=True)
class Sm100SharedExpertWeights(Sequence):
    """One routed FC1/FC2 pair and one replicated shared pair."""

    routed: tuple
    shared: tuple

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return self.routed[index]


def validate_shared_config(config):
    shared = config.shared_expert
    if shared is None:
        return
    if not isinstance(shared, Sm100SharedExpertConfig):
        raise MoEEpConfigError("shared_expert requires Sm100SharedExpertConfig")
    if config.kernel_name.endswith("_legacy") or config.kernel_variant != "genphase":
        raise MoEEpConfigError(
            "Blackwell shared_expert requires kernel_variant='genphase'"
        )
    if config.swiglu_alpha is not None or config.swiglu_beta is not None:
        raise MoEEpConfigError("shared_expert requires default SwiGLU constants")
    if (
        config.batch_invariant
        or config.combine_dtype != "bf16"
        or config.enable_in_kernel_fc2_reduce
        or config.finalize_mode not in (FinalizeMode.AUTO, FinalizeMode.DEFAULT)
        or config.num_valid_tokens_tensor is not None
    ):
        raise MoEEpConfigError(
            "Blackwell shared_expert requires non-batch-invariant execution "
            "with separate BF16 reduction"
        )


def split_shared_weights(config, prepared):
    """Separate the routed weights without dropping the owned shared pair."""
    if isinstance(prepared, Sm100SharedExpertWeights):
        if config.shared_expert is None:
            raise MoEEpConfigError("prepared shared weights require shared_expert")
        return prepared.routed, prepared.shared
    if config.shared_expert is not None:
        raise MoEEpConfigError("shared_expert requires Sm100SharedExpertWeights")
    return prepared, None


def prepare_shared_weights(config, source, routed, fleet):
    shared = config.shared_expert
    pack = getattr(source, "shared_expert", None)
    if shared is None:
        if pack is not None:
            raise MoEEpConfigError("shared weights require shared_expert configuration")
        return routed
    if not isinstance(pack, MoEWeightPack) or pack.shared_expert is not None:
        raise MoEEpConfigError("shared_expert requires one nonnested MoEWeightPack")
    if (
        pack.w13.ndim != 3
        or pack.w13.shape[0] != 1
        or pack.w2.ndim != 3
        or pack.w2.shape[0] != 1
    ):
        raise MoEEpConfigError(
            "shared weights must contain one replicated expert per rank"
        )

    import torch
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
        preprocess_block_scaled_weights,
        preprocess_prequantized_block_scaled_weights,
    )

    options = dict(quant_kind=shared.kind, intermediate_size=shared.intermediate_size)
    if isinstance(pack, PrequantizedMoEWeights):
        scale1, scale2 = pack.w13_scale, pack.w2_scale
        if scale1.dtype == torch.uint8:
            scale1 = scale1.view(torch.float8_e8m0fnu)
        if scale2.dtype == torch.uint8:
            scale2 = scale2.view(torch.float8_e8m0fnu)
        prepared = preprocess_prequantized_block_scaled_weights(
            pack.w13,
            pack.w2,
            scale1,
            scale2,
            hidden_size=fleet.token_hidden_size,
            **options,
        )
    else:
        if pack.w13.shape[-1] != fleet.token_hidden_size:
            raise MoEEpConfigError("shared weights must match the routed hidden size")
        prepared = preprocess_block_scaled_weights(pack.w13, pack.w2, **options)
    return Sm100SharedExpertWeights(routed, prepared)
