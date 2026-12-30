"""Shared-expert configuration, weight ownership and input staging for Rubin."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..shared_expert import (
    stage_shared_inputs as _stage_shared_inputs,
    validate_shared_inputs as validate_shared_inputs,
)
from .....core.validation.common import MoEEpConfigError
from .....config import Sm107SharedExpertConfig as Sm107SharedExpertConfig


def validate_feature_config(config):
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import validate_feature_config

    validate_feature_config(config)


@dataclass(frozen=True)
class Sm107SharedExpertWeights(Sequence):
    """Prepared routed FC1/FC2 pairs and one replicated shared FC1/FC2 pair.

    Indexing and iteration retain the existing routed-pair protocol. The shared
    pair owns its storage separately and is bound along with the routed weights.
    """

    routed: tuple
    shared: tuple

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return self.routed[index]


def prepare_shared_weights(config, source, routed, fleet):
    shared = config.shared_expert
    pack = getattr(source, "shared_expert", None)
    if shared is None:
        if pack is not None:
            raise MoEEpConfigError("shared weights require shared_expert configuration")
        return routed
    from .....weights import MoEWeightPack
    from .mxfp8_mxfp8_bf16_cutedsl.weights import preprocess_mega_weights

    if not isinstance(pack, MoEWeightPack) or pack.shared_expert is not None:
        raise MoEEpConfigError("shared_expert requires one nonnested MoEWeightPack")
    if pack.w13.shape[0] != 1 or pack.w2.shape[0] != 1:
        raise MoEEpConfigError(
            "shared weights must contain one replicated FFN per rank"
        )
    transformed = preprocess_mega_weights(
        pack,
        intermediate_size=shared.intermediate_size,
        hidden_size=fleet.token_hidden_size,
        kind=shared.kind,
    )
    return Sm107SharedExpertWeights(routed, transformed)


def validate_shared_weights(config, weights, fleet):
    if config.shared_expert is None:
        if isinstance(weights, Sm107SharedExpertWeights):
            raise MoEEpConfigError(
                "prepared shared weights require shared_expert configuration"
            )
        return weights
    if not isinstance(weights, Sm107SharedExpertWeights):
        raise MoEEpConfigError(
            "shared_expert requires Sm107SharedExpertWeights when supplying prepared weights"
        )
    from .mxfp8_mxfp8_bf16_cutedsl.weights import validate_transformed_mega_weights

    shared = config.shared_expert
    validate_transformed_mega_weights(
        weights.shared,
        intermediate_size=shared.intermediate_size,
        hidden_size=fleet.token_hidden_size,
        kind=shared.kind,
        world_size=1,
        num_experts=1,
    )
    if weights.shared[0][0].device != weights.routed[0][0].device:
        raise MoEEpConfigError("routed and shared weights must use the same device")
    return weights.routed


def bind_shared_weights(workspace, weights):
    pair = weights.shared if isinstance(weights, Sm107SharedExpertWeights) else None
    if (
        pair is None
        and getattr(getattr(workspace, "config", None), "shared_expert", None) is None
    ):
        return
    workspace.bind_shared_weights(pair)


def stage_shared_inputs(tensors, workspace, *, quantize_input):
    if workspace.config.shared_expert is None:
        return
    staged_rows = workspace.shared_staging_rows(tensors.num_tokens)
    if staged_rows:
        from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
            quantize_mxfp8_block32,
            swizzled_flat_sf_size,
            to_blocked,
        )

        _stage_shared_inputs(
            tensors,
            workspace,
            quantize_input=quantize_input,
            quantize=quantize_mxfp8_block32,
            block_scales=to_blocked,
            staged_rows=staged_rows,
            blocked_scale_size=swizzled_flat_sf_size,
        )
    workspace._shared_staged_rows = staged_rows
