# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Public admission contracts for batch-invariant outer selection."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from flashinfer import moe_ep
from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("other_mode", ("ordinary", "clamp"))
def test_bi_outer_candidates_require_the_same_computation(other_mode):
    first = moe_ep.Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=256, top_k=3, batch_invariant=True
    )
    other = (
        replace(first, batch_invariant=False)
        if other_mode == "ordinary"
        else replace(first, gate_up_clamp=2.0)
    )
    with pytest.raises(ValueError, match="cannot mix|same calculation"):
        moe_ep.AutoConfig(
            candidates=(moe_ep.MegaConfig(first), moe_ep.MegaConfig(other))
        )


def test_bi_outer_candidates_require_the_same_weight_source():
    kernel = moe_ep.Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=256, top_k=3, batch_invariant=True
    )
    first = moe_ep.MegaConfig(
        kernel, preprocess_weights=False, transformed_weights=object()
    )
    moe_ep.AutoConfig(candidates=(first, replace(first)))
    with pytest.raises(ValueError, match="same weight sources"):
        moe_ep.AutoConfig(
            candidates=(first, replace(first, transformed_weights=object()))
        )


@pytest.mark.parametrize("auto", [False, True])
def test_nosync_cannot_override_batch_invariant_dispatch(auto):
    kernel = moe_ep.Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=256, top_k=2, batch_invariant=True
    )
    mega = moe_ep.MegaConfig(kernel)
    backend = moe_ep.AutoConfig((mega,)) if auto else mega
    options = moe_ep.NosyncOptions(swiglu_limit=float("inf"))
    # The factory must fail before device setup, weight preparation or collectives.
    with pytest.raises(moe_ep.MoEEpConfigError, match="NosyncOptions.*batch_invariant"):
        moe_ep.MoEEpLayer(None, None, None, backend=backend, nosync=options)
    with pytest.raises(moe_ep.MoEEpConfigError, match="NosyncOptions.*batch_invariant"):
        moe_ep.MoEEpNosyncLayer(None, None, None, None, backend, options)

    # The public wrapper also accepts an already constructed base layer.
    base = (
        SimpleNamespace(_config=backend)
        if auto
        else SimpleNamespace(_kernel=create_mega_kernel(kernel))
    )
    ordinary = moe_ep.MegaConfig(replace(kernel, batch_invariant=False))
    with pytest.raises(moe_ep.MoEEpConfigError, match="NosyncOptions.*batch_invariant"):
        moe_ep.MoEEpNosyncLayer(base, None, None, None, ordinary, options)


@pytest.mark.parametrize(
    "config_cls",
    [
        moe_ep.Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig,
        moe_ep.Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        moe_ep.Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
        moe_ep.Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    ],
)
def test_batch_invariant_is_not_a_tuning_knob(config_cls):
    with pytest.raises(ValueError, match="batch_invariant"):
        create_mega_kernel(config_cls(256, 2, knobs={"batch_invariant": True}))
