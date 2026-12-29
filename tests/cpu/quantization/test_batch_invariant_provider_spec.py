# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Tie FlashInfer's reference terms to the specifications checked by cuDNN's Lean suite."""

import pytest

from cudnn.quantize.batch_invariant import mx_spec as provider_mx
from cudnn.quantize.batch_invariant import nvfp4_spec as provider_nvfp4
from flashinfer.batch_invariant.quantization import mx_spec, nvfp4_spec

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("fmt", ["MXFP8", "MXFP4"])
@pytest.mark.parametrize(
    "rule",
    ["DEFAULT_RULE", "OCP_FLOOR_RULE", "FI_CLAMP_RULE", "TE_FMA_RULE", "div", "rn"],
)
def test_mx_spec_matches_provider(fmt, rule):
    def fingerprint(spec):
        if rule == "div":
            scale = spec.ScaleRule(norm="div")
        elif rule == "rn":
            scale = spec.ScaleRule(round="rn")
        else:
            scale = getattr(spec, rule)
        return spec.spec_fingerprint(getattr(spec, fmt), scale)

    assert fingerprint(mx_spec) == fingerprint(provider_mx)


@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize(
    "recipe", [None, ("mae", 448), ("mae", 256), ("mse", 448), ("mse", 256)]
)
def test_nvfp4_spec_matches_provider(per_token, recipe):
    def fingerprints(spec):
        variant = spec.Variant(per_token, spec.Recipe(*recipe) if recipe else None)
        # Include a partial reduction tree and a power-of-two block count.
        return [spec.spec_fingerprint(k, variant) for k in (48, 256)]

    assert fingerprints(nvfp4_spec) == fingerprints(provider_nvfp4)
