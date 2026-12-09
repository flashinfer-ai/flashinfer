# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Case admission for the strict MegaMoE batch-invariant qualifier."""

import pytest

from flashinfer.moe_ep.core.validation import common
from tests.moe_ep import qualify_batch_invariant as qualify

pytestmark = pytest.mark.cpu_only

A16 = "tests/moe_ep/test_a16_megamoe_batch_invariant.py"
OUTER = "tests/moe_ep/test_blackwell_bi_outer_autoconfig.py"
W8A16_CASES = (
    (
        f"{A16}::test_a16_batch_invariant_expert_parallel[w8a16_e4m3-True]",
        {"kind": "w8a16_e4m3", "early": True},
    ),
    (
        f"{A16}::test_a16_batch_invariant_expert_parallel[w8a16_e5m2-True]",
        {"kind": "w8a16_e5m2", "early": True},
    ),
    (
        f"{OUTER}::test_blackwell_batch_invariant_outer_autoconfig_expert_parallel[w8a16]",
        {"kind": "w8a16"},
    ),
)
OTHER_CASES = (
    (
        f"{A16}::test_a16_batch_invariant_expert_parallel[w4a16-True]",
        {"kind": "w4a16", "early": True},
    ),
    (
        f"{OUTER}::test_blackwell_batch_invariant_outer_autoconfig_expert_parallel[nvfp4]",
        {"kind": "nvfp4"},
    ),
)


@pytest.mark.parametrize("arch", ("sm_100", "sm_103"))
@pytest.mark.parametrize("cuda13", (False, True))
def test_w8a16_cases_follow_the_test_cuda_requirement(monkeypatch, arch, cuda13):
    monkeypatch.setattr(common, "is_bf16_mxfp8_cutedsl_supported", lambda: cuda13)
    for nodeid, params in W8A16_CASES:
        assert qualify.supported_case(nodeid, params, arch) is cuda13, nodeid
    for nodeid, params in OTHER_CASES:
        assert qualify.supported_case(nodeid, params, arch), nodeid
