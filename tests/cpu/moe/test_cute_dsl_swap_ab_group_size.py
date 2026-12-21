"""Host-side checks of the CuTe DSL swap-AB gated weight layout per architecture.

``swap_ab=True`` uses 16-row up/gate groups on SM100 / SM103 for every pair, and
on SM107 for NVFP4×NVFP4 only (the runner declines the other pairs there), so
weight preparation rejects the other pairs on SM107 before quantizing anything.
The architecture is patched: no GPU work.
"""

import pytest
import torch

from flashinfer.fused_moe import prepare
from flashinfer.fused_moe.api import QuantConfig, QuantFormat

CPU = torch.device("cpu")
NVFP4 = (QuantFormat.NVFP4, QuantFormat.NVFP4)
OTHERS = [
    (QuantFormat.MXFP4, QuantFormat.MXFP8),
    (QuantFormat.MXFP8, QuantFormat.MXFP8),
    (QuantFormat.NVFP4, QuantFormat.BF16),
]


def _arch(monkeypatch, arch):
    monkeypatch.setattr(prepare, "get_compute_capability", lambda device: arch)


@pytest.mark.parametrize("arch", [(10, 0), (10, 3)])
@pytest.mark.parametrize("pair", [NVFP4, *OTHERS, None])
def test_sm100_family_swap_ab_layout_for_every_pair(monkeypatch, arch, pair):
    _arch(monkeypatch, arch)
    assert prepare._cute_dsl_gated_weight_group_size(CPU, True, pair) == 16
    assert prepare._cute_dsl_gated_weight_group_size(CPU, False, pair) == 64


def test_sm107_swap_ab_layout_nvfp4_only(monkeypatch):
    _arch(monkeypatch, (10, 7))
    size = prepare._cute_dsl_gated_weight_group_size
    assert size(CPU, True, NVFP4) == 16
    assert size(CPU, True) == 16  # the layout only, no pair given
    for pair in OTHERS:
        assert size(CPU, False, pair) == 64
        with pytest.raises(ValueError, match="NVFP4×NVFP4 only"):
            size(CPU, True, pair)


def test_swap_ab_rejected_on_other_archs(monkeypatch):
    _arch(monkeypatch, (12, 0))
    with pytest.raises(ValueError, match="requires SM100, SM103 or SM107"):
        prepare._cute_dsl_gated_weight_group_size(CPU, True, NVFP4)


@pytest.mark.parametrize("pair", OTHERS[:2])
def test_sm107_swap_ab_preparation_rejects_before_quantizing(monkeypatch, pair):
    _arch(monkeypatch, (10, 7))
    e, h, i = 2, 256, 128
    w1 = torch.zeros(e, 2 * i, h, dtype=torch.bfloat16)
    w2 = torch.zeros(e, h, i, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="NVFP4×NVFP4 only"):
        prepare.prepare_cute_dsl_weights(
            w1,
            w2,
            quant=QuantConfig(weight=pair[0], activation=pair[1]),
            num_local_experts=e,
            hidden_size=h,
            intermediate_size=i,
            device=CPU,
            swap_ab=True,
        )
