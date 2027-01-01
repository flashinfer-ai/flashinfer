"""Host-side checks of the default W4A4 swap-AB autotune shortlist (no GPU work)."""

import pytest

from flashinfer.fused_moe.cute_dsl.blackwell import moe_swap_ab_tuner as tuner


def _legal_up_to(max_route_tile):
    return [t for t in tuner.ALL_SWAP_AB_MOE_TACTICS if t[0] <= max_route_tile]


@pytest.mark.parametrize("max_route_tile", [16, 32, 64, 128, 256])
def test_shortlist_keeps_two_largest_tiles(max_route_tile):
    legal = _legal_up_to(max_route_tile)
    short = tuner.shortlist_swap_ab_tactics(legal)
    tiles = sorted({t[0] for t in legal})[-2:]
    assert short and set(short) <= set(legal)
    assert {t[0] for t in short} == set(tiles)
    assert {t[1][1] for t in short} == {(2, 1)}
    assert {t[3] for t in short} == {(4, 4), (8, 4)}
    # 2 FC1 shapes x 3 FC2 shapes x 2 K-step pairs per tile.
    assert len(short) == 12 * len(tiles)


class _Runner:
    top_k = 8
    num_local_experts = 32
    use_per_token_activation = False

    @property
    def output_dtype(self):
        import torch

        return torch.bfloat16

    def __init__(self, quant_mode):
        self.quant_mode = quant_mode

    def _weights_for_tuning(self, inputs):
        return inputs[4], inputs[8]


@pytest.mark.parametrize("full", ["0", "1"])
@pytest.mark.parametrize("quant_mode", ["w4a4", "mxfp8"])
def test_shortlist_applies_to_w4a4_unless_full(monkeypatch, full, quant_mode):
    torch = pytest.importorskip("torch")
    kernel = pytest.importorskip(
        "flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab_kernel"
    )
    monkeypatch.setattr(
        kernel.Sm100BlockScaledGroupedGemmKernel,
        "can_implement",
        staticmethod(lambda **kwargs: True),
    )
    monkeypatch.setenv("FLASHINFER_CUTE_DSL_MOE_SWAP_AB_FULL_TACTICS", full)
    # 4096 tokens: every routing tile is legal.
    x = torch.empty(4096, 2048, dtype=torch.uint8)
    w1 = torch.empty(32, 4096, 2048, dtype=torch.uint8)
    w2 = torch.empty(32, 4096, 1024, dtype=torch.uint8)
    inputs = [x, None, None, None, w1, None, None, None, w2]
    tactics = tuner.get_valid_swap_ab_tactics(_Runner(quant_mode), inputs)
    if quant_mode == "w4a4" and full == "0":
        assert tactics == tuner.shortlist_swap_ab_tactics(tuner.ALL_SWAP_AB_MOE_TACTICS)
    else:
        assert tactics == tuner.ALL_SWAP_AB_MOE_TACTICS
