"""The SM8x FP4 MoE's tuning configs must keep AutoTuner's profile-cache key stable."""

import pytest
import torch

from flashinfer.autotuner import AutoTuner
from flashinfer.fused_moe.w4a16_moe_sm80 import _w4a16_moe_sm80_tuning

TOKENS, HIDDEN, TOP_K = 100, 256, 2


def _inputs(codes: bool, slots: bool) -> list:
    inputs = [None] * 13
    inputs[0] = (
        torch.empty(TOKENS, HIDDEN // 2, dtype=torch.uint8)
        if codes
        else torch.empty(TOKENS, HIDDEN, dtype=torch.bfloat16)
    )
    inputs[1] = torch.empty(TOKENS, TOP_K, dtype=torch.int32)
    inputs[2] = torch.empty(TOKENS, TOP_K)
    if codes:  # 128x4-swizzled
        inputs[8] = torch.empty(128 * HIDDEN // 16, dtype=torch.uint8)
    if slots:
        inputs[11] = torch.empty(TOKENS * TOP_K, dtype=torch.int32)
    return inputs


@pytest.mark.parametrize("codes,slots", [(True, False), (False, True), (True, True)])
def test_profile_cache_hits_on_repeated_calls(codes, slots):
    AutoTuner._find_nearest_profile_cached.cache_clear()
    for _ in range(10):
        inputs = _inputs(codes, slots)  # new tensors per call, as in serving
        shapes = tuple((0,) if t is None else tuple(t.shape) for t in inputs)
        config = _w4a16_moe_sm80_tuning(8, TOKENS, 1024, inputs, sf_swizzled=codes)
        AutoTuner._find_nearest_profile(shapes, config)
    info = AutoTuner._find_nearest_profile_cached.cache_info()
    AutoTuner._find_nearest_profile_cached.cache_clear()
    assert (info.misses, info.hits) == (1, 9)


def test_configs_are_shared_only_within_one_kind_and_bucket():
    def tuning(
        codes=False, slots=False, given=(), experts=8, tokens=TOKENS, cap=1024, **kwargs
    ):
        inputs = _inputs(codes, slots)
        for i in given:
            inputs[i] = torch.empty(TOKENS)
        return _w4a16_moe_sm80_tuning(experts, tokens, cap, inputs, **kwargs)

    assert tuning(tokens=TOKENS - 1) is tuning()  # one bucket
    configs = [
        tuning(),
        tuning(codes=True),
        tuning(codes=True, sf_swizzled=True),
        tuning(slots=True),
        tuning(given=(7,)),
        tuning(given=(12,)),
        tuning(codes=True, sf_swizzled=True, x_fmt=1),
        tuning(experts=16),
        tuning(tokens=1000),
        tuning(cap=2048),
    ]
    assert len({id(config) for config in configs}) == len(configs)
