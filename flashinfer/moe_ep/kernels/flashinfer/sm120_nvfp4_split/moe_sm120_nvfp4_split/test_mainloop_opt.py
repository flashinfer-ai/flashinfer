"""Host-only tests for the main-loop option policy (prefill N128, decode bit 64)."""

from dataclasses import replace

import pytest

from .api import MegaMoECompileSpec, MegaMoEProblemSpec, select_compile_spec
from .heuristic import (
    MegaMoEHeuristicOverrides,
    DECODE_MAINLOOP_OPT,
    DECODE_MAINLOOP_OPT_STAGED_ADEEP,
    DECODE_MAINLOOP_OPT_MAX_TOKENS,
    DECODE_MAINLOOP_OPT_MIN_TOKENS,
    PREFILL_MAINLOOP_OPT,
    PREFILL_M128_SPLIT_MAINLOOP_OPT,
    PREFILL_SPLIT_MAINLOOP_OPT,
)
from .jit_config import Sm120JitConfig

MODELS = {"dsv41": (5120, 4608, 6, 384), "glm53": (4096, 4096, 8, 288)}


def _spec(model, tokens, ep=4, jit=None):
    hidden, inter, topk, experts = MODELS[model]
    return select_compile_spec(
        problem=MegaMoEProblemSpec(tokens, topk, experts, hidden, inter, ep, 0,
                                   gate_up_clamp=10.0),
        ep_same_numa_peer_count=ep - 1, ep_cross_numa_peer_count=0, num_sms=110,
        sm_min_partition=8, sm_partition_alignment=8, jit=jit,
    )


@pytest.mark.parametrize("model", sorted(MODELS))
@pytest.mark.parametrize("tokens", [16, 64, 512, 1024, 2048, 4096, 8192])
def test_default_follows_n128_tiles(model, tokens):
    spec = _spec(model, tokens)
    n128 = spec.kernel.k1_tile[1] == 128 or spec.kernel.k2_tile[1] == 128
    grouped = (not n128 and spec.kernel.k1_tile[1] == 16
               and DECODE_MAINLOOP_OPT_MIN_TOKENS <= tokens <= DECODE_MAINLOOP_OPT_MAX_TOKENS)
    expected = PREFILL_MAINLOOP_OPT if n128 else (DECODE_MAINLOOP_OPT if grouped else 0)
    assert spec.jit.mainloop_opt == expected
    assert spec.canonical_dict()["jit"]["mainloop_opt"] == expected


def test_decode_and_large_ep_keep_unchanged_main_loop():
    assert _spec("dsv41", 16).jit.mainloop_opt == 0
    assert _spec("dsv41", 64).jit.mainloop_opt == 0
    assert _spec("dsv41", 4096, ep=8).jit.mainloop_opt == PREFILL_M128_SPLIT_MAINLOOP_OPT
    assert select_compile_spec(
        problem=MegaMoEProblemSpec(4096, 6, 384, 5120, 4608, 8, 0, gate_up_clamp=10.0),
        ep_same_numa_peer_count=7, ep_cross_numa_peer_count=0, num_sms=110,
        sm_min_partition=8, sm_partition_alignment=8, numerical_contract="ordinary_topk",
    ).jit.mainloop_opt == PREFILL_SPLIT_MAINLOOP_OPT
    assert select_compile_spec(
        problem=MegaMoEProblemSpec(4096, 6, 384, 5120, 4608, 8, 0, gate_up_clamp=10.0),
        ep_same_numa_peer_count=7, ep_cross_numa_peer_count=0, num_sms=110,
        sm_min_partition=8, sm_partition_alignment=8, numerical_contract="owner_bf16",
        overrides=MegaMoEHeuristicOverrides(
            k1_tile=(128, 128, 128), k2_tile=(128, 128, 128), k2_warps=12, k2_stages=4,
        ),
    ).jit.mainloop_opt == PREFILL_M128_SPLIT_MAINLOOP_OPT


def test_decode_grouped_publish_default():
    # Expert-grouped K1 publish (bit 64) only for K1 N16 decode above 64
    # tokens per rank on one P2P domain: DSv4.1 EP4 T128; GLM5.3 T128 runs a
    # K1 N32 tile and keeps 0.
    spec = _spec("dsv41", 128)
    assert spec.kernel.k1_tile[1] == 16
    assert spec.jit.mainloop_opt == DECODE_MAINLOOP_OPT
    assert _spec("glm53", 128).kernel.k1_tile[1] == 32
    assert _spec("glm53", 128).jit.mainloop_opt == 0
    assert _spec("dsv41", 128, ep=8).jit.mainloop_opt == DECODE_MAINLOOP_OPT_STAGED_ADEEP
    assert _spec("dsv41", 256).jit.mainloop_opt == 0


@pytest.mark.parametrize("opt", [0, 1, 32, 45])
def test_explicit_value_wins_and_keeps_kernel_config(opt):
    auto = _spec("dsv41", 2048)
    explicit = _spec("dsv41", 2048, jit=Sm120JitConfig(mainloop_opt=opt))
    assert explicit.kernel == auto.kernel
    assert explicit.jit == replace(auto.jit, mainloop_opt=opt)
    assert (explicit.cache_key == auto.cache_key) == (opt == auto.jit.mainloop_opt)


def test_direct_spec_resolves_to_unchanged_main_loop():
    auto = _spec("dsv41", 2048)
    direct = MegaMoECompileSpec(problem=auto.problem, kernel=auto.kernel)
    assert direct.jit.mainloop_opt == 0


@pytest.mark.parametrize("bad", [-1, 128, True])
def test_range_validation(bad):
    with pytest.raises(ValueError):
        Sm120JitConfig(mainloop_opt=bad)
