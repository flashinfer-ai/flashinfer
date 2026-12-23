from types import SimpleNamespace

import pytest

from b12x.moe._shared.kernels.w4a16.host import (
    packed_e4m3_fc1_n_tail,
    w4a16_fc1_scratch_cols,
)
from b12x.moe._shared.kernels.w4a16.kernel import (
    _DEFAULT_MAX_SHARED_MEM,
    _K32_TILE_CONFIGS,
    _TC_DECODE_MAX_M,
    _TC_DECODE_PACK_COLLIDING_PAIRS,
    _TC_DECODE_PACK_SM_COVERAGE_CAP,
    _TC_DECODE_PACK_SM_COVERAGE_DENOMINATOR,
    _TC_DECODE_PACK_SM_COVERAGE_NUMERATOR,
    _LARGE_BATCH_TILE_CONFIGS,
    _SMALL_BATCH_TILE_CONFIGS,
    _candidate_tile_fits,
    _determine_blocks_per_sm,
    _select_tile_config,
    _w4a16_num_regs,
    _w4a16_pipeline_stages,
    _w4a16_tc_decode_preferred,
)


def _fits(
    *,
    tile_k: int,
    tile_n: int,
    cta_threads: int,
    allow_qualified_fc2_tile: bool = False,
) -> bool:
    return _candidate_tile_fits(
        problem_n=4096,
        problem_k=512,
        cta_m_blocks=1,
        tile_n=tile_n,
        tile_k=tile_k,
        cta_threads=cta_threads,
        max_shared_mem=1 << 30,
        scale_format="e8m0_k32",
        weight_layout="modelopt",
        weight_bits=4,
        allow_qualified_fc2_tile=allow_qualified_fc2_tile,
    )


def test_wave_balanced_fc2_tile_is_valid_as_an_explicit_pin() -> None:
    assert _fits(
        tile_k=32,
        tile_n=512,
        cta_threads=256,
        allow_qualified_fc2_tile=True,
    )


def test_wave_balanced_fc2_tile_is_rejected_for_fc1() -> None:
    assert not _fits(tile_k=32, tile_n=512, cta_threads=256)


def test_other_sub64_k_tiles_remain_unsupported() -> None:
    assert not _fits(tile_k=32, tile_n=256, cta_threads=128)
    assert not _fits(tile_k=16, tile_n=512, cta_threads=128)


def _packed_e4m3_fits(
    *,
    problem_n: int,
    problem_k: int,
    tile_k: int,
    tile_n: int,
    cta_threads: int,
    allow_logical_tail: bool = False,
) -> bool:
    return _candidate_tile_fits(
        problem_n=problem_n,
        problem_k=problem_k,
        cta_m_blocks=1,
        tile_n=tile_n,
        tile_k=tile_k,
        cta_threads=cta_threads,
        max_shared_mem=1 << 30,
        scale_format="e4m3_k16",
        weight_layout="packed",
        weight_bits=4,
        allow_logical_tail=allow_logical_tail,
    )


def test_k32_tiles_serve_only_packed_e4m3_k_that_is_32_mod_64() -> None:
    for tile_k, tile_n, cta_threads in _K32_TILE_CONFIGS:
        for problem_k, expected in (
            (160, True),
            (224, True),
            (192, False),
            (256, False),
        ):
            assert (
                _packed_e4m3_fits(
                    problem_n=2560,
                    problem_k=problem_k,
                    tile_k=tile_k,
                    tile_n=tile_n,
                    cta_threads=cta_threads,
                )
                is expected
            )
    # Native E8M0 shapes keep their logical K tail instead.
    assert not _candidate_tile_fits(
        problem_n=4096,
        problem_k=160,
        cta_m_blocks=1,
        tile_n=256,
        tile_k=32,
        cta_threads=128,
        max_shared_mem=1 << 30,
        scale_format="e8m0_k32",
        weight_layout="modelopt",
        weight_bits=4,
        allow_logical_tail=True,
    )


def test_packed_e4m3_n_tail_covers_at_most_128_alignment() -> None:
    # Gated FC1 of intermediate 160: N = 320, K = hidden.
    fc1 = dict(problem_n=320, problem_k=2560)
    assert not _packed_e4m3_fits(**fc1, tile_k=64, tile_n=128, cta_threads=128)
    assert _packed_e4m3_fits(
        **fc1, tile_k=64, tile_n=128, cta_threads=128, allow_logical_tail=True
    )
    assert _packed_e4m3_fits(
        **fc1, tile_k=128, tile_n=128, cta_threads=256, allow_logical_tail=True
    )
    # 2 x 256 = 512 columns would exceed round_up(320, 128) = 384.
    assert not _packed_e4m3_fits(
        **fc1, tile_k=64, tile_n=256, cta_threads=256, allow_logical_tail=True
    )
    # Packed E4M3 still has no K tail.
    assert not _packed_e4m3_fits(
        problem_n=2560,
        problem_k=160,
        tile_k=64,
        tile_n=128,
        cta_threads=128,
        allow_logical_tail=True,
    )


def test_intermediate_160_selects_wide_fc1_and_k32_fc2() -> None:
    # 512 experts, top-10, hidden 2560, a 2048-token prefill chunk.
    fc1_tile_k, fc1_tile_n, fc1_threads, _ = _select_tile_config(
        problem_m=2048,
        problem_n=320,
        problem_k=2560,
        top_k=10,
        moe_block_size=64,
        sms=170,
        max_shared_mem=_DEFAULT_MAX_SHARED_MEM,
        allow_logical_tail=True,
    )
    fc2_tile_k, fc2_tile_n, fc2_threads, _ = _select_tile_config(
        problem_m=20480,
        problem_n=2560,
        problem_k=160,
        top_k=1,
        moe_block_size=64,
        sms=170,
        max_shared_mem=_DEFAULT_MAX_SHARED_MEM,
        required_cta_threads=fc1_threads,
    )
    assert fc1_tile_n >= 128
    assert fc2_tile_k == 32


def test_packed_e4m3_fc1_n_tail_is_for_gated_fc1_only() -> None:
    packed = dict(weight_layout="packed", scale_format="e4m3_k16")
    assert packed_e4m3_fc1_n_tail(320, is_gated=True, **packed)
    # Non-gated FC1 with I = 64 mod 128 already ran untailed tiles.
    assert not packed_e4m3_fc1_n_tail(192, is_gated=False, **packed)
    assert not packed_e4m3_fc1_n_tail(384, is_gated=True, **packed)
    assert not packed_e4m3_fc1_n_tail(
        320, is_gated=True, weight_layout="modelopt", scale_format="e8m0_k32"
    )
    # The split-K scratch covers whole N tiles of up to round_up(N, 128).
    assert w4a16_fc1_scratch_cols(320, is_gated=True, **packed) == 384
    assert w4a16_fc1_scratch_cols(448, is_gated=True, **packed) == 512
    assert w4a16_fc1_scratch_cols(192, is_gated=False, **packed) == 192
    assert w4a16_fc1_scratch_cols(384, is_gated=True, **packed) == 384


def test_block_48_route_tile_has_a_resource_model() -> None:
    assert (
        _w4a16_num_regs(
            cta_threads=256,
            cta_m_blocks=3,
            cta_n_blocks=8,
            cta_k_blocks=8,
            uses_m_block_8=False,
            weight_layout="trellis_t256",
        )
        == 255
    )


def test_wide_n_single_route_tile_has_a_resource_model() -> None:
    assert (
        _w4a16_num_regs(
            cta_threads=256,
            cta_m_blocks=1,
            cta_n_blocks=16,
            cta_k_blocks=4,
            uses_m_block_8=False,
        )
        == 255
    )


def test_every_generic_route_tile_has_a_resource_model() -> None:
    for route_block_size in (8, 16, 32, 48, 64):
        cta_m_blocks = (route_block_size + 15) // 16
        configs = (
            _LARGE_BATCH_TILE_CONFIGS if cta_m_blocks > 1 else _SMALL_BATCH_TILE_CONFIGS
        )
        for tile_k, tile_n, cta_threads in configs:
            assert (
                _w4a16_num_regs(
                    cta_threads=cta_threads,
                    cta_m_blocks=cta_m_blocks,
                    cta_n_blocks=tile_n // 16,
                    cta_k_blocks=tile_k // 16,
                    uses_m_block_8=route_block_size == 8,
                )
                > 0
            )


def test_tc_decode_planner_keeps_underfilled_direct_route() -> None:
    assert _w4a16_tc_decode_preferred(m=8, topk=6, num_experts=256, sms=188)


def test_tc_decode_planner_caps_route_coverage_on_large_gpus() -> None:
    assert _w4a16_tc_decode_preferred(m=6, topk=8, num_experts=256, sms=188)
    assert not _w4a16_tc_decode_preferred(m=7, topk=8, num_experts=256, sms=188)


def test_tc_decode_coverage_cap_preserves_smaller_gpu_policy() -> None:
    for sms in range(1, _TC_DECODE_PACK_SM_COVERAGE_CAP + 1):
        for m in range(1, _TC_DECODE_MAX_M + 1):
            for topk in (1, 4, 6, 8, 16):
                for num_experts in (1, 64, 128, 256, 512):
                    routed_rows = m * topk
                    uncapped_pack_has_reuse = (
                        routed_rows * _TC_DECODE_PACK_SM_COVERAGE_DENOMINATOR
                        >= sms * _TC_DECODE_PACK_SM_COVERAGE_NUMERATOR
                        and routed_rows * (routed_rows - 1)
                        >= 2 * _TC_DECODE_PACK_COLLIDING_PAIRS * num_experts
                    )
                    assert (
                        _w4a16_tc_decode_preferred(
                            m=m,
                            topk=topk,
                            num_experts=num_experts,
                            sms=sms,
                        )
                        is not uncapped_pack_has_reuse
                    )


def test_tc_decode_planner_packs_near_full_machine_with_expected_reuse() -> None:
    assert not _w4a16_tc_decode_preferred(m=7, topk=6, num_experts=256, sms=48)
    assert not _w4a16_tc_decode_preferred(m=8, topk=6, num_experts=256, sms=48)


def test_tc_decode_planner_keeps_lower_coverage_direct_route() -> None:
    assert _w4a16_tc_decode_preferred(m=6, topk=6, num_experts=256, sms=48)


def test_tc_decode_planner_keeps_low_collision_direct_route() -> None:
    assert _w4a16_tc_decode_preferred(m=8, topk=6, num_experts=512, sms=48)


def _small_m_residency(scale_format: str, weight_layout: str = "packed"):
    """GLM-5.3 (744B) TP8 decode geometry: 256 channels per rank."""
    common = dict(
        tile_n=128, tile_k=128, uses_m_block_8=True, weight_layout=weight_layout
    )
    stages = _w4a16_pipeline_stages(scale_format=scale_format, **common)
    blocks = _determine_blocks_per_sm(
        problem_m=4,
        problem_n=512,
        top_k=8,
        cta_threads=256,
        cta_m_blocks=1,
        sms=188,
        max_shared_mem=101_376,
        scale_format=scale_format,
        **common,
    )
    return stages, blocks


@pytest.mark.parametrize("scale_format", ["e4m3_k16"])
def test_small_m_occupancy_two_runs_three_stages_on_two_ctas(
    monkeypatch, scale_format
) -> None:
    monkeypatch.delenv("B12X_W4A16_SMALL_M_OCCUPANCY", raising=False)
    assert _small_m_residency(scale_format) == (4, 1)
    monkeypatch.setenv("B12X_W4A16_SMALL_M_OCCUPANCY", "2")
    assert _small_m_residency(scale_format) == (3, 2)


def test_small_m_occupancy_two_keeps_other_scale_formats_on_one_cta(
    monkeypatch,
) -> None:
    """E8M0 kernels need more resources than the estimate: two CTAs per SM
    fail the cooperative launch, so they keep the default schedule."""
    monkeypatch.setenv("B12X_W4A16_SMALL_M_OCCUPANCY", "2")
    assert _small_m_residency("e8m0_k32", weight_layout="modelopt") == (4, 1)


def test_small_m_occupancy_rejects_other_values(monkeypatch) -> None:
    monkeypatch.setenv("B12X_W4A16_SMALL_M_OCCUPANCY", "3")
    with pytest.raises(ValueError, match="must be 1 or 2"):
        _small_m_residency("e4m3_k16")


@pytest.mark.parametrize("tile_k,tile_n,blocks", [(128, 128, 1), (64, 256, 4)])
def test_prq2_g128_accepts_matched_iq2_tiles(tile_k, tile_n, blocks):
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig, _validate_block_moe_launch

    common = dict(
        problem_n=2048,
        problem_k=1024,
        cta_m_blocks=blocks,
        tile_n=tile_n,
        tile_k=tile_k,
        cta_threads=256,
        max_shared_mem=1 << 30,
        weight_layout="prq2",
        uses_m_block_8=blocks == 1,
    )
    assert _candidate_tile_fits(**common, scale_format="prq2_g128")
    # Other PRQ2 scale groups retain their previously qualified tile set.
    for group in (16, 32, 64):
        assert not _candidate_tile_fits(**common, scale_format=f"prq2_g{group}")
    # Public override validation must retain the query's scale format.
    query = SimpleNamespace(
        source_format="prq2",
        activation="relu2",
        hidden_size=1024,
        intermediate_size=2048,
        w4a16_scale_format="prq2_g128",
        w4a16_block_size_m=None,
    )
    config = MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="direct" if blocks == 1 else "packed",
        w4a16_tile_config=(tile_k, tile_n, tile_k, tile_n),
        w4a16_block_size_m=8 if blocks == 1 else 64,
        w4a16_pipeline_stages=2 if blocks == 1 else 4,
    )
    _validate_block_moe_launch(query, config)


def test_prq2_half_group_tile_reserves_one_scale_group():
    from b12x.moe._shared.kernels.w4a16.kernel import _shared_memory_footprint

    common = dict(
        cta_m_blocks=4,
        tile_n=256,
        tile_k=64,
        weight_layout="prq2",
        pipeline_stages=4,
    )
    # K64 consumes one staged scale group for both G64 and G128.
    assert _shared_memory_footprint(**common, scale_format="prq2_g128") == (
        _shared_memory_footprint(**common, scale_format="prq2_g64")
    )


@pytest.mark.parametrize("tokens", [1, 8])
@pytest.mark.parametrize("intermediate", [2048, 2304])
def test_prq2_default_decode_selects_two_ctas(tokens, intermediate):
    from b12x.moe._shared.kernels.w4a16.kernel import _select_tile_config

    assert (
        _w4a16_pipeline_stages(
            weight_layout="prq2",
            scale_format="prq2_g128",
            tile_n=128,
            tile_k=128,
            uses_m_block_8=True,
            pipeline_stages=None,
        )
        == 2
    )
    for n, k, m, topk in (
        (intermediate, 1024, tokens, 9),
        (1024, intermediate, tokens * 9, 1),
    ):
        assert _select_tile_config(
            problem_m=m,
            problem_n=n,
            problem_k=k,
            top_k=topk,
            moe_block_size=8,
            sms=48,
            max_shared_mem=101_376,
            scale_format="prq2_g128",
            weight_layout="prq2",
        ) == (128, 128, 256, 2)


def test_prq2_register_budget_keeps_unmeasured_cases_conservative():
    measured = dict(
        cta_threads=256,
        cta_m_blocks=1,
        cta_n_blocks=8,
        cta_k_blocks=8,
        uses_m_block_8=True,
        weight_layout="prq2",
        scale_format="prq2_g128",
    )
    for stages in (None, 2):
        assert _w4a16_num_regs(**measured, pipeline_stages=stages) == 128
    for change in (
        {"pipeline_stages": 3},
        {"pipeline_stages": 4},
        {"pipeline_stages": 5},
        {"scale_format": "prq2_g64"},
        {"cta_threads": 128, "cta_n_blocks": 4},
        {"uses_m_block_8": False},
        {"cta_m_blocks": 4, "cta_n_blocks": 16, "cta_k_blocks": 4},
    ):
        assert _w4a16_num_regs(**(measured | change)) == 255
