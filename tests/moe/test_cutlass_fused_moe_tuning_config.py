"""
Regression test for #5625: the cached tuning-config builder used to write to
shared class state, so a later first-seen ``tune_max_num_tokens`` could
re-bucket calls that were already tuned.

The builder is now a pure module-level function, so it can be tested without
building the CUTLASS module (which needs a GPU toolchain).
"""

from flashinfer.autotuner import TuningConfig
from flashinfer.fused_moe.core import make_cutlass_fused_moe_tuning_config


def test_tuning_config_is_cached_per_token_budget():
    make_cutlass_fused_moe_tuning_config.cache_clear()

    cfg_8192 = make_cutlass_fused_moe_tuning_config(8192)
    cfg_256 = make_cutlass_fused_moe_tuning_config(256)
    cfg_8192_again = make_cutlass_fused_moe_tuning_config(8192)

    assert isinstance(cfg_8192, TuningConfig)
    # Same budget -> same object, so autotuner cache keys stay stable.
    assert cfg_8192 is cfg_8192_again
    # Different budget -> different config, not a shared mutation.
    assert cfg_256 is not cfg_8192


def test_tuning_buckets_follow_the_token_budget():
    cfg_8192 = make_cutlass_fused_moe_tuning_config(8192)
    cfg_256 = make_cutlass_fused_moe_tuning_config(256)

    spec_8192 = cfg_8192.dynamic_tensor_specs[0]
    spec_256 = cfg_256.dynamic_tensor_specs[0]

    assert tuple(spec_8192.gen_tuning_buckets) != tuple(spec_256.gen_tuning_buckets)
    assert max(spec_256.gen_tuning_buckets) <= 256
    assert max(spec_8192.gen_tuning_buckets) >= 4096


def test_builder_has_no_class_state_side_effects():
    """The builder must not mutate anything - it only returns a config."""
    before = dict(vars(TuningConfig))
    make_cutlass_fused_moe_tuning_config.cache_clear()
    make_cutlass_fused_moe_tuning_config(8192)
    make_cutlass_fused_moe_tuning_config(256)
    assert dict(vars(TuningConfig)) == before
