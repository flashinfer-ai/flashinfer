import pytest

from flashinfer.fused_moe.core import MoERunner


def test_refine_tuning_config_returns_call_local_config():
    """Regression test for #5625.

    A cached side effect used to overwrite the shared class config, so a later
    first-seen tune_max_num_tokens could re-bucket subsequent calls.
    """
    MoERunner.tuning_config = None
    MoERunner.refine_tuning_config.cache_clear()

    cfg_8192 = MoERunner.refine_tuning_config(8192)
    cfg_256 = MoERunner.refine_tuning_config(256)
    cfg_8192_again = MoERunner.refine_tuning_config(8192)

    assert cfg_8192 is cfg_8192_again
    assert cfg_256 is not cfg_8192
    assert (
        cfg_256.dynamic_tensor_specs[0].opt_shapes
        != cfg_8192.dynamic_tensor_specs[0].opt_shapes
    )
    # The cached method must not mutate shared class state.
    assert MoERunner.tuning_config is None
