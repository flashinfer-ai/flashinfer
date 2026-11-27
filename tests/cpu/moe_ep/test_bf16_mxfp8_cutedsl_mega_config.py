"""Host-only validation for mixed MXFP8-weight/BF16-activation MegaMoE."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from flashinfer.moe_ep import FinalizeMode

from flashinfer.moe_ep.core.validation.common import is_bf16_mxfp8_cutedsl_supported

cuda_13_required = pytest.mark.skipif(
    not is_bf16_mxfp8_cutedsl_supported(),
    reason="bf16_mxfp8 requires CUDA 13+",
)

from flashinfer.moe_ep import Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
from flashinfer.moe_ep.backends.mega.kernel.sm100.common.bf16_config import (
    Sm100_Bf16_Cutedsl_MegaMoeConfigBase,
)
from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
    MegaMoEBf16Mxfp8Config,
)
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.autotune import (
    bf16_mxfp8_candidates,
)
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.bf16_mxfp8 import (
    MegaMoEBf16Mxfp8Frontend,
)
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.tuner import (
    default_knobs,
    is_valid_bf16_mxfp8,
)

_LEGAL_IMPLS = {
    ((256, 64, 128), "tmem", False, 128),
    ((256, 128, 128), "tmem", False, 128),
    ((256, 256, 128), "smem", False, 128),
    ((256, 256, 128), "tmem", True, 64),
}


def _config(**kwargs):
    return MegaMoEBf16Mxfp8Config(
        rank=0,
        world_size=4,
        num_tokens_per_rank=256,
        num_topk=4,
        num_total_experts=32,
        hidden=1024,
        intermediate=1024,
        **kwargs,
    )


def _impl_key(knobs):
    return (
        knobs["mma_tiler_mnk"],
        knobs["transform_buffer"],
        knobs["accumulator_overlap"],
        knobs["transform_k_tile"],
    )


@pytest.mark.cpu_only
@cuda_13_required
def test_mixed_knobs_and_candidates():
    knobs = default_knobs(256, dtype="bf16_mxfp8")
    assert is_valid_bf16_mxfp8(knobs)
    assert knobs["load_balance_mode"] == "static"
    for experts_per_rank, mode in ((4, "static"), (16, "atomic_counter")):
        assert (
            default_knobs(256, dtype="bf16_mxfp8", experts_per_rank=experts_per_rank)[
                "load_balance_mode"
            ]
            == mode
        )
    assert is_valid_bf16_mxfp8(
        {
            **knobs,
            "mma_tiler_mnk": (256, 256, 128),
            "transform_buffer": "smem",
            "accumulator_overlap": False,
            "transform_k_tile": 128,
            "num_weight_stages": None,
            "num_activation_stages": None,
            "runtime_mma_split": False,
        }
    )
    assert not is_valid_bf16_mxfp8({**knobs, "mma_tiler_mnk": (256, 256, 128)})
    assert not is_valid_bf16_mxfp8({**knobs, "token_back_mode": "standalone_warps"})
    assert not is_valid_bf16_mxfp8({**knobs, "clc_bundle_size": 1})
    for token_back in ("epi_warps", "reuse_dispatch_warps"):
        assert is_valid_bf16_mxfp8(
            {
                **knobs,
                "in_kernel_fc2_reduce": True,
                "token_back_mode": token_back,
            }
        )

    candidates = bf16_mxfp8_candidates()
    assert len(candidates) == 24
    smem_n256 = {
        "mma_tiler_mnk": (256, 256, 128),
        "transform_buffer": "smem",
        "accumulator_overlap": False,
        "transform_k_tile": 128,
        "hidden": 4096,
        "num_total_experts": 256,
    }
    assert is_valid_bf16_mxfp8({**smem_n256, "num_activation_stages": 3})
    assert not is_valid_bf16_mxfp8({**smem_n256, "num_activation_stages": 4})
    # The dispatch buffer grows with hidden: w6a5 fits H4096 but not H7168.
    assert is_valid_bf16_mxfp8({**knobs, "hidden": 4096, "num_total_experts": 512})
    assert not is_valid_bf16_mxfp8(
        {**knobs, "num_activation_stages": 6, "hidden": 4096, "num_total_experts": 512}
    )
    assert not is_valid_bf16_mxfp8({**knobs, "hidden": 7168, "num_total_experts": 384})
    fitted = default_knobs(256, dtype="bf16_mxfp8", hidden=7168, num_total_experts=384)
    assert (fitted["num_weight_stages"], fitted["num_activation_stages"]) == (5, 5)
    assert (
        default_knobs(256, dtype="bf16_mxfp8", hidden=4096, num_total_experts=512)
        == knobs
    )
    assert not is_valid_bf16_mxfp8({**knobs, "num_activation_stages": 1})
    assert {c.get("num_activation_stages") for c in candidates} == {None, 5}
    assert all(is_valid_bf16_mxfp8(c) for c in candidates)
    assert {_impl_key(c) for c in candidates} == _LEGAL_IMPLS
    assert {c["token_back_mode"] for c in candidates} == {
        "epi_warps",
        "reuse_dispatch_warps",
    }

    assert all(c["in_kernel_fc2_reduce"] is False for c in candidates)
    # Permitting ikr adds it as a sweep axis: the deterministic half stays,
    # and stays first so --max-candidates truncates to it.
    permitted = bf16_mxfp8_candidates(enable_in_kernel_fc2_reduce=True)
    assert len(permitted) == 48
    assert permitted[:24] == candidates
    assert all(c["in_kernel_fc2_reduce"] is True for c in permitted[24:])

    assert not is_valid_bf16_mxfp8(
        {
            **knobs,
            "mma_tiler_mnk": (256, 256, 128),
            "transform_buffer": "tmem",
            "accumulator_overlap": True,
            "transform_k_tile": 64,
            "num_activation_stages": None,
            "runtime_mma_split": True,
        }
    )
    assert not is_valid_bf16_mxfp8(
        {
            **knobs,
            "mma_tiler_mnk": (256, 256, 128),
            "transform_buffer": "smem",
        }
    )

    frontend = MegaMoEBf16Mxfp8Frontend(_config())
    frontend.apply_knobs(knobs)
    assert frontend.config == _config(
        group_hint=512,
        flag_batch=4,
        epi_flag_batch=(2, 4),
        runtime_mma_split=True,
        num_weight_stages=6,
        num_activation_stages=5,
    )


@pytest.mark.cpu_only
@cuda_13_required
def test_mixed_batch_invariant_config_defaults_and_runtime_split():
    assert _config(batch_invariant=True).batch_invariant
    with pytest.raises(ValueError, match="runtime_mma_split=False"):
        _config(batch_invariant=True, runtime_mma_split=True)


@pytest.mark.cpu_only
@cuda_13_required
@pytest.mark.parametrize(
    ("mma_tiler_mnk", "transform_buffer", "accumulator_overlap", "transform_k_tile"),
    sorted(_LEGAL_IMPLS),
)
def test_mixed_config_accepts_supported_implementation(
    mma_tiler_mnk, transform_buffer, accumulator_overlap, transform_k_tile
):
    config = _config(
        mma_tiler_mnk=mma_tiler_mnk,
        transform_buffer=transform_buffer,
        accumulator_overlap=accumulator_overlap,
        transform_k_tile=transform_k_tile,
    )
    assert config.num_experts_per_rank == 8


@pytest.mark.cpu_only
@cuda_13_required
def test_mixed_config_rejects_unsupported_implementation_and_token_back():
    with pytest.raises(ValueError, match="implementation tuple"):
        _config(mma_tiler_mnk=(256, 256, 128))
    with pytest.raises(ValueError, match="standalone"):
        _config(token_back_mode="standalone_warps")  # type: ignore[arg-type]


@pytest.mark.cpu_only
@cuda_13_required
def test_mixed_frontend_rejects_unsupported_knobs():
    frontend = MegaMoEBf16Mxfp8Frontend(_config())
    with pytest.raises(ValueError, match="unsupported mixed MegaMoE knobs"):
        frontend.apply_knobs({"mma_tiler_mnk": (256, 256, 128)})


@pytest.mark.cpu_only
@cuda_13_required
def test_mixed_factory_accepts_session_compatible_pinned_knobs(monkeypatch):
    import torch

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import bf16_mxfp8

    def fake_zeros(shape, dtype):
        tensor = torch.zeros(shape, dtype=dtype)
        tensor._mega_plain_alloc = True
        return tensor

    monkeypatch.setattr(bf16_mxfp8, "sym_zeros", fake_zeros)
    knobs = default_knobs(8, dtype="bf16_mxfp8")
    knobs["token_back_mode"] = "reuse_dispatch_warps"
    buf = bf16_mxfp8.get_symm_buffer_for_bf16_mxfp8_mega_moe(
        4,
        8,
        2,
        128,
        128,
        0,
        1,
        knobs=knobs,
    )
    try:
        assert buf._frontend.config.token_back_mode == "reuse_dispatch_warps"
        assert buf._frontend.config.in_kernel_fc2_reduce is False
    finally:
        buf.destroy()


@pytest.mark.cpu_only
@cuda_13_required
def test_mixed_factory_accepts_knobs_on_an_ikr_session(monkeypatch):
    """An ikr + dispatch-warp session must still accept pinned perf knobs."""
    import torch

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import bf16_mxfp8

    def fake_zeros(shape, dtype):
        tensor = torch.zeros(shape, dtype=dtype)
        tensor._mega_plain_alloc = True
        return tensor

    monkeypatch.setattr(bf16_mxfp8, "sym_zeros", fake_zeros)
    buf = bf16_mxfp8.get_symm_buffer_for_bf16_mxfp8_mega_moe(
        4,
        8,
        2,
        128,
        128,
        0,
        1,
        enable_in_kernel_fc2_reduce=True,
        knobs={
            "flag_batch": 4,
            "token_back_mode": "reuse_dispatch_warps",
            "in_kernel_fc2_reduce": True,
        },
    )
    try:
        config = buf._frontend.config
        assert config.in_kernel_fc2_reduce is True
        assert config.token_back_mode == "reuse_dispatch_warps"
        assert config.flag_batch == 4
        assert buf.output_activation.shape == (8, 128)
    finally:
        buf.destroy()


@pytest.mark.cpu_only
@cuda_13_required
def test_mixed_factory_rejects_unpermitted_pinned_ikr(monkeypatch):
    import torch

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import bf16_mxfp8

    monkeypatch.setattr(
        bf16_mxfp8, "sym_zeros", lambda shape, dtype: torch.zeros(shape, dtype=dtype)
    )
    with pytest.raises(ValueError, match="unsupported mixed MegaMoE knobs"):
        bf16_mxfp8.get_symm_buffer_for_bf16_mxfp8_mega_moe(
            4,
            8,
            2,
            128,
            128,
            0,
            1,
            knobs={
                **default_knobs(8, dtype="bf16_mxfp8"),
                "in_kernel_fc2_reduce": True,
            },
        )


@pytest.mark.cpu_only
@cuda_13_required
def test_mixed_frontend_rejects_unpermitted_ikr_knobs():
    with pytest.raises(ValueError, match="unsupported mixed MegaMoE knobs"):
        MegaMoEBf16Mxfp8Frontend(_config()).apply_knobs({"in_kernel_fc2_reduce": True})

    permitted = MegaMoEBf16Mxfp8Frontend(_config(enable_in_kernel_fc2_reduce=True))
    permitted.apply_knobs({"in_kernel_fc2_reduce": True})
    assert permitted.config.in_kernel_fc2_reduce is True


@pytest.mark.cpu_only
@cuda_13_required
def test_mixed_autotune_filters_unpermitted_ikr_candidates(monkeypatch):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import autotune

    frontend = MegaMoEBf16Mxfp8Frontend(_config())
    valid = default_knobs(8, dtype="bf16_mxfp8")
    monkeypatch.setattr(
        "flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.tuning_protocol.choose_knobs",
        lambda _frontend, _launch, candidates, **kwargs: kwargs["candidate_filter"](
            candidates
        ),
    )
    buffer = SimpleNamespace(_frontend=frontend)
    with pytest.warns(
        RuntimeWarning, match="in_kernel_fc2_reduce=True is not permitted"
    ):
        assert autotune.autotune_bf16_mxfp8_mega_moe(
            None,
            None,
            None,
            buffer,
            candidates=[{**valid, "in_kernel_fc2_reduce": True}, valid],
        ) == [valid]
    with pytest.raises(ValueError, match="no valid mixed") as excinfo:
        autotune.autotune_bf16_mxfp8_mega_moe(
            None,
            None,
            None,
            buffer,
            candidates=[{**valid, "in_kernel_fc2_reduce": True}],
        )
    assert "in_kernel_fc2_reduce=True is not permitted" in str(excinfo.value)


@pytest.mark.cpu_only
@cuda_13_required
def test_mixed_backend_is_registered():
    backend = create_mega_kernel(
        Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=128,
            top_k=2,
        )
    )
    assert backend.kernel_name() == "sm100_bf16_mxfp8_bf16_cutedsl"


@pytest.mark.cpu_only
@cuda_13_required
def test_mixed_config_inherits_bf16_options():
    import torch

    config = Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=128,
        top_k=2,
        gate_up_clamp=1.5,
        enable_in_kernel_fc2_reduce=True,
        finalize_mode=FinalizeMode.PERSISTENT,
        num_valid_tokens_tensor=torch.zeros(1, dtype=torch.int32),
    )
    assert isinstance(config, Sm100_Bf16_Cutedsl_MegaMoeConfigBase)
    assert config.gate_up_clamp == 1.5
    assert config.enable_in_kernel_fc2_reduce
    assert config.finalize_mode is FinalizeMode.PERSISTENT
    with pytest.raises(ValueError, match="requires num_valid_tokens_tensor"):
        Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=128,
            top_k=2,
            finalize_mode=FinalizeMode.PERSISTENT,
        )


@pytest.mark.cpu_only
@cuda_13_required
def test_mixed_config_none_finalize_constraints():
    config = Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=128, top_k=2, finalize_mode=FinalizeMode.NONE
    )
    assert config.finalize_mode is FinalizeMode.NONE
    with pytest.raises(ValueError, match="enable_in_kernel_fc2_reduce=False"):
        Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=128,
            top_k=2,
            finalize_mode=FinalizeMode.NONE,
            enable_in_kernel_fc2_reduce=True,
        )
    with pytest.raises(ValueError, match="fixed/offline-tuned knobs"):
        Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=128,
            top_k=2,
            finalize_mode=FinalizeMode.NONE,
            knobs="auto",
        )
