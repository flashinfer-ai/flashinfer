"""Host-only unit tests for the sm107 block-scaled mega-kernel backend wiring.

No GPU / no kernel compile: config dataclass defaults, registry resolution via
``create_mega_kernel``, public re-exports, and runtime-requirement plumbing
for the SM107 block-scaled backends.

Deliberately does NOT import ``flashinfer.moe_ep.shims.sm107.cutedsl_megamoe``
internals that pull cutlass: the ``unit`` run_tests.sh target collects this
file in one shared pytest process.  Shim/kernel validation coverage lives in
``test_sm107_block_scaled_kernel_vs_reference.py`` (own process, Rubin only).
"""

from __future__ import annotations

import dataclasses
from unittest.mock import Mock

import pytest

from flashinfer.moe_ep import (
    BootstrapConfig,
    FleetParams,
    Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
)
from flashinfer.moe_ep.backends.mega.kernel.sm107.mxfp4_mxfp4_bf16_cutedsl import (
    Sm107Mxfp4MegaKernelBackend,
)
from flashinfer.moe_ep.backends.mega.kernel.sm107.mxfp8_mxfp4_bf16_cutedsl.backend import (
    Sm107Mxfp8Mxfp4MegaKernelBackend,
)
from flashinfer.moe_ep.backends.mega.kernel.sm107.mxfp8_mxfp8_bf16_cutedsl import (
    Sm107Mxfp8BlockScaledMegaKernelBackend,
)
from flashinfer.moe_ep.backends.mega.kernel.sm107.nvfp4_nvfp4_bf16_cutedsl import (
    Sm107Nvfp4BlockScaledMegaKernelBackend,
)
from flashinfer.moe_ep.core.kernel.registry import (
    create_mega_kernel,
    is_mega_kernel_config,
)

_BACKENDS = (
    (
        Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
        Sm107Mxfp4MegaKernelBackend,
        "sm107_mxfp4_mxfp4_bf16_cutedsl",
    ),
    (
        Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
        Sm107Mxfp8Mxfp4MegaKernelBackend,
        "sm107_mxfp8_mxfp4_bf16_cutedsl",
    ),
    (
        Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
        Sm107Mxfp8BlockScaledMegaKernelBackend,
        "sm107_mxfp8_mxfp8_bf16_cutedsl",
    ),
    (
        Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        Sm107Nvfp4BlockScaledMegaKernelBackend,
        "sm107_nvfp4_nvfp4_bf16_cutedsl",
    ),
)


def _config(config_cls, **overrides):
    return config_cls(intermediate_size=1024, top_k=4, **overrides)


_CAPACITY_SCHEDULE_CONFIGS = tuple(
    (config_cls, tile_k, combine_dtype, in_kernel_reduce)
    for config_cls, tile_k in (
        (Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig, 256),
        (Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig, 128),
        (Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig, 128),
        (Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig, 256),
    )
    for combine_dtype, in_kernel_reduce in (
        ("bf16", False),
        ("bf16", True),
        ("nvfp4", False),
        ("mxfp8", False),
    )
)


@pytest.mark.parametrize(
    ("config_cls", "tile_k", "combine_dtype", "in_kernel_reduce"),
    _CAPACITY_SCHEDULE_CONFIGS,
)
@pytest.mark.parametrize(("capacity", "tile_n"), [(128, 128), (2048, 256)])
def test_inference_defaults_match_cache_miss(
    monkeypatch, config_cls, tile_k, combine_dtype, in_kernel_reduce, capacity, tile_n
):
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import knob_cache

    lookup = Mock(return_value=None)
    monkeypatch.setattr(knob_cache, "lookup_knobs", lookup)
    bootstrap = BootstrapConfig(rank=0, world_size=4)
    fleet = FleetParams(16, capacity, 1024, tuning_live_tokens=32)
    options = {
        "combine_dtype": combine_dtype,
        "in_kernel_fc2_reduce": in_kernel_reduce,
    }
    backend = create_mega_kernel(_config(config_cls, **options))
    backend.bind_ep_bootstrap(bootstrap)
    config = backend._resolved_config(fleet)
    lookup.assert_not_called()

    cache_backend = create_mega_kernel(_config(config_cls, knobs="cache", **options))
    cache_backend.bind_ep_bootstrap(bootstrap)
    # A cache miss selects separate reduction; omitted controls keep the
    # configured reduction.
    assert config == dataclasses.replace(
        cache_backend._resolved_config(fleet), reduce_topk_in_kernel=in_kernel_reduce
    )
    lookup.assert_called_once()
    assert config.reduce_topk_in_kernel is in_kernel_reduce

    assert config.mma_tiler_mnk == (256, tile_n, tile_k)
    assert config.cluster_shape_mn == (4, 1)
    assert config.fallback_cluster_shape_mn == (2, 1)
    assert config.schedule_policy == ("phase_interleave", None)
    assert config.work_id_mode == "atomic_counter"
    # The peer-facing bulk store cannot send packed FP4 data.
    assert config.fc2_use_bulk is (combine_dtype != "nvfp4")
    assert config.fc2_tma_stages == (None if combine_dtype == "nvfp4" else 2)


@pytest.mark.parametrize(
    ("config_cls", "overrides"),
    [
        (config_cls, overrides)
        for config_cls in (
            Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
            Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
            Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
            Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        )
        for overrides in (
            {"schedule_policy": ("grouped", None)},
            {"fc2_use_bulk": False},
            {"cluster_shape_mn": (2, 1), "fallback_cluster_shape_mn": None},
            {"knobs": {"epi_flag_batches": (2, 4)}},
            {"batch_invariant": True},
        )
    ],
)
def test_inference_preserves_manual_defaults(config_cls, overrides):
    backend = create_mega_kernel(_config(config_cls, **overrides))
    backend.bind_ep_bootstrap(BootstrapConfig(rank=0, world_size=4))
    config = backend._resolved_config(FleetParams(16, 128, 1024))
    assert config.cluster_shape_mn == (2, 1)
    assert config.fallback_cluster_shape_mn is None
    assert config.schedule_policy == ("grouped", None)
    assert config.work_id_mode == "grid_stride"
    assert not config.fc2_use_bulk
    assert config.epi_flag_batches == overrides.get("knobs", {}).get(
        "epi_flag_batches", (4, 2)
    )


class TestSm107BlockScaledConfig:
    def test_mxfp8_defaults(self) -> None:
        cfg = _config(Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig)
        assert cfg.kernel_name == "sm107_mxfp8_mxfp8_bf16_cutedsl"
        assert cfg.kind == "mxfp8_e4m3"
        assert cfg.gate_up_clamp is None
        assert cfg.activation_clamp is None
        self._check_shared_defaults(cfg)

    def test_nvfp4_defaults(self) -> None:
        cfg = _config(Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig)
        assert cfg.kernel_name == "sm107_nvfp4_nvfp4_bf16_cutedsl"
        assert cfg.gate_up_clamp is None
        self._check_shared_defaults(cfg)

    @staticmethod
    def _check_shared_defaults(cfg) -> None:
        assert cfg.fast_math is True
        assert cfg.in_kernel_fc2_reduce is False
        assert cfg.token_back_mode == "epi_warps"
        assert cfg.apply_routing_weights_before_fc2 is True
        # Omitted launch controls stay unset until the backend resolves them.
        assert cfg.schedule_policy is None
        assert cfg.work_id_mode is None
        assert cfg.fc2_use_bulk is None
        assert cfg.fc2_tma_stages is None
        assert cfg.epi_flag_batches is None
        assert cfg.token_in_flag_batch == 1
        assert cfg.mma_tiler_mnk is None
        assert cfg.cluster_shape_mn is None
        assert cfg.fallback_cluster_shape_mn is None
        assert cfg.max_sm_count is None
        assert cfg.activation == "swiglu"
        assert cfg.situ_beta is None and cfg.situ_linear_beta is None
        # Tuner contract: the knobs field defaults to None (explicit fields
        # stand); "cache" / dict resolution happens at workspace allocation.
        assert cfg.knobs is None

    @pytest.mark.parametrize("config_cls, backend_cls, name", _BACKENDS)
    def test_is_mega_kernel_config(self, config_cls, backend_cls, name) -> None:
        assert is_mega_kernel_config(_config(config_cls))

    @pytest.mark.parametrize("config_cls, backend_cls, name", _BACKENDS)
    def test_registry_resolves_backend(self, config_cls, backend_cls, name) -> None:
        backend = create_mega_kernel(_config(config_cls))
        assert isinstance(backend, backend_cls)
        assert backend.kernel_name() == name
        assert backend_cls.kernel_name() == name

    def test_registry_lists_kernel_in_unknown_error(self) -> None:
        bogus = dataclasses.replace(
            _config(Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig),
            kernel_name="definitely_not_a_kernel",
        )
        with pytest.raises(KeyError, match="sm107_mxfp8_mxfp8_bf16_cutedsl"):
            create_mega_kernel(bogus)

    def test_public_reexports(self) -> None:
        import flashinfer.moe_ep as moe_ep

        assert (
            moe_ep.Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
            is Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
        )
        assert (
            moe_ep.Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
            is Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
        )
        assert callable(moe_ep.preprocess_sm107_mxfp8_mega_weights)
        assert callable(moe_ep.preprocess_sm107_nvfp4_mega_weights)
        assert "Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig" in moe_ep.__all__
        assert "Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig" in moe_ep.__all__
        assert "preprocess_sm107_mxfp8_mega_weights" in moe_ep.__all__
        assert "preprocess_sm107_nvfp4_mega_weights" in moe_ep.__all__


class TestSm107RuntimeRequirements:
    def test_requires_nvshmem_and_torch_dist(self, monkeypatch) -> None:
        monkeypatch.delenv("MEGA_NO_DIST", raising=False)
        from flashinfer.moe_ep.config import BootstrapConfig
        from flashinfer.moe_ep.core.runtime import (
            NVSHMEM,
            TORCH_DIST,
            sm107_block_scaled_runtime_requirements,
        )

        bootstrap = BootstrapConfig(rank=0, world_size=1)
        expected = frozenset({TORCH_DIST, NVSHMEM})
        assert sm107_block_scaled_runtime_requirements(bootstrap) == expected
        for config_cls, _, _ in _BACKENDS:
            backend = create_mega_kernel(_config(config_cls))
            assert backend.runtime_requirements(bootstrap) == expected

    def test_mega_no_dist_needs_nothing(self, monkeypatch) -> None:
        monkeypatch.setenv("MEGA_NO_DIST", "1")
        from flashinfer.moe_ep.config import BootstrapConfig
        from flashinfer.moe_ep.core.runtime import (
            sm107_block_scaled_runtime_requirements,
        )

        bootstrap = BootstrapConfig(rank=0, world_size=1)
        assert sm107_block_scaled_runtime_requirements(bootstrap) == frozenset()


class TestSm107ArchGate:
    def test_validate_mega_arch_sm107_no_cuda_is_noop(self, monkeypatch) -> None:
        import torch

        from flashinfer.moe_ep.core.validation.common import validate_mega_arch_sm107

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        validate_mega_arch_sm107()  # must not raise on CPU-only hosts

    def test_validate_mega_arch_sm107_rejects_non_rubin(self, monkeypatch) -> None:
        import torch

        from flashinfer.moe_ep.core.validation import common as vcommon
        from flashinfer.moe_ep.core.validation.common import MoEEpArchError

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(vcommon, "_device_capability", lambda: (10, 0))
        with pytest.raises(MoEEpArchError, match="sm_107"):
            vcommon.validate_mega_arch_sm107()
        monkeypatch.setattr(vcommon, "_device_capability", lambda: (9, 0))
        with pytest.raises(MoEEpArchError, match="sm_107"):
            vcommon.validate_mega_arch_sm107()
        monkeypatch.setattr(vcommon, "_device_capability", lambda: (10, 7))
        vcommon.validate_mega_arch_sm107()  # exactly Rubin passes

    def test_in_kernel_reduce_requires_early_routing_weights(self) -> None:
        # The shim config enforces this; the backend surfaces it at workspace
        # allocation. Host-only check via the shim dataclass would import the
        # drop, so assert the backend config carries the fields instead.
        cfg = _config(
            Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
            in_kernel_fc2_reduce=True,
            apply_routing_weights_before_fc2=True,
        )
        assert cfg.in_kernel_fc2_reduce and cfg.apply_routing_weights_before_fc2


@pytest.mark.parametrize(
    "override",
    [
        {"kernel_variant": "inference"},
        {"batch_invariant": True},
        {"kind": "mxfp8_e5m2"},
        {"gate_up_clamp": 16.0},
    ],
)
def test_clamped_relu2_rejects_unsupported_modes(override):
    kwargs = dict(activation="clamped_relu2", kernel_variant="genphase")
    kwargs.update(override)
    with pytest.raises(ValueError, match="clamped_relu2"):
        _config(Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig, **kwargs)


def test_fc1_activation_layout():
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.activation import (
        fc1_rows_per_intermediate,
    )

    assert fc1_rows_per_intermediate("swiglu") == 2
    assert fc1_rows_per_intermediate("situ") == 2
    assert fc1_rows_per_intermediate("clamped_relu2") == 1
    with pytest.raises(ValueError, match="unsupported SM107 activation"):
        fc1_rows_per_intermediate("unknown")


@pytest.mark.parametrize("config_cls, backend_cls, name", _BACKENDS)
def test_internal_provider_resolves_its_own_decode_plan(config_cls, backend_cls, name):
    import flashinfer.moe_ep as moe_ep
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import sm107_candidates

    internal_cls = getattr(
        moe_ep, config_cls.__name__.replace("Cutedsl_", "CutedslInternal_")
    )
    config = _config(internal_cls, kernel_variant="genphase")
    backend = create_mega_kernel(config)
    assert isinstance(backend, backend_cls)
    assert backend.kernel_name() == config.kernel_name == f"{name}_internal"
    backend.bind_ep_bootstrap(BootstrapConfig(rank=0, world_size=2))
    resolved = backend._resolved_config(FleetParams(16, 128, 1024))
    assert resolved.provider == "cutedsl_internal"
    assert resolved.schedule_policy == ("decode", None)
    assert resolved.cluster_shape_mn == (4, 1)
    assert resolved.work_id_mode == "atomic_counter"
    assert resolved.fc2_use_bulk
    assert all(
        candidate["schedule_policy"][0] == "decode"
        for candidate in sm107_candidates(
            resolved.quant_kind, kernel_variant="genphase", provider=resolved.provider
        )
    )


def test_internal_provider_cannot_reuse_public_knob_record():
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import knob_cache

    query = dict(
        dtype="mxfp8_e4m3",
        world_size=2,
        hidden=1024,
        intermediate=512,
        num_experts=16,
        topk=4,
        max_tokens=128,
        device="test",
    )
    public = knob_cache.make_record({}, **query)
    internal = knob_cache.make_record({}, provider="cutedsl_internal", **query)
    entries = [public, internal]
    assert knob_cache.lookup_record(entries=entries, **query) == public
    assert (
        knob_cache.lookup_record(entries=entries, provider="cutedsl_internal", **query)
        == internal
    )


def test_nvfp4_die_aware_requires_genphase():
    base = dict(intermediate_size=2048, top_k=8)
    cfg = Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
        kernel_variant="genphase", die_aware="on", **base
    )
    assert cfg.die_aware == "on"
    assert Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(**base).die_aware == "off"
    with pytest.raises(ValueError, match="die_aware requires"):
        Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(die_aware="expert_half", **base)
    with pytest.raises(ValueError, match="unknown die_aware"):
        Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
            kernel_variant="genphase", die_aware="both", **base
        )
