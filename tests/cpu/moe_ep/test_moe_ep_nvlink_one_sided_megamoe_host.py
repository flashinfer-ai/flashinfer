"""Host-only contracts of the NVLinkOneSided MegaMoE backend.

``sm103_mxfp8_mxfp4_bf16_nvlink_one_sided`` without a GPU and without
importing the CuTe DSL: registration and exports, config and knob validation,
``sync_protocol`` and the engine protocols it selects, the tactics a
workspace holds and how a call's largest token count over the ranks picks
one, the shapes and devices ``validate_init`` rejects, the CUDA graph capture guard,
the activation (SwiGLU or SiTU) and its engine configs, the shared expert's
config and weights, and the host mirror of the main kernel's token tile
choice; and the same backend on SM107
(``sm107_mxfp8_mxfp4_bf16_nvlink_one_sided``): its registration, devices,
engine config and ``sync_protocol``. The engine path each capacity resolves
to is asserted by the layer-vs-oracle cases in
``tests/moe_ep/test_moe_ep_nvlink_one_sided_megamoe_multirank.py``.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from flashinfer.moe_ep import (
    BootstrapConfig,
    FleetParams,
    MoEEpConfigError,
    Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig as Config,
    Sm107_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig as RubinConfig,
    preprocess_sm103_mxfp4_nvlink_one_sided_mega_weights,
)
from flashinfer.moe_ep.backends.mega.kernel.sm103.mxfp8_mxfp4_bf16_nvlink_one_sided import (
    Sm103Mxfp8Mxfp4NVLinkOneSidedMegaKernelBackend,
    preprocess_mega_weights,
)
from flashinfer.moe_ep.backends.mega.kernel.sm107.mxfp8_mxfp4_bf16_nvlink_one_sided import (
    Sm107Mxfp8Mxfp4NVLinkOneSidedMegaKernelBackend,
)
from flashinfer.moe_ep.core.kernel.registry import (
    _available_mega_kernels,
    create_mega_kernel,
)

pytestmark = pytest.mark.cpu_only

NAME = "sm103_mxfp8_mxfp4_bf16_nvlink_one_sided"
RUBIN_NAME = "sm107_mxfp8_mxfp4_bf16_nvlink_one_sided"
HIDDEN = 4096
INTERMEDIATE = 2048
EXPERTS = 256
TOPK = 6
CLAMP = 10.0
SHARED = {"shared_expert": "fp8_in_kernel"}
# The protocols a config forces, and the engine fields each one resolves to.
SENTINEL = {"sync_protocol": "sentinel"}
FENCE = {"sync_protocol": "fence"}
SENTINEL_ENGINE = {"dispatch_protocol": "sentinel", "combine_protocol": "sentinel"}
FENCE_ENGINE = {"dispatch_protocol": "pull", "combine_protocol": "counter"}
POOL = {"fc1_token_pool": True}
LAZY = {"lazy_claims": True}
EAGER = {"lazy_claims": False}
NO_HEAD = {"shared_expert_entry": False}
DIE_LOCAL = {"die_local_weights": True}
IN_KERNEL = {"reduce_topk_in_kernel": True}
# Kimi-K3's SiTU betas.
SITU = {"activation": "situ", "situ_beta": 4.0, "situ_linear_beta": 25.0}


def _config(**fields):
    return Config(intermediate_size=INTERMEDIATE, top_k=TOPK, **fields)


def _kernel(world: int, *, top_k: int = TOPK, **fields):
    kernel = create_mega_kernel(
        Config(
            intermediate_size=INTERMEDIATE,
            top_k=top_k,
            activation_clamp=CLAMP,
            **fields,
        )
    )
    kernel.bind_ep_bootstrap(
        BootstrapConfig(world_size=world, rank=world - 1, auto_bootstrap=False)
    )
    return kernel


def _fleet(capacity: int, hidden: int = HIDDEN) -> FleetParams:
    return FleetParams(
        num_experts=EXPERTS, max_tokens_per_rank=capacity, token_hidden_size=hidden
    )


def _engine_config(capacity: int, world: int = 8, knobs=None, **fields):
    return _kernel(world, knobs=knobs, **fields)._engine_config(_fleet(capacity))


def test_registration_and_exports():
    assert NAME in _available_mega_kernels()
    config = _config(gate_up_clamp=CLAMP)
    assert config.kernel_name == NAME
    backend = create_mega_kernel(config)
    assert isinstance(backend, Sm103Mxfp8Mxfp4NVLinkOneSidedMegaKernelBackend)
    assert backend.kernel_name() == NAME
    assert backend.supports_output_view
    assert backend.supports_staging_buffers
    assert (
        preprocess_sm103_mxfp4_nvlink_one_sided_mega_weights is preprocess_mega_weights
    )


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"knobs": "auto"}, "no autotuner"),
        ({"gate_up_clamp": 7.0, "activation_clamp": 10.0}, "same clamp"),
        ({"die_local_weights": 1}, "die_local_weights must be None or a bool"),
        ({"reduce_topk_in_kernel": 1}, "reduce_topk_in_kernel must be a bool"),
        ({"routing_weights_after_fc2": 1}, "routing_weights_after_fc2 must be a bool"),
        ({"fc1_token_pool_capacity": -1}, "fc1_token_pool_capacity"),
        ({"shared_expert": "bf16"}, "shared_expert must be"),
        ({**SHARED, "shared_gate_up_clamp": -1.0}, "shared_gate_up_clamp"),
        ({**SHARED, "shared_bf16_rounding": 1}, "shared_bf16_rounding must be a bool"),
        ({"shared_gate_up_clamp": 10.0}, "need shared_expert"),
        # The recipe's BF16 rounding of the routes' sum needs the separate reduce.
        (
            {**SHARED, "shared_bf16_rounding": True, "reduce_topk_in_kernel": True},
            "reduce_topk_in_kernel",
        ),
        # SiTU takes both betas, positive and finite real numbers, and no clamp;
        # SwiGLU takes neither beta; the shared expert runs SwiGLU only.
        ({"activation": "gelu"}, "activation must be 'swiglu' or 'situ'"),
        ({"activation": "situ"}, "needs situ_beta positive"),
        ({**SITU, "situ_linear_beta": None}, "needs situ_linear_beta positive"),
        ({**SITU, "situ_beta": 0.0}, "needs situ_beta positive"),
        ({**SITU, "situ_linear_beta": -25.0}, "needs situ_linear_beta positive"),
        ({**SITU, "situ_beta": float("inf")}, "needs situ_beta positive"),
        ({**SITU, "situ_beta": float("nan")}, "needs situ_beta positive"),
        ({**SITU, "situ_beta": True}, "needs situ_beta positive"),
        ({**SITU, "situ_linear_beta": "25"}, "needs situ_linear_beta positive"),
        ({"situ_beta": 4.0, "situ_linear_beta": 25.0}, "need activation='situ'"),
        ({"situ_linear_beta": 25.0}, "need activation='situ'"),
        ({**SITU, "gate_up_clamp": CLAMP}, "takes no clamp"),
        ({**SITU, "activation_clamp": CLAMP}, "takes no clamp"),
        ({**SITU, **SHARED}, "shared expert runs SwiGLU only"),
        ({**SITU, **SHARED, "shared_gate_up_clamp": CLAMP}, "SwiGLU only"),
        ({**SITU, "shared_gate_up_clamp": CLAMP}, "need shared_expert"),
        # One protocol selector, with the all-to-all's values; the engine's
        # protocol fields are not knobs.
        ({"sync_protocol": "pull"}, "sync_protocol must be one of"),
        ({"sync_protocol": "counter"}, "sync_protocol must be one of"),
        ({"sync_protocol": None}, "sync_protocol must be one of"),
        ({"knobs": {"dispatch_protocol": "pull"}}, "select the protocols with sync"),
        ({"knobs": {"combine_protocol": "counter"}}, "select the protocols with sync"),
        (
            {**SENTINEL, "knobs": {"dispatch_protocol": "sentinel"}},
            "cannot set \\['dispatch_protocol'\\]",
        ),
    ],
)
def test_config_validation(fields, message):
    with pytest.raises(ValueError, match=message):
        _config(**fields)


@pytest.mark.parametrize(
    "capacity, knobs, fields, message",
    [
        # Engine fields the host owns, names no engine field has, and the capacity.
        (128, {"hidden": 1024}, {}, "unknown"),
        (128, {"weight_layout": "kmajor"}, {}, "unknown"),
        (8200, None, {}, "at most 8192 tokens per rank"),
        (1024, {"dispatch_rounds": 4}, {}, "unknown"),
        # The pull dispatch's knobs need the pull dispatch, which the Sentinel
        # protocols do not run.
        (512, {"comm_pull_depth": 2}, SENTINEL, "comm_pull_depth"),
        (512, {"pull_warps": 4}, SENTINEL, "pull_warps"),
        (512, {"comm_exchange_ctas": 8}, SENTINEL, "comm_exchange_ctas"),
        (128, {"pull_warps": 4}, {}, "pull_warps"),
        (512, {"pull_warps": 5}, FENCE, "pull_warps"),
        # FC1's token pool takes the walking CTAs' rows and four Gather-B warps.
        (2048, {"fc1_token_pool": 1}, FENCE, "fc1_token_pool"),
        (2048, {**POOL, "pull_warps": 4}, FENCE, "fc1_token_pool"),
        (2048, {**POOL, "gather_b_warps": 8}, FENCE, "fc1_token_pool"),
        (128, POOL, SENTINEL, "fc1_token_pool"),
        (2048, {"fc1_token_pool_fallback": "expert"}, {}, "fc1_token_pool_fallback"),
        (2048, {"gather_b_warps": 6}, {}, "gather_b_warps must be"),
        # Rings, tiles, prefetch and die-local weights.
        (512, {"token_ab_stages": 1}, {}, "token_ab_stages must be"),
        (1024, {"alternate_token_tile_n": 64}, {}, "alternate_token_tile_n must be"),
        (1024, {"token_tile_choice": "alternate"}, {}, "token_tile_choice must be"),
        (256, {"entry_prefetch_bytes": -1}, {}, "entry_prefetch_bytes must be"),
        (1024, {"work_id_mode": "grid_stride"}, DIE_LOCAL, "die_local_weights req"),
        # Lazy claims and their lead.
        (128, {"lazy_claims": 1}, {}, "Python bool"),
        (128, {**LAZY, "claim_lead_k_tiles": 0}, {}, "positive Python integer"),
        (128, {**EAGER, "claim_lead_k_tiles": 8}, {}, "only to lazy claims"),
        # Combine-slot knobs belong to the Fence combine's slots.
        (256, {"discard_combine_slots": True}, SENTINEL, "protocol='counter'"),
        (256, {"combine_warp_stores": True}, SENTINEL, "protocol='counter'"),
        (
            4096,
            {"discard_combine_slots": True},
            {**FENCE, **IN_KERNEL},
            "no combine slots",
        ),
        # Shared-expert knobs need a shared expert, and take only their values.
        (256, {"shared_expert_entry": True}, {}, "need shared_expert"),
        (256, {"shared_fc2_placement": "late"}, SHARED, "shared_fc2_placement must"),
        (2048, {"shared_head_token_tiles": 0}, SHARED, "shared_head_token_tiles must"),
        (2048, {"shared_head_token_tiles": 2, **NO_HEAD}, SHARED, "caps the entry"),
    ],
)
def test_knob_validation(dist_not_initialized, capacity, knobs, fields, message):
    with pytest.raises(MoEEpConfigError, match=message):
        _engine_config(capacity, 8, knobs, **fields)


def test_engine_config_validation():
    """The engine config rejects the combinations the backend never resolves to."""
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        Sm100GenphaseMoeConfig,
    )

    common = dict(
        num_total_experts=EXPERTS,
        max_tokens_per_rank=256,
        num_topk=TOPK,
        hidden=HIDDEN,
        intermediate=INTERMEDIATE,
        rank=0,
        world_size=8,
        quant_kind="mxfp4_mxfp8",
        cluster_shape_mn=(2, 1),
        mma_tiler_mnk=(256, 128, 128),
        **SENTINEL_ENGINE,
    )
    Sm100GenphaseMoeConfig(**SHARED, **common)
    Sm100GenphaseMoeConfig(**{**common, **FENCE_ENGINE})
    shared_rounding = {**SHARED, "shared_bf16_rounding": True}
    for fields, message in (
        # Two dispatch protocols; "counter" names the Fence combine only.
        ({"dispatch_protocol": "counter"}, "'sentinel' or 'pull'"),
        # The pull dispatch needs the Fence combine, whose tail signals order
        # the peers' fetches before the next staging.
        ({"dispatch_protocol": "pull"}, "requires combine_protocol='counter'"),
        (IN_KERNEL, "only under combine_protocol='counter'"),
        ({**SHARED, "cluster_shape_mn": (4, 1)}, "shared_expert needs GenPhase"),
        ({**shared_rounding, **IN_KERNEL, **FENCE_ENGINE}, "in-kernel top-k reduce"),
    ):
        with pytest.raises(ValueError, match=message):
            Sm100GenphaseMoeConfig(**{**common, **fields})


@pytest.mark.parametrize(
    "tokens, world, experts, topk, hidden, dispatch",
    [
        # Top-6 of 384 experts at hidden 5120: the routed rows bound the Sentinel
        # dispatch at 397 tokens per rank (12 MiB of 2382 rows of 5280 bytes) at
        # every EP size.
        (397, 8, 384, 6, 5120, "sentinel"),
        (398, 8, 384, 6, 5120, "pull"),
        (4096, 8, 384, 6, 5120, "pull"),
        (397, 4, 384, 6, 5120, "sentinel"),
        (398, 4, 384, 6, 5120, "pull"),
        (397, 1, 48, 6, 5120, "sentinel"),
        (398, 1, 48, 6, 5120, "pull"),
        # Top-16 of 896 experts at hidden 3584: at 212 tokens per rank, at EP8 and
        # EP16 alike.
        (212, 16, 896, 16, 3584, "sentinel"),
        (213, 16, 896, 16, 3584, "pull"),
        (212, 8, 896, 16, 3584, "sentinel"),
        (213, 8, 896, 16, 3584, "pull"),
    ],
)
def test_dispatch_rule(tokens, world, experts, topk, hidden, dispatch):
    """The Sentinel dispatch while a rank's routed rows take at most 12 MiB, at any EP size.

    The combine follows the dispatch.
    """
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        dispatch_protocol,
        nvlink_one_sided_tiling,
        sentinel_max_tokens,
    )

    assert dispatch_protocol(tokens, topk, hidden) == dispatch
    assert (tokens <= sentinel_max_tokens(topk, hidden)) == (dispatch == "sentinel")
    tiling = nvlink_one_sided_tiling(tokens, world, experts, topk, hidden)
    assert tiling["dispatch_protocol"] == dispatch
    combine = "sentinel" if dispatch == "sentinel" else "counter"
    assert tiling["combine_protocol"] == combine
    # "auto" is the rule, and forcing the protocol the rule picks changes nothing.
    chosen = "sentinel" if dispatch == "sentinel" else "fence"
    for protocol in ("auto", chosen):
        assert tiling == nvlink_one_sided_tiling(
            tokens, world, experts, topk, hidden, sync_protocol=protocol
        )


@pytest.mark.parametrize("topk", [1, 6, 8, 16, 32])
def test_dispatch_rule_stays_within_the_sentinel_plane(topk):
    """The rule's Sentinel bound stays within what one CTA stages of a rank's top-k plane.

    The Sentinel exchange stages a rank's ids and scores, 8 bytes per route, in
    one CTA's shared memory: about 29,000 routes. The routed-rows bound keeps
    the rule below that at every admitted hidden size, a multiple of 512.
    """
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        sentinel_max_tokens,
    )

    for hidden in (512, 1024, 3584, 7168):
        assert sentinel_max_tokens(topk, hidden) * topk <= 29_000


@pytest.mark.parametrize("capacity", [1, 16, 128, 256, 288, 512, 1024, 2048, 4096])
@pytest.mark.parametrize("world", [2, 8])
def test_sync_protocol(dist_not_initialized, capacity, world):
    """``sync_protocol`` selects the dispatch and combine pair; the schedule follows it.

    "sentinel" runs the Sentinel dispatch and combine and "fence" the pull
    dispatch and the Fence (counter) combine at every capacity; "auto" resolves
    to the one of them the dispatch rule picks, field for field. The pull
    dispatch's pipelined groups and lazy claims, and the in-kernel
    top-k reduce, follow the protocol, not the capacity alone.
    """
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        dispatch_protocol,
    )
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend.block_scaled import (
        LAZY_CLAIMS_MAX_TOKENS,
    )
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend.genphase import (
        PULL_LAZY_CLAIMS_MIN_TOKENS,
        SINGLE_GROUP_MAX_TOKENS,
    )

    assert _config().sync_protocol == "auto"
    configs = {
        protocol: _engine_config(capacity, world, sync_protocol=protocol)
        for protocol in ("auto", "sentinel", "fence")
    }
    sentinel, fence = configs["sentinel"], configs["fence"]
    assert (sentinel.dispatch_protocol, sentinel.combine_protocol) == (
        "sentinel",
        "sentinel",
    )
    assert (fence.dispatch_protocol, fence.combine_protocol) == ("pull", "counter")
    rule = dispatch_protocol(capacity, TOPK, HIDDEN)
    assert configs["auto"] == (sentinel if rule == "sentinel" else fence)
    # Cluster shape follows the load; Sentinel promotes N64 to N128 (with N64
    # alternate) from 128 tokens per rank upward so skewed routing keeps one
    # tile per expert while balanced routing switches dynamically to N64.
    assert sentinel.cluster_shape_mn == fence.cluster_shape_mn
    if capacity >= 128 and fence.resolved_mma_tiler_mnk[1] == 64:
        assert sentinel.resolved_mma_tiler_mnk == (256, 128, 128)
        assert sentinel.resolved_alternate_token_tile_n == 64
        assert sentinel.fc2_tma_stages == 1
    else:
        for name in ("mma_tiler_mnk", "fc2_tma_stages"):
            assert getattr(sentinel, name) == getattr(fence, name)
    # Up to SINGLE_GROUP_MAX_TOKENS one schedule group holds every FC1 tile;
    # above it the kernel sizes the groups in rounds of its clusters (no hint)
    # and pipelines them. Lazy claims: the pull dispatch's from
    # PULL_LAZY_CLAIMS_MIN_TOKENS, the Sentinel dispatch's at the smallest
    # capacities.
    single = capacity <= SINGLE_GROUP_MAX_TOKENS
    assert sentinel.pipelined_groups == fence.pipelined_groups == (not single)
    assert sentinel.schedule_policy == fence.schedule_policy
    assert sentinel.schedule_policy == ("grouped", 4096 if single else None)
    assert fence.resolved_lazy_claims == (capacity >= PULL_LAZY_CLAIMS_MIN_TOKENS)
    assert sentinel.resolved_lazy_claims == (capacity <= LAZY_CLAIMS_MAX_TOKENS)
    # The in-kernel top-k reduce takes effect under the Fence combine only.
    for protocol, config in configs.items():
        inplace = _engine_config(capacity, world, sync_protocol=protocol, **IN_KERNEL)
        assert inplace.reduce_topk_in_kernel == (config.combine_protocol == "counter")
        assert inplace == dataclasses.replace(
            config, reduce_topk_in_kernel=inplace.reduce_topk_in_kernel
        )


def test_sync_protocol_tiling_rejects_other_names():
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        nvlink_one_sided_tiling,
    )

    for protocol in ("pull", "counter", "flag"):
        with pytest.raises(ValueError, match="sync_protocol must be one of"):
            nvlink_one_sided_tiling(
                128, 8, EXPERTS, TOPK, HIDDEN, sync_protocol=protocol
            )


def test_forced_sentinel_build_failure_names_sync_protocol(
    dist_not_initialized, monkeypatch
):
    """An engine the forced Sentinel protocols cannot build fails at init and names ``sync_protocol``.

    Where "auto" would run the Fence protocols the message says so; where it
    would run the Sentinel ones too, or the protocol is not forced, the
    engine's own error stands.
    """
    import torch

    from flashinfer.moe_ep.backends.mega.kernel.sm103.mxfp8_mxfp4_bf16_nvlink_one_sided import (
        backend,
    )

    def fail(config):
        raise MoEEpConfigError("cannot build its engine: SMEM plan needs more")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (10, 3))
    monkeypatch.setattr(backend, "_build_engine", fail)
    bootstrap = BootstrapConfig(world_size=8, rank=7, auto_bootstrap=False)
    for capacity, fields, hint in (
        (4096, SENTINEL, True),
        (128, SENTINEL, False),
        (4096, FENCE, False),
        (4096, {}, False),
    ):
        with pytest.raises(MoEEpConfigError, match="SMEM plan") as error:
            _kernel(8, **fields).validate_init(bootstrap, _fleet(capacity))
        named = "sync_protocol='auto' runs the Fence protocols" in str(error.value)
        assert named == hint, (capacity, fields)


def test_init_rejections(dist_not_initialized, monkeypatch):
    """Rows not in runs of 32 x 16 bytes and top_k above 32 fail at init."""
    import torch

    # Host-only: skip the device checks and the engine build of validate_init.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    bootstrap = BootstrapConfig(world_size=4, rank=3, auto_bootstrap=False)
    for capacity in (128, 256):
        for hidden in (2304, 3840):
            with pytest.raises(MoEEpConfigError, match="multiple of 512"):
                _kernel(4).validate_init(bootstrap, _fleet(capacity, hidden))
        # Kimi-K3's 3584 among them.
        for hidden in (2560, 3072, 3584):
            _kernel(4).validate_init(bootstrap, _fleet(capacity, hidden))
    with pytest.raises(MoEEpConfigError, match="top_k up to 32"):
        _kernel(4, top_k=33).validate_init(bootstrap, _fleet(128))
    _kernel(4, top_k=32).validate_init(bootstrap, _fleet(128))


def test_init_admits_sm100_and_sm103(dist_not_initialized, monkeypatch):
    """``validate_init`` builds the engine on SM100 (B200) and SM103 (B300) devices only."""
    import torch

    from flashinfer.moe_ep import MoEEpArchError
    from flashinfer.moe_ep.backends.mega.kernel.sm103.mxfp8_mxfp4_bf16_nvlink_one_sided import (
        backend,
    )

    built = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(backend, "_build_engine", built.append)
    bootstrap = BootstrapConfig(world_size=4, rank=3, auto_bootstrap=False)
    for capability in ((10, 0), (10, 3), (10, 7), (9, 0), (11, 0), (12, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: capability)
        built.clear()
        if capability in ((10, 0), (10, 3)):
            kernel = _kernel(4)
            kernel.validate_init(bootstrap, _fleet(128))
            # Every tactic's engine, the capacity's own last.
            assert built == list(kernel._tactic_configs(_fleet(128)))
            assert built[-1] == kernel._engine_config(_fleet(128))
        else:
            with pytest.raises(MoEEpArchError, match="sm_100 or sm_103"):
                _kernel(4).validate_init(bootstrap, _fleet(128))
            assert not built


def test_sm107_backend(dist_not_initialized, monkeypatch):
    """The SM107 backend: its registration, the SM107 devices it admits, and Blackwell's engine configs on Rubin.

    Every field of the SM103 config carries over: at every capacity, under
    each ``sync_protocol`` and with SwiGLU or SiTU, the Rubin engine config
    equals the Blackwell one field for field, in Rubin's config and workspace
    classes. Its config validates ``sync_protocol`` and the protocol knobs
    under its own name, and a forced Sentinel engine that cannot build names
    ``sync_protocol`` on Rubin as on Blackwell.
    """
    import torch

    from flashinfer.moe_ep import MoEEpArchError
    from flashinfer.moe_ep.backends.mega.kernel.sm103.mxfp8_mxfp4_bf16_nvlink_one_sided import (
        backend,
    )
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        Sm100GenphaseSymmBuffer,
        Sm107GenphaseMoeConfig,
        Sm107GenphaseSymmBuffer,
        genphase_symm_buffer_type,
    )

    def rubin_config(**fields):
        return RubinConfig(intermediate_size=INTERMEDIATE, top_k=TOPK, **fields)

    bootstrap = BootstrapConfig(world_size=8, rank=7, auto_bootstrap=False)

    def kernels(**fields):
        """The SM107 and SM103 backends of one config, bound as EP8 rank 7."""
        pair = (
            create_mega_kernel(rubin_config(**fields)),
            create_mega_kernel(_config(**fields)),
        )
        for kernel in pair:
            kernel.bind_ep_bootstrap(bootstrap)
        return pair

    assert RUBIN_NAME in _available_mega_kernels()
    config = rubin_config(activation_clamp=CLAMP)
    assert config.kernel_name == RUBIN_NAME
    rubin = create_mega_kernel(config)
    assert isinstance(rubin, Sm107Mxfp8Mxfp4NVLinkOneSidedMegaKernelBackend)
    assert rubin.kernel_name() == RUBIN_NAME
    # SiTU still excludes the shared expert on Rubin as on Blackwell.
    with pytest.raises(ValueError, match="shared expert runs SwiGLU only"):
        rubin_config(**SITU, **SHARED)
    with pytest.raises(ValueError, match="sync_protocol must be one of"):
        rubin_config(sync_protocol="pull")
    with pytest.raises(ValueError, match=f"{RUBIN_NAME} knobs cannot set"):
        rubin_config(knobs={"dispatch_protocol": "pull"})

    # The same tiling, protocols, activation and shared expert as on Blackwell,
    # in the Rubin engine config and workspace.
    for variant in (
        {"activation_clamp": CLAMP},
        SITU,
        {"activation_clamp": CLAMP, **SHARED},
        {"activation_clamp": CLAMP, **SHARED, "shared_gate_up_clamp": 7.0},
        {"activation_clamp": CLAMP, **SHARED, "shared_bf16_rounding": True},
        {"activation_clamp": CLAMP, **SHARED, **DIE_LOCAL},
    ):
        for protocol in ("auto", "sentinel", "fence"):
            rubin, blackwell = kernels(sync_protocol=protocol, **variant)
            for capacity in (1, 128, 256, 512, 1024, 2048, 4096, 8192):
                rubin_engine = rubin._engine_config(_fleet(capacity))
                blackwell_engine = blackwell._engine_config(_fleet(capacity))
                assert type(rubin_engine) is Sm107GenphaseMoeConfig
                assert rubin_engine.instruction_k == 64
                assert blackwell_engine.instruction_k == 32
                rubin_dict = dataclasses.asdict(rubin_engine)
                blackwell_dict = dataclasses.asdict(blackwell_engine)
                # SM107's 327 KiB SMEM keeps fc2_tma_stages=2 at N128 and enables
                # 2-WG (8-warp) epilogue + TMA combine + fc2_wait_read for Pull >= 2048.
                sm107_large_epi8 = (
                    capacity >= 2048
                    and rubin_engine.dispatch_protocol == "pull"
                    and rubin_engine.resolved_mma_tiler_mnk[1] >= 128
                )
                if sm107_large_epi8:
                    assert rubin_dict.pop("epilogue_warps") == 8
                    assert blackwell_dict.pop("epilogue_warps") is None
                    assert rubin_dict.pop("combine_warp_stores") is False
                    assert blackwell_dict.pop("combine_warp_stores") is None
                    assert rubin_dict.pop("fc2_wait_read") is True
                    assert blackwell_dict.pop("fc2_wait_read") is False
                    assert rubin_dict.pop("fc2_tma_stages") == 2
                    assert blackwell_dict.pop("fc2_tma_stages") == 1
                elif rubin_engine.resolved_mma_tiler_mnk[1] == 128:
                    assert rubin_dict.pop("fc2_tma_stages") == 2
                    assert blackwell_dict.pop("fc2_tma_stages") == 1
                assert rubin_dict == blackwell_dict
                assert (
                    genphase_symm_buffer_type(rubin_engine) is Sm107GenphaseSymmBuffer
                )
                assert (
                    genphase_symm_buffer_type(blackwell_engine)
                    is Sm100GenphaseSymmBuffer
                )
            if protocol != "auto":
                sentinel = protocol == "sentinel"
                assert rubin_engine.dispatch_protocol == (
                    "sentinel" if sentinel else "pull"
                )
                assert rubin_engine.combine_protocol == (
                    "sentinel" if sentinel else "counter"
                )

    rubin = kernels(activation_clamp=CLAMP)[0]
    built = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(backend, "_build_engine", built.append)
    for capability in ((10, 7), (10, 0), (10, 3), (12, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: capability)
        built.clear()
        if capability == (10, 7):
            rubin.validate_init(bootstrap, _fleet(128))
            # Every tactic's engine, the capacity's own last.
            assert built == list(rubin._tactic_configs(_fleet(128)))
            assert built[-1] == rubin._engine_config(_fleet(128))
            assert all(type(config) is Sm107GenphaseMoeConfig for config in built)
        else:
            with pytest.raises(MoEEpArchError, match="sm_107"):
                rubin.validate_init(bootstrap, _fleet(128))
            assert not built

    def fail(config):
        raise MoEEpConfigError("cannot build its engine: SMEM plan needs more")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (10, 7))
    monkeypatch.setattr(backend, "_build_engine", fail)
    for fields, hint in ((SENTINEL, True), ({}, False)):
        forced = kernels(activation_clamp=CLAMP, **fields)[0]
        with pytest.raises(MoEEpConfigError, match="SMEM plan") as error:
            forced.validate_init(bootstrap, _fleet(4096))
        named = "sync_protocol='auto' runs the Fence protocols" in str(error.value)
        assert named == hint, fields


@pytest.mark.parametrize("config", [Config, RubinConfig])
def test_reject_compile_token_bucket(config):
    backend = create_mega_kernel(config(intermediate_size=INTERMEDIATE, top_k=TOPK))
    workspace = SimpleNamespace(config=_fleet(64))
    backend.set_compile_tokens_per_rank(workspace, None)
    with pytest.raises(NotImplementedError, match="compile token buckets"):
        backend.set_compile_tokens_per_rank(workspace, 32)


def test_capture_requires_compiled_workspace():
    """The capture guard runs before staging, so nothing is recorded on failure."""
    backend = create_mega_kernel(_config())
    for workspace, message in (
        (SimpleNamespace(_destroyed=False, compiled=False), "warmup"),
        (SimpleNamespace(_destroyed=True, compiled=False), "destroyed"),
    ):
        with pytest.raises(MoEEpConfigError, match=message):
            backend.validate_capture_ready(workspace, None)
    backend.validate_capture_ready(
        SimpleNamespace(_destroyed=False, compiled=True), None
    )


@pytest.mark.parametrize(
    "capacity, topk, hidden, protocol, capacities",
    [
        # Top-6 at hidden 5120: the Sentinel bound at 397, between powers of two.
        (
            8192,
            6,
            5120,
            "auto",
            (1, 2, 4, 8, 16, 32, 64, 128, 256, 397, 512, 1024, 2048, 4096, 8192),
        ),
        (
            2048,
            6,
            5120,
            "auto",
            (1, 2, 4, 8, 16, 32, 64, 128, 256, 397, 512, 1024, 2048),
        ),
        # Top-16 at hidden 3584: the bound at 212.
        (
            2048,
            16,
            3584,
            "auto",
            (1, 2, 4, 8, 16, 32, 64, 128, 212, 256, 512, 1024, 2048),
        ),
        (300, 16, 3584, "auto", (1, 2, 4, 8, 16, 32, 64, 128, 212, 256, 300)),
        # Below the Sentinel bound the capacity is the last tactic.
        (100, 16, 3584, "auto", (1, 2, 4, 8, 16, 32, 64, 100)),
        (1, 6, 5120, "auto", (1,)),
        # A forced protocol has no protocol boundary.
        (2048, 16, 3584, "fence", tuple(1 << n for n in range(12))),
        (300, 16, 3584, "sentinel", (1, 2, 4, 8, 16, 32, 64, 128, 256, 300)),
    ],
)
def test_tactic_capacities(capacity, topk, hidden, protocol, capacities):
    """A tactic per power of two below the capacity, at the capacity, and under "auto" at the Sentinel bound."""
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        dispatch_protocol,
        sentinel_max_tokens,
        tactic_capacities,
    )

    tactics = tactic_capacities(capacity, topk, hidden, sync_protocol=protocol)
    assert tactics == capacities
    # Every count runs the first tactic that reaches it, whose protocol is the
    # one the rule picks for the count itself.
    bound = sentinel_max_tokens(topk, hidden)
    assert dispatch_protocol(bound, topk, hidden) == "sentinel"
    assert dispatch_protocol(bound + 1, topk, hidden) == "pull"
    if protocol == "auto":
        for count in range(1, capacity + 1):
            tactic = next(t for t in tactics if count <= t)
            assert dispatch_protocol(tactic, topk, hidden) == dispatch_protocol(
                count, topk, hidden
            )


def test_tactic_configs(dist_not_initialized):
    """A workspace's tactics: the engine config of each capacity, the last the capacity's own.

    Under "auto" the Sentinel protocols run up to the rule's bound and the
    Fence protocols above it; a forced protocol runs at every tactic; every
    tactic places its weights as the capacity does, since the weights belong to
    the layer.
    """
    for world, capacity in ((2, 1024), (8, 1024), (8, 4096)):
        for protocol in ("auto", "sentinel", "fence"):
            kernel = _kernel(world, sync_protocol=protocol)
            tactics = kernel._tactic_configs(_fleet(capacity))
            assert tactics[-1] == kernel._engine_config(_fleet(capacity))
            assert [config.max_tokens_per_rank for config in tactics] == sorted(
                {config.max_tokens_per_rank for config in tactics}
            )
            for config in tactics:
                assert config == kernel._engine_config(
                    _fleet(config.max_tokens_per_rank)
                )
                assert config.die_local_weights is None
                expected = (
                    "pull"
                    if protocol == "fence"
                    else "sentinel"
                    if protocol == "sentinel"
                    else None
                )
                if expected is not None:
                    assert config.dispatch_protocol == expected
    auto = _kernel(8)._tactic_configs(_fleet(1024))
    assert [config.dispatch_protocol for config in auto] == ["sentinel"] * 10 + [
        "pull"
    ] * 2


def test_situ_config(dist_not_initialized):
    """SiTU reaches the engine config as its own configuration, one per pair of betas.

    The activation and its betas change no other engine field, so the tiling,
    protocols and workspace layout follow the capacity as under SwiGLU, while
    the engine configs, which key the built engines and the workspace pool,
    differ from SwiGLU's and from each other's.
    """
    config = Config(
        intermediate_size=INTERMEDIATE,
        top_k=TOPK,
        activation="situ",
        situ_beta=4,
        situ_linear_beta=25,
    )
    assert (config.situ_beta, config.situ_linear_beta) == (4.0, 25.0)
    assert all(
        type(value) is float for value in (config.situ_beta, config.situ_linear_beta)
    )
    assert config.resolved_gate_up_clamp is None
    swiglu = _config()
    assert (swiglu.activation, swiglu.situ_beta, swiglu.situ_linear_beta) == (
        "swiglu",
        None,
        None,
    )
    # SiTU combines with the options that do not touch the activation.
    for fields in (IN_KERNEL, {"routing_weights_after_fc2": True}, DIE_LOCAL):
        _config(**SITU, **fields)
    other = {**SITU, "situ_beta": 2.0, "situ_linear_beta": 8.0}
    for capacity in (16, 128, 256, 1024, 4096):
        for world in (2, 8):
            # _kernel sets the SwiGLU clamp, which SiTU rejects.
            plain = create_mega_kernel(_config())
            situ = create_mega_kernel(_config(**SITU))
            situ_other = create_mega_kernel(_config(**other))
            configs = []
            for kernel in (plain, situ, situ_other):
                kernel.bind_ep_bootstrap(
                    BootstrapConfig(world_size=world, rank=0, auto_bootstrap=False)
                )
                configs.append(kernel._engine_config(_fleet(capacity)))
            plain_config, situ_config, other_config = configs
            assert plain_config.activation == "swiglu"
            assert plain_config.situ_beta is plain_config.situ_linear_beta is None
            assert situ_config == dataclasses.replace(plain_config, **SITU)
            assert other_config == dataclasses.replace(plain_config, **other)
            assert len({plain_config, situ_config, other_config}) == 3


def test_situ_engine_config_validation():
    """The engine config takes SiTU with its betas, without a clamp or a shared expert."""
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        Sm100GenphaseMoeConfig,
    )

    common = dict(
        num_total_experts=EXPERTS,
        max_tokens_per_rank=256,
        num_topk=TOPK,
        hidden=HIDDEN,
        intermediate=INTERMEDIATE,
        rank=0,
        world_size=8,
        quant_kind="mxfp4_mxfp8",
        cluster_shape_mn=(2, 1),
        mma_tiler_mnk=(256, 128, 128),
        **SENTINEL_ENGINE,
    )
    Sm100GenphaseMoeConfig(**SITU, **common)
    for fields, message in (
        ({**SITU, "gate_up_clamp": CLAMP}, "SiTU does not support gate_up_clamp"),
        ({**SITU, "situ_linear_beta": None}, "positive, finite situ_linear_beta"),
        ({"situ_beta": 4.0}, "require activation='situ'"),
        ({**SITU, **SHARED}, "excludes shared_expert"),
    ):
        with pytest.raises(ValueError, match=message):
            Sm100GenphaseMoeConfig(**{**common, **fields})


def test_routing_weights_after_fc2_config(dist_not_initialized):
    """Off by default; on, it changes only the engine's order of the routing weight."""
    assert not _config().routing_weights_after_fc2
    for capacity in (128, 4096):
        plain = _engine_config(capacity)
        assert plain.apply_routing_weights_before_fc2
        after = _engine_config(capacity, routing_weights_after_fc2=True)
        assert after == dataclasses.replace(
            plain, apply_routing_weights_before_fc2=False
        )


def test_shared_expert_weights(dist_not_initialized):
    """The shared expert's weights become two more K-major E4M3 legs; packs and the config must agree."""
    import torch

    from flashinfer.moe_ep import MoEWeightPack
    from flashinfer.moe_ep import PrequantizedMoEWeightsWithSharedExpert as Pack
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend.kernel_helpers import (
        swizzled_flat_sf_size,
    )

    experts, hidden, inter = 2, 512, 256
    generator = torch.Generator().manual_seed(5)

    def randint(low, high, *shape):
        return torch.randint(low, high, shape, dtype=torch.uint8, generator=generator)

    routed = (
        randint(0, 255, experts, 2 * inter, hidden // 2),
        randint(0, 255, experts, hidden, inter // 2),
        randint(100, 140, experts, 2 * inter, hidden // 32),
        randint(100, 140, experts, hidden, inter // 32),
    )
    shared = dict(
        shared_w13=randint(0, 126, 2 * inter, hidden),
        shared_w2=randint(0, 126, hidden, inter).view(torch.float8_e4m3fn),
        shared_w13_scale=randint(100, 140, 2 * inter, hidden // 32),
        shared_w2_scale=randint(100, 140, hidden, inter // 32).view(
            torch.float8_e8m0fnu
        ),
    )
    pack = Pack(*routed, **shared)
    sizes = dict(intermediate_size=inter, hidden_size=hidden, weight_layout="kmajor")
    legs = preprocess_mega_weights(pack, **SHARED, **sizes)
    plain = preprocess_mega_weights(MoEWeightPack(*routed), **sizes)
    assert len(legs) == 4 and len(plain) == 2
    for leg, plain_leg in zip(legs[:2], plain, strict=True):
        assert all(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            for a, b in zip(leg, plain_leg, strict=True)
        )
    (w1, s1), (w2, s2) = legs[2:]
    assert tuple(w1.shape) == (1, hidden, 2 * inter) and w1.dtype == torch.float8_e4m3fn
    assert tuple(w2.shape) == (1, inter, hidden) and w2.dtype == torch.float8_e4m3fn
    assert w1.permute(0, 2, 1).is_contiguous() and w1._mega_weight_layout == "kmajor"
    assert tuple(s1.shape) == (1, swizzled_flat_sf_size(2 * inter, hidden // 32))
    assert tuple(s2.shape) == (1, swizzled_flat_sf_size(hidden, inter // 32))
    assert torch.equal(
        w2[0].permute(1, 0).view(torch.uint8), shared["shared_w2"].view(torch.uint8)
    )
    # The pack and the config must agree, and the shared expert has the routed width
    # and E4M3 weights.
    narrow = {**shared, "shared_w2": shared["shared_w2"][:, : inter // 2]}
    wide = {**shared, "shared_w13": shared["shared_w13"].float()}
    for weights, fields, message in (
        (MoEWeightPack(*routed), SHARED, "PrequantizedMoEWeightsWithSharedExpert"),
        (pack, {}, "PrequantizedMoEWeightsWithSharedExpert"),
        (Pack(*routed, **narrow), SHARED, "intermediate width"),
        (Pack(*routed, **wide), SHARED, "E4M3"),
    ):
        with pytest.raises(MoEEpConfigError, match=message):
            preprocess_mega_weights(weights, **fields, **sizes)


def test_token_tile_choice_rule():
    """The host mirror of the main kernel's choice: the alternate exactly when every plan tile fits it."""
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        chosen_token_tile_n,
    )

    # V4.1-Flash, EP8, perfect routing: every local expert takes T * 8 * 6 / 384
    # routes; at 1024 and 2048 tokens per rank every N192 token tile holds 128.
    assert chosen_token_tile_n([128] * 48, 192, 128) == 128
    assert chosen_token_tile_n([256] * 48, 192, 128) == 128
    assert chosen_token_tile_n([512] * 48, 192, 128) == 192
    # One expert past one N128 tile (129 routes, or 257 over two tiles) keeps N192.
    assert chosen_token_tile_n([128] * 47 + [129], 192, 128) == 192
    assert chosen_token_tile_n([256] * 47 + [257], 192, 128) == 192
    # Experts without routes fit any tile; no alternate keeps the plan's tile.
    assert chosen_token_tile_n([0] * 48, 192, 128) == 128
    assert chosen_token_tile_n([128] * 48, 192, 0) == 192
    # N240's slots hold two N128 tiles' scale factors as well.
    assert chosen_token_tile_n([120] * 32, 240, 128) == 128
    assert chosen_token_tile_n([200] * 32, 240, 128) == 240


def test_staging_buffers_host_contract(monkeypatch):
    """staging_buffers() binds views to the workspace and lets forward skip re-staging."""
    import torch

    from flashinfer.moe_ep import MegaConfig, MoEEpMegaLayer, MoEEpTensors
    from flashinfer.moe_ep.backends.mega.kernel.sm103.mxfp8_mxfp4_bf16_nvlink_one_sided import (
        backend as nvlos_backend,
    )

    capacity, hidden, top_k = 64, 512, TOPK
    sf_cols = hidden // 32

    class _FakeWorkspace:
        def __init__(self):
            self._destroyed = False
            self.compiled = True
            self.config = SimpleNamespace(
                max_tokens_per_rank=capacity, hidden=hidden, shared_expert=None
            )
            self.x = torch.zeros(capacity, hidden, dtype=torch.float8_e4m3fn)
            self.x_sf = torch.zeros(capacity, sf_cols, dtype=torch.float8_e8m0fnu)
            self.topk_idx = torch.full((capacity, top_k), -1, dtype=torch.int32)
            self.topk_weights = torch.zeros(capacity, top_k, dtype=torch.float32)
            self.output_activation = torch.zeros(capacity, hidden, dtype=torch.bfloat16)
            self._selected_rows = capacity
            self.selected_bounds: list[int | None] = []
            self.noted_tokens: list[int] = []
            self._dispatch_protocol = "sentinel"

        def resolve_tactic(self, max_num_tokens):
            rows = capacity if max_num_tokens is None else max(16, max_num_tokens)
            return SimpleNamespace(
                padded_tokens_per_rank=rows,
                dispatch_protocol=self._dispatch_protocol,
            )

        def select_tactic(self, max_num_tokens):
            self.selected_bounds.append(max_num_tokens)
            tactic = self.resolve_tactic(max_num_tokens)
            self._selected_rows = tactic.padded_tokens_per_rank
            return tactic

        @property
        def selected_rows(self) -> int:
            return self._selected_rows

        def note_staged_tokens(self, num_tokens: int) -> None:
            self.noted_tokens.append(num_tokens)

        def staged_tokens(self) -> int:
            return self.noted_tokens[-1]

    fake_ws = _FakeWorkspace()
    other_ws = _FakeWorkspace()
    backend = _kernel(world=8)
    assert backend.supports_staging_buffers

    stage_calls: list[MoEEpTensors] = []
    monkeypatch.setattr(
        nvlos_backend,
        "stage_inputs",
        lambda t, ws, *, quantize_input: stage_calls.append(t),
    )

    # Returning staging buffers resolves the tactic without mutating workspace
    # selection, and slices topk_ids to the resolved tactic's rows.
    t = backend.staging_buffers(fake_ws, num_tokens=10, runtime_max_tokens_per_rank=32)
    assert fake_ws.selected_bounds == []
    assert fake_ws.selected_rows == capacity
    assert t.hidden_states.shape == (10, hidden)
    assert t.scales.shape == (10, sf_cols)
    assert t.topk_ids.shape == (32, top_k)
    assert t.topk_weights.shape == (10, top_k)
    assert t.hidden_states.data_ptr() == fake_ws.x.data_ptr()
    assert t.scales.data_ptr() == fake_ws.x_sf.data_ptr()
    assert t.topk_ids.data_ptr() == fake_ws.topk_idx.data_ptr()
    assert t.topk_weights.data_ptr() == fake_ws.topk_weights.data_ptr()
    assert t.runtime_max_tokens_per_rank == 32
    assert t._prestaged_workspace is fake_ws
    assert t._prestaged_rows == 32
    assert t._prestaged_protocol == "sentinel"

    # Passing the returned bundle back to stage_inputs skips the staging kernel.
    backend.stage_inputs(t, fake_ws, quantize_input=False)
    assert stage_calls == []
    assert fake_ws.selected_bounds == [32]
    assert fake_ws.noted_tokens == [10]

    # An ordinary MoEEpTensors pointing at the exact same workspace memory still
    # runs staging (receipt-based, not pointer-based).
    plain = MoEEpTensors(
        hidden_states=fake_ws.x[:10],
        scales=fake_ws.x_sf[:10],
        topk_ids=fake_ws.topk_idx[:10],
        topk_weights=fake_ws.topk_weights[:10],
        runtime_max_tokens_per_rank=32,
    )
    backend.stage_inputs(plain, fake_ws, quantize_input=False)
    assert len(stage_calls) == 1

    # Reassigning a field, binding to another workspace, or changing dispatch
    # protocol is rejected without mutating the workspace's selected tactic.
    with pytest.raises(MoEEpConfigError, match="different workspace"):
        backend.stage_inputs(t, other_ws, quantize_input=False)
    assert other_ws.selected_bounds == []

    mutated = backend.staging_buffers(
        fake_ws, num_tokens=10, runtime_max_tokens_per_rank=32
    )
    mutated.hidden_states = torch.zeros_like(mutated.hidden_states)
    bounds_before = list(fake_ws.selected_bounds)
    with pytest.raises(MoEEpConfigError, match="no longer matches"):
        backend.stage_inputs(mutated, fake_ws, quantize_input=False)
    assert fake_ws.selected_bounds == bounds_before

    mismatched_tactic = backend.staging_buffers(
        fake_ws, num_tokens=10, runtime_max_tokens_per_rank=32
    )
    mismatched_tactic.runtime_max_tokens_per_rank = 64
    with pytest.raises(MoEEpConfigError, match="sized for 32 tactic rows"):
        backend.stage_inputs(mismatched_tactic, fake_ws, quantize_input=False)
    assert fake_ws.selected_bounds == bounds_before

    mismatched_protocol = backend.staging_buffers(
        fake_ws, num_tokens=10, runtime_max_tokens_per_rank=32
    )
    fake_ws._dispatch_protocol = "pull"
    with pytest.raises(MoEEpConfigError, match="dispatch protocol"):
        backend.stage_inputs(mismatched_protocol, fake_ws, quantize_input=False)
    assert fake_ws.selected_bounds == bounds_before
    fake_ws._dispatch_protocol = "sentinel"

    # Shared-expert layers advertise supports_staging_buffers=False and reject staging_buffers().
    shared_backend = _kernel(world=8, **SHARED)
    assert not shared_backend.supports_staging_buffers
    with pytest.raises(MoEEpConfigError, match="shared_expert"):
        shared_backend.staging_buffers(fake_ws, num_tokens=10)

    # MoEEpMegaLayer forwards staging_buffers() and skips quantize_input=True BF16
    # rejection when a prestaged bundle is passed on a quantize_input=True layer.
    layer = object.__new__(MoEEpMegaLayer)
    layer._destroyed = False
    layer._bootstrap_validated = True
    layer._fleet_params = _fleet(capacity, hidden=hidden)
    layer._mega_config = MegaConfig(
        megakernel=_config(gate_up_clamp=CLAMP), quantize_input=True
    )
    layer._kernel = backend
    layer._workspace = fake_ws
    layer._default_workspace_handle = None
    layer._workspaces = {}
    layer._forward_signatures = {}
    assert layer.supports_staging_buffers
    t_layer = layer.staging_buffers(10, runtime_max_tokens_per_rank=32)
    assert t_layer._prestaged_workspace is fake_ws
    assert layer._resolve_quantize_input(t_layer) is False
    with pytest.raises(MoEEpConfigError, match="num_tokens must be an int"):
        layer.staging_buffers(capacity + 1)
    with pytest.raises(MoEEpConfigError, match="runtime_max_tokens_per_rank"):
        layer.staging_buffers(10, runtime_max_tokens_per_rank=8)


def test_sm107_shared_expert_smem_overlay_and_descriptors(
    dist_not_initialized, monkeypatch
):
    """SM107 shared-expert mainloop overlays packed E2M1 and E4M3 A stages at 16 KiB stride."""
    cutlass = pytest.importorskip("cutlass")
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        Sm107GenphaseSymmBuffer,
        block_scaled,
    )

    monkeypatch.setattr(
        block_scaled, "_max_active_clusters", lambda cluster_size: 216 // cluster_size
    )
    smem_limit = cutlass.memory.get_smem_capacity_in_bytes("sm_107")
    fleet = FleetParams(
        num_experts=384, max_tokens_per_rank=8192, token_hidden_size=5120
    )
    bootstrap = BootstrapConfig(world_size=8, rank=0, auto_bootstrap=False)

    for capacity, die_local, knobs in (
        (1, False, None),
        (64, True, None),
        (512, True, None),
        (1024, False, None),
        (2048, True, {"shared_alternate_token_tile": "always"}),
        (8192, True, None),
    ):
        backend = create_mega_kernel(
            RubinConfig(
                intermediate_size=2304,
                top_k=6,
                activation_clamp=CLAMP,
                die_local_weights=die_local,
                knobs=knobs,
                **SHARED,
            )
        )
        backend.bind_ep_bootstrap(bootstrap)
        cfg = backend._engine_config(
            dataclasses.replace(fleet, max_tokens_per_rank=capacity)
        )
        kernel = Sm107GenphaseSymmBuffer._build_kernel(cfg)
        configs = [kernel._primary]
        if kernel._alternate is not None:
            configs.append(kernel._alternate)
        for tile_cfg in configs:
            ml = tile_cfg.mainloop
            sw = tile_cfg.smem_workspace
            assert ml.shared_a_wider
            assert ml.a_smem_alloc_dtype is cutlass.Float4E2M1FN
            assert ml.shared_a_smem_region.dtype is cutlass.Float8E4M3FN
            # Both A overlay lifetimes start at the same 128B-aligned SMEM offset
            # and step by 16 KiB (1024 in >>4 descriptor units).
            a_off = sw.offset(ml.a_smem_tensor_region)
            sa_off = sw.offset(ml.shared_a_smem_tensor_region)
            assert a_off == sa_off and a_off % 128 == 0
            assert sw.total_bytes <= smem_limit
            assert ml.a_stage_descriptor_step == (128 * 128) >> 4
            assert ml.a_mma_descriptor_step == 2
            assert ml.shared_a_mma_descriptor_step == 4
            assert ml.umma_a_descriptor_bits == ml._kmajor_descriptor_bits(64)
            assert ml.shared_umma_a_descriptor_bits == ml._kmajor_descriptor_bits(128)
            assert ml.shared_a_extra_tx == 128 * 128 * 2 - 128 * 64 * 2
            assert (ml.umma_instruction_descriptor_base >> 31) & 1 == 1
            assert (ml.shared_umma_instruction_descriptor_base >> 31) & 1 == 1
            assert (ml.umma_instruction_descriptor_base >> 7) & 7 == 5
            assert (ml.shared_umma_instruction_descriptor_base >> 7) & 7 == 0
            if ml.num_weight_ab_stages > 1:
                assert (
                    ml.a_smem_region.stride[-1] * int(ml.a_smem_region.dtype.width) // 8
                    == 16384
                )
                assert (
                    ml.shared_a_smem_region.stride[-1]
                    * int(ml.shared_a_smem_region.dtype.width)
                    // 8
                    == 16384
                )


def test_nested_shared_expert_weight_pack_rejected():
    """Plain MoEWeightPack with a nested shared_expert attribute is rejected."""
    torch = pytest.importorskip("torch")
    from flashinfer.moe_ep.weights import MoEWeightPack

    dummy = torch.zeros(1)
    pack = MoEWeightPack(
        w13=dummy, w2=dummy, shared_expert=SimpleNamespace(w13=dummy, w2=dummy)
    )
    for shared_expert in (None, "fp8_in_kernel"):
        with pytest.raises(
            MoEEpConfigError, match="nested MoEWeightPack.shared_expert"
        ):
            preprocess_mega_weights(
                pack,
                intermediate_size=INTERMEDIATE,
                hidden_size=HIDDEN,
                shared_expert=shared_expert,
            )


def test_retune_die_local_guard_and_subtactic_updates(monkeypatch):
    """retune() rejects die-local layout flips and rebuilds when only a sub-tactic changes."""
    torch = pytest.importorskip("torch")
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        Sm100GenphaseMoeConfig,
        Sm100GenphaseSymmBuffer,
        comm,
    )

    monkeypatch.setattr(comm, "ensure_not_capturing", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    base = Sm100GenphaseMoeConfig(
        num_total_experts=64,
        max_tokens_per_rank=128,
        num_topk=6,
        hidden=1024,
        intermediate=1024,
        rank=0,
        world_size=8,
        quant_kind="mxfp4_mxfp8",
        cluster_shape_mn=(2, 1),
        work_id_mode="atomic_counter",
        die_local_weights=None,
    )
    sub = dataclasses.replace(base, max_tokens_per_rank=32, entry_prefetch_bytes=0)
    top = dataclasses.replace(base, entry_prefetch_bytes=65536)

    def _make_buf(tactics_cfgs):
        buf = object.__new__(Sm100GenphaseSymmBuffer)
        buf._destroyed = False
        buf.config = tactics_cfgs[-1]
        buf._tactics = tuple(
            SimpleNamespace(config=cfg, kernel=SimpleNamespace(cfg=cfg))
            for cfg in tactics_cfgs
        )
        buf.kernel = buf._tactics[-1].kernel
        buf._selected = buf._launched = buf._tactics[-1]
        buf._selected_max_tokens = None
        buf._launch_kwargs = buf._launch_weights = None
        buf._pre_reduced_activation = buf._pre_reduced_activation_sf = None
        built: list[tuple] = []
        buf._build_tactics = lambda cfgs: (
            built.append(cfgs)
            or tuple(
                SimpleNamespace(config=cfg, kernel=SimpleNamespace(cfg=cfg))
                for cfg in cfgs
            )
        )
        buf._release_tactics = lambda: None
        buf._allocate_kernel_workspace = lambda: None
        return buf, built

    # Flipping resolved_die_local_weights (e.g. changing cluster_shape_mn away from
    # (2, 1) while die_local_weights is auto-enabled on a dual-die device) is rejected.
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        block_scaled,
    )

    monkeypatch.setattr(block_scaled, "_device_has_two_locality_domains", lambda: True)
    buf_dl, built_dl = _make_buf((top,))
    assert buf_dl.config.resolved_die_local_weights is True
    with pytest.raises(ValueError, match="resolved_die_local_weights"):
        buf_dl.retune({"cluster_shape_mn": (4, 1)})
    assert built_dl == []

    # When top-level config already has entry_prefetch_bytes=65536 but sub-tactic has 0,
    # retune must not early-return; it must rebuild all tactics with the new knob.
    buf_sub, built_sub = _make_buf((sub, top))
    buf_sub.retune({"entry_prefetch_bytes": 65536})
    assert len(built_sub) == 1
    assert [cfg.entry_prefetch_bytes for cfg in built_sub[0]] == [65536, 65536]


def test_sm_die_map_non_contiguous_sm_ids():
    """SmDieMap and _decide support non-contiguous %smid values (< SM_TABLE_SLOTS)."""
    torch = pytest.importorskip("torch")
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend.die_local import (
        SM_TABLE_SLOTS,
        _decide,
    )

    # 4 SMs with a harvested TPC gap: {0, 1} on die 0, {4, 5} on die 1.
    sm_ids = torch.tensor([0, 1, 4, 5, 0, 1, 4, 5], dtype=torch.int32)
    cycles = torch.tensor(
        [
            [100, 200],
            [100, 200],
            [200, 100],
            [200, 100],
            [102, 204],
            [102, 204],
            [204, 102],
            [204, 102],
        ],
        dtype=torch.int64,
    )
    die_map = _decide(sm_ids, cycles, sm_count=4)
    assert die_map is not None
    assert die_map.sm_ids == (0, 1, 4, 5)
    assert die_map.die == (0, 0, 1, 1)
    assert die_map.sm_count_per_die == (2, 2)
    table = die_map.table()
    assert table[0].item() == 0 and table[SM_TABLE_SLOTS + 0].item() == 0
    assert table[1].item() == 0 and table[SM_TABLE_SLOTS + 1].item() == 1
    assert table[4].item() == 1 and table[SM_TABLE_SLOTS + 4].item() == 0
    assert table[5].item() == 1 and table[SM_TABLE_SLOTS + 5].item() == 1
    assert table[2 * SM_TABLE_SLOTS].item() == 2
    assert table[2 * SM_TABLE_SLOTS + 1].item() == 2

    # Mismatched dies within a TPC pair (4 vs 5) must be rejected.
    bad_cycles = cycles.clone()
    bad_cycles[3] = torch.tensor([100, 200], dtype=torch.int64)
    bad_cycles[7] = torch.tensor([102, 204], dtype=torch.int64)
    assert _decide(sm_ids, bad_cycles, sm_count=4) is None


def test_integer_gate_up_clamp_coerced_to_float():
    """Integer clamp values coerce to float in config and engine descriptors."""
    cfg = _config(gate_up_clamp=7)
    assert cfg.gate_up_clamp == 7.0 and type(cfg.gate_up_clamp) is float
    assert (
        cfg.resolved_gate_up_clamp == 7.0 and type(cfg.resolved_gate_up_clamp) is float
    )

    shared_cfg = _config(**SHARED, shared_gate_up_clamp=8)
    assert (
        shared_cfg.shared_gate_up_clamp == 8.0
        and type(shared_cfg.shared_gate_up_clamp) is float
    )

    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        Sm100GenphaseMoeConfig,
    )

    eng = Sm100GenphaseMoeConfig(
        num_total_experts=64,
        max_tokens_per_rank=16,
        num_topk=6,
        hidden=512,
        intermediate=512,
        rank=0,
        world_size=1,
        quant_kind="mxfp4_mxfp8",
        gate_up_clamp=7,
    )
    assert eng.gate_up_clamp == 7


def test_die_local_weights_admits_max_sm_count(dist_not_initialized, monkeypatch):
    """die_local_weights admits max_sm_count and caps launch_cluster_count accordingly."""
    pytest.importorskip("cutlass")
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        Sm100GenphaseSymmBuffer,
        block_scaled,
    )

    monkeypatch.setattr(
        block_scaled, "_max_active_clusters", lambda cluster_size: 148 // cluster_size
    )
    # Symmetric 74/74 SM die split (37 clusters per die): single-die caps
    # (<= 74 SMs / 37 clusters) drop lead_limit to -1; multi-die caps keep 16.
    monkeypatch.setattr(block_scaled, "_max_die_clusters", lambda cs, tc: 74 // cs)
    for capacity, cap_sms, expected_lead in (
        (128, 120, 16),
        (1024, 100, 16),
        (128, 76, 16),
        (128, 74, -1),
        (128, 60, -1),
        (128, 32, -1),
        (128, 2, -1),
    ):
        cfg = _engine_config(
            capacity, 8, {"max_sm_count": cap_sms}, die_local_weights=True
        )
        assert cfg.max_sm_count == cap_sms
        assert cfg.resolved_die_local_weights is True
        kernel = Sm100GenphaseSymmBuffer._build_kernel(cfg)
        assert kernel.die_local_weights is True
        assert kernel.launch_cluster_count == cap_sms // 2
        assert kernel.scheduler._effective_die_claim_lead_limit == expected_lead
        assert f"_dielocal{expected_lead}" in kernel.name()
        assert f"clusters{cap_sms // 2}_" in kernel.name()

    # Same launch cluster count with different effective die lead limits must
    # produce distinct kernel cache names.
    cfg_same = _engine_config(128, 8, {"max_sm_count": 76}, die_local_weights=True)
    monkeypatch.setattr(block_scaled, "_max_die_clusters", lambda cs, tc: 74 // cs)
    k_lead_pos = Sm100GenphaseSymmBuffer._build_kernel(cfg_same)
    monkeypatch.setattr(block_scaled, "_max_die_clusters", lambda cs, tc: 78 // cs)
    k_lead_neg = Sm100GenphaseSymmBuffer._build_kernel(cfg_same)
    assert k_lead_pos.scheduler._effective_die_claim_lead_limit == 16
    assert k_lead_neg.scheduler._effective_die_claim_lead_limit == -1
    assert k_lead_pos.name() != k_lead_neg.name()

    # Asymmetric 70/78 SM die split (39 max-die clusters): 78 SMs -> -1, 80 SMs -> 16.
    monkeypatch.setattr(block_scaled, "_max_die_clusters", lambda cs, tc: 78 // cs)
    k78 = Sm100GenphaseSymmBuffer._build_kernel(
        _engine_config(128, 8, {"max_sm_count": 78}, die_local_weights=True)
    )
    k80 = Sm100GenphaseSymmBuffer._build_kernel(
        _engine_config(128, 8, {"max_sm_count": 80}, die_local_weights=True)
    )
    assert k78.scheduler._effective_die_claim_lead_limit == -1
    assert k80.scheduler._effective_die_claim_lead_limit == 16

    # max_sm_count below one cluster is still rejected.
    with pytest.raises(MoEEpConfigError, match="at least one cluster"):
        _engine_config(128, 8, {"max_sm_count": 1}, die_local_weights=True)


def test_sm107_routed_only_smem_descriptor_mask(dist_not_initialized, monkeypatch):
    """SM107 uses the 15-bit SMEM descriptor start mask even when shared_expert is None."""
    pytest.importorskip("cutlass")
    import inspect

    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.engine.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_fc12_mainloop_gen_specialized import (
        BlockScaledSwapAbFc12MainloopGenSpecialized,
    )
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        Sm107GenphaseSymmBuffer,
        block_scaled,
    )

    monkeypatch.setattr(
        block_scaled, "_max_active_clusters", lambda cluster_size: 212 // cluster_size
    )
    # Routed-only SM107 N128 with token_ab_stages=6 places B SMEM past 256 KiB.
    kernel = create_mega_kernel(
        RubinConfig(
            intermediate_size=INTERMEDIATE,
            top_k=TOPK,
            activation_clamp=CLAMP,
            knobs={"token_ab_stages": 6},
        )
    )
    kernel.bind_ep_bootstrap(
        BootstrapConfig(world_size=8, rank=0, auto_bootstrap=False)
    )
    cfg = kernel._engine_config(_fleet(512))
    built = Sm107GenphaseSymmBuffer._build_kernel(cfg)
    ml = built._mainloop
    assert not ml.shared_a_wider
    assert ml.architecture == "sm_107"
    b_off = built._smem_workspace.offset(ml.b_smem_tensor_region)
    assert b_off >= 256 * 1024
    src = inspect.getsource(
        BlockScaledSwapAbFc12MainloopGenSpecialized._smem_descriptor_base
    )
    assert 'self.architecture == "sm_107"' in src


def test_lazy_claims_die_local_rejects_fc1_flag_batch_gt_1(dist_not_initialized):
    """lazy_claims + die_local_weights rejects epi_flag_batches[0] > 1."""
    # Default Pull at M=512 enables lazy_claims=True and epi_flag_batches=(1, 2).
    ok = _engine_config(512, 8, die_local_weights=True)
    assert ok.resolved_lazy_claims is True
    assert ok.epi_flag_batches[0] == 1

    with pytest.raises(MoEEpConfigError, match="epi_flag_batches\\[0\\] == 1"):
        _engine_config(512, 8, {"epi_flag_batches": (2, 2)}, die_local_weights=True)
    with pytest.raises(MoEEpConfigError, match="epi_flag_batches\\[0\\] == 1"):
        _engine_config(16, 8, {"epi_flag_batches": (4, 2)}, die_local_weights=True)


def test_staging_kernel_precompiles_all_shared_tactic_tiles(monkeypatch):
    """Outside graph capture, shared-expert staging pre-compiles both id widths across all tactics."""
    torch = pytest.importorskip("torch")
    from flashinfer.moe_ep.backends.mega.kernel.sm103.mxfp8_mxfp4_bf16_nvlink_one_sided import (
        staging_kernel,
    )

    recorded_keys: list[tuple] = []
    fake_cache: dict[tuple, object] = {}

    def fake_compiled(key):
        if key not in fake_cache:
            recorded_keys.append(key)
            fake_cache[key] = lambda *args: None
        return fake_cache[key]

    monkeypatch.setattr(staging_kernel, "_COMPILED", fake_cache)
    monkeypatch.setattr(staging_kernel, "_compiled", fake_compiled)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda dev: 0)

    hidden, top_k, tokens, capacity = 512, 6, 8, 256
    x_in = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    ids = torch.zeros((tokens, top_k), dtype=torch.int64)
    wts = torch.zeros((tokens, top_k), dtype=torch.float32)

    ws_x = torch.zeros((capacity, hidden), dtype=torch.float8_e4m3fn)
    ws_x_sf = torch.zeros((capacity, hidden // 32), dtype=torch.uint8)
    ws_ids = torch.zeros((capacity, top_k), dtype=torch.int32)
    ws_wts = torch.zeros((capacity, top_k), dtype=torch.float32)
    shared_sf = torch.zeros((256 * (hidden // 32),), dtype=torch.uint8)
    records = torch.zeros((256,), dtype=torch.int64)
    scores = torch.zeros((256,), dtype=torch.float32)

    tactics = tuple(
        SimpleNamespace(
            kernel=SimpleNamespace(
                shared_expert_tiles=SimpleNamespace(tile_rows=tr, slot_rows=sr)
            )
        )
        for tr, sr in ((64, 64), (128, 128), (192, 256), (240, 256))
    )
    workspace = SimpleNamespace(
        config=SimpleNamespace(hidden=hidden, shared_expert="fp8_in_kernel"),
        selected_rows=capacity,
        x=ws_x,
        x_sf=ws_x_sf,
        topk_idx=ws_ids,
        topk_weights=ws_wts,
        _tactics=tactics,
        shared_expert_scale_layout=lambda: (shared_sf, 240, 256),
        shared_expert_routing_layout=lambda: (records, scores, capacity, 0),
    )

    assert staging_kernel.stage(x_in, None, ids, wts, workspace, quantize=True) is True
    expected = {
        (hidden, top_k, True, wid, st)
        for wid in (False, True)
        for st in ((64, 64), (128, 128), (192, 256), (240, 256))
    }
    assert set(recorded_keys) == expected


def test_sentinel_optimizations_defaults_and_alt64(dist_not_initialized, monkeypatch):
    """Sentinel defaults: tile-ready gating, N128+alt64@C>=128, SM107 s2/shared ring, 32 MiB prefetch."""
    pytest.importorskip("cutlass")
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        Sm100GenphaseSymmBuffer,
        Sm107GenphaseSymmBuffer,
        block_scaled,
        chosen_token_tile_n,
    )

    monkeypatch.setattr(
        block_scaled, "_max_active_clusters", lambda cluster_size: 148 // cluster_size
    )

    # C<=64 stays on N64 with 32 MiB entry prefetch; C=128 promotes to N128+alt64.
    cfg64 = _engine_config(64, 8)
    assert cfg64.dispatch_protocol == "sentinel"
    assert cfg64.resolved_mma_tiler_mnk == (256, 64, 128)
    assert cfg64.resolved_alternate_token_tile_n == 0
    assert cfg64.resolved_entry_prefetch_bytes == 32 * 1024 * 1024
    # Dense N64 tiles share 128-row SFB atoms across even/odd tiles, so
    # sentinel_tile_ready stays off at N64 and enables from N128 up.
    k64 = Sm100GenphaseSymmBuffer._build_kernel(cfg64)
    assert k64.token_comm.sentinel_tile_ready is False
    assert k64.token_comm.uses_tile_ready is False

    cfg128 = _engine_config(128, 8)
    assert cfg128.dispatch_protocol == "sentinel"
    assert cfg128.resolved_mma_tiler_mnk == (256, 128, 128)
    assert cfg128.resolved_alternate_token_tile_n == 64
    assert cfg128.resolved_entry_prefetch_bytes == 32 * 1024 * 1024
    k128 = Sm100GenphaseSymmBuffer._build_kernel(cfg128)
    assert k128.token_comm.sentinel_tile_ready is True
    assert k128.token_comm.uses_tile_ready is True
    assert k128._mainloop.fc2_b_live_rows is True
    assert k128._alternate is not None and k128._alternate.tile_n == 64
    assert k128.epilogue.fc2_ublk_uses_lsu_store is True

    # Pull N128 keeps fc2_b_live_rows disabled so pull PTX is unchanged.
    cfg_pull_n128 = _engine_config(512, 8, sync_protocol="fence")
    assert cfg_pull_n128.resolved_mma_tiler_mnk == (256, 128, 128)
    assert cfg_pull_n128.resolved_alternate_token_tile_n == 0
    k_pull = Sm100GenphaseSymmBuffer._build_kernel(cfg_pull_n128)
    assert k_pull._mainloop.fc2_b_live_rows is False

    # SM107 N128 keeps fc2_tma_stages=2 and shared single-barrier ring (token_ab_stages=0).
    monkeypatch.setattr(
        block_scaled, "_max_active_clusters", lambda cluster_size: 212 // cluster_size
    )
    sm107 = create_mega_kernel(
        RubinConfig(intermediate_size=INTERMEDIATE, top_k=TOPK, activation_clamp=CLAMP)
    )
    sm107.bind_ep_bootstrap(BootstrapConfig(world_size=8, rank=0, auto_bootstrap=False))
    cfg128_r = sm107._engine_config(_fleet(128))
    assert cfg128_r.fc2_tma_stages == 2
    assert cfg128_r.resolved_token_ab_stages == 0
    k128_r = Sm107GenphaseSymmBuffer._build_kernel(cfg128_r)
    assert k128_r.epilogue.fc2_tma_stages == 2
    assert k128_r._mainloop.uses_asymmetric_ab_stages is False
    assert k128_r._alternate is not None and k128_r._alternate.tile_n == 64
    assert k128_r._alternate.epilogue.fc2_tma_stages == 1

    # Host mirror of dense N128 -> alt64 choice rule.
    assert chosen_token_tile_n([32] * 32, 128, 64) == 64
    assert chosen_token_tile_n([64] * 32, 128, 64) == 64
    assert chosen_token_tile_n([64] * 31 + [65], 128, 64) == 128


def test_sm107_large_batch_8warp_epilogue_and_fast_situ(
    dist_not_initialized, monkeypatch
):
    """SM107 capacity >= 2048 Pull enables 8-warp epilogue + s2 + fc2_wait_read; SM100/SM103 stay 4-warp."""
    pytest.importorskip("cutlass")
    import inspect

    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.engine.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_fc12_epilogue import (
        SwapABFc1Epilogue,
    )
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        Sm100GenphaseSymmBuffer,
        Sm107GenphaseSymmBuffer,
        block_scaled,
    )

    monkeypatch.setattr(
        block_scaled, "_max_active_clusters", lambda cluster_size: 212 // cluster_size
    )
    sm107 = create_mega_kernel(
        RubinConfig(intermediate_size=INTERMEDIATE, top_k=TOPK, activation_clamp=CLAMP)
    )
    sm107.bind_ep_bootstrap(BootstrapConfig(world_size=8, rank=0, auto_bootstrap=False))

    # Below 2048 stays 4-warp even on SM107.
    cfg1024_r = sm107._engine_config(_fleet(1024))
    assert cfg1024_r.epilogue_warps is None
    k1024_r = Sm107GenphaseSymmBuffer._build_kernel(cfg1024_r)
    assert k1024_r.epilogue_warps == 4
    assert k1024_r.threads_per_cta == 12 * 32

    # At 2048 and 8192 on SM107: 8-warp epilogue, 192/64 reg split, s2, TMA combine, fc2_wait_read.
    for cap in (2048, 8192):
        cfg_r = sm107._engine_config(_fleet(cap))
        assert cfg_r.epilogue_warps == 8
        assert cfg_r.fc2_tma_stages == 2
        assert cfg_r.combine_warp_stores is False
        assert cfg_r.fc2_wait_read is True
        k_r = Sm107GenphaseSymmBuffer._build_kernel(cfg_r)
        assert k_r.epilogue_warps == 8
        assert k_r._epi_reg_count == 192
        assert k_r._other_reg_count == 64
        assert k_r.threads_per_cta == 16 * 32
        assert k_r.epilogue.epilogue_wg_count == 2
        assert k_r.epilogue.fc2_tma_stages == 2
        assert k_r.epilogue.fc2_wait_read is True
        assert k_r.epilogue.combine_warp_stores is False
        if k_r._alternate is not None:
            assert k_r._alternate.epilogue.epilogue_wg_count == 2
            assert k_r._alternate.epilogue.fc2_tma_stages == 2

    # SM100/SM103 stays 4-warp at 2048 and 8192.
    monkeypatch.setattr(
        block_scaled, "_max_active_clusters", lambda cluster_size: 148 // cluster_size
    )
    cfg2048_b = _engine_config(2048, 8)
    assert cfg2048_b.epilogue_warps is None
    assert cfg2048_b.fc2_wait_read is False
    k2048_b = Sm100GenphaseSymmBuffer._build_kernel(cfg2048_b)
    assert k2048_b.epilogue_warps == 4
    assert k2048_b.epilogue.fc2_tma_stages == 1

    # SiTU uses tanh.approx.f32 by default.
    assert "tanh.approx.f32" in inspect.getsource(SwapABFc1Epilogue.alpha_swiglu_clamp)


def test_sm107_n64_tiler_override_and_cpu_only_validation(
    dist_not_initialized, monkeypatch
):
    """Overriding SM107 to N64 resets default fc2_tma_stages; default epi_flag_batches skips CUDA init."""
    from flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import (
        die_local,
    )

    # Default epi_flag_batches[0] == 1 must not trigger CUDA die-local probing
    # during config validation (matters on CPU-only test runners).
    def _fail_cuda(*_args, **_kwargs):
        raise AssertionError(
            "die_local probe must not run for epi_flag_batches[0] == 1"
        )

    monkeypatch.setattr(die_local, "locality_domain_count", _fail_cuda)
    cfg_pull = _engine_config(512, 8, sync_protocol="fence")
    assert cfg_pull.epi_flag_batches[0] == 1
    assert cfg_pull.resolved_lazy_claims is True

    # On SM107 at C=128, nvlink_one_sided_tiling defaults to N128 + fc2_tma_stages=2.
    # Overriding mma_tiler_mnk to N64 without explicit fc2_tma_stages must clear
    # the inherited stage count so validation succeeds instead of rejecting 2 > 1.
    sm107_n64 = create_mega_kernel(
        RubinConfig(
            intermediate_size=INTERMEDIATE,
            top_k=TOPK,
            activation_clamp=CLAMP,
            knobs={"mma_tiler_mnk": (256, 64, 128)},
        )
    )
    sm107_n64.bind_ep_bootstrap(
        BootstrapConfig(world_size=8, rank=0, auto_bootstrap=False)
    )
    cfg_n64 = sm107_n64._engine_config(_fleet(128))
    assert cfg_n64.resolved_mma_tiler_mnk == (256, 64, 128)
    assert cfg_n64.fc2_tma_stages is None

    # Explicit invalid fc2_tma_stages with N64 override is still rejected.
    sm107_bad = create_mega_kernel(
        RubinConfig(
            intermediate_size=INTERMEDIATE,
            top_k=TOPK,
            activation_clamp=CLAMP,
            knobs={"mma_tiler_mnk": (256, 64, 128), "fc2_tma_stages": 2},
        )
    )
    sm107_bad.bind_ep_bootstrap(
        BootstrapConfig(world_size=8, rank=0, auto_bootstrap=False)
    )
    with pytest.raises(MoEEpConfigError, match="fc2_tma_stages"):
        sm107_bad._engine_config(_fleet(128))
