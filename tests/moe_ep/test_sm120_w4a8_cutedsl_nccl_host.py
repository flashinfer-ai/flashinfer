"""Host-only contracts of the SM120 W4A8 NCCL transport and EP8 p2p_split."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

from flashinfer.moe_ep.shims.sm120.split_cutedsl import (
    MegaMoESm120W4A8Config,
    bootstrap_paths,
    select_comm_backend,
    workspace_compile_buckets,
)

bootstrap_paths()

from moe_sm120_mxfp4mxfp8_split import tuned_table  # noqa: E402
from moe_sm120_mxfp4mxfp8_split.api import (  # noqa: E402
    MegaMoEProblemSpec,
    select_compile_spec,
)
from moe_sm120_mxfp4mxfp8_split.heuristic import MegaMoEHeuristicInput  # noqa: E402
from moe_sm120_mxfp4mxfp8_split.runtime.gpu_topology import (  # noqa: E402
    GpuTopologyEntry,
    derive_ep_transport_topology,
)
from moe_sm120_mxfp4mxfp8_split.transport.nccl import (  # noqa: E402
    runtime as nccl_runtime,
)
from moe_sm120_mxfp4mxfp8_split.transport.nccl.shadow import (  # noqa: E402
    ShadowLayout,
)
from moe_sm120_mxfp4mxfp8_split.transport.xnuma_layout import (  # noqa: E402
    XnumaLayout,
)

# (hidden, post-SwiGLU intermediate, top-k, experts) of the tuned models.
DSV41 = (5120, 2304, 6, 384)
GLM53 = (4096, 2048, 8, 288)


def _topology(numa_nodes: tuple[int, ...], rank: int):
    peers = [
        GpuTopologyEntry(
            global_rank=index,
            local_rank=index,
            pci_bus_id=f"0000:{index + 1:02x}:00.0",
            numa_node=node,
            host="host0",
        )
        for index, node in enumerate(numa_nodes)
    ]
    return derive_ep_transport_topology(peers, ep_rank=rank)


def _config(model, *, rank: int, world_size: int, knobs=None, experts=None):
    hidden, intermediate, topk, num_experts = model
    return MegaMoESm120W4A8Config(
        rank=rank,
        world_size=world_size,
        max_tokens_per_rank=128,
        num_topk=topk,
        num_total_experts=experts or num_experts,
        hidden=hidden,
        intermediate=intermediate,
        knobs=knobs,
    )


def _shape(model, tokens: int, *, ep: int, same: int, cross: int, split=False):
    hidden, intermediate, topk, experts = model
    return MegaMoEHeuristicInput(
        tokens_per_rank=tokens,
        hidden=hidden,
        intermediate=2 * intermediate,
        num_topk=topk,
        num_total_experts=experts,
        data_parallel_size=1,
        tensor_parallel_size=1,
        expert_parallel_size=ep,
        ep_same_numa_peer_count=same,
        ep_cross_numa_peer_count=cross,
        num_sms=110,
        sm_min_partition=8,
        sm_partition_alignment=8,
        ep_numa_split=split,
    )


def _spec(model, tokens: int, *, ep: int, same: int, cross: int, split: bool):
    hidden, intermediate, topk, experts = model
    return select_compile_spec(
        problem=MegaMoEProblemSpec(
            tokens_per_rank=tokens,
            num_topk=topk,
            num_total_experts=experts,
            hidden=hidden,
            intermediate=2 * intermediate,
            expert_parallel_size=ep,
            expert_parallel_rank=0,
        ),
        ep_same_numa_peer_count=same,
        ep_cross_numa_peer_count=cross,
        num_sms=110,
        sm_min_partition=8,
        sm_partition_alignment=8,
        ep_numa_split=split,
    )


TWO_BY_FOUR = (0, 0, 0, 0, 1, 1, 1, 1)


@pytest.mark.parametrize("rank", range(8))
def test_two_numa_ep8_topology_and_shadow_segments(rank: int) -> None:
    topology = _topology(TWO_BY_FOUR, rank)
    assert (topology.same_numa_peer_count, topology.cross_numa_peer_count) == (3, 4)
    cross = [peer for peer in range(8) if TWO_BY_FOUR[peer] != TWO_BY_FOUR[rank]]
    assert topology.force_ibgda_peer_mask == sum(1 << peer for peer in cross)
    shadow = ShadowLayout.from_topology(topology, rank)
    assert shadow.num_segments == 5
    assert shadow.cross_mask == topology.force_ibgda_peer_mask
    # Every source computes the segment its owner uses for it.
    for peer, segment in shadow.local_segments().items():
        assert ShadowLayout.from_topology(topology, peer).remote_segments()[rank] == (
            segment
        )


def test_single_numa_ep4_topology_has_no_network_peers() -> None:
    topology = _topology((1, 1, 1, 1), 2)
    assert (topology.same_numa_peer_count, topology.cross_numa_peer_count) == (3, 0)
    assert topology.force_ibgda_peer_mask == 0


def test_comm_backend_follows_topology() -> None:
    ep4 = _topology((0, 0, 0, 0), 1)
    assert select_comm_backend(_config(DSV41, rank=1, world_size=4), ep4) == (
        "p2p_direct"
    )
    ep8 = _topology(TWO_BY_FOUR, 5)
    for knobs in (None, {"comm_backend": "p2p_split"}):
        config = _config(GLM53, rank=5, world_size=8, knobs=knobs)
        assert select_comm_backend(config, ep8) == "p2p_split"


def test_comm_backend_rejects_unsupported_requests() -> None:
    ep4 = _topology((0, 0, 0, 0), 0)
    ep8 = _topology(TWO_BY_FOUR, 0)
    with pytest.raises(ValueError, match="cross-NUMA"):
        select_comm_backend(
            _config(DSV41, rank=0, world_size=4, knobs={"comm_backend": "p2p_split"}),
            ep4,
        )
    with pytest.raises(ValueError, match="MEGAMOE_P2P_DOMAIN=host"):
        select_comm_backend(
            _config(DSV41, rank=0, world_size=8, knobs={"comm_backend": "p2p_direct"}),
            ep8,
        )
    with pytest.raises(ValueError, match="unsupported"):
        select_comm_backend(
            _config(
                DSV41, rank=0, world_size=8, knobs={"comm_backend": "nvshmem_hybrid"}
            ),
            ep8,
        )
    # The forwarder tracks completed experts in a 128-bit mask.
    with pytest.raises(ValueError, match="experts per rank"):
        select_comm_backend(
            _config(DSV41, rank=0, world_size=8, experts=1032),
            ep8,
        )
    # Shadow segments need the same cross-NUMA peer count on every rank.
    with pytest.raises(ValueError, match="same cross-NUMA"):
        select_comm_backend(
            _config(DSV41, rank=0, world_size=4, experts=128),
            _topology((0, 0, 0, 1), 0),
        )


@pytest.mark.parametrize("model", (DSV41, GLM53), ids=("dsv41", "glm53"))
@pytest.mark.parametrize("tokens", (16, 32, 64, 128))
def test_ep8_decode_prefers_p2p_split(model, tokens: int) -> None:
    real = _shape(model, tokens, ep=8, same=3, cross=4)
    assert tuned_table.topology_of(real) == "ep8_2numa"
    assert tuned_table.preferred_ep8_backend(real) == "p2p_split"
    folded = _shape(model, tokens, ep=8, same=7, cross=0, split=True)
    assert tuned_table.topology_of(folded) == "ep8_2numa"
    assert tuned_table.lookup(folded)["knobs"]["backend"] == "p2p_split"
    # The real (unfolded) view is the hybrid backend FlashInfer does not run.
    assert tuned_table.lookup(real) is None


@pytest.mark.parametrize("model", (DSV41, GLM53), ids=("dsv41", "glm53"))
def test_ep4_anchor_table_lookup(model) -> None:
    shape = _shape(model, 16, ep=4, same=3, cross=0)
    assert tuned_table.topology_of(shape) == "ep4_1numa"
    entry = tuned_table.lookup(shape)
    assert entry is not None and entry["tokens"] == 16
    # A folded EP8 view is not an EP4 topology.
    assert tuned_table.lookup(_shape(model, 16, ep=8, same=7, cross=0)) is None


def _expected_table_fields(entry) -> dict:
    expected = tuned_table.overrides_for(entry["knobs"])
    for key in ("comm_backend", "token_back_mode", "weight_eviction_policy"):
        expected.pop(key, None)
    return expected


@pytest.mark.parametrize("model", (DSV41, GLM53), ids=("dsv41", "glm53"))
@pytest.mark.parametrize("tokens", (16, 128))
def test_p2p_split_compile_spec_applies_ep8_anchor(model, tokens: int) -> None:
    spec = _spec(model, tokens, ep=8, same=7, cross=0, split=True)
    entry = tuned_table.lookup(_shape(model, tokens, ep=8, same=7, cross=0, split=True))
    assert entry["tokens"] == tokens
    for field, value in _expected_table_fields(entry).items():
        assert getattr(spec.kernel, field) == value, field
    assert spec.kernel.comm_backend == "p2p_direct"
    assert not spec.kernel.rank_local_combine
    assert spec.kernel.k2_warps in (8, 12)


def test_xnuma_region_covers_every_bucket() -> None:
    hidden, _intermediate, topk, experts = DSV41
    buckets = workspace_compile_buckets(512)
    assert buckets == (7, 16, 32, 64, 128, 168, 256, 320, 384, 512)
    region = XnumaLayout(
        world=8,
        n_cross=4,
        experts_per_rank=experts // 8,
        tokens_per_rank=max(buckets),
        topk=topk,
        hidden=hidden,
    )
    for bucket in buckets:
        layout = dataclasses.replace(region, tokens_per_rank=bucket)
        assert layout.reserved_bytes <= region.reserved_bytes
        assert layout.record_bytes <= region.record_bytes
    # Return rows: n_cross * fsplit * T * topk slots of 16 B + one BF16 row.
    offsets = region.offsets
    assert offsets["stage"] - offsets["ret"] == 4 * 2 * 512 * topk * (16 + 2 * hidden)

    # P1 ret compaction: tile_fwd stripes routes across fsplit CTAs (2x smaller
    # ret & stage when fsplit=2), and direct_ret eliminates ret/stage completely.
    tf_region = dataclasses.replace(region, tile_fwd=True)
    assert tf_region.ret_cta_slots == (512 * topk + 1) // 2
    assert tf_region.offsets["stage"] - tf_region.offsets[
        "ret"
    ] == 4 * 2 * tf_region.ret_cta_slots * (16 + 2 * hidden)
    dr_region = dataclasses.replace(tf_region, direct_ret=True)
    assert dr_region.ret_stride == 0
    assert dr_region.offsets["stage"] == dr_region.offsets["ret"]

    # A region carrying the chunk, owner-combine, and tile_fwd regions covers
    # span/chunked and ocomb/tile_fwd buckets alike (one inbox stride, one
    # placement of every word).
    full = dataclasses.replace(region, chunks=8, ocomb=True, tile_fwd=True)
    assert {"csig", "txc", "cstage", "oslot", "ostate"} <= set(full.offsets)
    for bucket in buckets:
        for chunks in (0, 8):
            for ocomb, tile_fwd in ((False, True), (True, False)):
                layout = dataclasses.replace(
                    full,
                    tokens_per_rank=bucket,
                    chunks=chunks,
                    ocomb=ocomb,
                    tile_fwd=tile_fwd,
                )
                assert layout.record_stride <= full.record_stride
                assert layout.ret_stride <= full.ret_stride
                assert layout.reserved_bytes <= full.reserved_bytes
                if chunks:
                    # Record | map | aux rows fit the region's inbox stride.
                    assert (
                        layout.record_bytes
                        + layout.map_bytes
                        + bucket * layout.aux_row_bytes
                        <= full.record_stride
                    )


def test_workspace_buckets_respect_capacity() -> None:
    assert workspace_compile_buckets(7) == (7,)
    assert workspace_compile_buckets(100) == (7, 16, 32, 64, 100)
    assert workspace_compile_buckets(8192)[-2:] == (4096, 8192)


def _fake_nccl(root: Path, version: int = 23007, lib: str = "lib") -> Path:
    (root / "include").mkdir(parents=True)
    (root / "include" / "nccl.h").write_text(f"#define NCCL_VERSION_CODE {version}\n")
    (root / "include" / "nccl_device.h").write_text("\n")
    (root / lib).mkdir()
    (root / lib / "libnccl.so.2").write_bytes(b"")
    return root


@pytest.fixture
def nccl_discovery(monkeypatch):
    from flashinfer.moe_ep.shims.sm120.split_cutedsl import comm

    monkeypatch.setattr(comm, "_NCCL_DISCOVERY_CONFIGURED", False)
    monkeypatch.setattr(nccl_runtime, "PREFERRED_ROOTS", [])
    monkeypatch.setattr(nccl_runtime, "DEFAULT_CACHE_ROOT", None)
    monkeypatch.delenv("MEGAMOE_NCCL_ROOT", raising=False)
    nccl_runtime.find_nccl.cache_clear()
    yield comm
    nccl_runtime.find_nccl.cache_clear()


def test_flashinfer_nccl_discovery_precedes_megamoe_root(
    nccl_discovery, monkeypatch, tmp_path
) -> None:
    from flashinfer.moe_ep.shims.sm120.cake_mxfp4 import cake_jit

    preferred = _fake_nccl(tmp_path / "flashinfer_nccl", lib="lib64")
    fallback = _fake_nccl(tmp_path / "megamoe_nccl")
    monkeypatch.setattr(
        cake_jit,
        "nccl_installation",
        lambda: (preferred / "include", preferred / "lib64" / "libnccl.so.2"),
    )
    monkeypatch.setenv("MEGAMOE_NCCL_ROOT", str(fallback))
    nccl_discovery.configure_nccl_discovery()
    found = nccl_runtime.find_nccl()
    assert found.root == preferred.resolve()
    assert found.library == (preferred / "lib64" / "libnccl.so.2").resolve()
    assert found.version == 23007
    assert nccl_runtime.DEFAULT_CACHE_ROOT is not None


def test_megamoe_nccl_root_is_the_fallback(
    nccl_discovery, monkeypatch, tmp_path
) -> None:
    from flashinfer.moe_ep.shims.sm120.cake_mxfp4 import cake_jit

    def unavailable():
        raise RuntimeError("NCCL 2.30.7 development files were not found")

    fallback = _fake_nccl(tmp_path / "megamoe_nccl")
    monkeypatch.setattr(cake_jit, "nccl_installation", unavailable)
    monkeypatch.setenv("MEGAMOE_NCCL_ROOT", str(fallback))
    nccl_discovery.configure_nccl_discovery()
    assert nccl_runtime.PREFERRED_ROOTS == []
    assert nccl_runtime.find_nccl().root == fallback.resolve()


def test_old_nccl_is_rejected(nccl_discovery, monkeypatch, tmp_path) -> None:
    old = _fake_nccl(tmp_path / "old_nccl", version=22903)
    monkeypatch.setattr(nccl_runtime, "PREFERRED_ROOTS", [("test", old)])
    monkeypatch.setenv("MEGAMOE_NCCL_ROOT", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="2.30.7"):
        nccl_runtime.find_nccl()


def test_prebuilt_device_bitcode_matches_vendored_sources() -> None:
    import hashlib
    import json

    stamp = nccl_runtime.prebuilt_bitcode_path(nccl_runtime.MIN_NCCL_VERSION)
    meta = json.loads(stamp.with_suffix(".json").read_text())
    assert meta["nccl_version"] == nccl_runtime.MIN_NCCL_VERSION
    for name, digest in meta["sources"].items():
        source = nccl_runtime.HERE / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest, name


def test_runtime_requirements_do_not_need_nvshmem(monkeypatch) -> None:
    from flashinfer.moe_ep import BootstrapConfig
    from flashinfer.moe_ep.core.runtime import (
        NVSHMEM,
        TORCH_DIST,
        sm120_w4a8_cutedsl_runtime_requirements,
    )

    bootstrap = BootstrapConfig(world_size=8, rank=0, auto_bootstrap=False)
    monkeypatch.delenv("MEGA_NO_DIST", raising=False)
    requirements = sm120_w4a8_cutedsl_runtime_requirements(bootstrap)
    assert requirements == frozenset({TORCH_DIST})
    assert NVSHMEM not in requirements
    monkeypatch.setenv("MEGA_NO_DIST", "1")
    assert sm120_w4a8_cutedsl_runtime_requirements(bootstrap) == frozenset()


def test_local_topology_is_single_numa() -> None:
    from flashinfer.moe_ep.shims.sm120.split_cutedsl.runtime import (
        local_ep_topology,
    )

    topology = local_ep_topology(1)
    assert isinstance(topology, SimpleNamespace)
    assert (topology.same_numa_peer_count, topology.cross_numa_peer_count) == (0, 0)
    assert (
        select_comm_backend(_config(DSV41, rank=0, world_size=1), topology)
        == "p2p_direct"
    )


@pytest.mark.parametrize("model", (DSV41, GLM53), ids=("dsv41", "glm53"))
def test_push_dispatch_follows_decode_buckets(model) -> None:
    from moe_sm120_mxfp4mxfp8_split.heuristic import PUSH_DISPATCH_MAX_TOKENS

    for tokens in (16, 32, 64, 128):
        expected = tokens <= PUSH_DISPATCH_MAX_TOKENS
        assert (
            _spec(
                model, tokens, ep=4, same=3, cross=0, split=False
            ).kernel.push_dispatch
            == expected
        )
        split = _spec(model, tokens, ep=8, same=7, cross=0, split=True)
        entry = tuned_table.lookup(
            _shape(model, tokens, ep=8, same=7, cross=0, split=True)
        )
        if entry is not None and entry["knobs"].get("push_dispatch") is not None:
            assert split.kernel.push_dispatch == (
                entry["knobs"]["push_dispatch"] == "on"
            )
        else:
            assert split.kernel.push_dispatch == expected


@pytest.mark.parametrize(
    "ep,same,split", ((8, 7, True), (4, 3, False)), ids=("ep8_split", "ep4")
)
def test_launch_guard_rejects_k2_residency_without_tail_reclaim(
    ep, same, split
) -> None:
    # k2_launch_factor=2 without tail reclaim hangs at the first launch with an
    # 8-warp K2 N16 tile (standalone check_launch_safety).
    from moe_sm120_mxfp4mxfp8_split.heuristic import MegaMoEHeuristicOverrides

    hidden, intermediate, topk, experts = DSV41
    kwargs = dict(
        problem=MegaMoEProblemSpec(
            tokens_per_rank=16,
            num_topk=topk,
            num_total_experts=experts,
            hidden=hidden,
            intermediate=2 * intermediate,
            expert_parallel_size=ep,
            expert_parallel_rank=0,
        ),
        ep_same_numa_peer_count=same,
        ep_cross_numa_peer_count=0,
        num_sms=110,
        sm_min_partition=8,
        sm_partition_alignment=8,
        ep_numa_split=split,
    )
    bad = MegaMoEHeuristicOverrides(
        k2_tile=(64, 16, 128), k2_warps=8, k2_launch_factor=2, k2_tail_reclaim=False
    )
    with pytest.raises(ValueError, match="k2_tail_reclaim"):
        select_compile_spec(overrides=bad, **kwargs)
    ok = select_compile_spec(
        overrides=dataclasses.replace(bad, k2_tail_reclaim=True), **kwargs
    )
    assert (ok.kernel.k2_launch_factor, ok.kernel.k2_tail_reclaim) == (2, True)


@pytest.mark.parametrize("model", (DSV41, GLM53), ids=("dsv41", "glm53"))
def test_k1_t0_prefetch_follows_push_dispatch(model) -> None:
    from moe_sm120_mxfp4mxfp8_split.heuristic import K1_T0_PREFETCH_DEFAULT_K_TILES

    for tokens in (16, 32, 64, 128):
        expected = K1_T0_PREFETCH_DEFAULT_K_TILES if tokens <= 64 else 0
        ep4 = _spec(model, tokens, ep=4, same=3, cross=0, split=False)
        split = _spec(model, tokens, ep=8, same=7, cross=0, split=True)
        assert ep4.kernel.k1_t0_prefetch == expected
        # An EP8 anchor may pin the prefetch (GLM-5.3 T128 ships it).
        entry = tuned_table.lookup(
            _shape(model, tokens, ep=8, same=7, cross=0, split=True)
        )
        pinned = entry["knobs"].get("k1_t0_prefetch")
        assert split.kernel.k1_t0_prefetch == (expected if pinned is None else pinned)


def test_push_shadow_stride_covers_the_staged_inputs() -> None:
    from flashinfer.moe_ep.shims.sm120.split_cutedsl import runtime as shim_runtime
    from flashinfer.moe_ep.shims.sm120.split_cutedsl.comm import page_bytes

    config = _config(DSV41, rank=0, world_size=4)
    shapes = shim_runtime._input_shapes(config)
    span = sum(
        page_bytes(n * d.itemsize) for n, d in ((s[0] * s[1], d) for s, d in shapes[:4])
    )
    assert shim_runtime._push_stride(config) == span
    # The output buffer stays outside the pushed span.
    assert len(shapes) == 5


def test_host_p2p_domain_runs_p2p_direct_over_both_sockets(monkeypatch) -> None:
    """MEGAMOE_P2P_DOMAIN=host: one P2P domain per host, so an EP8 over both
    sockets has no cross-NUMA peers and selects p2p_direct (no GIN)."""
    from moe_sm120_mxfp4mxfp8_split.runtime.gpu_topology import (
        GpuTopologyEntry,
        derive_ep_transport_topology,
    )

    peers = [
        GpuTopologyEntry(
            r,
            r,
            f"0000:{r + 1:02x}:00.0",
            0 if r < 4 else 1,
            host="h",
            p2p_scope="host",
        )
        for r in range(8)
    ]
    topology = derive_ep_transport_topology(peers, ep_rank=5)
    assert (topology.same_numa_peer_count, topology.cross_numa_peer_count) == (7, 0)
    assert (
        select_comm_backend(_config(DSV41, rank=5, world_size=8), topology)
        == "p2p_direct"
    )
    assert (
        select_comm_backend(
            _config(DSV41, rank=5, world_size=8, knobs={"comm_backend": "p2p_direct"}),
            topology,
        )
        == "p2p_direct"
    )
    with pytest.raises(ValueError, match="cross-NUMA"):
        select_comm_backend(
            _config(DSV41, rank=5, world_size=8, knobs={"comm_backend": "p2p_split"}),
            topology,
        )
    one_domain = _shape(DSV41, 16, ep=8, same=7, cross=0)
    assert tuned_table.topology_of(one_domain) == "ep8_1domain"


@pytest.mark.parametrize("tokens", (16, 128, 512, 4096, 16384, 32768))
def test_cross_numa_default_is_p2p_split_on_any_sm_count(tokens: int) -> None:
    """Decode-to-prefill sizes of a cross-NUMA EP8 on another device (e.g.
    156-SM RTX 6000D) stay on p2p_split (its table anchors, else the vendored
    rule's p2p_split range up to SPLIT_RULE_MAX_TOKENS); the FlashInfer shim
    runs p2p_split for every cross-NUMA world in any case."""
    import dataclasses

    real = dataclasses.replace(
        _shape(DSV41, tokens, ep=8, same=3, cross=4), num_sms=156
    )
    assert tuned_table.preferred_ep8_backend(real) == "p2p_split"


@pytest.mark.parametrize("tokens", (16, 128))
@pytest.mark.parametrize(
    "ep,same,split", ((4, 3, False), (8, 7, True)), ids=("ep4", "ep8_split")
)
def test_untabulated_decode_uses_the_generic_preset(
    tokens: int, ep: int, same: int, split: bool
) -> None:
    """A model without a tuned table gets the vendored generic decode preset
    (k1_stages 3, K2 tail reclaim, FC1 utility, 80/30 SMs); tabulated models
    keep their table entries."""
    from moe_sm120_mxfp4mxfp8_split.heuristic import generic_decode_knobs

    other = (7168, 3072, 8, 256)  # no table on any topology/device
    assert generic_decode_knobs(
        _shape(other, tokens, ep=ep, same=same, cross=0, split=split)
    )
    spec = _spec(other, tokens, ep=ep, same=same, cross=0, split=split)
    assert spec.kernel.k1_stages == 3
    assert spec.kernel.k2_tail_reclaim and spec.kernel.fc1_utility_postprocess
    assert (spec.kernel.k1_sms, spec.kernel.k2_sms) == (80, 30)
    assert spec.kernel.comm_backend == "p2p_direct"
    for model in (DSV41, GLM53):
        assert (
            generic_decode_knobs(
                _shape(model, tokens, ep=ep, same=same, cross=0, split=split)
            )
            is None
        )


def _xnuma_options(model, bucket: int, *, num_sms: int = 110, pull="token_strided"):
    from flashinfer.moe_ep.shims.sm120.split_cutedsl.runtime import (
        select_xnuma_options,
    )

    spec = _spec(model, bucket, ep=8, same=7, cross=0, split=True)
    bundle = SimpleNamespace(
        k1=SimpleNamespace(token_comm=SimpleNamespace(dispatch_pull_mode=pull))
    )
    config = _config(model, rank=0, world_size=8)
    return select_xnuma_options(config, bucket, spec, bundle, 4, num_sms)


@pytest.mark.parametrize(
    "model,owner_combine_buckets",
    ((DSV41, ()), (GLM53, (128,))),
    ids=("dsv41", "glm53"),
)
def test_p2p_split_xnuma_options_follow_the_vendored_defaults(
    model, owner_combine_buckets, monkeypatch
) -> None:
    """Chunked dispatch from 128 to 256 tokens per rank (EP8, 8 chunks; the
    prefill buckets keep the span dispatch); owner combine at the gated 110-SM
    decode anchors only (DSv4.1 T64 window [32, 90], GLM-5.3 T128 window
    [91, 128])."""
    from moe_sm120_mxfp4mxfp8_split.api import KERNEL_CACHE_ABI

    assert KERNEL_CACHE_ABI == 62
    monkeypatch.delenv("MEGAMOE_XNUMA_CHUNKS", raising=False)
    monkeypatch.delenv("MEGAMOE_XNUMA_OWNER_COMBINE", raising=False)
    for bucket in (7, 16, 32, 64, 128, 168, 256, 320, 384, 512, 1024, 4096):
        chunks, owner_combine = _xnuma_options(model, bucket)
        assert chunks == (8 if 128 <= bucket <= 16384 else 0), bucket
        assert owner_combine == (bucket in owner_combine_buckets), bucket
        # Measured on the 110-SM device only; the tile-cooperative pull has
        # no chunk wait, so it keeps the span dispatch.
        assert _xnuma_options(model, bucket, num_sms=156)[1] is False
        assert _xnuma_options(model, bucket, pull="tile_cooperative")[0] == 0

    monkeypatch.setenv("MEGAMOE_XNUMA_CHUNKS", "0")
    monkeypatch.setenv("MEGAMOE_XNUMA_OWNER_COMBINE", "1")
    assert _xnuma_options(model, 256) == (0, True)
    monkeypatch.setenv("MEGAMOE_XNUMA_CHUNKS", "4")
    monkeypatch.setenv("MEGAMOE_XNUMA_OWNER_COMBINE", "0")
    assert _xnuma_options(model, 16) == (4, False)
    with pytest.raises(ValueError, match="token-strided"):
        _xnuma_options(model, 16, pull="tile_cooperative")
    monkeypatch.setenv("MEGAMOE_XNUMA_OWNER_COMBINE", "yes")
    with pytest.raises(ValueError, match="expected 0 or 1"):
        _xnuma_options(model, 16)


def test_p2p_split_prefill_buckets_use_paced_chunked_dispatch() -> None:
    """With CHUNK_PACE + equal-row chunking + dispatch-before-return isolation,
    chunked p2p_split dispatch has no token upper bound on EP4, EP8, or EP16."""
    from moe_sm120_mxfp4mxfp8_split.heuristic import (
        XNUMA_CHUNKS_MAX_TOKENS as W4_MAX_TOKENS,
        select_xnuma_chunks as w4_select_xnuma_chunks,
    )
    from moe_sm120_mxfp8_split.heuristic import (
        XNUMA_CHUNKS_MAX_TOKENS as W8_MAX_TOKENS,
        select_xnuma_chunks as w8_select_xnuma_chunks,
    )

    for max_tokens, select_chunks, ep16_prefill_chunks in (
        (W4_MAX_TOKENS, w4_select_xnuma_chunks, 8),  # 128-bit K1 landed-chunk mask
        (W8_MAX_TOKENS, w8_select_xnuma_chunks, 8),  # 128-bit K1 landed-chunk mask
    ):
        assert max_tokens == {}
        for experts in (36, 48):  # GLM-5.3 / DSv4.1 experts per rank at EP8
            assert select_chunks(64, 8, 4, experts) == 0
            for tokens in (
                128,
                168,
                256,
                320,
                384,
                512,
                1024,
                2048,
                4096,
                8192,
                16384,
                32768,
            ):
                assert select_chunks(tokens, 8, 4, experts) == 8, tokens
        for tokens in (512, 4096, 16384, 32768):
            assert select_chunks(tokens, 4, 3, 96) == 11, tokens
        assert select_chunks(4096, 16, 12, 24) == ep16_prefill_chunks


def test_p2p_split_early_forwarder_only_with_prefill_tail_reclaim(
    monkeypatch,
) -> None:
    from flashinfer.moe_ep.shims.sm120.split_cutedsl.runtime import (
        select_xnuma_early_forwarder,
    )

    monkeypatch.delenv("MEGAMOE_XNUMA_FWD_CTX", raising=False)
    decode_t1 = _spec(DSV41, 1, ep=8, same=7, cross=0, split=True).kernel
    decode_t16 = _spec(DSV41, 16, ep=8, same=7, cross=0, split=True).kernel
    decode_t32 = _spec(DSV41, 32, ep=8, same=7, cross=0, split=True).kernel
    # Decode early forwarder turns on for tiny T <= 4 and T >= 32 (k2_sms >= 46),
    # and stays off at T = 16 or when K2 has too few SMs.
    assert select_xnuma_early_forwarder(decode_t1, tokens_per_rank=1)
    assert select_xnuma_early_forwarder(decode_t1, tokens_per_rank=4)
    assert not select_xnuma_early_forwarder(decode_t16, tokens_per_rank=16)
    assert select_xnuma_early_forwarder(
        dataclasses.replace(decode_t32, k2_sms=54, k2_launch_factor=2),
        tokens_per_rank=32,
    )
    assert not select_xnuma_early_forwarder(
        dataclasses.replace(decode_t32, k2_sms=30), tokens_per_rank=32
    )
    # The DSv4.1 EP8 T2048 anchor runs N128 tiles with K2 tail reclaim.
    prefill = _spec(DSV41, 2048, ep=8, same=7, cross=0, split=True).kernel
    assert prefill.k2_tail_reclaim and prefill.k2_tile[1] == 128
    assert select_xnuma_early_forwarder(prefill)
    assert not select_xnuma_early_forwarder(
        dataclasses.replace(prefill, k2_tail_reclaim=False)
    )
    monkeypatch.setenv("MEGAMOE_XNUMA_FWD_CTX", "k2")
    assert select_xnuma_early_forwarder(decode_t16, tokens_per_rank=16)
    monkeypatch.setenv("MEGAMOE_XNUMA_FWD_CTX", "after_k1")
    assert not select_xnuma_early_forwarder(prefill)


def test_p2p_split_record_flags_follow_vendored_defaults(monkeypatch) -> None:
    from flashinfer.moe_ep.shims.sm120.split_cutedsl.runtime import (
        select_xnuma_record_flags,
    )

    monkeypatch.delenv("MEGAMOE_XNUMA_RECORD_FLAGS", raising=False)
    cfg = _config(DSV41, rank=0, world_size=8)
    assert not select_xnuma_record_flags(cfg, 64, chunks=0)
    assert select_xnuma_record_flags(cfg, 128, chunks=8)
    assert not select_xnuma_record_flags(cfg, 128, chunks=0)
    assert not select_xnuma_record_flags(cfg, 256, chunks=8)
    cfg16 = _config(DSV41, rank=0, world_size=16)
    assert select_xnuma_record_flags(cfg16, 16, chunks=4, n_cross=12)
    assert not select_xnuma_record_flags(cfg16, 256, chunks=4, n_cross=12)
    monkeypatch.setenv("MEGAMOE_XNUMA_RECORD_FLAGS", "0")
    assert not select_xnuma_record_flags(cfg, 128, chunks=8)
    monkeypatch.setenv("MEGAMOE_XNUMA_RECORD_FLAGS", "1")
    assert select_xnuma_record_flags(cfg, 64, chunks=0)


@pytest.mark.parametrize("model", (DSV41, GLM53), ids=("dsv41", "glm53"))
def test_mainloop_options_follow_the_vendored_defaults(model) -> None:
    """mainloop_opt 61 for N128 (prefill) kernels on EP4 p2p_direct and EP8
    p2p_split; grouped K1 publish (64) for EP4 p2p_direct decode (<= 128) and
    EP8 p2p_split decode [64, 128); grouped K1 publish + staged K2 stores (96)
    for EP8 p2p_split decode [128, 256]."""
    from moe_sm120_mxfp4mxfp8_split.heuristic import (
        DECODE_MAINLOOP_OPT,
        DECODE_MAINLOOP_OPT_STAGED_ADEEP,
        PREFILL_MAINLOOP_OPT,
    )

    for tokens in (16, 64, 128, 2048):
        for ep, same, split in ((4, 3, False), (8, 7, True)):
            spec = _spec(model, tokens, ep=ep, same=same, cross=0, split=split)
            n128 = 128 in (spec.kernel.k1_tile[1], spec.kernel.k2_tile[1])
            if n128 and spec.kernel.k1_ctas_per_sm == 1:
                expected = PREFILL_MAINLOOP_OPT
            elif not split and not n128 and tokens <= 128:
                expected = DECODE_MAINLOOP_OPT
            elif split and not n128 and 128 <= tokens <= 256:
                expected = DECODE_MAINLOOP_OPT_STAGED_ADEEP
            elif split and not n128 and 64 <= tokens < 128:
                expected = DECODE_MAINLOOP_OPT
            else:
                expected = 0
            assert spec.jit.mainloop_opt == expected, (tokens, ep)


def test_p2p_split_fused_single_kernel_auto_switch(monkeypatch) -> None:
    """B3 fused single-kernel activates automatically for p2p_split T <= 16 on
    any SM count (110-SM and 156-SM), stays off for T >= 32 and p2p_direct,
    and honors MEGAMOE_FUSED_SINGLE_KERNEL and explicit knob overrides."""
    from moe_sm120_mxfp4mxfp8_split.api import select_compile_spec
    from moe_sm120_mxfp4mxfp8_split.heuristic import (
        MegaMoEHeuristicOverrides,
        select_config_and_dispatch,
    )

    monkeypatch.delenv("MEGAMOE_FUSED_SINGLE_KERNEL", raising=False)
    for num_sms in (110, 156):
        for tokens in (1, 4, 8, 16):
            select_compile_spec.cache_clear()
            select_config_and_dispatch.cache_clear()
            spec = select_compile_spec(
                problem=_spec(DSV41, tokens, ep=8, same=7, cross=0, split=True).problem,
                ep_same_numa_peer_count=7,
                ep_cross_numa_peer_count=0,
                num_sms=num_sms,
                sm_min_partition=8,
                sm_partition_alignment=8,
                ep_numa_split=True,
                ep_split_domain_size=4,
            )
            assert spec.kernel.fused_single_kernel, (num_sms, tokens)
        for tokens in (32, 64, 128, 256):
            select_compile_spec.cache_clear()
            select_config_and_dispatch.cache_clear()
            spec = select_compile_spec(
                problem=_spec(DSV41, tokens, ep=8, same=7, cross=0, split=True).problem,
                ep_same_numa_peer_count=7,
                ep_cross_numa_peer_count=0,
                num_sms=num_sms,
                sm_min_partition=8,
                sm_partition_alignment=8,
                ep_numa_split=True,
                ep_split_domain_size=4,
            )
            assert not spec.kernel.fused_single_kernel, (num_sms, tokens)

    # p2p_direct (EP4) stays split
    select_compile_spec.cache_clear()
    select_config_and_dispatch.cache_clear()
    assert not _spec(
        DSV41, 8, ep=4, same=3, cross=0, split=False
    ).kernel.fused_single_kernel

    # Explicit knob override & env override
    monkeypatch.setenv("MEGAMOE_FUSED_SINGLE_KERNEL", "0")
    select_compile_spec.cache_clear()
    select_config_and_dispatch.cache_clear()
    assert not _spec(
        DSV41, 8, ep=8, same=7, cross=0, split=True
    ).kernel.fused_single_kernel

    monkeypatch.setenv("MEGAMOE_FUSED_SINGLE_KERNEL", "1")
    select_compile_spec.cache_clear()
    select_config_and_dispatch.cache_clear()
    assert _spec(
        DSV41, 32, ep=8, same=7, cross=0, split=True
    ).kernel.fused_single_kernel
    assert not _spec(
        DSV41, 8, ep=4, same=3, cross=0, split=False
    ).kernel.fused_single_kernel

    monkeypatch.delenv("MEGAMOE_FUSED_SINGLE_KERNEL", raising=False)
    select_compile_spec.cache_clear()
    select_config_and_dispatch.cache_clear()
    spec_off = select_compile_spec(
        problem=_spec(DSV41, 8, ep=8, same=7, cross=0, split=True).problem,
        ep_same_numa_peer_count=7,
        ep_cross_numa_peer_count=0,
        num_sms=110,
        sm_min_partition=8,
        sm_partition_alignment=8,
        overrides=MegaMoEHeuristicOverrides(fused_single_kernel=False),
        ep_numa_split=True,
        ep_split_domain_size=4,
    )
    assert not spec_off.kernel.fused_single_kernel


def test_sm120_w4a8_pdl_toggle_parsing(monkeypatch) -> None:
    from moe_sm120_mxfp4mxfp8_split.runtime import green_context as green

    monkeypatch.delenv("MEGAMOE_PDL_TEST_VAR", raising=False)
    assert green.pdl_toggle("MEGAMOE_PDL_TEST_VAR", True) is True
    assert green.pdl_toggle("MEGAMOE_PDL_TEST_VAR", False) is False
    for raw in ("", "auto", "AUTO"):
        monkeypatch.setenv("MEGAMOE_PDL_TEST_VAR", raw)
        assert green.pdl_toggle("MEGAMOE_PDL_TEST_VAR", True) is True
        assert green.pdl_toggle("MEGAMOE_PDL_TEST_VAR", False) is False
    for raw in ("0", "false", "OFF"):
        monkeypatch.setenv("MEGAMOE_PDL_TEST_VAR", raw)
        assert green.pdl_toggle("MEGAMOE_PDL_TEST_VAR", True) is False
    for raw in ("1", "true", "ON"):
        monkeypatch.setenv("MEGAMOE_PDL_TEST_VAR", raw)
        assert green.pdl_toggle("MEGAMOE_PDL_TEST_VAR", False) is True
    monkeypatch.setenv("MEGAMOE_PDL_TEST_VAR", "invalid")
    with pytest.raises(ValueError, match="MEGAMOE_PDL_TEST_VAR"):
        green.pdl_toggle("MEGAMOE_PDL_TEST_VAR", True)
