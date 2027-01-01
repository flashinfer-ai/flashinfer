from dataclasses import replace
from unittest.mock import patch

from . import tuned_table
from .heuristic import MegaMoEHeuristicInput, MegaMoEHeuristicOverrides, select_megamoe_config

TABLE = dict(schema=1, tables=[
    dict(model="glm53", signature=[4096, 4096, 8, 288], topology="ep4_1numa", entries=[
        dict(tokens=16, knobs=dict(k1_ctas_per_sm=2, k2_stages=3, fc1_utility_postprocess="on")),
        dict(tokens=512, knobs=dict()),
    ]),
    dict(model="glm53", signature=[4096, 4096, 8, 288], topology="ep8_2numa", entries=[
        dict(tokens=16, knobs=dict(backend="p2p_split")),
        dict(tokens=2048, knobs=dict(backend="gin_hybrid")),
    ]),
])


def shape(tokens, ep=4, same=3, cross=0):
    return MegaMoEHeuristicInput(
        tokens_per_rank=tokens, hidden=4096, intermediate=4096, num_topk=8, num_total_experts=288,
        data_parallel_size=1, tensor_parallel_size=1, expert_parallel_size=ep,
        ep_same_numa_peer_count=same, ep_cross_numa_peer_count=cross, num_sms=110,
        sm_min_partition=8, sm_partition_alignment=8)


def test_nearest_anchor_and_utility():
    with patch.object(tuned_table, "_load", return_value=TABLE):
        assert tuned_table.lookup(shape(90))["tokens"] == 16
        assert tuned_table.lookup(shape(91))["tokens"] == 512
        assert tuned_table.utility_for(shape(32)) is True
        assert tuned_table.utility_for(shape(4096)) is None


def test_ep8_backend_selection_and_folded_view():
    with patch.object(tuned_table, "_load", return_value=TABLE):
        real = shape(32, ep=8, same=3, cross=4)
        assert tuned_table.preferred_ep8_backend(real) == "p2p_split"
        assert tuned_table.preferred_ep8_backend(replace(real, tokens_per_rank=4096)) == "gin_hybrid"
        folded = shape(32, ep=8, same=7, cross=0)  # p2p_split view of the same EP
        assert tuned_table.topology_of(folded) == "ep8_2numa"
        assert tuned_table.lookup(folded)["tokens"] == 16
        assert tuned_table.lookup(real) is None  # hybrid view, entry tuned for p2p_split
        assert tuned_table.preferred_ep8_backend(folded) is None


def test_rule_without_table():
    import os
    from .runtime import driver_caps

    x = tuned_table.SPLIT_RULE_MAX_TOKENS
    driver_caps.hybrid_sm_split_available.cache_clear()
    try:
        with patch.object(tuned_table, "_load", return_value=dict(schema=1, tables=[])), \
                patch.dict(os.environ, {driver_caps.HYBRID_SM_SPLIT_ENV: "1"}):
            real = shape(64, ep=8, same=3, cross=4)
            assert tuned_table.preferred_ep8_backend(real) == "p2p_split"
            assert tuned_table.preferred_ep8_backend(replace(real, tokens_per_rank=x)) == "p2p_split"
            assert tuned_table.preferred_ep8_backend(replace(real, tokens_per_rank=x + 1)) == "gin_hybrid"
    finally:
        driver_caps.hybrid_sm_split_available.cache_clear()


def test_overrides_mapping():
    o = tuned_table.overrides_for(dict(backend="gin_hybrid", k1_n=16, k2_n=32, k2_warps=8, sms=[72, 38],
                                       k2_tail_reclaim="off", dispatch_rank_cache="on",
                                       k2_ready_queue_bundle=2))
    assert o == dict(comm_backend="gin_hybrid", k1_tile=(64, 16, 128), k2_tile=(64, 32, 128), k2_warps=8,
                     k1_sms=72, tx_sms=0, rx_sms=0, k2_sms=38, k2_tail_reclaim=False,
                     dispatch_rank_cache=True, ready_queue_bundle=2)


def test_table_knobs_reach_the_selection():
    with patch.object(tuned_table, "_load", return_value=TABLE):
        c = select_megamoe_config(shape(16))
        assert (c.k1_ctas_per_sm, c.dispatch_warps, c.k2_stages) == (2, 1, 3)
        explicit = select_megamoe_config(shape(16), MegaMoEHeuristicOverrides(k1_ctas_per_sm=1))
        assert explicit.k1_ctas_per_sm == 1


OWNER_TABLE = dict(schema=1, tables=[
    dict(model="glm53", signature=[4096, 4096, 8, 288], topology="ep4_1numa", entries=[
        dict(tokens=2048, knobs=dict(weight_prefetch_ahead=4),
             owner_bf16=dict(rank_local_combine="on", sms=[64, 46])),
        dict(tokens=8192, knobs=dict(rank_local_combine="on", sms=[64, 46])),
    ]),
])


def test_owner_bf16_knobs_apply_only_to_owner_callers():
    with patch.object(tuned_table, "_load", return_value=OWNER_TABLE):
        assert tuned_table.lookup(shape(2048))["knobs"] == dict(weight_prefetch_ahead=4)
        assert tuned_table.lookup(shape(2048), "owner_bf16")["knobs"]["rank_local_combine"] == "on"
        assert tuned_table.overrides_for(dict(rank_local_combine="on"))["rank_local_combine"] is True
        owner = select_megamoe_config(shape(2048), numerical_contract="owner_bf16")
        assert owner.rank_local_combine and (owner.k1_sms, owner.k2_sms) == (64, 46)
        assert owner.weight_prefetch_ahead == 0
        ordinary = select_megamoe_config(shape(2048), numerical_contract="ordinary_topk")
        assert not ordinary.rank_local_combine and ordinary.weight_prefetch_ahead == 4
        # A rank-local combine knob in the shared knobs never reaches an
        # ordinary_topk caller (its other knobs still do).
        ordinary = select_megamoe_config(shape(8192), numerical_contract="ordinary_topk")
        assert not ordinary.rank_local_combine and (ordinary.k1_sms, ordinary.k2_sms) == (64, 46)
        # Callers win; forcing K2 tail reclaim keeps the anchor's rank-local combine.
        c = select_megamoe_config(shape(2048), MegaMoEHeuristicOverrides(rank_local_combine=False),
                                  numerical_contract="owner_bf16")
        assert not c.rank_local_combine and (c.k1_sms, c.k2_sms) == (64, 46)
        c = select_megamoe_config(shape(2048), MegaMoEHeuristicOverrides(k2_tail_reclaim=True),
                                  numerical_contract="owner_bf16")
        assert c.rank_local_combine and c.k2_tail_reclaim


def _shipped_cases():
    for table in tuned_table._load()["tables"]:
        h, i, k, e = table["signature"]
        dev_sms, dev_min, dev_align = tuned_table.table_device(table)
        for entry in table["entries"]:
            ep, real = {"ep4_1numa": (4, (3, 0)), "ep8_2numa": (8, (3, 4)),
                        "ep16_2x2numa": (16, (3, 12))}[table["topology"]]
            split = entry["knobs"].get("backend") == "p2p_split"
            same, cross = (ep - 1, 0) if split else real
            yield MegaMoEHeuristicInput(
                tokens_per_rank=entry["tokens"], hidden=h, intermediate=i, num_topk=k, num_total_experts=e,
                data_parallel_size=1, tensor_parallel_size=1, expert_parallel_size=ep,
                ep_same_numa_peer_count=same, ep_cross_numa_peer_count=cross, num_sms=dev_sms,
                sm_min_partition=dev_min, sm_partition_alignment=dev_align), entry


def test_shipped_table_entries_select_legal_configs():
    from .heuristic import legality_errors, semantic_errors
    cases = list(_shipped_cases())
    for s, entry in cases:
        assert tuned_table.lookup(s) is entry
        c = select_megamoe_config(s, numerical_contract="ordinary_topk")
        assert not legality_errors(s, c), (s.tokens_per_rank, entry)
        assert not semantic_errors(c, "ordinary_topk"), (s.tokens_per_rank, entry)
        for key, value in tuned_table.overrides_for(entry["knobs"]).items():
            if key not in ("comm_backend", "rank_local_combine"):
                assert getattr(c, key) == value, (s.tokens_per_rank, key, entry)
        if entry.get("owner_bf16") is not None:
            c = select_megamoe_config(s, numerical_contract="owner_bf16")
            assert not legality_errors(s, c), (s.tokens_per_rank, entry)
            for key, value in tuned_table.overrides_for(entry["owner_bf16"]).items():
                if key != "comm_backend":
                    assert getattr(c, key) == value, (s.tokens_per_rank, key, entry)


def test_ep16_two_host_topology_uses_the_split_rule():
    with patch.object(tuned_table, "_load", return_value=TABLE):
        real = shape(64, ep=16, same=3, cross=12)
        assert tuned_table.topology_of(real) == "ep16_2x2numa"
        assert tuned_table.preferred_ep8_backend(real) == "p2p_split"
        folded = shape(64, ep=16, same=15, cross=0)
        assert tuned_table.topology_of(folded) == "ep16_2x2numa"
        assert tuned_table.preferred_ep8_backend(folded) is None
        assert tuned_table.lookup(folded) is None  # nothing tabulated for EP16
        assert tuned_table.topology_of(shape(64, ep=16, same=7, cross=8)) is None


def test_every_shipped_entry_resolves_and_passes_the_launch_guard():
    """Shipped anchors (this module sees the real table): every entry resolves
    through the selection and the transport overlay (which runs
    check_launch_safety) without error."""
    from .heuristic import select_transport_overlay

    folded = {"ep4_1numa": (4, 3, 0), "ep8_2numa": (8, 7, 0), "ep16_2x2numa": (16, 15, 0)}
    real = {"ep8_2numa": (8, 3, 4)}
    count = 0
    for table in tuned_table._load()["tables"]:
        h, i, k, e = table["signature"]
        for entry in table["entries"]:
            backend = entry["knobs"].get("backend")
            ep, same, cross = (real[table["topology"]] if backend == "gin_hybrid"
                               else folded[table["topology"]])
            shp = MegaMoEHeuristicInput(
                tokens_per_rank=entry["tokens"], hidden=h, intermediate=i, num_topk=k, num_total_experts=e,
                data_parallel_size=1, tensor_parallel_size=1, expert_parallel_size=ep,
                ep_same_numa_peer_count=same, ep_cross_numa_peer_count=cross, num_sms=110,
                sm_min_partition=8, sm_partition_alignment=8)
            o = MegaMoEHeuristicOverrides(rank_local_combine=False) if backend == "p2p_split" else None
            select_transport_overlay(shp, select_megamoe_config(shp, o))
            count += 1
    assert count >= 50


def test_ep16_dsv41_tuned_table_and_policy():
    from .heuristic import (
        MegaMoEHeuristicInput,
        select_mainloop_opt,
        select_megamoe_config,
        select_transport_overlay,
        select_xnuma_early_forwarder,
    )

    for t, want_opt in ((1, 0), (4, 0), (8, 0), (16, 0), (32, 0), (64, 64), (128, 112), (256, 64)):
        s = MegaMoEHeuristicInput(
            tokens_per_rank=t,
            hidden=5120,
            intermediate=4608,
            num_topk=6,
            num_total_experts=384,
            data_parallel_size=1,
            tensor_parallel_size=1,
            expert_parallel_size=16,
            ep_same_numa_peer_count=15,
            ep_cross_numa_peer_count=0,
            num_sms=110,
            sm_min_partition=8,
            sm_partition_alignment=8,
        )
        cfg = select_transport_overlay(s, select_megamoe_config(s))
        assert select_mainloop_opt(s, cfg, ep_numa_split=True) == want_opt, (t, cfg)
        assert select_xnuma_early_forwarder(cfg, t, n_cross=12) == (t == 256), (t, cfg)
        if t <= 128:
            assert cfg.k1_t0_prefetch == 64, (t, cfg)
        if t == 128:
            assert cfg.k1_tile == (64, 32, 128) and cfg.k2_tile == (64, 32, 128)
            assert cfg.k1_sms == 80 and cfg.k2_sms == 30
        if t == 256:
            assert cfg.k1_tile == (128, 128, 128) and cfg.k2_tile == (128, 128, 128)
            assert cfg.xnuma_chunks == 2
            assert cfg.k1_sms == 64 and cfg.k2_sms == 46
            cfg_ord = select_transport_overlay(
                s,
                select_megamoe_config(s, numerical_contract="ordinary_topk"),
                numerical_contract="ordinary_topk",
            )
            assert cfg_ord.xnuma_chunks == 4
            assert cfg_ord.k1_sms == 88 and cfg_ord.k2_sms == 22
            assert select_mainloop_opt(s, cfg_ord, ep_numa_split=True) == 33


def test_ep16_dsv41_prefill_owner_bf16_overlay():
    from .heuristic import (
        MegaMoEHeuristicInput,
        select_mainloop_opt,
        select_megamoe_config,
        select_p2p_domain,
        select_transport_overlay,
    )

    for t, want_owner_chunks, want_ordinary_chunks in (
        (512, 2, 4),
        (1024, 2, 8),
        (2048, 4, 8),
        (4096, 4, 8),
        (8192, 8, 8),
    ):
        assert select_p2p_domain(t, 16) == "self"
        s = MegaMoEHeuristicInput(
            tokens_per_rank=t,
            hidden=5120,
            intermediate=4608,
            num_topk=6,
            num_total_experts=384,
            data_parallel_size=1,
            tensor_parallel_size=1,
            expert_parallel_size=16,
            ep_same_numa_peer_count=15,
            ep_cross_numa_peer_count=0,
            num_sms=110,
            sm_min_partition=8,
            sm_partition_alignment=8,
        )
        cfg_owner = select_transport_overlay(
            s,
            select_megamoe_config(s, numerical_contract="owner_bf16"),
            numerical_contract="owner_bf16",
        )
        assert cfg_owner.k1_tile == (128, 128, 128), (t, cfg_owner)
        assert cfg_owner.k2_tile == (128, 128, 128), (t, cfg_owner)
        assert cfg_owner.dispatch_warps == 4, (t, cfg_owner)
        assert cfg_owner.xnuma_chunks == want_owner_chunks, (t, cfg_owner)
        assert select_mainloop_opt(s, cfg_owner, ep_numa_split=True) == 64, (t, cfg_owner)

        cfg_ord = select_transport_overlay(
            s,
            select_megamoe_config(s, numerical_contract="ordinary_topk"),
            numerical_contract="ordinary_topk",
        )
        assert cfg_ord.xnuma_chunks == want_ordinary_chunks, (t, cfg_ord)
