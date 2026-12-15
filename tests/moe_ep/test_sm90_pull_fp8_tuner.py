"""Host-side tests for the SM90 pull FP8 tuner / knob-cache / autotune stack.

No kernel compile or GPU launch: knob taxonomy, validity, heuristic-table
parity, cache round-trips, and the shim/backend knob wiring contracts.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import warnings

import pytest


def _pkg():
    from flashinfer.moe_ep.shims.sm90 import (
        cutedsl_megamoe as pull_style_cutedsl_megakernel,
    )

    return pull_style_cutedsl_megakernel


# Small single-rank problem for host-side config construction.
_CFG_BASE = dict(
    rank=0,
    world_size=1,
    num_tokens_per_rank=64,
    num_topk=4,
    num_total_experts=4,
    hidden=1024,
    intermediate=512,
)


class TestDefaultKnobs:
    @pytest.mark.parametrize("scale_mode", ["per_tensor", "blockwise"])
    @pytest.mark.parametrize("tokens", [8, 100, 2048, 32768, 10**6])
    def test_matches_heuristic_table(self, scale_mode, tokens):
        pkg = _pkg()
        pkg.bootstrap_paths()
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.heuristic_config import (
            select_heuristic_config,
        )

        knobs = pkg.default_knobs(tokens, fp8_scale_mode=scale_mode)
        # The FI adapter runs the 1x128 h-scale table (HEURISTIC_CONFIGS).
        sel = select_heuristic_config(scale_mode, tokens)
        assert knobs["swap_ab"] == sel.config.swap_ab
        assert knobs["pingpong"] == sel.config.pingpong
        assert knobs["mma_tiler_mnk"] == tuple(sel.config.mma_tiler_mnk)
        assert knobs["cluster_shape_mnk"] == tuple(sel.config.cluster_shape_mnk)
        assert knobs["fp8_accum_mode"] == sel.config.accum_mode
        assert knobs["token_back_mode"] == sel.config.token_back_mode
        assert knobs["group_hint"] == sel.config.group_hint
        assert knobs["tail_split_pairs"] == sel.config.tail_split_pairs
        assert pkg.is_valid(knobs, fp8_scale_mode=scale_mode)


class TestTunedShapeOverrides:
    @pytest.mark.parametrize("world_size", [4, 8, 16])
    @pytest.mark.parametrize("tokens", [1024, 2048, 8192, 32768])
    def test_per_tensor_reuse_only_on_tuned_shape(
        self, world_size, tokens, monkeypatch
    ):
        pkg = _pkg()
        pkg.bootstrap_paths()
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.heuristic_config import (
            TAIL_SPLIT_ENV,
            select_heuristic_config,
        )

        monkeypatch.delenv(TAIL_SPLIT_ENV, raising=False)
        tuned = select_heuristic_config("per_tensor", tokens, world_size=world_size)
        flash = select_heuristic_config(
            "per_tensor", tokens, world_size=world_size, num_experts=512, num_topk=10
        )
        if tokens >= 2048:
            assert tuned.config.token_back_mode == "reuse_dispatch_warps"
        assert flash.config.token_back_mode == "epi_warps"


class TestEightRankOverrides:
    @pytest.mark.parametrize("world_size", [8, 16])
    @pytest.mark.parametrize("scale_mode", ["per_tensor", "blockwise"])
    @pytest.mark.parametrize(
        "tokens", [8, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    )
    def test_eight_rank_rows(self, world_size, scale_mode, tokens, monkeypatch):
        pkg = _pkg()
        pkg.bootstrap_paths()
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.heuristic_config import (
            EP8_OVERRIDES,
            EP16_OVERRIDES,
            HEURISTIC_CONFIGS,
            TAIL_SPLIT_ENV,
            select_heuristic_config,
            token_bucket,
        )

        # The env override would rewrite both rows; compare the table itself.
        monkeypatch.delenv(TAIL_SPLIT_ENV, raising=False)

        overrides = {8: EP8_OVERRIDES, 16: EP16_OVERRIDES}[world_size]
        bucket = token_bucket(tokens)
        four = select_heuristic_config(scale_mode, tokens).config
        eight = select_heuristic_config(
            scale_mode, tokens, world_size=world_size
        ).config
        assert eight == overrides[scale_mode].get(bucket, four)
        # Only the tuned model layout takes the multi-rank rows.
        assert (
            select_heuristic_config(
                scale_mode, tokens, world_size=world_size, num_experts=256
            ).config
            == HEURISTIC_CONFIGS[scale_mode][bucket]
        )
        knobs = pkg.default_knobs(
            tokens, fp8_scale_mode=scale_mode, world_size=world_size
        )
        assert knobs["mma_tiler_mnk"] == tuple(eight.mma_tiler_mnk)
        assert knobs["cluster_shape_mnk"] == tuple(eight.cluster_shape_mnk)
        assert knobs["group_hint"] == eight.group_hint
        assert knobs["tail_split_pairs"] == eight.tail_split_pairs
        assert knobs["token_back_mode"] == eight.token_back_mode
        assert pkg.is_valid(knobs, fp8_scale_mode=scale_mode)

    @pytest.mark.parametrize("world_size", [8, 16])
    @pytest.mark.parametrize("scale_mode", ["per_tensor", "blockwise"])
    @pytest.mark.parametrize("max_tokens", [256, 1024])
    def test_eight_rank_default_leads_candidates(
        self, world_size, scale_mode, max_tokens, monkeypatch
    ):
        pkg = _pkg()
        pkg.bootstrap_paths()
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.heuristic_config import (
            TAIL_SPLIT_ENV,
        )

        monkeypatch.delenv(TAIL_SPLIT_ENV, raising=False)
        cands = pkg.hopper_fp8_candidates(
            fp8_scale_mode=scale_mode, max_tokens=max_tokens, world_size=world_size
        )
        assert cands[0] == pkg.default_knobs(
            max_tokens, fp8_scale_mode=scale_mode, world_size=world_size
        )

    def test_ep8_and_internode_blockwise_workload_rules(self, monkeypatch):
        pkg = _pkg()
        pkg.bootstrap_paths()
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.heuristic_config import (
            TAIL_SPLIT_ENV,
            select_heuristic_config,
        )

        monkeypatch.delenv(TAIL_SPLIT_ENV, raising=False)
        # Wide EP8 blockwise (DSV4-Pro): mu=32 (T=256) sits in the Poisson-tail
        # Swap-AB N48 band; mu >= 64 (T >= 512) uses native N256 with 2-CTA
        # token cluster, tail-split pairs, and one-wave grouping.
        cfg_256 = select_heuristic_config(
            "blockwise",
            256,
            hidden=7168,
            intermediate=6144,
            world_size=8,
            num_total_experts=384,
            num_topk=6,
            ranks_per_node=8,
        ).config
        assert cfg_256.swap_ab is True
        assert tuple(cfg_256.mma_tiler_mnk) == (256, 48, 128)
        assert tuple(cfg_256.cluster_shape_mnk) == (2, 1, 1)
        assert cfg_256.token_back_mode == "epi_warps"

        for tokens in (512, 1024, 2048, 4096, 8192):
            cfg = select_heuristic_config(
                "blockwise",
                tokens,
                hidden=7168,
                intermediate=6144,
                world_size=8,
                num_total_experts=384,
                num_topk=6,
                ranks_per_node=8,
            ).config
            assert not cfg.swap_ab
            assert tuple(cfg.mma_tiler_mnk) == (64, 256, 128)
            assert tuple(cfg.cluster_shape_mnk) == (2, 1, 1)
            assert cfg.tail_split_pairs is True
            assert cfg.group_hint is None
            assert cfg.token_back_mode == "epi_warps"

        # Narrow EP8 blockwise (Qwen3.8 Flash Next): mu >= 128 (T >= 1024) uses
        # native N256 without cluster and with one-wave grouping.
        for tokens in (1024, 2048, 4096, 8192, 16384, 32768):
            cfg = select_heuristic_config(
                "blockwise",
                tokens,
                hidden=2560,
                intermediate=1280,
                world_size=8,
                num_total_experts=512,
                num_topk=10,
                ranks_per_node=8,
            ).config
            assert not cfg.swap_ab
            assert tuple(cfg.mma_tiler_mnk) == (64, 256, 128)
            assert tuple(cfg.cluster_shape_mnk) == (1, 1, 1)
            assert cfg.tail_split_pairs is False
            assert cfg.group_hint is None
            assert cfg.token_back_mode == "epi_warps"

        # Internode non-DSV4 blockwise (Qwen3.8 Flash Next EP16): stays on
        # epi_warps for GIN early return and scales tile/cluster by mu.
        for tokens, exp_cga in ((8, (2, 1, 1)), (16, (1, 1, 1)), (32, (1, 1, 1))):
            cfg = select_heuristic_config(
                "blockwise",
                tokens,
                hidden=2560,
                intermediate=1280,
                world_size=16,
                num_total_experts=512,
                num_topk=10,
                ranks_per_node=8,
            ).config
            assert cfg.swap_ab
            assert tuple(cfg.mma_tiler_mnk) == (256, 16, 128)
            assert tuple(cfg.cluster_shape_mnk) == exp_cga
            assert cfg.token_back_mode == "epi_warps"
        cfg64 = select_heuristic_config(
            "blockwise",
            64,
            hidden=2560,
            intermediate=1280,
            world_size=16,
            num_total_experts=512,
            num_topk=10,
            ranks_per_node=8,
        ).config
        assert cfg64.swap_ab and tuple(cfg64.mma_tiler_mnk) == (256, 32, 128)
        for tokens in (128, 256, 512, 1024, 4096, 16384, 32768):
            cfg = select_heuristic_config(
                "blockwise",
                tokens,
                hidden=2560,
                intermediate=1280,
                world_size=16,
                num_total_experts=512,
                num_topk=10,
                ranks_per_node=8,
            ).config
            assert not cfg.swap_ab
            assert tuple(cfg.mma_tiler_mnk) == (64, 256, 128)
            assert tuple(cfg.cluster_shape_mnk) == (1, 1, 1)
            assert cfg.tail_split_pairs is False
            assert cfg.group_hint is None
            assert cfg.token_back_mode == "epi_warps"

        cfg_wide = select_heuristic_config(
            "blockwise",
            1024,
            hidden=4096,
            intermediate=2048,
            world_size=16,
            num_total_experts=512,
            num_topk=10,
            ranks_per_node=8,
        ).config
        assert not cfg_wide.swap_ab
        assert tuple(cfg_wide.mma_tiler_mnk) == (64, 256, 128)
        assert tuple(cfg_wide.cluster_shape_mnk) == (2, 1, 1)
        assert cfg_wide.token_back_mode == "epi_warps"


class TestIsValid:
    def test_geometry_rules(self):
        pkg = _pkg()
        ok = dict(swap_ab=False, pingpong=False, mma_tiler_mnk=(64, 128, 128))
        assert pkg.is_valid(ok)
        # native tile must be M=64.
        assert not pkg.is_valid({**ok, "mma_tiler_mnk": (128, 128, 128)})
        # swap-AB N is any multiple of 8 in [8, 256].
        assert pkg.is_valid(dict(swap_ab=True, mma_tiler_mnk=(128, 256, 128)))
        assert pkg.is_valid(dict(swap_ab=True, mma_tiler_mnk=(128, 104, 128)))
        assert not pkg.is_valid(dict(swap_ab=True, mma_tiler_mnk=(128, 264, 128)))
        assert not pkg.is_valid(dict(swap_ab=True, mma_tiler_mnk=(128, 12, 128)))
        # ping-pong tile coupling.
        assert not pkg.is_valid(
            dict(swap_ab=False, pingpong=True, mma_tiler_mnk=(64, 256, 128))
        )
        assert not pkg.is_valid(
            dict(swap_ab=True, pingpong=True, mma_tiler_mnk=(256, 32, 128))
        )
        assert pkg.is_valid(
            dict(swap_ab=True, pingpong=True, mma_tiler_mnk=(128, 32, 128))
        )
        # cluster domain.
        assert not pkg.is_valid({**ok, "cluster_shape_mnk": (4, 1, 1)})
        assert not pkg.is_valid({**ok, "cluster_shape_mnk": (1, 1, 2)})
        assert pkg.is_valid({**ok, "cluster_shape_mnk": (2, 2, 1)})
        # tail-split pair tasks need exactly two CTAs along the tokens and
        # one along the weights: non-swap cga (2, 1, 1), swap-AB cga (1, 2, 1).
        assert pkg.is_valid(
            {**ok, "cluster_shape_mnk": (2, 1, 1), "tail_split_pairs": True}
        )
        assert not pkg.is_valid(
            {**ok, "cluster_shape_mnk": (1, 2, 1), "tail_split_pairs": True}
        )
        assert not pkg.is_valid(
            {**ok, "cluster_shape_mnk": (2, 2, 1), "tail_split_pairs": True}
        )
        swap = dict(swap_ab=True, pingpong=True, mma_tiler_mnk=(128, 128, 128))
        assert pkg.is_valid(
            {**swap, "cluster_shape_mnk": (1, 2, 1), "tail_split_pairs": True}
        )
        assert not pkg.is_valid(
            {**swap, "cluster_shape_mnk": (2, 1, 1), "tail_split_pairs": True}
        )
        # IKR requires routing weights before FC2.
        assert not pkg.is_valid(
            {**ok, "in_kernel_fc2_reduce": True},
            apply_routing_weights_before_fc2=False,
        )
        # Batched dispatch pull: 4-slot buffer, epi_warps token-back, no
        # dispatch dedup, batch x active dispatch warps <= 4.
        batched = {**ok, "compact_pull_buffer": False, "dispatch_pull_batch": 3}
        assert pkg.is_valid(batched)
        assert not pkg.is_valid({**batched, "compact_pull_buffer": True})
        assert not pkg.is_valid({**batched, "token_back_mode": "reuse_dispatch_warps"})
        assert not pkg.is_valid({**batched, "dedup_dispatch": True})
        assert not pkg.is_valid({**batched, "active_dispatch_warps": 2})
        assert pkg.is_valid(
            {**batched, "dispatch_pull_batch": 2, "active_dispatch_warps": 2}
        )
        # Swap-AB N72/N80 are ordinary multiple-of-8 token tiles; blockwise
        # still needs the M=256 weight tile.
        n72 = dict(swap_ab=True, mma_tiler_mnk=(256, 72, 128))
        assert pkg.is_valid(n72, fp8_scale_mode="blockwise")
        assert pkg.is_valid(n72, fp8_scale_mode="per_tensor")
        n80 = dict(swap_ab=True, mma_tiler_mnk=(128, 80, 128))
        assert pkg.is_valid(n80, fp8_scale_mode="per_tensor")
        assert not pkg.is_valid(n80, fp8_scale_mode="blockwise")
        # Rotation needs token-back in the epilogue warps.
        assert pkg.is_valid({**ok, "dispatch_pull_rotate": True})
        assert not pkg.is_valid(
            {**ok, "dispatch_pull_rotate": True, "token_back_mode": "standalone_warps"}
        )
        # The explicit mode overrides the legacy dispatch-side token-back flag.
        for pull in (batched, {**ok, "dispatch_pull_rotate": True}):
            assert not pkg.is_valid({**pull, "token_back_by_dispatch": True})
            assert not pkg.is_valid(
                {**pull, "token_back_by_dispatch": True, "token_back_mode": None}
            )
            assert pkg.is_valid({**pull, "token_back_by_dispatch": False})
            assert pkg.is_valid(
                {**pull, "token_back_by_dispatch": True, "token_back_mode": "epi_warps"}
            )

    def test_blockwise_geometry_rules(self):
        pkg = _pkg()
        # Blockwise forms one 1x128 FC2-activation scale per task tile, so a
        # tile must produce 128 channels: native N=256, swap-AB M=256, and
        # never ping-pong (an N128 / M128 schedule).
        for knobs in (
            dict(swap_ab=False, mma_tiler_mnk=(64, 256, 128)),
            dict(swap_ab=True, mma_tiler_mnk=(256, 8, 128)),
        ):
            assert pkg.is_valid(knobs, fp8_scale_mode="blockwise")
        for knobs in (
            dict(swap_ab=False, mma_tiler_mnk=(64, 128, 128)),
            dict(swap_ab=False, pingpong=True, mma_tiler_mnk=(64, 128, 128)),
            dict(swap_ab=True, mma_tiler_mnk=(128, 32, 128)),
            dict(swap_ab=True, pingpong=True, mma_tiler_mnk=(128, 32, 128)),
        ):
            assert not pkg.is_valid(knobs, fp8_scale_mode="blockwise")
            # per_tensor keeps the 64-channel tiles.
            assert pkg.is_valid(knobs)
            # The config enforces the same rule.
            with pytest.raises(ValueError, match="128 output channels"):
                pkg.MegaMoEHopperFp8Config(
                    **_CFG_BASE, fp8_scale_mode="blockwise", **knobs
                )

    def test_hybrid_configs_keep_1x64_geometry(self):
        pkg = _pkg()
        # The fused MXFP4 / NVFP4 x FP8 configs validate through a blockwise
        # proxy; with 1x64 hybrid h blocks the swap-AB M=128 tiles
        # (cooperative and ping-pong) stay legal.  The default is 1x128.
        for config_cls in (pkg.MegaMoEHopperMxfp4Config, pkg.MegaMoEHopperNvfp4Config):
            assert (
                config_cls(**_CFG_BASE, mma_tiler_mnk=(256, 32, 128)).fc2_act_scale_k
                == 128
            )
            for pingpong in (False, True):
                config_cls(
                    **_CFG_BASE,
                    pingpong=pingpong,
                    mma_tiler_mnk=(128, 32, 128),
                    fc2_act_scale_k=64,
                )
            # Their kernels never received the deterministic slot path.
            with pytest.raises(ValueError, match="deterministic"):
                config_cls(**_CFG_BASE, deterministic=True)

    def test_hybrid_h128_needs_m256_cooperative(self):
        pkg = _pkg()
        # fc2_act_scale_k=128 spans both M=256 epilogue warpgroups, so it
        # takes the blockwise 1x128 geometry: no M=128, no ping-pong.
        for config_cls in (pkg.MegaMoEHopperMxfp4Config, pkg.MegaMoEHopperNvfp4Config):
            for tile_k in (128, 256):
                config = config_cls(
                    **_CFG_BASE, mma_tiler_mnk=(256, 32, tile_k), fc2_act_scale_k=128
                )
                assert config.fc2_act_scale_k == 128
            for pingpong in (False, True):
                with pytest.raises(ValueError, match="fc2_act_scale_k=128 needs"):
                    config_cls(
                        **_CFG_BASE,
                        pingpong=pingpong,
                        mma_tiler_mnk=(128, 32, 128),
                        fc2_act_scale_k=128,
                    )
            for scale_k in (32, 256, True):
                with pytest.raises(ValueError, match="fc2_act_scale_k"):
                    config_cls(**_CFG_BASE, fc2_act_scale_k=scale_k)

    def test_hybrid_h128_tuning_identity_and_fallback(self):
        pkg = _pkg()
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe import (
            mxfp4_tuner,
        )
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.nvfp4_tuner import (
            hopper_nvfp4_cache_provenance_sha256,
        )

        # 1x64 keeps the historical cache identity; 1x128 winners get their own.
        mx_prov = mxfp4_tuner.hopper_mxfp4_cache_provenance_sha256
        assert mx_prov() == mx_prov(fc2_act_scale_k=64) != mx_prov(fc2_act_scale_k=128)
        nv_shape = dict(
            routing_profile="block_permutation_v1",
            kperm=64,
            overlap=None,
            max_tokens=128,
            hidden=7168,
            intermediate=3072,
            num_experts=384,
            world_size=4,
        )
        assert hopper_nvfp4_cache_provenance_sha256(
            **nv_shape
        ) != hopper_nvfp4_cache_provenance_sha256(**nv_shape, fc2_act_scale_k=128)

        # Heuristic fallback (and autotune) keep only tactics that can form the
        # h block: M=256 cooperative for 1x128.
        shape = dict(hidden=7168, intermediate=3072)
        h128 = mxfp4_tuner._ordered_base_candidates(128, **shape, fc2_act_scale_k=128)
        assert h128
        assert all(c["mma_tiler_mnk"][0] == 256 and not c["pingpong"] for c in h128)
        h64 = mxfp4_tuner._ordered_base_candidates(128, **shape)
        assert any(c["mma_tiler_mnk"][0] == 128 for c in h64)

        # The default h block is 1x128 for 384 experts / top-6 only; manual
        # mode picks an M=256 tile for it.
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_mxfp4 import (
            default_fp4_fc2_act_scale_k,
        )

        assert default_fp4_fc2_act_scale_k(384, 6) == 128
        assert default_fp4_fc2_act_scale_k(512, 10) == 64
        common = dict(
            num_max_tokens=64,
            hidden=1024,
            intermediate=512,
            rank=0,
            world_size=1,
            swap_ab=True,
        )
        for resolve in (
            pkg._resolve_hopper_mxfp4_mega_moe_config,
            pkg._resolve_hopper_nvfp4_mega_moe_config,
        ):
            config = resolve(**common, num_total_experts=384, num_topk=6)
            assert config.fc2_act_scale_k == 128
            assert config.mma_tiler_mnk[0] == 256
            config = resolve(**common, num_total_experts=4, num_topk=4)
            assert config.fc2_act_scale_k == 64
            assert config.mma_tiler_mnk[0] == 128
            config = resolve(
                **common, num_total_experts=4, num_topk=4, fc2_act_scale_k=128
            )
            assert config.mma_tiler_mnk[0] == 256

    def test_deterministic_rules(self):
        pkg = _pkg()
        ok = dict(swap_ab=True, mma_tiler_mnk=(256, 32, 128))
        assert pkg.is_valid({**ok, "deterministic": True})
        pkg.MegaMoEHopperFp8Config(**_CFG_BASE, **ok, deterministic=True)
        # Deterministic slots replace the atomic dispatch path dedup / grouped
        # token-back reserve on; the in-kernel reduce sums in arrival order.
        for extra in (
            {"dedup_dispatch": True},
            {"grouped_token_back": True, "token_back_mode": "reuse_dispatch_warps"},
            {"in_kernel_fc2_reduce": True},
        ):
            assert pkg.is_valid({**ok, **extra})
            assert not pkg.is_valid({**ok, **extra, "deterministic": True})
            with pytest.raises(ValueError, match="deterministic"):
                pkg.MegaMoEHopperFp8Config(
                    **_CFG_BASE, **ok, **extra, deterministic=True
                )

    @pytest.mark.parametrize("scale_mode", ["per_tensor", "blockwise"])
    def test_is_valid_matches_config_geometry(self, scale_mode):
        pkg = _pkg()
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.tuner import (
            PERF_KNOBS,
        )

        # is_valid mirrors the config's geometry validation in both
        # directions over the whole geometry space.
        names = (
            "swap_ab",
            "pingpong",
            "mma_tiler_mnk",
            "cluster_shape_mnk",
            "fp8_accum_mode",
            "tail_split_pairs",
        )
        accepted_count = 0
        for values in itertools.product(*(PERF_KNOBS[n] for n in names)):
            knobs = dict(zip(names, values, strict=True))
            try:
                pkg.MegaMoEHopperFp8Config(
                    **_CFG_BASE, fp8_scale_mode=scale_mode, **knobs
                )
                accepted = True
            except ValueError:
                accepted = False
            assert accepted == pkg.is_valid(knobs, fp8_scale_mode=scale_mode), knobs
            accepted_count += accepted
        assert accepted_count > 0
        assert next(pkg.iter_candidates(fp8_scale_mode=scale_mode), None) is not None

    @pytest.mark.parametrize("scale_mode", ["per_tensor", "blockwise"])
    @pytest.mark.parametrize("max_tokens", [512, 2048])
    def test_autotune_candidates(self, scale_mode, max_tokens):
        pkg = _pkg()
        cands = pkg.hopper_fp8_candidates(
            fp8_scale_mode=scale_mode, max_tokens=max_tokens
        )
        # The sweep geometries legal for the scale mode (blockwise keeps the
        # N256 / M256 tiles) x {epi_warps, reuse_dispatch_warps}.
        assert len(cands) >= (30 if scale_mode == "per_tensor" else 20)
        cfg = pkg.MegaMoEHopperFp8Config(
            **_CFG_BASE, fp8_scale_mode=scale_mode, mma_tiler_mnk=(64, 256, 128)
        )
        for c in cands:
            pkg.with_knobs(cfg, c)
        # heuristic winner leads (ties keep the established default).
        assert cands[0] == pkg.default_knobs(max_tokens, fp8_scale_mode=scale_mode)
        # Dispatch-pull variants of the epi_warps candidates for large buffers.
        pull_keys = ("dispatch_pull_batch", "dispatch_pull_rotate")
        pulled = [c for c in cands if any(k in c for k in pull_keys)]
        assert bool(pulled) == (max_tokens >= 1024)
        assert all(c["token_back_mode"] == "epi_warps" for c in pulled)
        assert not any(c["pingpong"] and "dispatch_pull_batch" in c for c in pulled)
        if max_tokens >= 1024:
            for candidate in cands:
                if (
                    candidate["token_back_mode"] != "epi_warps"
                    or candidate["pingpong"]
                    or any(k in candidate for k in pull_keys)
                ):
                    continue
                batched = {
                    **candidate,
                    "compact_pull_buffer": False,
                    "dispatch_pull_batch": 3,
                }
                assert batched in cands
                assert {**batched, "dispatch_pull_rotate": True} in cands
        # Blockwise also gets the swap-AB M256 N72/N80 tiles.
        rows_fit = [c for c in cands if c["mma_tiler_mnk"][1] in (72, 80)]
        assert bool(rows_fit) == (scale_mode == "blockwise")
        # deduplicated.
        keys = [json.dumps(c, sort_keys=True, default=list) for c in cands]
        assert len(keys) == len(set(keys))


class TestWithKnobs:
    def _cfg(self, **overrides):
        pkg = _pkg()
        base = dict(
            rank=0,
            world_size=1,
            num_tokens_per_rank=64,
            num_topk=4,
            num_total_experts=4,
            hidden=1024,
            intermediate=512,
        )
        base.update(overrides)
        return pkg.MegaMoEHopperFp8Config(**base)

    def test_applies_declared_fields(self):
        pkg = _pkg()
        cfg = self._cfg()
        knobs = dict(
            swap_ab=True,
            pingpong=True,
            mma_tiler_mnk=(128, 32, 128),
            cluster_shape_mnk=(1, 2, 1),
            flag_batch=4,
            token_back_mode="reuse_dispatch_warps",
            not_a_field=123,  # silently dropped
        )
        out = pkg.with_knobs(cfg, knobs)
        assert out.swap_ab and out.pingpong
        assert out.mma_tiler_mnk == (128, 32, 128)
        assert out.cluster_shape_mnk == (1, 2, 1)
        assert out.flag_batch == 4
        assert out.resolved_token_back_mode == "reuse_dispatch_warps"
        assert not hasattr(out, "not_a_field")
        frontend = pkg.MegaMoEHopperFp8Frontend(cfg)
        frontend.apply_knobs(
            dict(
                compact_pull_buffer=False,
                dispatch_pull_batch=3,
                dispatch_pull_rotate=True,
                flag_batch=4,
            )
        )
        previous = frontend.config
        assert not previous.compact_pull_buffer
        assert previous.dispatch_pull_batch == 3
        assert previous.dispatch_pull_rotate
        frontend.apply_knobs(None)
        assert frontend.config is previous
        frontend.apply_knobs({})
        assert frontend.config.compact_pull_buffer
        assert frontend.config.dispatch_pull_batch == 1
        assert not frontend.config.dispatch_pull_rotate
        assert frontend.config.flag_batch == 4

    def test_load_aware_grouping_follows_its_hint(self):
        pkg = _pkg()
        # Blockwise EP8 at 1024 routed rows per expert (h=4096, I=1024).
        knobs = pkg.default_knobs(
            8192,
            fp8_scale_mode="blockwise",
            world_size=8,
            num_experts=512,
            num_topk=8,
            hidden=4096,
            intermediate=1024,
        )
        assert knobs["group_hint"] == 264 and knobs["adaptive_grouping"]
        cfg = pkg.with_knobs(self._cfg(), knobs)
        assert cfg.group_hint == 264 and cfg.adaptive_grouping
        # Any other hint is static: the mode never outlives its hint.
        assert not pkg.with_knobs(cfg, {"group_hint": 128}).adaptive_grouping
        static = pkg.default_knobs(8192, fp8_scale_mode="per_tensor")
        assert "adaptive_grouping" not in static

    def test_none_is_identity_and_invalid_raises(self):
        pkg = _pkg()
        cfg = self._cfg()
        assert pkg.with_knobs(cfg, None) is cfg
        with pytest.raises(ValueError):
            pkg.with_knobs(cfg, dict(swap_ab=True, mma_tiler_mnk=(64, 128, 128)))
        for tile_n in (64, 72, 80, 128):
            blockwise = self._cfg(
                fp8_scale_mode="blockwise",
                swap_ab=True,
                mma_tiler_mnk=(256, tile_n, 128),
            )
            # generate_c pads tokens to lcm(128, tile_n), so every N works.
            assert pkg.with_knobs(blockwise, {"generate_c": True}).generate_c


class TestKnobCache:
    _KEY = dict(
        dtype="fp8_e4m3",
        fp8_scale_mode="per_tensor",
        world_size=4,
        hidden=7168,
        intermediate=3072,
        num_experts=384,
        topk=6,
    )

    @classmethod
    def _heuristic_context(cls, **overrides):
        # resolve_knobs falls back to the shape-aware heuristic.
        key = {**cls._KEY, **overrides}
        return dict(
            fp8_scale_mode=key["fp8_scale_mode"],
            world_size=key["world_size"],
            num_experts=key["num_experts"],
            num_topk=key["topk"],
            hidden=key["hidden"],
            intermediate=key["intermediate"],
        )

    def test_record_lookup_roundtrip_and_bucketing(self, tmp_path, monkeypatch):
        pkg = _pkg()
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "cache.json"))
        knobs = pkg.default_knobs(2048, fp8_scale_mode="per_tensor")
        assert (
            pkg.record_knobs(knobs, **self._KEY, max_tokens=2048, device="test-gpu")
            is not None
        )
        # Exact bucket.
        got = pkg.lookup_knobs(**self._KEY, max_tokens=2048, device="test-gpu")
        assert got == knobs
        # Smaller request rounds UP to the recorded bucket.
        assert pkg.lookup_knobs(**self._KEY, max_tokens=100, device="test-gpu") == knobs
        # Larger request falls back to the largest recorded bucket.
        assert (
            pkg.lookup_knobs(**self._KEY, max_tokens=8192, device="test-gpu") == knobs
        )
        # Key isolation: a different scale mode / topk never matches.
        assert (
            pkg.lookup_knobs(
                **{**self._KEY, "fp8_scale_mode": "blockwise"},
                max_tokens=2048,
                device="test-gpu",
            )
            is None
        )
        assert (
            pkg.lookup_knobs(
                **{**self._KEY, "topk": 8}, max_tokens=2048, device="test-gpu"
            )
            is None
        )

    def test_resolve_falls_back_to_heuristic(self, tmp_path, monkeypatch):
        pkg = _pkg()
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "cache.json"))
        knobs, source = pkg.resolve_knobs(**self._KEY, max_tokens=4096)
        assert source == "heuristic"
        assert knobs == pkg.default_knobs(4096, **self._heuristic_context())

    def test_resolve_skips_entry_the_kernel_rejects(self, tmp_path, monkeypatch):
        pkg = _pkg()
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "cache.json"))
        # A blockwise winner recorded before the 1x128 FC2-activation scales:
        # falls back to the heuristic instead of failing at workspace creation.
        stale = dict(
            swap_ab=True,
            pingpong=True,
            mma_tiler_mnk=(128, 16, 128),
            cluster_shape_mnk=(1, 2, 1),
        )
        blockwise = {**self._KEY, "fp8_scale_mode": "blockwise"}
        assert pkg.record_knobs(stale, **blockwise, max_tokens=32) is not None
        with pytest.warns(UserWarning, match="ignoring cached knobs"):
            knobs, source = pkg.resolve_knobs(**blockwise, max_tokens=32)
        assert source == "heuristic"
        assert knobs == pkg.default_knobs(
            32, **self._heuristic_context(fp8_scale_mode="blockwise")
        )
        # The same geometry stays a valid per_tensor entry.
        assert pkg.record_knobs(stale, **self._KEY, max_tokens=32) is not None
        assert pkg.resolve_knobs(**self._KEY, max_tokens=32) == (stale, "cache")
        # An entry without geometry keeps the table's, as the shim merges it.
        partial = {"group_hint": 128}
        assert pkg.record_knobs(partial, **blockwise, max_tokens=64) is not None
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert pkg.resolve_knobs(**blockwise, max_tokens=64) == (partial, "cache")

    def test_disabled_cache(self, monkeypatch):
        pkg = _pkg()
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
        assert pkg.knob_cache_path() is None
        assert pkg.lookup_knobs(**self._KEY, max_tokens=8) is None

    def test_sm100_entries_never_cross_match(self, tmp_path, monkeypatch):
        from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION

        pkg = _pkg()
        path = tmp_path / "cache.json"
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(path))
        # An SM100-shaped entry (no fp8_scale_mode field, nvfp4 dtype).
        path.write_text(
            json.dumps(
                {
                    "version": KNOB_CACHE_VERSION,
                    "entries": [
                        dict(
                            device="test-gpu",
                            dtype="nvfp4",
                            world_size=4,
                            hidden=7168,
                            intermediate=3072,
                            num_experts=384,
                            topk=6,
                            combine_dtype="bf16",
                            max_tokens=2048,
                            knobs={"flag_batch": 8},
                        )
                    ],
                }
            )
        )
        assert pkg.lookup_knobs(**self._KEY, max_tokens=2048, device="test-gpu") is None


class TestShimAndBackendWiring:
    @pytest.mark.parametrize(
        ("swap_ab", "tile"), [(False, (64, 256, 256)), (True, (256, 32, 256))]
    )
    def test_blockwise_requires_k128(self, swap_ab, tile):
        pkg = _pkg()
        base = dict(
            num_total_experts=4,
            num_max_tokens=64,
            num_topk=4,
            hidden=1024,
            intermediate=512,
            rank=0,
            world_size=1,
        )
        geometry = dict(swap_ab=swap_ab, pingpong=False, mma_tiler_mnk=tile)
        assert not pkg.is_valid(geometry, fp8_scale_mode="blockwise")
        assert pkg.is_valid(geometry, fp8_scale_mode="per_tensor")
        for selection in (geometry, {"knobs": geometry}):
            with pytest.raises(ValueError, match="requires MMA tile K=128"):
                pkg.resolve_hopper_fp8_mega_moe_config(
                    **base, **selection, fp8_scale_mode="blockwise"
                )
            resolved = pkg.resolve_hopper_fp8_mega_moe_config(
                **base, **selection, fp8_scale_mode="per_tensor"
            )
            assert resolved.mma_tiler_mnk == tile

    def test_symm_buffer_rejects_knobs_plus_manual_geometry(self):
        pkg = _pkg()
        with pytest.raises(ValueError, match="not both"):
            pkg.get_symm_buffer_for_hopper_fp8_mega_moe(
                384,
                64,
                6,
                7168,
                3072,
                0,
                1,
                knobs={"flag_batch": 4},
                swap_ab=False,
            )
        base = dict(
            num_total_experts=4,
            num_max_tokens=64,
            num_topk=4,
            hidden=1024,
            intermediate=512,
            rank=0,
            world_size=1,
            token_back_mode="epi_warps",
        )
        manual = pkg.resolve_hopper_fp8_mega_moe_config(
            **base,
            swap_ab=False,
            pingpong=False,
            mma_tiler_mnk=(64, 128, 128),
            cluster_shape_mnk=(1, 1, 1),
            dispatch_pull_batch=3,
            dispatch_pull_rotate=True,
        )
        assert manual.dispatch_pull_batch == 3
        assert manual.dispatch_pull_rotate
        assert not manual.compact_pull_buffer
        # Validate the explicit pull against the tactic's final warp count.
        out = pkg.resolve_hopper_fp8_mega_moe_config(
            **base,
            active_dispatch_warps=2,
            dispatch_pull_batch=3,
            dispatch_pull_rotate=True,
            knobs=dict(
                active_dispatch_warps=1,
                compact_pull_buffer=True,
                dispatch_pull_batch=1,
                dispatch_pull_rotate=False,
            ),
        )
        assert out.active_dispatch_warps == 1
        assert out.dispatch_pull_batch == 3
        assert out.dispatch_pull_rotate
        assert not out.compact_pull_buffer
        with pytest.raises(ValueError, match="4 pull slots"):
            pkg.resolve_hopper_fp8_mega_moe_config(
                **base,
                active_dispatch_warps=1,
                dispatch_pull_batch=3,
                knobs={"active_dispatch_warps": 2},
            )
        tactic = dict(
            compact_pull_buffer=False,
            dispatch_pull_batch=3,
            dispatch_pull_rotate=True,
        )
        for layout in (
            {"active_dispatch_warps": 2},
            {"dedup_dispatch": True},
            {"token_back_mode": "reuse_dispatch_warps"},
        ):
            out = pkg.resolve_hopper_fp8_mega_moe_config(
                **{**base, **layout}, knobs=tactic
            )
            assert out.dispatch_pull_batch == 1
            assert out.dispatch_pull_rotate == (
                out.resolved_token_back_mode == "epi_warps"
            )

    def test_backend_config_knobs_field(self):
        from flashinfer.moe_ep import Sm90_Fp8_Fp8_Bf16_PullCutedsl_MegaMoeConfig

        cfg = Sm90_Fp8_Fp8_Bf16_PullCutedsl_MegaMoeConfig(
            intermediate_size=1024, top_k=4
        )
        assert cfg.knobs is None
        auto = dataclasses.replace(cfg, knobs="auto")
        assert auto.knobs == "auto"

    def test_backend_rejects_bad_knobs_value_and_geometry_conflict(self):
        from flashinfer.moe_ep import Sm90_Fp8_Fp8_Bf16_PullCutedsl_MegaMoeConfig
        from flashinfer.moe_ep.backends.mega.kernel.sm90.fp8_fp8_bf16_pull_cutedsl.backend import (  # noqa: E501
            Sm90PullFp8MegaKernelBackend,
        )

        base = Sm90_Fp8_Fp8_Bf16_PullCutedsl_MegaMoeConfig(
            intermediate_size=1024, top_k=4
        )
        with pytest.raises(ValueError, match="knobs must be"):
            Sm90PullFp8MegaKernelBackend(dataclasses.replace(base, knobs="Auto"))
        for knobs in ("auto", {"flag_batch": 4}):
            with pytest.raises(ValueError, match="mutually exclusive"):
                Sm90PullFp8MegaKernelBackend(
                    dataclasses.replace(base, knobs=knobs, swap_ab=True)
                )
        for pull in (
            {"dispatch_pull_batch": 1},
            {"dispatch_pull_batch": 3},
            {"dispatch_pull_rotate": False},
            {"dispatch_pull_rotate": True},
        ):
            with pytest.raises(ValueError, match="dispatch_pull"):
                Sm90PullFp8MegaKernelBackend(
                    dataclasses.replace(base, knobs="auto", **pull)
                )
            for knobs in (None, {}):
                backend = Sm90PullFp8MegaKernelBackend(
                    dataclasses.replace(base, knobs=knobs, **pull)
                )
                assert not backend._autotune_pending
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # knobs="auto" collective warning
            for compact in (True, False):
                backend = Sm90PullFp8MegaKernelBackend(
                    dataclasses.replace(base, knobs="auto", compact_pull_buffer=compact)
                )
                assert backend._autotune_pending


class TestHopperPushDispatchPolicy:
    def test_workload_push_policy_and_wave_aligned_group_hint(self):
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.hopper.workload import (
            HopperMoeWorkload,
            select_hopper_bf16_push_policy,
            select_hopper_fp8_push_policy,
            validate_hopper_dispatch_mode,
            wave_aligned_swapab_group_hint,
        )

        # Wide synthetic EP8 (E=512, K=8, H=6144, I=3584) blockwise decode: T=1..16 -> Push N8; T>=32 -> Pull.
        for t in (1, 2, 4, 8, 16):
            w = HopperMoeWorkload(t, 8, 8, 512, 6144, 3584)
            p = select_hopper_fp8_push_policy(w, scale_mode="blockwise")
            assert p is not None and p.mma_tiler_mnk == (256, 8, 128)
            assert p.sf_pushers == 1
        assert (
            select_hopper_fp8_push_policy(
                HopperMoeWorkload(32, 8, 8, 512, 6144, 3584), scale_mode="blockwise"
            )
            is None
        )
        assert (
            select_hopper_fp8_push_policy(
                HopperMoeWorkload(64, 8, 8, 512, 6144, 3584), scale_mode="blockwise"
            )
            is None
        )

        # Narrow synthetic EP8 (E=256, K=8, H=3072, I=768) blockwise decode: T=1..16 -> Push N8; T=32 -> Push N16; T>=64 -> Pull.
        for t in (1, 2, 4, 8, 16):
            p = select_hopper_fp8_push_policy(
                HopperMoeWorkload(t, 8, 8, 256, 3072, 768), scale_mode="blockwise"
            )
            assert p is not None and p.mma_tiler_mnk == (256, 8, 128)
        p32 = select_hopper_fp8_push_policy(
            HopperMoeWorkload(32, 8, 8, 256, 3072, 768), scale_mode="blockwise"
        )
        assert p32 is not None and p32.mma_tiler_mnk == (256, 16, 128)
        assert (
            select_hopper_fp8_push_policy(
                HopperMoeWorkload(64, 8, 8, 256, 3072, 768), scale_mode="blockwise"
            )
            is None
        )

        # Large-weight wide synthetic EP8 (H=6144, I=3584, H*I=22M) per_tensor decode: T=1 -> Push N8; T>=2 -> Pull.
        p_pt = select_hopper_fp8_push_policy(
            HopperMoeWorkload(1, 8, 8, 512, 6144, 3584), scale_mode="per_tensor"
        )
        assert p_pt is not None and p_pt.mma_tiler_mnk == (256, 8, 128)
        assert p_pt.sf_pushers == 0
        for t in (2, 4, 8, 16, 32):
            assert (
                select_hopper_fp8_push_policy(
                    HopperMoeWorkload(t, 8, 8, 512, 6144, 3584), scale_mode="per_tensor"
                )
                is None
            )

        # Smaller wide synthetic EP8 (H=6144, I=1536, H*I=9.4M) per_tensor decode: T=1..8 -> Push; T=16 (mu=4) -> Pull.
        for t in (1, 2, 4, 8):
            assert (
                select_hopper_fp8_push_policy(
                    HopperMoeWorkload(t, 8, 8, 256, 6144, 1536), scale_mode="per_tensor"
                )
                is not None
            )
        assert (
            select_hopper_fp8_push_policy(
                HopperMoeWorkload(16, 8, 8, 256, 6144, 1536), scale_mode="per_tensor"
            )
            is None
        )

        # Narrow synthetic EP8 per_tensor decode: T=1..32 -> Push.
        for t in (1, 2, 4, 8, 16, 32):
            p_qpt = select_hopper_fp8_push_policy(
                HopperMoeWorkload(t, 8, 8, 256, 3072, 768), scale_mode="per_tensor"
            )
            assert p_qpt is not None and p_qpt.sf_pushers == 0

        # Shared H100/H200 board classifier and balanced-route comm policy selectors.
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.hopper.workload import (
            classify_hopper_board,
            select_fp8_forward_geometry,
        )
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.heuristic_config import (
            select_hopper_fp8_comm_policy,
        )
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_bf16.heuristic_config import (
            select_hopper_bf16_comm_policy,
        )

        assert classify_hopper_board("NVIDIA H100 80GB HBM3") == "h100"
        assert classify_hopper_board("NVIDIA H200") == "h200"
        assert classify_hopper_board("") == "other"
        # Dynamic max_active_clusters scales wave-aligned group_hint for non-132-SM GPUs.
        g_114 = select_fp8_forward_geometry(
            HopperMoeWorkload(64, 8, 8, 256, 3072, 768),
            generate_c=False,
            deterministic=False,
            scale_mode="blockwise",
            max_active_clusters=57,
        )
        assert g_114.group_hint is not None and g_114.group_hint <= 57
        # H200 dense balanced inference selects rank_dedup="both" + reuse_dispatch_warps.
        cp_h200 = select_hopper_fp8_comm_policy(
            HopperMoeWorkload(16384, 4, 8, 256, 4096, 2048),
            scale_mode="blockwise",
            device_name="NVIDIA H200",
            gate_up_clamp=10.0,
        )
        assert cp_h200.rank_dedup == "both"
        assert cp_h200.token_back_mode == "reuse_dispatch_warps"
        # H100 per_tensor dispatch window selects rank_dedup="dispatch".
        cp_h100 = select_hopper_fp8_comm_policy(
            HopperMoeWorkload(2560, 16, 8, 128, 2048, 512),
            scale_mode="per_tensor",
            device_name="NVIDIA H100 80GB HBM3",
        )
        assert cp_h100.rank_dedup == "dispatch"
        # BF16 H100 stripe rule selects dispatch + stripe=1.
        bf_h100 = select_hopper_bf16_comm_policy(
            HopperMoeWorkload(2048, 4, 8, 128, 1536, 768),
            device_name="NVIDIA H100 80GB HBM3",
            inference_dispatch_stripe_rows=1,
        )
        assert bf_h100.rank_dedup == "dispatch"
        assert bf_h100.rank_source_stripe_rows == 1

        # Training / deterministic / single-rank stay Pull.
        w_small = HopperMoeWorkload(8, 8, 8, 256, 6144, 1536)
        assert select_hopper_fp8_push_policy(w_small, generate_c=True) is None
        assert select_hopper_fp8_push_policy(w_small, deterministic=True) is None
        assert (
            select_hopper_fp8_push_policy(HopperMoeWorkload(8, 8, 1, 256, 6144, 1536))
            is None
        )
        with pytest.raises(ValueError, match="inference-only"):
            validate_hopper_dispatch_mode("push", generate_c=True, deterministic=False)

        # BF16 decode: narrow T<=4 Push, wide T=1 Push / T>=2 Pull.
        assert (
            select_hopper_bf16_push_policy(HopperMoeWorkload(4, 8, 8, 256, 3072, 768))
            is not None
        )
        assert (
            select_hopper_bf16_push_policy(HopperMoeWorkload(1, 8, 8, 256, 6144, 1536))
            is not None
        )
        assert (
            select_hopper_bf16_push_policy(HopperMoeWorkload(2, 8, 8, 256, 6144, 1536))
            is None
        )

        # Wave-aligned group hint aligns multi-wave FC1 work to fc1_m.
        gh = wave_aligned_swapab_group_hint(
            max_active_clusters=128,
            intermediate_gateup=4096,
            tile_m=256,
            token_tile=8,
            cluster_m=1,
            experts_per_rank=32,
            mean_tokens_per_expert=1.0,
            routed_tokens_per_rank=32,
        )
        assert gh > 0 and gh % 16 == 0

    def test_shim_config_selects_push_intranode_and_keeps_internode_pull(
        self, monkeypatch
    ):
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_fp8 import (
            resolve_hopper_fp8_mega_moe_config,
        )

        monkeypatch.delenv("FLASHINFER_MOE_EP_DISPATCH_MODE", raising=False)
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")

        # Intranode EP8 decode -> Push
        cfg_push = resolve_hopper_fp8_mega_moe_config(
            256, 8, 8, 3072, 768, 0, 8, fp8_scale_mode="blockwise"
        )
        assert cfg_push.dispatch_mode == "push"
        assert cfg_push.swap_ab is True
        assert cfg_push.mma_tiler_mnk == (256, 8, 128)
        assert cfg_push.cluster_shape_mnk == (1, 1, 1)

        # Env override forces Pull
        monkeypatch.setenv("FLASHINFER_MOE_EP_DISPATCH_MODE", "pull")
        cfg_pull = resolve_hopper_fp8_mega_moe_config(
            256, 8, 8, 3072, 768, 0, 8, fp8_scale_mode="blockwise"
        )
        assert cfg_pull.dispatch_mode == "pull"
        monkeypatch.delenv("FLASHINFER_MOE_EP_DISPATCH_MODE", raising=False)

        # Internode EP16 (GIN) ALWAYS stays Pull even at T=8
        cfg_gin = resolve_hopper_fp8_mega_moe_config(
            256,
            8,
            8,
            3072,
            768,
            0,
            16,
            fp8_scale_mode="blockwise",
            ranks_per_node=8,
            enable_nccl_gin=True,
        )
        assert cfg_gin.dispatch_mode == "pull"
        assert cfg_gin.enable_nccl_gin is True

        # Training ALWAYS stays Pull
        cfg_train = resolve_hopper_fp8_mega_moe_config(
            256, 8, 8, 3072, 768, 0, 8, fp8_scale_mode="blockwise", generate_c=True
        )
        assert cfg_train.dispatch_mode == "pull"

    def test_hopper_fp4_push_policy_and_shim_resolution(self, monkeypatch):
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.hopper.workload import (
            HopperMoeWorkload,
            select_hopper_fp4_push_policy,
        )
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_mxfp4 import (
            _resolve_hopper_mxfp4_mega_moe_config,
        )
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_nvfp4 import (
            _resolve_hopper_nvfp4_mega_moe_config,
        )

        monkeypatch.delenv("FLASHINFER_MOE_EP_DISPATCH_MODE", raising=False)
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")

        # K=128 non-256-aligned I synthetic shape: T<=2 Push, T>=4 Pull on both EP4 & EP8.
        for ep in (4, 8):
            for t in (1, 2):
                p = select_hopper_fp4_push_policy(
                    HopperMoeWorkload(t, 8, ep, 256, 2048, 384), weight_format="nvfp4"
                )
                assert p is not None and p.mma_tiler_mnk == (256, 8, 128)
                assert p.sm_reserve == "resident"
            assert (
                select_hopper_fp4_push_policy(
                    HopperMoeWorkload(4, 8, ep, 256, 2048, 384), weight_format="nvfp4"
                )
                is None
            )

        # K=256 synthetic shape (e_local<=16 @ EP8 -> T<=64; e_local=32 @ EP4 -> T<=8).
        for t in (1, 8, 32, 64):
            p = select_hopper_fp4_push_policy(
                HopperMoeWorkload(t, 8, 8, 128, 3072, 1024), weight_format="mxfp4"
            )
            assert p is not None and p.mma_tiler_mnk[2] == 256
        assert (
            select_hopper_fp4_push_policy(
                HopperMoeWorkload(8, 8, 4, 128, 3072, 1024), weight_format="mxfp4"
            )
            is not None
        )
        assert (
            select_hopper_fp4_push_policy(
                HopperMoeWorkload(16, 8, 4, 128, 3072, 1024), weight_format="mxfp4"
            )
            is None
        )

        # K=256 large weight synthetic shape (H*I >= 20M): H100 uses Push only at T=1; T>=2 and H200 stay Pull.
        assert (
            select_hopper_fp4_push_policy(
                HopperMoeWorkload(1, 6, 8, 256, 6144, 3584),
                weight_format="nvfp4",
                device_name="NVIDIA H100 80GB HBM3",
            )
            is not None
        )
        assert (
            select_hopper_fp4_push_policy(
                HopperMoeWorkload(2, 6, 8, 256, 6144, 3584),
                weight_format="nvfp4",
                device_name="NVIDIA H100 80GB HBM3",
            )
            is None
        )
        assert (
            select_hopper_fp4_push_policy(
                HopperMoeWorkload(1, 6, 8, 256, 6144, 3584),
                weight_format="nvfp4",
                device_name="NVIDIA H200",
            )
            is None
        )
        # e_local > 32 wide shape (H > 4096, H*I < 20M): H100 keeps T<=4, H200 keeps T<=1.
        assert (
            select_hopper_fp4_push_policy(
                HopperMoeWorkload(2, 8, 4, 256, 6144, 2048),
                weight_format="mxfp4",
                device_name="NVIDIA H100 80GB HBM3",
            )
            is not None
        )
        assert (
            select_hopper_fp4_push_policy(
                HopperMoeWorkload(2, 8, 4, 256, 6144, 2048),
                weight_format="mxfp4",
                device_name="NVIDIA H200",
            )
            is None
        )

        # Shim resolution: MXFP4 & NVFP4 auto-select Push in decode, Pull when forced or single-rank.
        import flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_tuner as mxfp4_tuner

        monkeypatch.setattr(
            mxfp4_tuner,
            "_current_hopper_device_identity",
            lambda: ("NVIDIA H200", (9, 0), 132),
        )
        cfg_mx = _resolve_hopper_mxfp4_mega_moe_config(
            128, 8, 8, 3072, 1024, 0, 8, gate_up_clamp=10.0
        )
        assert cfg_mx.dispatch_mode == "push"
        assert cfg_mx.mma_tiler_mnk == (256, 8, 256)

        cfg_nv = _resolve_hopper_nvfp4_mega_moe_config(
            128, 8, 8, 3072, 1024, 0, 8, gate_up_clamp=10.0
        )
        assert cfg_nv.dispatch_mode == "push"
        assert cfg_nv.mma_tiler_mnk == (256, 8, 256)
        assert cfg_nv.nvfp4_fc1_k256_overlap is True

        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_int4 import (
            _resolve_hopper_int4_mega_moe_config,
        )

        cfg_i4 = _resolve_hopper_int4_mega_moe_config(
            128, 8, 8, 3072, 1024, 0, 8, gate_up_clamp=10.0
        )
        assert cfg_i4.dispatch_mode == "push"
        assert cfg_i4.mma_tiler_mnk == (256, 8, 256)
        cfg_i4_pull = _resolve_hopper_int4_mega_moe_config(
            128, 8, 8, 3072, 1024, 0, 8, gate_up_clamp=10.0, dispatch_mode="pull"
        )
        assert cfg_i4_pull.dispatch_mode == "pull"
        # INT4 e_local=32 on H200: T<=4 Push for narrow (H<=4096), T=8 Pull; EP4 keeps T<=1.
        assert (
            select_hopper_fp4_push_policy(
                HopperMoeWorkload(4, 8, 8, 256, 3072, 1024),
                weight_format="int4",
                device_name="NVIDIA H200",
            )
            is not None
        )
        assert (
            select_hopper_fp4_push_policy(
                HopperMoeWorkload(8, 8, 8, 256, 3072, 1024),
                weight_format="int4",
                device_name="NVIDIA H200",
            )
            is None
        )
        assert (
            select_hopper_fp4_push_policy(
                HopperMoeWorkload(2, 8, 4, 128, 4096, 1536),
                weight_format="int4",
                device_name="NVIDIA H200",
            )
            is None
        )

        # FP8 heuristic_config forwards max_active_clusters for inference grouping.
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.heuristic_config import (
            resolve_hopper_fp8_config,
        )

        fp8_args = dict(
            hidden=6144,
            intermediate=4096,
            world_size=8,
            num_total_experts=512,
            num_topk=8,
        )
        for clusters, expected_group in ((57, 56), (66, 64), (72, 72)):
            sel = resolve_hopper_fp8_config(
                "blockwise", 32, max_active_clusters=clusters, **fp8_args
            )
            assert sel.config.group_hint == expected_group
        sel_train = resolve_hopper_fp8_config(
            "blockwise",
            32,
            generate_c=True,
            deterministic=True,
            max_active_clusters=57,
            **fp8_args,
        )
        assert sel_train.config.group_hint == 264

        monkeypatch.setenv("FLASHINFER_MOE_EP_DISPATCH_MODE", "pull")
        cfg_nv_pull = _resolve_hopper_nvfp4_mega_moe_config(
            128, 8, 8, 3072, 1024, 0, 8, gate_up_clamp=10.0
        )
        assert cfg_nv_pull.dispatch_mode == "pull"
        monkeypatch.delenv("FLASHINFER_MOE_EP_DISPATCH_MODE", raising=False)

        cfg_ep1 = _resolve_hopper_nvfp4_mega_moe_config(
            128, 8, 8, 3072, 1024, 0, 1, gate_up_clamp=10.0
        )
        assert cfg_ep1.dispatch_mode == "pull"

        # split_reduce_tail=True (output_addend path) is Pull-only: auto falls back
        # to Pull and explicit dispatch_mode="push" raises ValueError.
        cfg_mx_split = _resolve_hopper_mxfp4_mega_moe_config(
            128, 8, 8, 3072, 1024, 0, 8, gate_up_clamp=10.0, split_reduce_tail=True
        )
        assert cfg_mx_split.dispatch_mode == "pull"
        assert cfg_mx_split.split_reduce_tail is True
        with pytest.raises(ValueError, match="split_reduce_tail"):
            _resolve_hopper_mxfp4_mega_moe_config(
                128,
                8,
                8,
                3072,
                1024,
                0,
                8,
                gate_up_clamp=10.0,
                dispatch_mode="push",
                split_reduce_tail=True,
            )

    def test_stream_max_active_clusters(self, monkeypatch):
        from types import SimpleNamespace

        import cutlass.utils as cutlass_utils
        import torch

        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe import comm
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.comm import (
            get_stream_max_active_clusters,
        )

        seen = []

        class _StreamAwareHw:
            def __init__(self, device_id: int = 0):
                self.device_id = device_id

            def get_max_active_clusters(self, cluster_size: int, stream=None) -> int:
                seen.append((self.device_id, cluster_size, stream))
                return 96 // cluster_size if stream is not None else 132 // cluster_size

        # Never pass synthetic stream handles (0x1234 / 0x5678) into the real
        # CUDA driver's cuStreamGetGreenCtx on GPU runners (dereferences handle).
        monkeypatch.setattr(comm, "_STREAM_MAX_CLUSTERS_CACHE", {})
        monkeypatch.setattr(
            comm,
            "_stream_green_ctx_cache_key",
            lambda ptr: (0, 0) if ptr == 0 else None,
        )
        monkeypatch.setattr(cutlass_utils, "HardwareInfo", _StreamAwareHw)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
        monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda dev: 0x1234)
        assert get_stream_max_active_clusters(2) == 48
        assert seen[-1][0] == 2 and seen[-1][1] == 2 and seen[-1][2] is not None

        # Zero raw stream handle (default stream) skips stream arg.
        monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda dev: 0)
        assert get_stream_max_active_clusters(1) == 132
        assert seen[-1][2] is None

        # Legacy 0-arg / 1-arg HardwareInfo doubles still work via TypeError fallback.
        monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda dev: 0x5678)
        monkeypatch.setattr(
            cutlass_utils,
            "HardwareInfo",
            lambda: SimpleNamespace(get_max_active_clusters=lambda cs: 64 // cs),
        )
        assert get_stream_max_active_clusters(2) == 32

        for green_key in ((0xCAFE, 7), (0xCAFE, -1)):
            monkeypatch.setattr(
                comm, "_stream_green_ctx_cache_key", lambda _: green_key
            )
            with pytest.raises(RuntimeError, match="stream-aware"):
                get_stream_max_active_clusters(2)

    def test_cluster_scale_forwarding_and_validation(self, monkeypatch):
        import flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_tuner as mxfp4_tuner
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_bf16 import (
            MegaMoEHopperBf16Config,
        )
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_fp8 import (
            resolve_hopper_fp8_mega_moe_config,
        )
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_int4 import (
            _resolve_hopper_int4_mega_moe_config,
        )
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_mxfp4 import (
            _resolve_hopper_mxfp4_mega_moe_config,
        )
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_nvfp4 import (
            _resolve_hopper_nvfp4_mega_moe_config,
        )

        monkeypatch.setattr(
            mxfp4_tuner,
            "_current_hopper_device_identity",
            lambda: ("NVIDIA H200", (9, 0), 132),
        )

        # cluster_scale forwarding + validation across all Hopper precisions.
        cfg_fp8 = resolve_hopper_fp8_mega_moe_config(
            128, 8, 8, 3072, 1024, 0, 8, fp8_scale_mode="blockwise", cluster_scale=0.5
        )
        assert cfg_fp8.cluster_scale == pytest.approx(0.5)
        assert cfg_fp8.dispatch_mode == "push"

        cfg_mx = _resolve_hopper_mxfp4_mega_moe_config(
            128, 8, 8, 3072, 1024, 0, 8, gate_up_clamp=10.0, cluster_scale=0.5
        )
        assert cfg_mx.cluster_scale == pytest.approx(0.5)
        cfg_mx_pull = _resolve_hopper_mxfp4_mega_moe_config(
            128,
            8,
            8,
            3072,
            1024,
            0,
            8,
            gate_up_clamp=10.0,
            dispatch_mode="pull",
            cluster_scale=0.5,
        )
        assert cfg_mx_pull.cluster_scale == pytest.approx(0.5)
        assert cfg_mx_pull.dispatch_mode == "pull"

        cfg_nv = _resolve_hopper_nvfp4_mega_moe_config(
            128, 8, 8, 3072, 1024, 0, 8, gate_up_clamp=10.0, cluster_scale=0.5
        )
        assert cfg_nv.cluster_scale == pytest.approx(0.5)

        cfg_int4 = _resolve_hopper_int4_mega_moe_config(
            128, 8, 8, 3072, 1024, 0, 8, cluster_scale=0.5
        )
        assert cfg_int4.cluster_scale == pytest.approx(0.5)

        for bad in (0.0, -0.25, 1.25):
            with pytest.raises(ValueError, match="cluster_scale"):
                resolve_hopper_fp8_mega_moe_config(
                    128, 8, 8, 3072, 1024, 0, 8, cluster_scale=bad
                )
            with pytest.raises(ValueError, match="cluster_scale"):
                MegaMoEHopperBf16Config(
                    rank=0,
                    world_size=8,
                    num_tokens_per_rank=8,
                    num_topk=8,
                    num_total_experts=128,
                    hidden=3072,
                    intermediate=1024,
                    cluster_scale=bad,
                )
            with pytest.raises(ValueError, match="cluster_scale"):
                _resolve_hopper_mxfp4_mega_moe_config(
                    128, 8, 8, 3072, 1024, 0, 8, gate_up_clamp=10.0, cluster_scale=bad
                )
            with pytest.raises(ValueError, match="cluster_scale"):
                _resolve_hopper_nvfp4_mega_moe_config(
                    128, 8, 8, 3072, 1024, 0, 8, gate_up_clamp=10.0, cluster_scale=bad
                )
            with pytest.raises(ValueError, match="cluster_scale"):
                _resolve_hopper_int4_mega_moe_config(
                    128, 8, 8, 3072, 1024, 0, 8, cluster_scale=bad
                )

    def test_push_policy_respects_constructor_caps_and_partial_direct_output(
        self, monkeypatch
    ):
        from types import SimpleNamespace

        import torch

        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.hopper.workload import (
            HopperMoeWorkload,
            select_hopper_bf16_push_policy,
            select_hopper_fp4_push_policy,
            select_hopper_fp8_push_policy,
        )
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_bf16 import (
            MegaMoEHopperBf16Config,
            MegaMoEHopperBf16Frontend,
            MegaMoEHopperBf16Inputs,
        )
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_fp8 import (
            MegaMoEHopperFp8Config,
            MegaMoEHopperFp8Frontend,
            MegaMoEHopperFp8Inputs,
            resolve_hopper_fp8_mega_moe_config,
        )

        # 1. Auto Push policy must reject experts_per_rank > 256 and world_size > 64.
        over_e = HopperMoeWorkload(8, 8, 2, 1024, 256, 256)
        assert over_e.experts_per_rank == 512
        assert select_hopper_fp8_push_policy(over_e, scale_mode="blockwise") is None
        assert select_hopper_fp8_push_policy(over_e, scale_mode="per_tensor") is None
        assert (
            select_hopper_bf16_push_policy(HopperMoeWorkload(1, 8, 2, 1024, 256, 256))
            is None
        )
        for fmt in ("mxfp4", "nvfp4", "int4"):
            assert (
                select_hopper_fp4_push_policy(
                    HopperMoeWorkload(1, 8, 2, 1024, 256, 256), weight_format=fmt
                )
                is None
            )

        over_ws = HopperMoeWorkload(1, 4, 128, 256, 256, 256)
        assert select_hopper_fp8_push_policy(over_ws, scale_mode="blockwise") is None
        assert select_hopper_bf16_push_policy(over_ws) is None
        assert select_hopper_fp4_push_policy(over_ws, weight_format="mxfp4") is None

        # Boundary E_per_rank == 256 remains eligible for Push.
        at_256 = HopperMoeWorkload(4, 8, 2, 512, 256, 256)
        assert at_256.experts_per_rank == 256
        assert select_hopper_fp8_push_policy(at_256, scale_mode="blockwise") is not None
        assert (
            select_hopper_bf16_push_policy(HopperMoeWorkload(1, 8, 2, 512, 256, 256))
            is not None
        )

        # End-to-end FP8 config resolution keeps Pull instead of raising later.
        cfg_pull = resolve_hopper_fp8_mega_moe_config(
            1024, 8, 8, 256, 256, 0, 2, fp8_scale_mode="blockwise"
        )
        assert cfg_pull.dispatch_mode == "pull"

        # 2. Partial-batch direct_output validation for FP8 and BF16 frontends.
        class _FakeCudaTensor:
            def __init__(
                self, shape, dtype, *, contiguous=True, ptr=0x1000, strides=None
            ):
                self.shape = tuple(shape)
                self.ndim = len(self.shape)
                self.dtype = dtype
                self.is_cuda = True
                self.device = SimpleNamespace(index=0)
                self._contiguous = contiguous
                self._ptr = ptr
                self._strides = strides

            def is_contiguous(self):
                return self._contiguous

            def data_ptr(self):
                return self._ptr

            def numel(self):
                n = 1
                for d in self.shape:
                    n *= d
                return n

            def stride(self, dim=None):
                if self._strides is not None:
                    s = self._strides
                else:
                    s = []
                    acc = 1
                    for d in reversed(self.shape):
                        s.append(acc)
                        acc *= d
                    s.reverse()
                    s = tuple(s)
                return s[dim] if dim is not None else s

        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            "flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_fp8.torch.Tensor",
            _FakeCudaTensor,
            raising=False,
        )

        # Verify FP8 _validate_inputs accepts (16, H) output_activation for buf_tokens=128.
        cfg_fp8 = MegaMoEHopperFp8Config(
            rank=0,
            world_size=4,
            num_tokens_per_rank=128,
            num_topk=4,
            num_total_experts=16,
            hidden=256,
            intermediate=256,
            fp8_scale_mode="blockwise",
            swap_ab=True,
            mma_tiler_mnk=(256, 32, 128),
        )
        fe_fp8 = MegaMoEHopperFp8Frontend(cfg_fp8)
        e_loc = cfg_fp8.num_experts_per_rank
        fp8_base = dict(
            activation=_FakeCudaTensor((128, 256), torch.float8_e4m3fn),
            activation_sf=_FakeCudaTensor((128, 4), torch.float32),
            topk_idx=_FakeCudaTensor((128, 4), torch.int64),
            topk_weights=_FakeCudaTensor((128, 4), torch.float32),
            fc1_weight=_FakeCudaTensor(
                (e_loc, 256, 512), torch.float8_e4m3fn, strides=(256 * 512, 1, 256)
            ),
            fc1_weight_sf=_FakeCudaTensor((e_loc, 4, 2), torch.float32),
            fc1_activation_dequant_scale=_FakeCudaTensor((1,), torch.float32),
            fc1_weight_dequant_scale=_FakeCudaTensor((e_loc,), torch.float32),
            fc2_weight=_FakeCudaTensor(
                (e_loc, 256, 256), torch.float8_e4m3fn, strides=(256 * 256, 1, 256)
            ),
            fc2_weight_sf=_FakeCudaTensor((e_loc, 2, 2), torch.float32),
            fc2_activation_dequant_scale=_FakeCudaTensor((1,), torch.float32),
            fc2_weight_dequant_scale=_FakeCudaTensor((e_loc,), torch.float32),
        )
        # Valid partial output (16 < 128) succeeds:
        fe_fp8._validate_inputs(
            MegaMoEHopperFp8Inputs(
                **fp8_base,
                output_activation=_FakeCudaTensor((16, 256), torch.bfloat16),
            ),
            num_tokens=128,
        )
        # Oversized output (129 > 128) still fails:
        with pytest.raises(ValueError, match="output_activation"):
            fe_fp8._validate_inputs(
                MegaMoEHopperFp8Inputs(
                    **fp8_base,
                    output_activation=_FakeCudaTensor((129, 256), torch.bfloat16),
                ),
                num_tokens=128,
            )

        # Verify BF16 _validate_inputs accepts (16, H) output_activation for buf_tokens=128.
        cfg_bf16 = MegaMoEHopperBf16Config(
            rank=0,
            world_size=4,
            num_tokens_per_rank=128,
            num_topk=4,
            num_total_experts=16,
            hidden=256,
            intermediate=256,
            swap_ab=True,
            mma_tiler_mnk=(256, 32, 64),
        )
        fe_bf16 = MegaMoEHopperBf16Frontend(cfg_bf16)
        bf16_base = dict(
            activation=_FakeCudaTensor((128, 256), torch.bfloat16),
            topk_idx=_FakeCudaTensor((128, 4), torch.int64),
            topk_weights=_FakeCudaTensor((128, 4), torch.float32),
            fc1_weight=_FakeCudaTensor(
                (e_loc, 256, 512), torch.bfloat16, strides=(256 * 512, 1, 256)
            ),
            fc2_weight=_FakeCudaTensor(
                (e_loc, 256, 256), torch.bfloat16, strides=(256 * 256, 1, 256)
            ),
        )
        fe_bf16._validate_inputs(
            MegaMoEHopperBf16Inputs(
                **bf16_base,
                output_activation=_FakeCudaTensor((16, 256), torch.bfloat16),
            ),
            num_tokens=128,
        )
        with pytest.raises(ValueError, match="output_activation"):
            fe_bf16._validate_inputs(
                MegaMoEHopperBf16Inputs(
                    **bf16_base,
                    output_activation=_FakeCudaTensor((129, 256), torch.bfloat16),
                ),
                num_tokens=128,
            )

    def test_nvfp4_schedule_switch_preserves_stream_compile_key(self, monkeypatch):
        from types import SimpleNamespace

        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe import hopper_nvfp4
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_nvfp4 import (
            MegaMoEHopperNvfp4Config,
            MegaMoEHopperNvfp4Frontend,
        )

        cfg = MegaMoEHopperNvfp4Config(
            rank=0,
            world_size=4,
            num_tokens_per_rank=32,
            num_topk=4,
            num_total_experts=16,
            hidden=512,
            intermediate=256,
            swap_ab=True,
            mma_tiler_mnk=(256, 32, 256),
            cluster_shape_mnk=(1, 1, 1),
            nvfp4_fc1_k256_overlap=None,
        )
        fe = MegaMoEHopperNvfp4Frontend(cfg)
        fe._nvfp4_device_identity = ("NVIDIA H100", (9, 0), 132)
        monkeypatch.setattr(
            hopper_nvfp4,
            "resolve_nvfp4_fc1_overlap",
            lambda *, num_tokens, override, **_kw: num_tokens >= 32,
        )

        # Simulate eager warmup of both schedules at stream_max_active_clusters=132.
        mega_false = SimpleNamespace(tag="false")
        mega_true = SimpleNamespace(tag="true")
        fe._nvfp4_fc1_k256_overlap = False
        key_false = (*fe._mega_compile_key(), ("stream_max_active_clusters", 132))
        fe._after_compile(mega_false, key_false)

        fe._nvfp4_fc1_k256_overlap = True
        key_true = (*fe._mega_compile_key(), ("stream_max_active_clusters", 132))
        fe._after_compile(mega_true, key_true)

        # Switching schedule back to False preserves the full stream-aware key
        # so _ensure_mega_compiled hits self._mega_key == key without recompiling.
        fake_inputs = SimpleNamespace(activation=SimpleNamespace(shape=(32, 512)))
        fe._select_nvfp4_fc1_schedule(fake_inputs, num_tokens=16, selection_tokens=16)
        assert fe._nvfp4_fc1_k256_overlap is False
        assert fe._mega is mega_false
        assert fe._mega_key == key_false
        assert fe._mega_key_matches_config() is True

        # Switching to a different SM partition (96 SMs) misses _prepare_compile
        # instead of returning the stale 132-SM schedule entry.
        key_false_96 = (*fe._mega_compile_key(), ("stream_max_active_clusters", 96))
        assert fe._prepare_compile(key_false_96) is None
        assert fe._prepare_compile(key_false) is mega_false


class TestMxfp4DeferredOutputResolution:
    # Qwen EP8 at capacity 8192: the per-bucket default uses rank-deduplicated
    # dispatch, which cannot keep one FC2 row per route.
    _QWEN_EP8 = dict(
        num_total_experts=512,
        num_max_tokens=8192,
        num_topk=10,
        hidden=2560,
        intermediate=640,
        rank=0,
        world_size=8,
    )

    @pytest.fixture(autouse=True)
    def _sm90_and_isolated_cache(self, tmp_path, monkeypatch):
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            9,
            0,
        ):
            pytest.skip("MXFP4 fused tactic resolution needs SM90")
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "cache.json"))

    @pytest.mark.parametrize("fc1_activation", ["swiglu", "relu2"])
    def test_default_tactic(self, fc1_activation):
        resolve = _pkg()._resolve_hopper_mxfp4_mega_moe_config
        reduced = resolve(**self._QWEN_EP8, fc1_activation=fc1_activation)
        assert reduced.dedup_dispatch
        deferred = resolve(
            **self._QWEN_EP8, fc1_activation=fc1_activation, defer_topk_reduce=True
        )
        assert deferred.defer_topk_reduce and not deferred.dedup_dispatch
        assert (
            dataclasses.replace(deferred, dedup_dispatch=True, defer_topk_reduce=False)
            == reduced
        )

    def test_cached_tactic(self, monkeypatch):
        pkg = _pkg()
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe import (
            hopper_mxfp4,
            mxfp4_optimization,
            mxfp4_tuner,
        )

        shape = {k: v for k, v in self._QWEN_EP8.items() if k != "rank"}
        tactic = pkg.resolve_hopper_mxfp4_knobs(None, **shape)
        assert tactic["dedup_dispatch"]
        assert pkg.record_knobs(
            tactic,
            dtype=hopper_mxfp4._MXFP4_TUNING_DTYPE_ID,
            fp8_scale_mode="mxfp4_hybrid",
            world_size=shape["world_size"],
            hidden=shape["hidden"],
            intermediate=shape["intermediate"],
            num_experts=shape["num_total_experts"],
            topk=shape["num_topk"],
            max_tokens=shape["num_max_tokens"],
            routing_profile=hopper_mxfp4.SM90_ROUTING_PROFILE_BLOCK_PERMUTATION,
            tuning_provenance_sha256=mxfp4_tuner.hopper_mxfp4_cache_provenance_sha256(
                routing_profile=hopper_mxfp4.SM90_ROUTING_PROFILE_BLOCK_PERMUTATION,
                fc2_act_scale_k=64,
            ),
        )

        def _no_default(*args, **kwargs):
            raise AssertionError("the cached tactic must be used")

        monkeypatch.setattr(
            mxfp4_optimization, "hopper_mxfp4_fused_default_tactic", _no_default
        )
        assert pkg.resolve_hopper_mxfp4_knobs(None, **shape) == tactic
        deferred = pkg.resolve_hopper_mxfp4_knobs(None, **shape, defer_topk_reduce=True)
        assert deferred == {**tactic, "dedup_dispatch": False}
        config = pkg._resolve_hopper_mxfp4_mega_moe_config(
            **self._QWEN_EP8, defer_topk_reduce=True
        )
        assert not config.dedup_dispatch
