"""Host-side tests for the SM90 pull BF16 tuner / knob-cache / autotune stack.

No kernel compile or GPU launch: knob taxonomy, validity, heuristic-table
parity, cache round-trips (including isolation from the FP8 and SM100 keys
sharing the same JSON file), and the shim/backend knob wiring contracts.
"""

from __future__ import annotations

import dataclasses
import json
import warnings

import pytest


def _pkg():
    from flashinfer.moe_ep.shims.sm90 import (
        cutedsl_megamoe as pull_style_cutedsl_megakernel,
    )

    return pull_style_cutedsl_megakernel


class TestDefaultKnobs:
    @pytest.mark.parametrize("tokens", [8, 100, 2048, 32768, 10**6])
    def test_matches_heuristic_table(self, tokens):
        pkg = _pkg()
        pkg.bootstrap_paths()
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_bf16.heuristic_config import (
            select_heuristic_config,
        )

        knobs = pkg.bf16_default_knobs(tokens)
        sel = select_heuristic_config(tokens)
        assert knobs["swap_ab"] == sel.config.swap_ab
        assert knobs["pingpong"] == sel.config.pingpong
        assert knobs["mma_tiler_mnk"] == tuple(sel.config.mma_tiler_mnk)
        assert knobs["cluster_shape_mnk"] == tuple(sel.config.cluster_shape_mnk)
        assert knobs["token_back_mode"] == sel.config.token_back_mode
        assert knobs["group_hint"] == sel.config.group_hint
        assert knobs["tail_split_pairs"] == sel.config.tail_split_pairs
        # BF16 has no accumulation-mode axis.
        assert "fp8_accum_mode" not in knobs
        assert pkg.bf16_is_valid(knobs)


class TestIsValid:
    def test_geometry_rules(self):
        pkg = _pkg()
        ok = dict(swap_ab=False, pingpong=False, mma_tiler_mnk=(64, 128, 64))
        assert pkg.bf16_is_valid(ok)
        assert pkg.bf16_is_valid({**ok, "mma_tiler_mnk": (64, 256, 64)})
        # native tile must be M=64, N in (128, 256).
        assert not pkg.bf16_is_valid({**ok, "mma_tiler_mnk": (128, 128, 64)})
        assert not pkg.bf16_is_valid({**ok, "mma_tiler_mnk": (64, 64, 64)})
        # swap-AB: M in (128, 256), N in (8, 16, 32, 64, 128).
        for n in (8, 16, 32, 64, 128):
            assert pkg.bf16_is_valid(dict(swap_ab=True, mma_tiler_mnk=(128, n, 64)))
            assert pkg.bf16_is_valid(dict(swap_ab=True, mma_tiler_mnk=(256, n, 64)))
        assert not pkg.bf16_is_valid(dict(swap_ab=True, mma_tiler_mnk=(128, 256, 64)))
        assert not pkg.bf16_is_valid(dict(swap_ab=True, mma_tiler_mnk=(64, 128, 64)))
        # tile K: any positive multiple of 64 (two-byte operands).
        assert pkg.bf16_is_valid({**ok, "mma_tiler_mnk": (64, 128, 128)})
        assert not pkg.bf16_is_valid({**ok, "mma_tiler_mnk": (64, 128, 96)})
        assert not pkg.bf16_is_valid({**ok, "mma_tiler_mnk": (64, 128, 32)})
        # ping-pong tile coupling.
        assert not pkg.bf16_is_valid(
            dict(swap_ab=False, pingpong=True, mma_tiler_mnk=(64, 256, 64))
        )
        assert pkg.bf16_is_valid(
            dict(swap_ab=False, pingpong=True, mma_tiler_mnk=(64, 128, 64))
        )
        assert not pkg.bf16_is_valid(
            dict(swap_ab=True, pingpong=True, mma_tiler_mnk=(256, 32, 64))
        )
        assert pkg.bf16_is_valid(
            dict(swap_ab=True, pingpong=True, mma_tiler_mnk=(128, 32, 64))
        )
        # cluster domain.
        assert not pkg.bf16_is_valid({**ok, "cluster_shape_mnk": (4, 1, 1)})
        assert not pkg.bf16_is_valid({**ok, "cluster_shape_mnk": (1, 1, 2)})
        assert pkg.bf16_is_valid({**ok, "cluster_shape_mnk": (2, 2, 1)})
        # tail-split pair tasks need exactly two CTAs along the tokens and
        # one along the weights: non-swap cga (2, 1, 1), swap-AB cga (1, 2, 1).
        assert pkg.bf16_is_valid(
            {**ok, "cluster_shape_mnk": (2, 1, 1), "tail_split_pairs": True}
        )
        assert not pkg.bf16_is_valid(
            {**ok, "cluster_shape_mnk": (1, 2, 1), "tail_split_pairs": True}
        )
        assert not pkg.bf16_is_valid(
            {**ok, "cluster_shape_mnk": (2, 2, 1), "tail_split_pairs": True}
        )
        swap = dict(swap_ab=True, pingpong=True, mma_tiler_mnk=(128, 128, 64))
        assert pkg.bf16_is_valid(
            {**swap, "cluster_shape_mnk": (1, 2, 1), "tail_split_pairs": True}
        )
        assert not pkg.bf16_is_valid(
            {**swap, "cluster_shape_mnk": (2, 1, 1), "tail_split_pairs": True}
        )
        # ikr requires apply_topk_in_fc1.
        assert not pkg.bf16_is_valid(
            {**ok, "in_kernel_fc2_reduce": True}, apply_topk_in_fc1=False
        )

    def test_iter_candidates_all_valid(self):
        pkg = _pkg()
        seen = 0
        for knobs in pkg.bf16_iter_candidates():
            assert pkg.bf16_is_valid(knobs)
            seen += 1
            if seen >= 500:
                break
        assert seen > 0

    def test_autotune_candidates(self):
        pkg = _pkg()
        cands = pkg.hopper_bf16_candidates(max_tokens=2048)
        # Every distinct table geometry x {epi_warps, reuse_dispatch_warps}.
        assert len(cands) >= 15
        assert all(pkg.bf16_is_valid(c) for c in cands)
        # heuristic winner leads (ties keep the established default).
        assert cands[0] == pkg.bf16_default_knobs(2048)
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
        return pkg.MegaMoEHopperBf16Config(**base)

    def test_applies_declared_fields(self):
        pkg = _pkg()
        cfg = self._cfg()
        knobs = dict(
            swap_ab=True,
            pingpong=True,
            mma_tiler_mnk=(128, 32, 64),
            cluster_shape_mnk=(1, 2, 1),
            flag_batch=4,
            token_back_mode="reuse_dispatch_warps",
            not_a_field=123,  # silently dropped
        )
        out = pkg.with_knobs(cfg, knobs)
        assert out.swap_ab and out.pingpong
        assert out.mma_tiler_mnk == (128, 32, 64)
        assert out.cluster_shape_mnk == (1, 2, 1)
        assert out.flag_batch == 4
        assert out.resolved_token_back_mode == "reuse_dispatch_warps"
        assert not hasattr(out, "not_a_field")

    def test_none_is_identity_and_invalid_raises(self):
        pkg = _pkg()
        cfg = self._cfg()
        assert pkg.with_knobs(cfg, None) is cfg
        with pytest.raises(ValueError):
            pkg.with_knobs(cfg, dict(swap_ab=True, mma_tiler_mnk=(64, 128, 64)))


class TestKnobCache:
    _KEY = dict(
        world_size=4,
        hidden=7168,
        intermediate=3072,
        num_experts=384,
        topk=6,
    )

    def test_record_lookup_roundtrip_and_bucketing(self, tmp_path, monkeypatch):
        pkg = _pkg()
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "cache.json"))
        knobs = pkg.bf16_default_knobs(2048)
        assert (
            pkg.bf16_record_knobs(
                knobs, **self._KEY, max_tokens=2048, device="test-gpu"
            )
            is not None
        )
        # Exact bucket.
        got = pkg.bf16_lookup_knobs(**self._KEY, max_tokens=2048, device="test-gpu")
        assert got == knobs
        # Smaller request rounds UP to the recorded bucket.
        assert (
            pkg.bf16_lookup_knobs(**self._KEY, max_tokens=100, device="test-gpu")
            == knobs
        )
        # Larger request falls back to the largest recorded bucket.
        assert (
            pkg.bf16_lookup_knobs(**self._KEY, max_tokens=8192, device="test-gpu")
            == knobs
        )
        # Key isolation: a different topk / device never matches.
        assert (
            pkg.bf16_lookup_knobs(
                **{**self._KEY, "topk": 8}, max_tokens=2048, device="test-gpu"
            )
            is None
        )
        assert (
            pkg.bf16_lookup_knobs(**self._KEY, max_tokens=2048, device="other-gpu")
            is None
        )

    def test_bf16_and_fp8_entries_never_cross_match(self, tmp_path, monkeypatch):
        pkg = _pkg()
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "cache.json"))
        bf16_knobs = pkg.bf16_default_knobs(2048)
        pkg.bf16_record_knobs(
            bf16_knobs, **self._KEY, max_tokens=2048, device="test-gpu"
        )
        # A bf16 entry of the same geometry is invisible to the FP8 lookup.
        assert (
            pkg.lookup_knobs(
                dtype="fp8_e4m3",
                fp8_scale_mode="per_tensor",
                **self._KEY,
                max_tokens=2048,
                device="test-gpu",
            )
            is None
        )
        # And an FP8 entry of the same geometry does not shadow the bf16 one.
        fp8_knobs = pkg.default_knobs(2048, fp8_scale_mode="per_tensor")
        pkg.record_knobs(
            fp8_knobs,
            dtype="fp8_e4m3",
            fp8_scale_mode="per_tensor",
            **self._KEY,
            max_tokens=2048,
            device="test-gpu",
        )
        assert (
            pkg.bf16_lookup_knobs(**self._KEY, max_tokens=2048, device="test-gpu")
            == bf16_knobs
        )

    def test_resolve_falls_back_to_heuristic(self, tmp_path, monkeypatch):
        pkg = _pkg()
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "cache.json"))
        knobs, source = pkg.bf16_resolve_knobs(**self._KEY, max_tokens=4096)
        assert source == "heuristic"
        # The fallback is the shape-aware heuristic for the cache key.
        assert knobs == pkg.bf16_default_knobs(
            4096,
            world_size=self._KEY["world_size"],
            num_experts=self._KEY["num_experts"],
            num_topk=self._KEY["topk"],
            hidden=self._KEY["hidden"],
            intermediate=self._KEY["intermediate"],
        )

    def test_disabled_cache(self, monkeypatch):
        pkg = _pkg()
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
        assert pkg.knob_cache_path() is None
        assert pkg.bf16_lookup_knobs(**self._KEY, max_tokens=8) is None

    def test_sm100_entries_never_cross_match(self, tmp_path, monkeypatch):
        from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION

        pkg = _pkg()
        path = tmp_path / "cache.json"
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(path))
        # An SM100-shaped entry: same dtype string "bf16" but no
        # fp8_scale_mode field (the SM90 bf16 key carries "none").
        path.write_text(
            json.dumps(
                {
                    "version": KNOB_CACHE_VERSION,
                    "entries": [
                        dict(
                            device="test-gpu",
                            dtype="bf16",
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
        assert (
            pkg.bf16_lookup_knobs(**self._KEY, max_tokens=2048, device="test-gpu")
            is None
        )


class TestShimAndBackendWiring:
    def test_symm_buffer_rejects_knobs_plus_manual_geometry(self):
        pkg = _pkg()
        with pytest.raises(ValueError, match="not both"):
            pkg.get_symm_buffer_for_hopper_bf16_mega_moe(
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

    def test_backend_config_knobs_field(self):
        from flashinfer.moe_ep import Sm90_Bf16_Bf16_Bf16_PullCutedsl_MegaMoeConfig

        cfg = Sm90_Bf16_Bf16_Bf16_PullCutedsl_MegaMoeConfig(
            intermediate_size=1024, top_k=4
        )
        assert cfg.knobs is None
        auto = dataclasses.replace(cfg, knobs="auto")
        assert auto.knobs == "auto"

    def test_backend_rejects_bad_knobs_value_and_geometry_conflict(self):
        from flashinfer.moe_ep import Sm90_Bf16_Bf16_Bf16_PullCutedsl_MegaMoeConfig
        from flashinfer.moe_ep.backends.mega.kernel.sm90.bf16_bf16_bf16_pull_cutedsl.backend import (  # noqa: E501
            Sm90PullBf16MegaKernelBackend,
        )

        base = Sm90_Bf16_Bf16_Bf16_PullCutedsl_MegaMoeConfig(
            intermediate_size=1024, top_k=4
        )
        with pytest.raises(ValueError, match="knobs must be"):
            Sm90PullBf16MegaKernelBackend(dataclasses.replace(base, knobs="Auto"))
        for knobs in ("auto", {"flag_batch": 4}):
            with pytest.raises(ValueError, match="mutually exclusive"):
                Sm90PullBf16MegaKernelBackend(
                    dataclasses.replace(base, knobs=knobs, swap_ab=True)
                )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # knobs="auto" collective warning
            backend = Sm90PullBf16MegaKernelBackend(
                dataclasses.replace(base, knobs="auto")
            )
        assert backend._autotune_pending

    def test_narrow_high_expert_bf16_pull_uses_m256_n8_and_direct_output_supported(self):
        from flashinfer.moe_ep.backends.mega.kernel.sm90.bf16_bf16_bf16_pull_cutedsl.backend import (  # noqa: E501
            Sm90PullBf16MegaKernelBackend,
        )
        from flashinfer.moe_ep.backends.mega.kernel.sm90.fp8_fp8_bf16_pull_cutedsl.backend import (  # noqa: E501
            Sm90PullFp8MegaKernelBackend,
        )
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.hopper.workload import (
            HopperMoeWorkload,
            select_bf16_forward_geometry,
        )
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_launch_cache import (
            _input_tensors,
        )

        # Pure synthetic high-expert-count narrow shape -> (256, 8, 64) on low-density Pull.
        geo = select_bf16_forward_geometry(
            HopperMoeWorkload(8, 8, 8, 512, 2304, 512)
        )
        assert geo.swap_ab is True
        assert geo.mma_tiler_mnk == (256, 8, 64)

        # Wide shape keeps (128, 16, 64).
        geo_wide = select_bf16_forward_geometry(
            HopperMoeWorkload(4, 6, 8, 256, 6144, 2048)
        )
        assert geo_wide.mma_tiler_mnk == (128, 16, 64)

        # Training N8 geometry is scoped to verified deterministic EP8 short FFNs.
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_bf16.heuristic_config import (
            resolve_hopper_bf16_config,
        )

        tr_args = dict(
            num_total_experts=512, num_topk=8, world_size=8, hidden=2304, intermediate=1024
        )
        assert (
            resolve_hopper_bf16_config(
                8, generate_c=True, deterministic=True, **tr_args
            ).config.mma_tiler_mnk
            == (256, 8, 64)
        )
        for override in (
            dict(deterministic=False),
            dict(world_size=4),
            dict(intermediate=1536),
        ):
            kw = {**tr_args, "generate_c": True, "deterministic": True, **override}
            assert resolve_hopper_bf16_config(8, **kw).config.mma_tiler_mnk == (
                128,
                16,
                64,
            )

        # Both FP8 and BF16 Mega backends advertise direct_output support.
        assert Sm90PullFp8MegaKernelBackend.supports_direct_output is True
        assert Sm90PullBf16MegaKernelBackend.supports_direct_output is True

        # Generalized launch-cache key supports 5-slot BF16 inputs.
        class _DummyBf16Inputs:
            activation = object()
            topk_idx = object()
            topk_weights = object()
            fc1_weight = object()
            fc2_weight = object()

        assert len(_input_tensors(_DummyBf16Inputs())) == 5
