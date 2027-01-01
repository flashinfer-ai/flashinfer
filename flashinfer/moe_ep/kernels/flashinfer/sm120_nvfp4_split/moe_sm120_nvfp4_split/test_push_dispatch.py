"""CPU tests for the transport overlay (push dispatch, t=0 FC1 weight
prefetch) and the fused graph-reset plan."""

import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from . import tuned_table
from .heuristic import (
    K1_T0_PREFETCH_DEFAULT_K_TILES,
    PUSH_DISPATCH_MAX_TOKENS,
    MegaMoEHeuristicInput,
    TransportOverlay,
    policy_asdict,
    select_megamoe_config,
    select_transport_overlay,
)
from .runtime import fused_fill
from .token_comm import PushDispatchConfig


def shape(tokens, ep=4, same=3, cross=0, model="dsv41"):
    h, i, k, e = dict(dsv41=(5120, 4608, 6, 384), glm53=(4096, 4096, 8, 288))[model]
    return MegaMoEHeuristicInput(
        tokens_per_rank=tokens, hidden=h, intermediate=i, num_topk=k, num_total_experts=e,
        data_parallel_size=1, tensor_parallel_size=1, expert_parallel_size=ep,
        ep_same_numa_peer_count=same, ep_cross_numa_peer_count=cross, num_sms=110,
        sm_min_partition=8, sm_partition_alignment=8)


def resolve(shp, overlay=None):
    return select_transport_overlay(shp, select_megamoe_config(shp), overlay)


class TransportOverlayTests(unittest.TestCase):
    def test_single_host_decode_defaults(self):
        for tokens in (1, 16, 32, 64):
            for shp in (shape(tokens), shape(tokens, ep=8, same=7)):
                cfg = resolve(shp)
                self.assertTrue(cfg.push_dispatch, (shp.expert_parallel_size, tokens))
                if cfg.k1_ready_queue:
                    self.assertEqual(cfg.k1_t0_prefetch, K1_T0_PREFETCH_DEFAULT_K_TILES)

    def test_defaults_off_above_threshold_and_ep16(self):
        cfg = resolve(shape(PUSH_DISPATCH_MAX_TOKENS * 2))
        self.assertFalse(cfg.push_dispatch)
        self.assertEqual(cfg.k1_t0_prefetch, 0)
        ep16 = resolve(shape(16, ep=16, same=15))
        self.assertEqual((ep16.push_dispatch, ep16.k1_t0_prefetch), (False, 0))
        ep16 = resolve(shape(16, ep=16, same=15), TransportOverlay(push_dispatch=True))
        self.assertEqual((ep16.push_dispatch, ep16.k1_t0_prefetch), (True, 64))
        ep32 = resolve(shape(16, ep=32, same=31), TransportOverlay(push_dispatch=True))
        self.assertEqual((ep32.push_dispatch, ep32.k1_t0_prefetch), (True, 0))

    def test_t0_prefetch_follows_push(self):
        cfg = resolve(shape(16), TransportOverlay(push_dispatch=False))
        self.assertEqual(cfg.k1_t0_prefetch, 0)
        cfg = resolve(shape(16, ep=8, same=7), TransportOverlay(push_dispatch=False))
        self.assertEqual(cfg.k1_t0_prefetch, 0)

    def test_explicit_overrides_win(self):
        cfg = resolve(shape(16), TransportOverlay(push_dispatch=False, k1_t0_prefetch=0))
        self.assertEqual((cfg.push_dispatch, cfg.k1_t0_prefetch), (False, 0))
        cfg = resolve(shape(512), TransportOverlay(push_dispatch=True, k1_t0_prefetch=8))
        self.assertTrue(cfg.push_dispatch)

    def test_table_knobs(self):
        knobs = dict(push_dispatch="off", k1_t0_prefetch=16)
        sig = [5120, 4608, 6, 384]
        data = dict(schema=1, tables=[dict(model="dsv41", signature=sig, topology="ep4_1numa",
                                           entries=[dict(tokens=16, knobs=knobs)])])
        with patch.object(tuned_table, "_load", return_value=data):
            cfg = select_transport_overlay(shape(16), select_megamoe_config(shape(16)))
            self.assertFalse(cfg.push_dispatch)
            if cfg.k1_ready_queue:
                self.assertEqual(cfg.k1_t0_prefetch, 16)
            # Explicit values still win over the table.
            cfg = select_transport_overlay(shape(16), cfg, TransportOverlay(push_dispatch=True))
            self.assertTrue(cfg.push_dispatch)
        # The knobs never become selection overrides.
        self.assertEqual(tuned_table.overrides_for(knobs), {})

    def test_overlay_invisible_to_policy_records(self):
        cfg = resolve(shape(16))
        base = replace(cfg, push_dispatch=False, k1_t0_prefetch=0)
        self.assertEqual(policy_asdict(cfg), policy_asdict(base))

    def test_invalid_values(self):
        cfg = resolve(shape(16))
        for bad in (-1, 65):
            with self.assertRaises(ValueError):
                replace(cfg, k1_t0_prefetch=bad)

    def test_config_is_hashable_constant(self):
        cfg = PushDispatchConfig(stride=94208, peers=(1, 2, 3), peer_mask=0b1110)
        self.assertEqual(hash(cfg), hash(PushDispatchConfig(stride=94208, peers=(1, 2, 3), peer_mask=0b1110)))


class FusedFillPlanTests(unittest.TestCase):
    def test_patterns_and_fallbacks(self):
        zeros = torch.zeros(64, dtype=torch.int32)
        ones = torch.zeros(16, dtype=torch.int64)
        minus = torch.zeros(10, dtype=torch.int32)
        odd = torch.zeros(3, dtype=torch.uint8)
        epoch = torch.zeros(4, dtype=torch.int64)
        strided = torch.zeros(8, 8, dtype=torch.int32)[:, 0]
        regions, rest = fused_fill.plan_regions(
            [(zeros, 0), (ones, -1), (minus, -1), (odd, 0), (epoch, 7), (strided, 0)])
        self.assertEqual([r[1:] for r in regions], [(256, 0), (128, 0xFFFFFFFF), (40, 0xFFFFFFFF)])
        self.assertEqual([t.data_ptr() for t, _ in rest], [odd.data_ptr(), epoch.data_ptr(), strided.data_ptr()])

    def test_front_path_switches_default_on(self):
        from . import token_comm
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MEGA_SPLIT_FUSED_RESET", None)
            self.assertTrue(fused_fill.enabled())
            self.assertTrue(fused_fill.enabled())
        if os.environ.get("MEGA_SPLIT_FENCED_PUBLISH") is None:
            self.assertEqual(token_comm._PUBLISH_SEM, "relaxed")


class XnumaPackTests(unittest.TestCase):
    def test_rule(self):
        from .heuristic import XNUMA_PACK_MIN_TOKENS, select_xnuma_pack

        lo = XNUMA_PACK_MIN_TOKENS[16]
        self.assertFalse(select_xnuma_pack(lo - 1, 16))
        self.assertTrue(select_xnuma_pack(lo, 16))
        self.assertTrue(select_xnuma_pack(4096, 16))
        for ep in (2, 4, 8):
            if ep not in XNUMA_PACK_MIN_TOKENS:
                self.assertFalse(select_xnuma_pack(4096, ep))

    def test_overlay_default_and_override(self):
        lo = __import__("moe_sm120_nvfp4_split.heuristic", fromlist=["x"]).XNUMA_PACK_MIN_TOKENS[16]
        self.assertTrue(resolve(shape(lo, ep=16, same=15)).xnuma_pack)
        self.assertFalse(resolve(shape(lo, ep=8, same=7)).xnuma_pack)
        self.assertFalse(resolve(shape(lo, ep=16, same=15), TransportOverlay(xnuma_pack=False)).xnuma_pack)
        self.assertTrue(resolve(shape(16, ep=8, same=7), TransportOverlay(xnuma_pack=True)).xnuma_pack)

    def test_layout_pack_regions(self):
        from .transport.xnuma_layout import XnumaLayout

        base = dict(world=16, n_cross=12, experts_per_rank=24, tokens_per_rank=32, topk=6, hidden=5120)
        plain, packed = XnumaLayout(**base), XnumaLayout(**dict(base, pack=True))
        o, q = plain.offsets, packed.offsets
        for k in ("inbox", "txrec", "dsig", "done", "txd", "txf", "k2cnt", "k2tot", "k2meta", "fscr", "sscr"):
            self.assertEqual(o[k], q[k])
        self.assertEqual(o["end"], o["pstage"])
        self.assertEqual(q["end"] - q["pstage"], 12 * packed.pack_stride)
        self.assertEqual(packed.act_row_bytes, 2560)
        self.assertEqual(packed.sf_row_bytes, 320)
        self.assertEqual(XnumaLayout(**dict(base, hidden=4096, topk=8)).sf_row_bytes, 256)
        self.assertEqual(packed.pack_small_bytes, 32 * 4 + 32 * 6 * 4 + 32 * 320)
        self.assertEqual(packed.pack_stride % 4096, 0)
        self.assertGreaterEqual(packed.pack_stride, 32 * 2560 + packed.pack_small_bytes)


class XnumaChunksTests(unittest.TestCase):
    SIGS = {"dsv41": (5120, 4608, 6, 384), "glm53": (4096, 4096, 8, 288), "custom": (4096, 3072, 8, 128)}

    def test_rule(self):
        from .heuristic import select_xnuma_chunks

        # Model- and SM-count-agnostic topology-driven chunking (aligned with W4A8/W8A8).
        for model, sig in self.SIGS.items():
            for sms in (110, 156, 188):
                e8 = sig[3] // 8
                self.assertEqual(select_xnuma_chunks(64, 8, 4, e8, sig, sms), 0)
                self.assertEqual(select_xnuma_chunks(128, 8, 4, e8, sig, sms), 8)
                self.assertEqual(select_xnuma_chunks(2048, 8, 4, e8, sig, sms), 12)
                self.assertEqual(select_xnuma_chunks(8192, 8, 4, e8, sig, sms), 16)
                self.assertEqual(select_xnuma_chunks(128, 8, 4, e8, None, sms), 8)
                self.assertEqual(select_xnuma_chunks(128, 8, 0, e8, sig, sms), 0)
                e16 = sig[3] // 16
                self.assertEqual(select_xnuma_chunks(8, 16, 12, e16, sig, sms), 0)
                self.assertEqual(select_xnuma_chunks(16, 16, 12, e16, sig, sms), 4)
                self.assertEqual(select_xnuma_chunks(512, 16, 12, e16, sig, sms), 4)
                self.assertEqual(select_xnuma_chunks(1024, 16, 12, e16, sig, sms), 8)
                self.assertEqual(select_xnuma_chunks(4096, 16, 12, e16, sig, sms), 8)
        self.assertEqual(select_xnuma_chunks(4096, 4, 0, 96, self.SIGS["dsv41"], 110), 0)

    def test_prefill_chunked_dispatch_no_upper_cap(self):
        from .heuristic import XNUMA_CHUNKS_MAX_TOKENS, select_xnuma_chunks

        self.assertEqual(XNUMA_CHUNKS_MAX_TOKENS, {})
        for model, sig in self.SIGS.items():
            e = sig[3] // 8
            for t in (128, 384, 512, 1024):
                self.assertEqual(select_xnuma_chunks(t, 8, 4, e, sig, 110), 8, (model, t))
            for t in (2048, 4096):
                self.assertEqual(select_xnuma_chunks(t, 8, 4, e, sig, 110), 12, (model, t))
            for t in (8192, 24576):
                self.assertEqual(select_xnuma_chunks(t, 8, 4, e, sig, 110), 16, (model, t))

    def test_overlay_default_and_override(self):
        def split_shape(tokens, ep, model="dsv41", domain=4):
            return tuned_table.with_ep_layout(shape(tokens, ep=ep, same=ep - 1, model=model),
                                              num_hosts=max(1, ep // 8), p2p_domain_size=domain)

        for ep, model, tokens, want in ((8, "dsv41", 512, 8), (8, "dsv41", 384, 8),
                                        (8, "dsv41", 128, 8), (8, "dsv41", 64, 0),
                                        (8, "glm53", 128, 8),
                                        (16, "dsv41", 128, 4), (16, "glm53", 16, 4),
                                        (16, "glm53", 2048, 8)):
            cfg = resolve(split_shape(tokens, ep, model))
            self.assertEqual(cfg.xnuma_chunks, want, (ep, model, tokens))
            if want:
                self.assertFalse(cfg.xnuma_pack)  # the chunked dispatch replaces pack
            self.assertEqual(resolve(split_shape(tokens, ep, model, domain=ep)).xnuma_chunks, 0)
        forced = resolve(split_shape(128, 16), TransportOverlay(xnuma_chunks=4))
        self.assertEqual(forced.xnuma_chunks, 4)
        self.assertFalse(forced.xnuma_pack)
        off = resolve(split_shape(128, 16), TransportOverlay(xnuma_chunks=0))
        self.assertEqual(off.xnuma_chunks, 0)
        self.assertTrue(off.xnuma_pack)
        self.assertEqual(resolve(split_shape(16, 8), TransportOverlay(xnuma_chunks=8)).xnuma_chunks, 8)


class RankLocalCombineAboveTopkTests(unittest.TestCase):
    def test_forced_rlc_legal_above_topk_on_p2p_split(self):
        # Owner partials are indexed by the token's first top-k slot on the
        # owner, so EP > top-k fits [tokens, topk, hidden]; p2p_split (cross
        # peers folded into the same-NUMA count) returns cross-NUMA partials
        # through the xnuma forwarder. Never selected by default.
        from .heuristic import MegaMoEHeuristicOverrides

        for ep, model, tokens in ((8, "dsv41", 64), (16, "dsv41", 16), (16, "glm53", 128)):
            shp = shape(tokens, ep=ep, same=ep - 1, model=model)
            self.assertGreater(ep, shp.num_topk)
            self.assertFalse(select_megamoe_config(shp, numerical_contract="owner_bf16").rank_local_combine)
            forced = select_megamoe_config(
                shp, MegaMoEHeuristicOverrides(rank_local_combine=True), numerical_contract="owner_bf16")
            self.assertTrue(forced.rank_local_combine)

    def test_owner_combine_selector(self):
        from .heuristic import XNUMA_OWNER_COMBINE_ANCHORS, XNUMA_OWNER_COMBINE_WINDOWS, select_xnuma_owner_combine

        sigs = {"dsv41": (5120, 4608, 6, 384), "glm53": (4096, 4096, 8, 288)}
        for ep in (4, 8, 16):
            for model, sig in sigs.items():
                anchors = XNUMA_OWNER_COMBINE_ANCHORS.get((ep, sig), ())
                for t in (1, 16, 31, 32, 64, 90, 91, 128, 129, 512):
                    want = any(lo <= t <= hi for a, (lo, hi) in XNUMA_OWNER_COMBINE_WINDOWS.items() if a in anchors)
                    self.assertEqual(select_xnuma_owner_combine(t, ep, sig, 110), want, (ep, model, t))
                    self.assertFalse(select_xnuma_owner_combine(t, ep, sig, 188))
                    self.assertFalse(select_xnuma_owner_combine(t, ep, None, 110))


if __name__ == "__main__":
    unittest.main()
