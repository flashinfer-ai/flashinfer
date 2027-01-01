"""CPU tests for the p2p_split reserved control-region layout (chunked dispatch)."""

import unittest

import os
from unittest import mock

from .transport.xnuma_layout import (
    MAX_SCATTER_Q, XnumaLayout, max_chunks, select_xnuma_direct_ret, select_xnuma_tile_fwd,
)

T32 = dict(world=8, n_cross=4, experts_per_rank=48, tokens_per_rank=32, topk=6, hidden=5120)


class XnumaChunkLayoutTests(unittest.TestCase):
    def test_chunk_regions(self):
        plain = XnumaLayout(**dict(T32, tokens_per_rank=128))
        ch = XnumaLayout(**dict(T32, tokens_per_rank=128, chunks=8))
        o, q = plain.offsets, ch.offsets
        self.assertEqual(plain.record_stride, plain.record_bytes)
        self.assertEqual(ch.map_bytes, 768)  # map[128] + counts[8], 256-aligned
        # NVFP4: E4M3 scale per 16 values (320 B at H5120) | 6 f32 weights
        self.assertEqual(ch.aux_row_bytes, 320 + 6 * 4)
        self.assertEqual(ch.record_stride, ch.record_bytes + 768 + 128 * 344)
        self.assertEqual(q["txrec"] - q["inbox"], 4 * ch.record_stride)
        self.assertEqual(q["dsig"] - q["txrec"], 4 * ch.record_stride)
        # Chunk regions are appended: every non-chunk region after dsig keeps
        # its offset relative to dsig.
        for k in ("done", "txd", "txf", "k2cnt", "k2tot", "k2meta", "fscr", "sscr"):
            self.assertEqual(o[k] - o["dsig"], q[k] - q["dsig"])
        keys = ["pstage", "csig", "txc", "rflag", "cscr", "cstage", "end"]
        self.assertEqual([q[k] for k in keys], sorted(q[k] for k in keys))
        self.assertEqual(q["cstage"] % 4096, 0)
        # NVFP4 activation rows are hidden / 2 bytes
        self.assertEqual(q["end"] - q["cstage"], 4 * 128 * 2560)
        self.assertGreaterEqual(q["cstage"] - q["cscr"], ch.sender_ctas * ch.cscr_bytes)
        self.assertEqual(ch.sender_ctas, 4 * 9)
        # chunk of an owner-local expert: contiguous, balanced ranges
        self.assertEqual([ch.chunk_of_expert(e) for e in (0, 5, 6, 47)], [0, 0, 1, 7])

    def test_chunk_limits(self):
        self.assertEqual(max_chunks(4, 48), 16)
        self.assertEqual(max_chunks(12, 24), 10)
        with self.assertRaises(ValueError):
            XnumaLayout(**dict(T32, chunks=4, pack=True))
        with self.assertRaises(ValueError):
            XnumaLayout(**dict(T32, n_cross=12, world=16, chunks=11))

    def test_rlc_regions_appended(self):
        for chunks in (0, 8):
            plain = XnumaLayout(**dict(T32, chunks=chunks))
            rlc = XnumaLayout(**dict(T32, chunks=chunks, rlc=True))
            o, q = plain.offsets, rlc.offsets
            # Regions before stage keep exact offsets; rlc compacts ret/stage to ceil(T / fsplit) rows/CTA.
            for k in ("inbox", "txrec", "dsig", "done", "txd", "txf", "k2cnt", "k2tot", "k2meta",
                      "fscr", "sscr", "pscr", "ret"):
                self.assertEqual(o[k], q[k], k)
            self.assertEqual(rlc.ret_cta_slots, (32 + rlc.fsplit - 1) // rlc.fsplit)
            self.assertLessEqual(q["stage"], o["stage"])
            self.assertEqual(o["end"], o["rlcq"])
            self.assertGreaterEqual(q["rlcn"] - q["rlcq"], 8 * 32 * 8)
            self.assertGreaterEqual(q["rscr"] - q["rlcn"], 8 * 4)
            self.assertGreaterEqual(q["end"] - q["rscr"], 4 * MAX_SCATTER_Q * 16 * 4)
            self.assertEqual(q["rlcq"] % 8, 0)
            # The forwarder batches scratch_bytes / 4 - 5 queue entries.
            self.assertGreaterEqual(rlc.scratch_bytes // 4 - 5, 32)

    def test_owner_combine_regions_appended(self):
        for fs in (1, 2, 4):
            plain = XnumaLayout(**dict(T32, fsplit=fs))
            oc = XnumaLayout(**dict(T32, fsplit=fs, ocomb=True))
            o, q = plain.offsets, oc.offsets
            for k in ("inbox", "txrec", "dsig", "done", "txd", "txf", "k2cnt", "k2tot", "k2meta",
                      "fscr", "sscr", "ret"):
                self.assertEqual(o[k], q[k], k)
            self.assertEqual(oc.ret_cta_slots, (32 + fs - 1) // fs)
            self.assertLessEqual(q["stage"], o["stage"])
            tl = (32 + fs - 1) // fs
            self.assertEqual(oc.ocomb_tokens, tl)
            self.assertGreaterEqual(q["oslot"] - q["rscr"], 4 * MAX_SCATTER_Q * 16 * 4)
            self.assertGreaterEqual(q["ostate"] - q["oslot"], 4 * fs * tl * 6 * 4)
            self.assertGreaterEqual(q["end"] - q["ostate"], 4 * fs * tl * 4)
            # forwarder batch: scratch_bytes / 4 - 8 tokens per put
            self.assertGreaterEqual(oc.scratch_bytes // 4 - 8, 32)
        with self.assertRaises(ValueError):
            XnumaLayout(**dict(T32, rlc=True, ocomb=True))


    def test_tile_fwd_and_direct_ret_layout(self):
        for fs in (1, 2, 4):
            plain = XnumaLayout(**dict(T32, tokens_per_rank=256, fsplit=fs))
            tf = XnumaLayout(**dict(T32, tokens_per_rank=256, fsplit=fs, tile_fwd=True))
            dr = XnumaLayout(**dict(T32, tokens_per_rank=256, fsplit=fs, tile_fwd=True, direct_ret=True))
            self.assertEqual(tf.ret_cta_slots, (tf.max_routes + fs - 1) // fs)
            if fs > 1:
                self.assertLess(tf.reserved_bytes, plain.reserved_bytes)
            self.assertEqual(dr.ret_cta_slots, 0)
            self.assertEqual(dr.ret_stride, 0)
            self.assertEqual(dr.offsets["stage"], dr.offsets["ret"])
            self.assertEqual(dr.offsets["pstage"], dr.offsets["ret"])
            self.assertLess(dr.reserved_bytes, tf.reserved_bytes)
        with self.assertRaises(ValueError):
            XnumaLayout(**dict(T32, tile_fwd=False, direct_ret=True))
        with self.assertRaises(ValueError):
            XnumaLayout(**dict(T32, tile_fwd=True, rlc=True, direct_ret=True))
        with self.assertRaises(ValueError):
            XnumaLayout(**dict(T32, tile_fwd=True, ocomb=True, direct_ret=True))
        with self.assertRaises(ValueError):
            XnumaLayout(**dict(T32, tile_fwd=True, pack=True, direct_ret=True))

    def test_select_xnuma_direct_ret_env(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MEGAMOE_XNUMA_DIRECT_RET", None)
            self.assertFalse(select_xnuma_direct_ret(tile_fwd=True))
        with mock.patch.dict(os.environ, {"MEGAMOE_XNUMA_DIRECT_RET": "1"}):
            self.assertTrue(select_xnuma_direct_ret(tile_fwd=True))
            self.assertFalse(select_xnuma_direct_ret(tile_fwd=False))
            self.assertFalse(select_xnuma_direct_ret(tile_fwd=True, rlc=True))
            self.assertFalse(select_xnuma_direct_ret(tile_fwd=True, ocomb=True))
            self.assertFalse(select_xnuma_direct_ret(tile_fwd=True, pack=True))
        with mock.patch.dict(os.environ, {"MEGAMOE_XNUMA_TILE_FWD": "1"}):
            self.assertTrue(select_xnuma_tile_fwd(8, 16))
            self.assertFalse(select_xnuma_tile_fwd(8, 16, rlc=True))


if __name__ == "__main__":
    unittest.main()
    def test_record_flag_regions_appended(self):
        base = XnumaLayout(**dict(T32, tokens_per_rank=128, chunks=8))
        flg = XnumaLayout(**dict(T32, tokens_per_rank=128, chunks=8, rflags=True))
        o, q = base.offsets, flg.offsets
        for k in o:
            if k != "end":
                self.assertEqual(o[k], q[k])
        # offs[E + 1] | lists[T * topk] | map[T] | rows per chunk | aux rows (one u64 per i32)
        aux_words = flg.aux_row_bytes // 4
        self.assertEqual(flg.fwords, 49 + 128 * 6 + 128 + 8 + 128 * aux_words)
        self.assertEqual(q["frx"] % 4096, 0)
        self.assertGreaterEqual(q["frx"], o["end"])
        self.assertEqual(q["ftx"] - q["frx"], 4 * flg.fstride)
        self.assertEqual(q["end"] - q["ftx"], 4 * flg.fstride)
        self.assertGreaterEqual(flg.fstride, flg.fwords * 8)

    def test_record_flags_span(self):
        base = XnumaLayout(**dict(T32))
        flg = XnumaLayout(**dict(T32, rflags=True))
        o, q = base.offsets, flg.offsets
        for k in o:
            if k != "end":
                self.assertEqual(o[k], q[k])
        # span: offs[E + 1] | lists[T * min(topk, E)] only
        self.assertEqual(flg.fwords, 49 + 32 * 6)
        self.assertEqual(q["frx"] % 4096, 0)
        self.assertEqual(q["ftx"] - q["frx"], 4 * flg.fstride)
        self.assertGreaterEqual(q["fsx"] - q["ftx"], 4 * flg.fstride)
        self.assertGreaterEqual(q["end"] - q["fsx"], 4 * 128 * 4)
        with self.assertRaises(ValueError):
            XnumaLayout(**dict(T32, pack=True, rflags=True))

