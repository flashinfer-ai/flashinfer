"""CPU tests for the p2p_split reserved control-region layout (chunked dispatch)."""

import unittest

from .transport.xnuma_layout import MAX_SCATTER_Q, XnumaLayout, max_chunks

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
        self.assertEqual(max_chunks(12, 24), 5)
        with self.assertRaises(ValueError):
            XnumaLayout(**dict(T32, chunks=4, pack=True))
        with self.assertRaises(ValueError):
            XnumaLayout(**dict(T32, n_cross=12, world=16, chunks=8))

    def test_rlc_regions_appended(self):
        for chunks in (0, 8):
            plain = XnumaLayout(**dict(T32, chunks=chunks))
            rlc = XnumaLayout(**dict(T32, chunks=chunks, rlc=True))
            o, q = plain.offsets, rlc.offsets
            # Rank-local combine only appends its queues: every other region
            # keeps its offset, so the non-RLC transport is unchanged.
            for k in o:
                if k not in ("rlcn", "rscr", "oslot", "ostate", "end"):
                    self.assertEqual(o[k], q[k], k)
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
                      "fscr", "sscr", "ret", "stage", "pstage", "rlcq", "rlcn", "rscr"):
                self.assertEqual(o[k], q[k], k)
            tl = (32 + fs - 1) // fs
            self.assertEqual(oc.ocomb_tokens, tl)
            self.assertGreaterEqual(q["oslot"] - q["rscr"], 4 * MAX_SCATTER_Q * 16 * 4)
            self.assertGreaterEqual(q["ostate"] - q["oslot"], 4 * fs * tl * 6 * 4)
            self.assertGreaterEqual(q["end"] - q["ostate"], 4 * fs * tl * 4)
            # forwarder batch: scratch_bytes / 4 - 8 tokens per put
            self.assertGreaterEqual(oc.scratch_bytes // 4 - 8, 32)
        with self.assertRaises(ValueError):
            XnumaLayout(**dict(T32, rlc=True, ocomb=True))


if __name__ == "__main__":
    unittest.main()
