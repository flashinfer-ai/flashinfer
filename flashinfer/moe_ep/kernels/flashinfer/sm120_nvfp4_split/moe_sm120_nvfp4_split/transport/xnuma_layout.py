"""Reserved control-region layout of the p2p_split (xnuma) transport.

Generalizes the T32/EP8 constants of the qualified V10 experiment
(``m1_xnuma.py``) to any shape. The region lives at the same offset in every
rank's segment 0 (symmetric), right after the P2P arena allocations:

  inbox [n_cross][record]   records received from each cross-NUMA source
  txrec [n_cross][record]   records this rank builds for each cross owner
  dsig  [world] u64         dispatch commit signal per source (epoch)
  done  [world] u64         return-complete signal per owner (epoch)
  txd   [world] u64         dispatch commit source words
  txf   [n_cross][fsplit] u64  return commit source words (one per forwarder CTA)
  k2cnt [experts] i32       K2 per-expert stored-token progress counters
  k2tot [experts] i32       K1 snapshot of per-expert totals for the epoch
  k2meta 64 B               snapshot epoch flag
  fscr  [n_cross][fsplit][64] i32  forwarder CTA scratch (per-expert "newly done" flags)
  sscr  [n_cross][experts][128] i32 sender scratch (per-thread route counts / write cursors)
  ret   [n_cross][fsplit][max_routes][slot]  packed return rows (receive)
  stage [n_cross][fsplit][max_routes][slot]  packed return rows (send)
  pscr  [n_cross][128 + tokens] i32  (pack) sender scan scratch + packed-row -> token
  pstage [n_cross][pack_stride]  (pack) routed activation rows | map | weights | scales
  csig  [n_cross][chunks] u64   (chunked) per-chunk dispatch commit signal per source (epoch)
  txc   [n_cross][chunks] u64 at a 64 B stride  (chunked) per-chunk commit source words
  rflag [n_cross] u64            (chunked) record put issued (epoch), local
  cscr  [n_cross * (1 + chunks)][128 + tokens] i32  (chunked) sender CTA scan scratch
  cstage [n_cross][tokens * act_row_bytes]  (chunked) routed NVFP4 activation rows by packed row
  rlcq  [world][tokens_per_rank] i64  (rlc) owner-partial return queue per source:
                                      epoch << 32 | token * topk + first slot
  rlcn  [world] i32                 (rlc) queue append cursors (K2)
  rscr  [n_cross * MAX_SCATTER_Q][16] i32  (rlc/ocomb) scatter CTA scratch (per-warp, per-fsplit counts)
  oslot [n_cross][fsplit][ceil(T/fsplit)][topk] i32  (ocomb) forwarder: expert of each local route (-1 none)
  ostate [n_cross][fsplit][ceil(T/fsplit)] i32       (ocomb) forwarder: token partial sent

record = i32 counts[experts] + i32 lists[experts][tokens_per_rank], where a list
entry is ``token * topk + slot``. Chunked dispatch (``chunks`` > 0) appends to
each record (inbox/txrec stride ``record_stride``) ``map[tokens]`` i32
(``packed_row | chunk << 24`` for a token routed to the owner), the rows per
chunk (i32 [chunks]) and one aux row
per packed row (``sf_row_bytes`` scales | ``topk`` f32 weights). slot = 16 B header (int64 entry) + one BF16
hidden row. Each rank sends one record and one input span per cross owner and
receives at most ``tokens_per_rank * topk`` rows back per cross owner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


SENDER_THREADS = 128
MAX_CHUNKS = 16
CSCR_SMALL = 128  # i32 words of per-CTA counters before the token list
# Per-chunk commit source words (txc) one per 64 B: the GIN runtime keys its
# signal shadow table (4096-entry linear probing on the source word address)
# by these words, so consecutive words form a probe cluster that other
# commit words (the forwarder's txf) can be displaced behind.
TXC_STRIDE = 64
MAX_SCATTER_Q = 16  # scatter CTAs per cross source (MEGAMOE_XNUMA_SCATTER_Q) the rscr scratch covers


def max_chunks(n_cross: int, experts_per_rank: int) -> int:
    """Largest chunk count the K1 landed-chunk mask allows."""
    return max(1, min(MAX_CHUNKS, experts_per_rank, 64 // max(1, n_cross)))


def _up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


@dataclass(frozen=True)
class XnumaLayout:
    world: int
    n_cross: int
    experts_per_rank: int
    tokens_per_rank: int
    topk: int
    hidden: int
    # Forwarder CTAs per cross source (experts split by id modulo fsplit).
    fsplit: int = 2
    # Packed dispatch: the sender stages only the rows routed to each cross
    # owner (pstage) and puts those instead of its whole input span.
    pack: bool = False
    # Chunked dispatch (scheme A): the record (+ map + aux rows) travels first
    # with its own commit; the routed activation rows follow in ``chunks``
    # puts ordered by the owner-local expert, one commit per chunk. 0 = off.
    chunks: int = 0
    # Rank-local combine: cross-NUMA owners return one BF16 partial per
    # (token, owner) through per-source queues instead of one row per route.
    rlc: bool = False
    # Forwarder-side owner combine (p2p_split, K2 unchanged): the forwarder
    # sums each token's route rows of a cross source into one BF16 partial.
    ocomb: bool = False

    def __post_init__(self):
        if self.fsplit not in (1, 2, 4):
            raise ValueError("fsplit must be 1, 2 or 4")
        if self.n_cross <= 0 or self.n_cross >= self.world:
            raise ValueError("xnuma needs 0 < n_cross < world")
        if self.rlc and self.ocomb:
            raise ValueError("rlc and ocomb are exclusive")
        if self.experts_per_rank > 64:
            raise ValueError("xnuma forwarder tracks completed experts in a 64-bit mask (experts_per_rank <= 64)")
        if self.chunks:
            if self.pack:
                raise ValueError("xnuma chunked dispatch replaces pack")
            if not 1 <= self.chunks <= min(self.experts_per_rank, MAX_CHUNKS):
                raise ValueError(f"xnuma chunks must be in 1..min(experts_per_rank, {MAX_CHUNKS})")
            if self.n_cross * self.chunks > 64:
                raise ValueError("xnuma chunked dispatch tracks landed chunks in a 64-bit mask (n_cross * chunks <= 64)")
            if self.tokens_per_rank >= 1 << 24:
                raise ValueError("xnuma chunked map packs the row index in 24 bits")

    @property
    def record_i32(self) -> int:
        return self.experts_per_rank * (1 + self.tokens_per_rank)

    @property
    def record_bytes(self) -> int:
        return _up(self.record_i32 * 4, 256)

    @property
    def map_bytes(self) -> int:
        # map[T] i32, then the rows per chunk (i32 [chunks])
        return _up(self.tokens_per_rank * 4 + self.chunks * 4, 256) if self.chunks else 0

    @property
    def aux_row_bytes(self) -> int:
        # chunked: scale row | top-k weights per packed row
        return self.sf_row_bytes + self.topk * 4

    @property
    def record_stride(self) -> int:
        """inbox / txrec stride: the record, plus map and aux rows if chunked."""
        if not self.chunks:
            return self.record_bytes
        return _up(self.record_bytes + self.map_bytes + self.tokens_per_rank * self.aux_row_bytes, 256)

    @property
    def sender_ctas(self) -> int:
        return self.n_cross * (1 + self.chunks) if self.chunks else self.n_cross

    @property
    def cscr_bytes(self) -> int:
        """Per sender CTA scan scratch (chunked)."""
        return _up((CSCR_SMALL + self.tokens_per_rank) * 4, 256)

    def chunk_of_expert(self, local_expert: int) -> int:
        return local_expert * self.chunks // self.experts_per_rank

    @property
    def row_bytes(self) -> int:
        return self.hidden * 2  # BF16 combine row

    @property
    def slot_bytes(self) -> int:
        return 16 + self.row_bytes

    @property
    def max_routes(self) -> int:
        return self.tokens_per_rank * self.topk

    @property
    def act_row_bytes(self) -> int:
        return self.hidden // 2  # NVFP4 activation row (two E2M1 values per byte)

    @property
    def sf_row_bytes(self) -> int:
        return _up((self.hidden + 15) // 16, 4)  # E4M3 scale per 16 values, padded to 4 B

    @property
    def pack_act_bytes(self) -> int:
        return _up(self.tokens_per_rank * self.act_row_bytes, 256)

    @property
    def pack_small_bytes(self) -> int:
        # map[T] i32 | weights[T][topk] f32 (packed rows) | scales[T][sf_row] (packed rows)
        T = self.tokens_per_rank
        return T * 4 + T * self.topk * 4 + T * self.sf_row_bytes

    @property
    def pack_stride(self) -> int:
        return _up(self.pack_act_bytes + self.pack_small_bytes, 4096)

    @property
    def scratch_bytes(self) -> int:
        return _up((self.experts_per_rank + 2) * 4, 256)

    @property
    def offsets(self) -> Dict[str, int]:
        o = {}
        o["inbox"] = 0
        o["txrec"] = o["inbox"] + self.n_cross * self.record_stride
        o["dsig"] = o["txrec"] + self.n_cross * self.record_stride
        o["done"] = o["dsig"] + _up(self.world * 8, 64)
        o["txd"] = o["done"] + _up(self.world * 8, 64)
        o["txf"] = o["txd"] + _up(self.world * 8, 64)
        o["k2cnt"] = o["txf"] + _up(self.n_cross * self.fsplit * 8, 64)
        o["k2tot"] = o["k2cnt"] + _up(self.experts_per_rank * 4, 256)
        o["k2meta"] = o["k2tot"] + _up(self.experts_per_rank * 4, 256)
        o["fscr"] = o["k2meta"] + 64
        o["sscr"] = o["fscr"] + self.n_cross * self.fsplit * self.scratch_bytes
        o["pscr"] = o["sscr"] + self.n_cross * self.experts_per_rank * SENDER_THREADS * 4
        pscr_bytes = self.n_cross * (SENDER_THREADS + self.tokens_per_rank) * 4 if self.pack else 0
        o["ret"] = _up(o["pscr"] + pscr_bytes, 4096)
        ret_bytes = self.n_cross * self.fsplit * self.max_routes * self.slot_bytes
        o["stage"] = o["ret"] + _up(ret_bytes, 4096)
        o["pstage"] = o["stage"] + _up(ret_bytes, 4096)
        o["end"] = o["pstage"] + (self.n_cross * self.pack_stride if self.pack else 0)
        if self.chunks:
            G = self.chunks
            o["csig"] = _up(o["end"], 64)
            o["txc"] = o["csig"] + _up(self.n_cross * G * 8, 64)
            o["rflag"] = o["txc"] + self.n_cross * G * TXC_STRIDE
            o["cscr"] = _up(o["rflag"] + _up(self.n_cross * 8, 64), 256)
            o["cstage"] = _up(o["cscr"] + self.sender_ctas * self.cscr_bytes, 4096)
            o["end"] = o["cstage"] + self.n_cross * _up(self.tokens_per_rank * self.act_row_bytes, 4096)
        # Rank-local combine / owner combine regions are appended last: every
        # other region keeps its offset when they are off.
        o["rlcq"] = _up(o["end"], 256)
        rlc = 1 if self.rlc else 0
        o["rlcn"] = o["rlcq"] + rlc * _up(self.world * self.tokens_per_rank * 8, 256)
        o["rscr"] = o["rlcn"] + rlc * _up(self.world * 4, 256)
        sc = 1 if (self.rlc or self.ocomb) else 0
        oc = 1 if self.ocomb else 0
        o["oslot"] = o["rscr"] + sc * _up(self.n_cross * MAX_SCATTER_Q * 16 * 4, 256)
        o["ostate"] = o["oslot"] + oc * _up(self.n_cross * self.fsplit * self.ocomb_tokens * self.topk * 4, 256)
        o["end"] = o["ostate"] + oc * _up(self.n_cross * self.fsplit * self.ocomb_tokens * 4, 256)
        return o

    @property
    def ocomb_tokens(self) -> int:
        """Tokens of one source a forwarder CTA owns (t % fsplit == h)."""
        return (self.tokens_per_rank + self.fsplit - 1) // self.fsplit

    @property
    def reserved_bytes(self) -> int:
        return _up(self.offsets["end"], 4096)


__all__ = ["XnumaLayout"]
