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
  txc   [n_cross][chunks] u64   (chunked) per-chunk commit source words
  rflag [n_cross] u64            (chunked) record put issued (epoch), local
  cscr  [n_cross * (1 + chunks)][128 + tokens] i32  (chunked) sender CTA scan scratch
  cstage [n_cross][tokens * hidden]  (chunked) routed activation rows by packed row
  rlcq  [world][tokens_per_rank] i64  (rlc) owner-partial return queue per source:
                                      epoch << 32 | token * topk + first slot
  rlcn  [world] i32                 (rlc) queue append cursors (K2)
  rscr  [n_cross][4][16] i32        (rlc/ocomb) scatter CTA scratch (per-warp, per-fsplit counts)
  oslot [n_cross][fsplit][ceil(T/fsplit)][topk] i32  (ocomb) forwarder: expert of each local route (-1 none)
  ostate [n_cross][fsplit][ceil(T/fsplit)] i32       (ocomb) forwarder: token partial sent
  frx   [n_cross][fwords] u64    (rflags) flagged records received from each cross source
  ftx   [n_cross][fwords] u64    (rflags) flagged records this rank builds for each cross owner
  fsx   [n_cross][128] i32       (rflags, span) sender scratch: per-expert list offsets, R at [126]

record = i32 counts[experts] + i32 lists[experts][tokens_per_rank], where a list
entry is ``token * topk + slot``. Chunked dispatch (``chunks`` > 0) appends to
each record (inbox/txrec stride ``record_stride``) ``map[tokens]`` i32
(``packed_row | chunk << 24`` for a token routed to the owner), the rows per
chunk (i32 [chunks]) and one aux row
per packed row (``sf_row_bytes`` scales | ``topk`` f32 weights). slot = 16 B header (int64 entry) + one BF16
hidden row.

Flagged records (``rflags``; chunked or span dispatch, not pack): the record
put carries no commit signal. Every 8-byte word of it is ``tag << 32 | payload`` with
``tag`` = the low 32 bits of the call epoch, so the owner sees each word
arrive on its own (the NIC writes an aligned 8-byte word atomically, but the
words of one put land in no particular order). Words, in put order:
``offs[E + 1]`` (exclusive prefix of the per-expert route counts; offs[E] =
R), ``lists[R]`` (``token * topk + slot | local_expert << 24``, expert-major),
``map[T]``, ``rows per chunk[chunks]`` and the aux rows (``aux_row_bytes / 4``
words per packed row), i.e. map at word E + 1 + R. K1 CTA 0 waits for offs
and lists and writes the plain record (counts + lists) into ``inbox`` for
the forwarder; the pull checks the map / aux words it reads. Span dispatch
(``chunks`` = 0): the record is only ``offs[E + 1] | lists[R]`` (the pull
reads scales and weights from the span) and the span put itself carries the
dispatch commit (``dsig``), which K1 CTA 0 waits for next to the record words.

Each rank sends one record and one input span per cross owner and
receives at most ``tokens_per_rank * topk`` rows back per cross owner.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict


SENDER_THREADS = 128
MAX_CHUNKS = 16
CSCR_SMALL = 128  # i32 words of per-CTA counters before the token list


def max_chunks(n_cross: int, experts_per_rank: int) -> int:
    """Largest chunk count the K1 landed-chunk mask allows (128-bit mask)."""
    return max(1, min(MAX_CHUNKS, experts_per_rank, 128 // max(1, n_cross)))


def select_xnuma_tile_fwd(
    world: int, tokens_per_rank: int, rlc: bool = False, ocomb: bool = False
) -> bool:
    """Resolve whether per-tile streaming return (forwarder_tile_kernel) is active."""
    env = os.environ.get("MEGAMOE_XNUMA_TILE_FWD")
    if env is not None:
        req = env != "0"
    else:
        req = (
            (not rlc)
            and (not ocomb)
            and (
                tokens_per_rank >= 64
                or (world >= 16 and tokens_per_rank >= 16)
                or (world <= 8 and tokens_per_rank >= 1)
            )
        )
    return bool(req and not rlc and not ocomb)


def select_xnuma_direct_ret(
    tile_fwd: bool = False, rlc: bool = False, ocomb: bool = False, pack: bool = False
) -> bool:
    """Opt-in P1-b low-VRAM direct RDMA return (shadow combine_output -> remote CO)."""
    env = os.environ.get("MEGAMOE_XNUMA_DIRECT_RET", "0").strip().lower()
    req = env in ("1", "true", "yes", "on")
    return bool(req and tile_fwd and not rlc and not ocomb and not pack)


def select_xnuma_compact_shadow_co(rlc: bool = False) -> bool:
    """Compact cross-NUMA RLC shadow combine buffer ([T, 1, H] vs [T, K, H])."""
    env = os.environ.get("MEGAMOE_XNUMA_COMPACT_SHADOW_CO", "1").strip().lower()
    req = env not in ("0", "false", "no", "off")
    return bool(req and rlc)



def select_xnuma_fuse_scatter_k3(
    tokens_per_rank: int,
    world: int,
    hidden: int,
    ocomb: bool = False,
    env_val: Optional[str] = None,
) -> bool:
    """Select zero-copy fused scatter_index + scatter_k3 combine."""
    raw = os.environ.get("MEGAMOE_XNUMA_FUSE_SCATTER_K3") if env_val is None else env_val
    if raw is not None and raw.strip() != "":
        sv = raw.strip().lower()
        if sv in ("0", "false", "no", "off"):
            req = False
        elif sv in ("1", "true", "yes", "on"):
            req = not ocomb
        else:
            req = (not ocomb) and (tokens_per_rank >= 128 or world >= 16)
    else:
        req = (not ocomb) and (tokens_per_rank >= 128 or world >= 16)
    return bool(req and hidden > 0 and hidden % 8 == 0)


def select_xnuma_combine_k(
    rlc: bool,
    ocomb: bool,
    direct_ret: bool,
    fuse_scatter_k3: bool,
    compact_shadow_co: bool,
    world: int,
    n_cross: int,
    topk: int,
    env_val: Optional[str] = None,
) -> int:
    """Select slot count (dim-1) of seg0.combine_output (P1-4).

    When p2p_split RLC uses fused scatter+K3 (cross-NUMA partials stay in
    xnuma.ret and never touch seg0.combine_output), only same-NUMA owners
    write to seg0.combine_output, so n_same = world - n_cross slots suffice
    whenever n_same < topk. Opt out with MEGAMOE_XNUMA_COMPACT_SAME_NUMA_CO=0.
    """
    raw = os.environ.get("MEGAMOE_XNUMA_COMPACT_SAME_NUMA_CO", "1") if env_val is None else env_val
    req = raw.strip().lower() not in ("0", "false", "no", "off")
    if req and rlc and not ocomb and not direct_ret and fuse_scatter_k3 and compact_shadow_co:
        n_same = int(world) - int(n_cross)
        if 0 < n_same < int(topk):
            return n_same
    return int(topk)


DEFAULT_STAGE_RING_SLOTS = 512


def select_xnuma_stage_ring_slots(
    rlc: bool,
    ocomb: bool,
    direct_ret: bool,
    ret_cta_slots: int,
    env_val: Optional[str] = None,
) -> int:
    """Select per-(peer, fsplit) send-stage ring capacity in slots (P1-2).

    Returns 0 to disable ringing (stage_stride == ret_stride), or a positive
    slot count (< ret_cta_slots) when RLC non-direct-ret forwarders use a
    bounded send staging ring with gin.quiet(fw) on wrap.
    """
    if not (rlc and not ocomb and not direct_ret):
        return 0
    raw = os.environ.get("MEGAMOE_XNUMA_STAGE_RING_SLOTS") if env_val is None else env_val
    if raw is None or raw.strip() == "":
        ring = DEFAULT_STAGE_RING_SLOTS
    else:
        s = raw.strip().lower()
        if s in ("0", "false", "no", "off", "none"):
            return 0
        ring = max(128, _up(int(s), 64))
    return ring if ret_cta_slots > ring else 0


def select_xnuma_fp8_combine(
    rlc: bool = False, direct_ret: bool = False, hidden: int = 0
) -> bool:
    """FP8 (E4M3 + FP32 scale per 32 elems) quantized cross-NUMA RLC combine.

    Enabled by default when RLC is active without direct_ret and hidden % 32 == 0;
    opt out with ``MEGAMOE_XNUMA_FP8_COMBINE=0``.
    """
    env = os.environ.get("MEGAMOE_XNUMA_FP8_COMBINE", "1").strip().lower()
    req = env not in ("0", "false", "no", "off")
    return bool(req and rlc and not direct_ret and hidden > 0 and hidden % 32 == 0)


def select_xnuma_fp8_scale_bytes() -> int:
    """Bytes per 32-element block scale for FP8 cross-NUMA combine.

    ``MEGAMOE_XNUMA_FP8_SCALE_FMT``: ``bf16`` (2 B, default; -5.5% wire & VRAM)
    or ``fp32`` (4 B).
    """
    fmt = os.environ.get("MEGAMOE_XNUMA_FP8_SCALE_FMT", "bf16").strip().lower()
    if fmt in ("bf16", "bfloat16", "2"):
        return 2
    if fmt in ("fp32", "f32", "4"):
        return 4
    raise ValueError(f"unsupported MEGAMOE_XNUMA_FP8_SCALE_FMT={fmt!r}")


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
    # Flagged records (chunked or span, not pack): the record put has no commit signal,
    # every 8 B word carries the epoch (see the module docstring).
    rflags: bool = False
    # Compact record layout: counts[E] | offs[E] | packed_entries[<= T*min(topk,E)] (8x smaller REC_B).
    compact_rec: bool = False
    # Per-tile streaming return (forwarder_tile_kernel): stripes routes across fsplit CTAs.
    tile_fwd: bool = False
    # Opt-in P1-b low-VRAM direct RDMA return: puts rows directly into remote combine_output,
    # eliminating both ret and stage buffers (ret_stride == 0).
    direct_ret: bool = False
    # Opt-in FP8 quantized cross-NUMA RLC combine: E4M3 payload + FP32 scale per 32 elems.
    fp8_combine: bool = False
    fp8_scale_bytes: int = -1
    # Minimum per-(peer, fsplit) return/stage stride in bytes. Used by mixed-bucket
    # workspaces where RLC prefill buckets use FP8 return slots while smaller
    # non-RLC decode buckets still use BF16 per-route slots in the same region.
    min_ret_stride: int = 0
    # P1-2: Per-(peer, fsplit) send-stage ring capacity in slots for RLC forwarders.
    # -1 = auto from MEGAMOE_XNUMA_STAGE_RING_SLOTS (default 512), 0 = full ret_cta_slots.
    stage_ring_slots: int = -1
    # Minimum per-(peer, fsplit) send-stage stride in bytes (for mixed-bucket workspaces).
    min_stage_stride: int = 0

    def __post_init__(self):
        if self.fp8_scale_bytes < 0:
            object.__setattr__(self, "fp8_scale_bytes", select_xnuma_fp8_scale_bytes())
        if self.fp8_scale_bytes not in (2, 4):
            raise ValueError(f"fp8_scale_bytes must be 2 or 4, got {self.fp8_scale_bytes}")
        if self.fsplit not in (1, 2, 4):
            raise ValueError("fsplit must be 1, 2 or 4")
        if self.n_cross <= 0 or self.n_cross >= self.world:
            raise ValueError("xnuma needs 0 < n_cross < world")
        if self.rlc and self.ocomb:
            raise ValueError("rlc and ocomb are exclusive")
        if self.direct_ret and (not self.tile_fwd or self.rlc or self.ocomb or self.pack):
            raise ValueError("xnuma direct_ret requires tile_fwd=True without rlc, ocomb, or pack")
        if self.fp8_combine and (not self.rlc or self.direct_ret or self.hidden % 32 != 0):
            raise ValueError("xnuma fp8_combine requires rlc=True, direct_ret=False, and hidden % 32 == 0")
        if self.experts_per_rank > 128:
            raise ValueError("xnuma forwarder tracks completed experts in up to 128 bits (experts_per_rank <= 128)")
        if self.ocomb and self.experts_per_rank > 128:
            raise ValueError("xnuma ocomb forwarder tracks completed experts in up to 128 bits (experts_per_rank <= 128)")
        if self.chunks:
            if self.pack:
                raise ValueError("xnuma chunked dispatch replaces pack")
            if not 1 <= self.chunks <= min(self.experts_per_rank, MAX_CHUNKS):
                raise ValueError(f"xnuma chunks must be in 1..min(experts_per_rank, {MAX_CHUNKS})")
            if self.n_cross * self.chunks > 128:
                raise ValueError("xnuma chunked dispatch tracks landed chunks in a 128-bit mask (n_cross * chunks <= 128)")
            if self.tokens_per_rank >= 1 << 24:
                raise ValueError("xnuma chunked map packs the row index in 24 bits")
        if self.rflags:
            if self.pack:
                raise ValueError("xnuma flagged records do not support the packed dispatch")
            if self.tokens_per_rank * self.topk >= 1 << 24:
                raise ValueError("xnuma flagged record entries pack token * topk + slot in 24 bits")

    @property
    def record_i32(self) -> int:
        if self.compact_rec:
            return 2 * self.experts_per_rank + self.fmax_routes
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
    def fmax_routes(self) -> int:
        """Most routes one source can send one owner."""
        return self.tokens_per_rank * min(self.topk, self.experts_per_rank)

    @property
    def fwords(self) -> int:
        """Flagged record capacity in 8 B words: offs | lists, plus map | chunk
        rows | aux rows with the chunked dispatch."""
        T = self.tokens_per_rank
        if not self.chunks:
            return self.experts_per_rank + 1 + self.fmax_routes
        return (self.experts_per_rank + 1 + self.fmax_routes + T + self.chunks
                + T * (self.aux_row_bytes // 4))

    @property
    def fstride(self) -> int:
        return _up(self.fwords * 8, 4096)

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
    def ret_row_bytes(self) -> int:
        if self.fp8_combine:
            # E4M3 data [hidden] + block-32 scales [hidden // 32] * fp8_scale_bytes, 16 B aligned.
            return _up(self.hidden + (self.hidden // 32) * self.fp8_scale_bytes, 16)
        return self.row_bytes

    @property
    def slot_bytes(self) -> int:
        return 16 + self.ret_row_bytes

    @property
    def max_routes(self) -> int:
        return self.tokens_per_rank * self.topk

    @property
    def sf_row_bytes(self) -> int:
        return _up((self.hidden + 31) // 32, 4)  # MXFP8 scale row (padded to 4 B)

    @property
    def pack_act_bytes(self) -> int:
        return _up(self.tokens_per_rank * self.hidden, 256)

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
    def ret_cta_slots(self) -> int:
        """Worst-case return rows owned by one forwarder CTA."""
        if self.direct_ret:
            return 0
        if self.tile_fwd:
            return (self.max_routes + self.fsplit - 1) // self.fsplit
        if self.ocomb or self.rlc:
            return (self.tokens_per_rank + self.fsplit - 1) // self.fsplit
        max_e_per_cta = (self.experts_per_rank + self.fsplit - 1) // self.fsplit
        return self.tokens_per_rank * min(self.topk, max_e_per_cta)

    @property
    def ret_stride(self) -> int:
        return max(self.ret_cta_slots * self.slot_bytes, int(self.min_ret_stride))

    @property
    def effective_stage_ring_slots(self) -> int:
        if not (self.rlc and not self.ocomb and not self.direct_ret):
            return 0
        if self.stage_ring_slots < 0:
            return select_xnuma_stage_ring_slots(
                self.rlc, self.ocomb, self.direct_ret, self.ret_cta_slots
            )
        if self.stage_ring_slots == 0 or self.ret_cta_slots <= self.stage_ring_slots:
            return 0
        return int(self.stage_ring_slots)

    @property
    def stage_stride(self) -> int:
        if self.direct_ret:
            return max(0, int(self.min_stage_stride))
        ring = self.effective_stage_ring_slots
        base = ring * self.slot_bytes if ring > 0 else self.ret_cta_slots * self.slot_bytes
        return max(base, int(self.min_stage_stride))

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
        ret_bytes = self.n_cross * self.fsplit * self.ret_stride
        stage_bytes = self.n_cross * self.fsplit * self.stage_stride
        o["stage"] = o["ret"] + _up(ret_bytes, 4096)
        o["pstage"] = o["stage"] + _up(stage_bytes, 4096)
        o["end"] = o["pstage"] + (self.n_cross * self.pack_stride if self.pack else 0)
        if self.chunks:
            G = self.chunks
            o["csig"] = _up(o["end"], 64)
            o["txc"] = o["csig"] + _up(self.n_cross * G * 8, 64)
            o["rflag"] = o["txc"] + _up(self.n_cross * G * 8, 64)
            o["cscr"] = _up(o["rflag"] + _up(self.n_cross * 8, 64), 256)
            o["cstage"] = _up(o["cscr"] + self.sender_ctas * self.cscr_bytes, 4096)
            o["end"] = o["cstage"] + self.n_cross * _up(self.tokens_per_rank * self.hidden, 4096)
        # Rank-local combine / owner combine regions are appended last: every
        # other region keeps its offset when they are off.
        o["rlcq"] = _up(o["end"], 256)
        rlc = 1 if self.rlc else 0
        o["rlcn"] = o["rlcq"] + rlc * _up(self.world * self.tokens_per_rank * 8, 256)
        o["rscr"] = o["rlcn"] + rlc * _up(self.world * 4, 256)
        sc = 1 if (self.rlc or self.ocomb) else 0
        oc = 1 if self.ocomb else 0
        o["oslot"] = o["rscr"] + sc * _up(self.n_cross * 4 * 16 * 4, 256)
        o["ostate"] = o["oslot"] + oc * _up(self.n_cross * self.fsplit * self.ocomb_tokens * self.topk * 4, 256)
        o["end"] = o["ostate"] + oc * _up(self.n_cross * self.fsplit * self.ocomb_tokens * 4, 256)
        if self.rflags:
            o["frx"] = _up(o["end"], 4096)
            o["ftx"] = o["frx"] + self.n_cross * self.fstride
            o["end"] = o["ftx"] + self.n_cross * self.fstride
            if not self.chunks:
                o["fsx"] = _up(o["end"], 256)
                o["end"] = o["fsx"] + _up(self.n_cross * CSCR_SMALL * 4, 256)
        return o

    @property
    def ocomb_tokens(self) -> int:
        """Tokens of one source a forwarder CTA owns (t % fsplit == h)."""
        return (self.tokens_per_rank + self.fsplit - 1) // self.fsplit

    @property
    def reserved_bytes(self) -> int:
        return _up(self.offsets["end"], 4096)


__all__ = [
    "XnumaLayout",
    "select_xnuma_tile_fwd",
    "select_xnuma_direct_ret",
    "select_xnuma_fp8_combine",
    "select_xnuma_fp8_scale_bytes",
    "select_xnuma_compact_shadow_co",
    "select_xnuma_fuse_scatter_k3",
    "select_xnuma_combine_k",
]
