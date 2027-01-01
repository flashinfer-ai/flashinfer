"""Cross-NUMA (xnuma) transport for the p2p_split backend.

Productized form of the qualified V10 experiment. Same-NUMA peers use the
unchanged p2p_direct path. A cross-NUMA peer is represented on every rank by a
local *shadow segment* (see ``transport/nccl/shadow.py``); this module keeps the
shadows in sync with GIN:

* ``bump``      (caller stream, before compute): epoch += 1, clear the K2
                 per-expert progress counters.
* ``sender``    (caller stream, after ``bump`` and before the compute graph):
                 chunked dispatch (``XnumaLayout.chunks``, scheme A): per
                 cross owner one CTA builds the record plus map/aux rows and
                 puts it first with its own commit (K1 needs only these to
                 pass its dispatch barrier), and ``chunks`` CTAs stage the
                 rows routed to that owner ordered by their smallest
                 owner-local expert and put one chunk each with a commit per
                 chunk (``csig``); K1's pull waits for the chunk of each cross
                 row it reads. Otherwise:
                 per cross owner, one span put of this rank's activation |
                 scale | topk-weight buffers into the owner's shadow-of-me, a
                 record (per-expert counts + ``token * topk + slot`` lists,
                 built in O(routes)) into the owner's inbox, then a
                 non-blocking strong commit (value = epoch); its local flush
                 is deferred to the next call. K1 on the owner waits for the
                 commit and installs the record (``token_comm.xnuma``). The
                 sender must precede K1 in stream order: K1 spins on the
                 commits, and persistent K1/K2 CTAs can otherwise occupy every
                 SM before an unordered sender is scheduled.
* ``forwarder`` (forked after K1 inside the compute graph, beside K2): per
                 cross source, ``fsplit`` CTAs (experts split by id modulo fsplit) poll the
                 K2 per-expert progress counters; each newly completed expert's
                 rows are packed in completion order (16 B header + row) and
                 sent with one contiguous put to the source's return region;
                 a non-blocking strong commit counts completion. The local
                 flush of the previous epoch is deferred to the next call.
* ``scatter``   (after compute, before K3): wait until every cross owner has
                 committed ``fsplit`` times this epoch, then copy each returned
                 row to ``combine_output[token, slot]``.

Cross-call reuse: a source's next send happens after its previous call
completed, which needed every owner's completion commit, which an owner only
issues after its K2 consumed the inputs. An owner's next forward needs the
source's next dispatch, i.e. after the source finished its previous K3.

Rank-local combine (``layout.rlc``): an owner returns one BF16 partial per
(source token, owner) instead of one row per route. K1 counts each cross
source's routes per token from the record (the source cannot peer-store
them); the K2 contributor that
completes a partial writes it to the shadow's ``combine_output[token, s]``
(``s`` = first top-k slot of the token on this owner) and appends the
epoch-tagged entry ``epoch << 32 | token * topk + s`` to the source's queue
``rlcq``. The forwarder counts the source's tokens with a nonzero
route count (D partials; ``set_rlc_counts`` gives it the count array) and
CTA ``h`` sends queue positions h, h + fsplit, ... (< D) in queue order as
soon as they are tagged; the scatter recomputes D
from the source's own top-k and copies its rows into ``combine_output``; K3
does not wait on ready flags of cross owners.

Forwarder-side owner combine (``layout.ocomb``, K2 unchanged): forwarder
CTA ``h`` of a source owns that source's tokens t with t % fsplit == h. It
maps each local route (record entry) to its expert, and once every expert of
a token is complete it sums the token's shadow rows in ascending top-k slot
order in FP32, rounds to BF16 and sends that one partial with header
``token * topk + s`` (s = the token's first slot here). The scatter counts
this rank's tokens routed to the owner per fsplit class. K3 sums the owner
partials in ascending owner order, forming the same-NUMA owners' partials
from their route rows with the same rounding (rank-local contract).

Requirements: 8-warp K2 (``Sm120Fc2CombineKernel``), non-streaming K3,
``experts_per_rank <= 64``, inputs allocated contiguously in segment 0.
"""

import os
from dataclasses import dataclass
from typing import Tuple

import cutlass
import cutlass.cute as cute
from ..rank_local_reduce import load128, store128
import cutlass.utils
import torch
from cuda.bindings import driver as cuda
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T as mlir_T, dsl_user_op

from .xnuma_layout import CSCR_SMALL, SENDER_THREADS, XnumaLayout, select_xnuma_combine_k, select_xnuma_compact_shadow_co, select_xnuma_fuse_scatter_k3, select_xnuma_tile_fwd


def _up4k(value: int) -> int:
    return (value + 4095) // 4096 * 4096


@dsl_user_op
def _load128_cg(addr: Int64, *, loc=None, ip=None):
    """128-bit cache-global load (bypasses L1, coherent with L2 / RDMA NIC)."""
    value = llvm.inline_asm(
        llvm.StructType.get_literal([mlir_T.i32()] * 4),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(mlir_T.i32(), value, [i])) for i in range(4))


@dsl_user_op
def _bf16x2_to_f32x2(packed: Int32, *, loc=None, ip=None):
    """Convert packed bf16x2 (in u32) to (f32_lo, f32_hi) via hardware cvt."""
    value = llvm.inline_asm(
        llvm.StructType.get_literal([mlir_T.f32(), mlir_T.f32()]),
        [packed.ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $2; cvt.f32.bf16 $0, lo; cvt.f32.bf16 $1, hi; }",
        "=f,=f,r",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(mlir_T.f32(), value, [0])),
        Float32(llvm.extractvalue(mlir_T.f32(), value, [1])),
    )


@dsl_user_op
def _f32x2_to_bf16x2(f0: Float32, f1: Float32, *, loc=None, ip=None):
    """Pack two FP32 values into bf16x2 (low 16 bits = f0, high 16 bits = f1)."""
    value = llvm.inline_asm(
        mlir_T.i32(),
        [f0.ir_value(loc=loc, ip=ip), f1.ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        "=r,f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Int32(value)


@dsl_user_op
def _store128_cs(addr: Int64, v0: Int32, v1: Int32, v2: Int32, v3: Int32, *, loc=None, ip=None):
    """128-bit cache-streaming global store (avoids polluting L1/L2 with write-only output)."""
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            v0.ir_value(loc=loc, ip=ip),
            v1.ir_value(loc=loc, ip=ip),
            v2.ir_value(loc=loc, ip=ip),
            v3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_i64_cg(addr: Int64, *, loc=None, ip=None):
    """64-bit cache-global load (bypasses L1, coherent with L2 after sys fence)."""
    value = llvm.inline_asm(
        mlir_T.i64(),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.cg.b64 $0, [$1];",
        "=l,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Int64(value)


@dsl_user_op
def _lanemask_lt(*, loc=None, ip=None):
    """Bitmask of lanes strictly less than current lane (%lanemask_lt)."""
    value = llvm.inline_asm(
        mlir_T.i32(),
        [],
        "mov.u32 $0, %lanemask_lt;",
        "=r",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Int32(value)


@dsl_user_op
def _load64_cg(addr: Int64, *, loc=None, ip=None):
    """64-bit cache-global load (``ld.global.cg.v2.b32``), bypassing L1."""
    value = llvm.inline_asm(
        llvm.StructType.get_literal([mlir_T.i32(), mlir_T.i32()]),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(mlir_T.i32(), value, [0])),
        Int32(llvm.extractvalue(mlir_T.i32(), value, [1])),
    )


@dsl_user_op
def _load_f32_cg(addr: Int64, *, loc=None, ip=None):
    """32-bit float cache-global load (``ld.global.cg.f32``), bypassing L1."""
    value = llvm.inline_asm(
        mlir_T.f32(),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.cg.f32 $0, [$1];",
        "=f,l",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Float32(value)


@dsl_user_op
def _store64(addr: Int64, v0: Int32, v1: Int32, *, loc=None, ip=None):
    """64-bit global store (``st.global.v2.b32``)."""
    llvm.inline_asm(
        mlir_T.i32(),
        [addr.ir_value(loc=loc, ip=ip), v0.ir_value(loc=loc, ip=ip), v1.ir_value(loc=loc, ip=ip)],
        "st.global.v2.b32 [$1], {$2, $3}; mov.b32 $0, 0;",
        "=r,l,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_f32(addr: Int64, val: Float32, *, loc=None, ip=None):
    """32-bit float global store (``st.global.f32``)."""
    llvm.inline_asm(
        mlir_T.i32(),
        [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$1], $2; mov.b32 $0, 0;",
        "=r,l,f",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_bf16_scale_cg(addr: Int64, *, loc=None, ip=None):
    """Load 16-bit BF16 scale (``ld.global.cg.u16``) and widen to FP32 via <<16."""
    value = llvm.inline_asm(
        mlir_T.f32(),
        [addr.ir_value(loc=loc, ip=ip)],
        "{ .reg .u16 b; .reg .u32 u; ld.global.cg.u16 b, [$1]; cvt.u32.u16 u, b; shl.b32 u, u, 16; mov.b32 $0, u; }",
        "=f,l",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Float32(value)


@dsl_user_op
def _store_bf16_scale(addr: Int64, val: Float32, *, loc=None, ip=None):
    """Round FP32 scale to BF16 and store 16-bit (``st.global.b16``)."""
    llvm.inline_asm(
        mlir_T.i32(),
        [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 b; cvt.rn.bf16.f32 b, $2; st.global.b16 [$1], b; mov.b32 $0, 0; }",
        "=r,l,f",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _f32x4_to_e4m3x4(f0: Float32, f1: Float32, f2: Float32, f3: Float32, *, loc=None, ip=None):
    """Pack 4 FP32 values into 4 E4M3 bytes (byte 0=f0, 1=f1, 2=f2, 3=f3)."""
    value = llvm.inline_asm(
        mlir_T.i32(),
        [
            f0.ir_value(loc=loc, ip=ip),
            f1.ir_value(loc=loc, ip=ip),
            f2.ir_value(loc=loc, ip=ip),
            f3.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 p01, p23; cvt.rn.satfinite.e4m3x2.f32 p01, $2, $1; cvt.rn.satfinite.e4m3x2.f32 p23, $4, $3; mov.b32 $0, {p01, p23}; }",
        "=r,f,f,f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Int32(value)


@dsl_user_op
def _e4m3x4_to_f32x4(packed: Int32, *, loc=None, ip=None):
    """Unpack 4 E4M3 bytes (byte 0..3) into (f0, f1, f2, f3) FP32."""
    value = llvm.inline_asm(
        llvm.StructType.get_literal([mlir_T.f32(), mlir_T.f32(), mlir_T.f32(), mlir_T.f32()]),
        [packed.ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 p01, p23, h0, h1, h2, h3; .reg .b32 f01, f23; mov.b32 {p01, p23}, $4; cvt.rn.f16x2.e4m3x2 f01, p01; cvt.rn.f16x2.e4m3x2 f23, p23; mov.b32 {h0, h1}, f01; mov.b32 {h2, h3}, f23; cvt.f32.f16 $0, h0; cvt.f32.f16 $1, h1; cvt.f32.f16 $2, h2; cvt.f32.f16 $3, h3; }",
        "=f,=f,=f,=f,r",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(mlir_T.f32(), value, [0])),
        Float32(llvm.extractvalue(mlir_T.f32(), value, [1])),
        Float32(llvm.extractvalue(mlir_T.f32(), value, [2])),
        Float32(llvm.extractvalue(mlir_T.f32(), value, [3])),
    )


@dsl_user_op
def _f32_abs_max2(a: Float32, b: Float32, *, loc=None, ip=None):
    value = llvm.inline_asm(
        mlir_T.f32(),
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 aa, bb; abs.f32 aa, $1; abs.f32 bb, $2; max.f32 $0, aa, bb; }",
        "=f,f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Float32(value)


@dsl_user_op
def _f32_max2(a: Float32, b: Float32, *, loc=None, ip=None):
    value = llvm.inline_asm(
        mlir_T.f32(),
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "max.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Float32(value)


@dsl_user_op
def _shfl_xor_f32(val: Float32, mask: Int32, *, loc=None, ip=None):
    value = llvm.inline_asm(
        mlir_T.f32(),
        [val.ir_value(loc=loc, ip=ip), mask.ir_value(loc=loc, ip=ip)],
        "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
        "=f,f,r",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Float32(value)


@dsl_user_op
def _rcp_approx_f32(val: Float32, *, loc=None, ip=None):
    value = llvm.inline_asm(
        mlir_T.f32(),
        [val.ir_value(loc=loc, ip=ip)],
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Float32(value)


@dataclass(frozen=True)
class XnumaK1Config:
    """Compile-time constants for the K1 hooks in ``token_comm``."""

    epoch_addr: int
    dsig_addr: int
    inbox_addr: int
    record_bytes: int
    cross_sources: Tuple[int, ...]
    experts_per_rank: int
    tokens_per_rank: int
    k2tot_addr: int
    k2meta_addr: int
    # FlashInfer: packed EP16 dispatch (``XnumaLayout.pack``) is not ported;
    # kept as False so K1's compile-time branch folds away cleanly.
    pack: bool = False
    cross_mask: int = 0
    # Chunked dispatch (``XnumaLayout.chunks``): the inbox record of source j
    # (stride ``record_stride``) is followed by map[T] i32 at ``map_off``
    # (packed row | chunk << 24) and aux rows (scales | top-k weights,
    # ``aux_row_bytes`` each) by packed row at ``aux_off``; activation row p
    # lands at the shadow activation base once csig[j][chunk] reaches the epoch.
    chunks: int = 0
    record_stride: int = 0
    csig_addr: int = 0
    map_off: int = 0
    aux_off: int = 0
    aux_row_bytes: int = 0
    # Diagnostic (MEGAMOE_XNUMA_CHUNK_WAIT_ALL=1): K1 CTA 0 also waits for every
    # non-empty chunk before the dispatch barrier (the old serialization with
    # the chunked format).
    chunk_wait_all: bool = False
    # Flagged records (``XnumaLayout.rflags``): source j's record arrives as
    # epoch-tagged 8 B words at ``frx_addr + j * fstride`` without a commit;
    # CTA 0 polls offs + lists and writes the plain record (counts + lists)
    # into the inbox. Chunked: the pull polls the map / aux words it reads.
    # Span: CTA 0 also waits for the span's commit (dsig); the pull reads the
    # span as before.
    rflags: bool = False
    frx_addr: int = 0
    fstride: int = 0
    aux_words: int = 0
    xwait_done_addr: int = 0
    compact_rec: bool = False
    same_numa_gsync_addr: int = 0


@dataclass(frozen=True)
class XnumaK2RlcConfig:
    """Compile-time constants of the K2 rank-local return queue."""

    queue_addr: int
    count_addr: int
    epoch_addr: int
    cross_mask: int
    tokens_per_rank: int
    compact_shadow_co: bool = False
    combine_k: int = 0
    same_numa_slot: int = -1


# Forwarder / scatter rows in flight per CTA from this many tokens per rank.
COPY_ROWS_PREFILL = 4
COPY_ROWS_MIN_TOKENS = 512

_TABLE_FIELDS = 9  # per cross peer j: peer, send_span_dst, inbox_dst, dsig_dst, shadow_comb, ret_dst, done_dst, csig_dst, frx_dst

@dataclass(frozen=True)
class XnumaK2TileFwdConfig:
    """Compile-time constants for K2 per-tile streaming return (Opt 2b)."""

    queue_addr: int
    count_addr: int
    tile_done_addr: int
    epoch_addr: int
    cross_mask: int
    hidden_tiles: int
    max_routes: int
    bridge_slot_done_addr: int = 0
    bridge_seg1_offset: int = 0

# Flagged records: every 2**REFRESH_LOG2 calls the sender rewrites its whole
# flagged region (unused words with the previous epoch's tag), so no receive
# word is ever 2**32 calls old and a 32-bit tag cannot alias.
FLAG_REFRESH_LOG2 = 31


@dataclass(frozen=True)
class XnumaK2HeadPfConfig:
    """Compile-time constants for K2 idle-window active-expert FC2 L2 prefetch."""

    epoch_addr: int
    k2meta_addr: int
    k2tot_addr: int
    fc2_addr: int
    fc2_per_exp: int
    num_experts: int
    max_bytes: int
    max_ctas: int = 16
    budget_ns: int = 12000
    check_stride: int = 8


class XnumaTransport:
    def __init__(self, tester, session, layout: XnumaLayout, *, region: XnumaLayout = None,
                 epoch: torch.Tensor = None, input_regions=None, zero_reserved: bool = True):
        """``layout`` is this call shape. Optional FlashInfer arguments:

        * ``region``: layout whose offsets/strides place the reserved control
          region (default ``layout``). Transports of different token buckets
          sharing one workspace pass the same, largest region so every signal
          word and commit-source word keeps a fixed address. It must carry the
          call layout's optional regions (same ``chunks`` if chunked, ``ocomb``
          / ``rlc`` / ``rflags`` if used).
        * ``epoch``: shared device epoch (default: a private one). GIN commits
          are signal-adds keyed by source word, so transports sharing a region
          must also share the epoch.
        * ``input_regions``: input tensors sent as separate puts by the span
          dispatch (default: one span from the first to the last input buffer).
        * ``zero_reserved``: clear the control region (only before first use).
        """
        self.tester = tester
        self.session = session
        self.layout = layout
        region = layout if region is None else region
        if (region.world, region.n_cross, region.experts_per_rank, region.topk, region.hidden,
                region.fsplit) != (layout.world, layout.n_cross, layout.experts_per_rank,
                                   layout.topk, layout.hidden, layout.fsplit) or (
                region.tokens_per_rank < layout.tokens_per_rank):
            raise ValueError("xnuma region layout does not cover the call layout")
        if (layout.chunks and region.chunks != layout.chunks) or (layout.ocomb and not region.ocomb) or (
                layout.rlc and not region.rlc) or (layout.rflags and not region.rflags):
            raise ValueError("xnuma region layout lacks the call layout's chunk / combine / rflags regions")
        if layout.rflags and not layout.chunks and "fsx" not in region.offsets:
            raise ValueError("xnuma region layout lacks the span rflags scratch region (fsx)")
        if layout.pack:
            raise ValueError("xnuma packed dispatch (XnumaLayout.pack) is not supported in FlashInfer")
        if not layout.direct_ret and region.direct_ret:
            raise ValueError("xnuma region layout uses direct_ret (ret_stride=0) but call layout needs ret buffer")
        if not layout.direct_ret and layout.ret_stride > region.ret_stride:
            raise ValueError("xnuma region layout ret_stride is smaller than the call layout")
        if not layout.direct_ret and layout.stage_stride > region.stage_stride:
            raise ValueError("xnuma region layout stage_stride is smaller than the call layout")
        if layout.record_stride > region.record_stride:
            raise ValueError("xnuma region layout record_stride is smaller than the call layout")
        self.region = region
        shadow = session.shadow
        me = tester.rank
        self.rank = me
        self.cross = shadow.cross_peers(me)
        if len(self.cross) != layout.n_cross:
            raise ValueError("layout n_cross differs from the topology")
        k2 = tester._kernel_k2
        from ..kernel_fc2_combine import Sm120Fc2CombineKernel
        from ..kernel_fc2_combine_n16_dual import Sm120Fc2CombineN16DualGroupKernel
        from ..megamoe_kernel import Sm120MegaMoEMxfp8SwapABKernel

        if type(k2) not in (
            Sm120Fc2CombineKernel,
            Sm120Fc2CombineN16DualGroupKernel,
            Sm120MegaMoEMxfp8SwapABKernel,
        ):
            raise RuntimeError(
                "p2p_split needs Sm120Fc2CombineKernel, "
                "Sm120Fc2CombineN16DualGroupKernel, or fused Sm120MegaMoEMxfp8SwapABKernel"
            )
        if layout.rlc and type(k2) is not Sm120Fc2CombineKernel:
            raise RuntimeError("p2p_split rank_local_combine needs the 8-warp K2 (Sm120Fc2CombineKernel)")
        if layout.hidden % int(k2.mma_tiler[0]):
            raise RuntimeError("hidden must be a multiple of the K2 M tile")
        self.hidden_tiles = layout.hidden // int(k2.mma_tiler[0])
        self.compute_warps = len(k2.compute_warp_id)

        arena = session.p2p.base
        self.reserved = arena + session.reserved_offset
        if region.reserved_bytes > session.reserved_bytes:
            raise RuntimeError("p2p_split reserved region is smaller than the xnuma layout")
        if zero_reserved:
            session.reserved_view(0, region.reserved_bytes).zero_()
        off = region.offsets
        self.addr = {name: self.reserved + value for name, value in off.items()}

        inputs = (tester.my_activation, tester.my_activation_sf, tester.my_topk_idx, tester.my_topk_weights)
        span_lo = min(int(t.data_ptr()) for t in inputs)
        span_hi = max(int(t.data_ptr()) + t.numel() * t.element_size() for t in inputs)
        combine = tester.combine_output
        co_lo = int(combine.data_ptr())
        co_hi = co_lo + combine.numel() * combine.element_size()
        if not (arena <= span_lo and span_hi <= self.reserved and (co_hi <= span_lo or co_lo >= span_hi)):
            raise RuntimeError("xnuma needs the input buffers contiguous in segment 0, disjoint from combine_output")
        self._compact_shadow_co = select_xnuma_compact_shadow_co(rlc=layout.rlc)
        self._fuse_scatter_k3 = select_xnuma_fuse_scatter_k3(
            layout.tokens_per_rank, layout.world, layout.hidden, ocomb=layout.ocomb
        )
        _exp_combine_k = select_xnuma_combine_k(
            rlc=layout.rlc,
            ocomb=layout.ocomb,
            direct_ret=layout.direct_ret,
            fuse_scatter_k3=self._fuse_scatter_k3,
            compact_shadow_co=self._compact_shadow_co,
            world=layout.world,
            n_cross=layout.n_cross,
            topk=layout.topk,
        )
        _n_same = layout.world - layout.n_cross
        _actual_ck = int(combine.shape[1]) if combine.ndim == 3 else -1
        if (
            combine.ndim != 3
            or int(combine.shape[0]) != layout.tokens_per_rank
            or int(combine.shape[2]) != layout.hidden
            or combine.dtype != torch.bfloat16
            or not (
                _actual_ck == layout.topk
                or (_exp_combine_k < layout.topk and _n_same <= _actual_ck <= layout.topk)
            )
        ):
            raise RuntimeError(
                f"xnuma expects a per-slot BF16 combine_output with dim-1 in ({_exp_combine_k}, {layout.topk}), got {tuple(combine.shape)}"
            )
        self._combine_k = _actual_ck
        self._compact_same_numa_co = _actual_ck < layout.topk
        _same_mask = ((1 << layout.world) - 1) ^ sum(1 << p for p in self.cross)
        self._same_numa_slot = (
            bin(_same_mask & ((1 << self.rank) - 1)).count("1")
            if self._compact_same_numa_co
            else -1
        )
        shadow_co_bytes = (
            layout.tokens_per_rank * layout.hidden * 2
            if self._compact_shadow_co
            else combine.numel() * combine.element_size()
        )
        if (span_hi - arena) > session.segment_bytes or (co_lo - arena + shadow_co_bytes) > session.segment_bytes:
            raise RuntimeError(
                f"xnuma shadow segment too small: span_end={span_hi - arena}, "
                f"shadow_co_end={co_lo - arena + shadow_co_bytes}, segment_bytes={session.segment_bytes}"
            )
        self.span_lo, self.span_bytes = span_lo, span_hi - span_lo
        if input_regions is None:
            regions = ((span_lo, span_hi - span_lo),)
        else:
            regions = []
            for t in input_regions:
                if not t.is_contiguous():
                    raise RuntimeError("xnuma input regions must be contiguous")
                regions.append((int(t.data_ptr()), t.numel() * t.element_size()))
            if any(not (span_lo <= lo and lo + n <= span_hi) for lo, n in regions):
                raise RuntimeError("xnuma input regions must lie inside the input span")
        # (source address, offset inside segment 0, bytes).
        self.input_regions = tuple((lo, lo - arena, n) for lo, n in regions if n > 0)
        self.combine_addr = co_lo
        # Chunked dispatch: activation rows land at the activation offset of
        # the owner's shadow-of-me segment (table field 1 is the segment base).
        self.act_off = int(tester.my_activation.data_ptr()) - arena
        self.sf_addr = int(tester.my_activation_sf.data_ptr())
        self.w_addr = int(tester.my_topk_weights.data_ptr())
        if layout.chunks:
            sf = tester.my_activation_sf
            sf_off = self.sf_addr - span_lo
            if not (int(tester.my_activation.data_ptr()) == span_lo
                    and tester.my_activation.element_size() == 1
                    and sf.shape[-1] * sf.element_size() == layout.sf_row_bytes
                    and (layout.hidden // 8) % SENDER_THREADS == 0
                    and sf_off % 16 == 0 and sf_off >= layout.tokens_per_rank * layout.hidden
                    and sf_off + layout.pack_small_bytes <= self.span_bytes):
                raise RuntimeError("xnuma chunked dispatch: unsupported input span layout")

        stride = region.ret_stride
        rows = []
        for j, peer in enumerate(self.cross):
            mine_on_peer = shadow.segment_of(peer, me) - 1  # my slot index on that peer
            rows.append([
                peer,
                arena + session.segment_offset(mine_on_peer + 1),  # owner's shadow-of-me (segment base)
                self.addr["inbox"] + mine_on_peer * region.record_stride,
                self.addr["dsig"] + mine_on_peer * 8,
                arena + session.segment_offset(j + 1) + (co_lo - arena),  # local shadow of source peer
                self.addr["ret"] + mine_on_peer * region.fsplit * stride,  # source's return region for me
                self.addr["done"] + mine_on_peer * 8,
                self.addr["csig"] + mine_on_peer * region.chunks * 8 if region.chunks else 0,
                self.addr["frx"] + mine_on_peer * region.fstride if region.rflags else 0,
            ])
        self.table = torch.tensor([v for row in rows for v in row], dtype=torch.int64, device="cuda")
        self._fuse_bump = True
        self.epoch = (
            torch.full((1,), 1, dtype=torch.int64, device="cuda")
            if epoch is None
            else epoch
        )
        self.scatter_done_cnt = torch.zeros((1,), dtype=torch.int32, device="cuda")
        self.xwait_done = torch.zeros((1,), dtype=torch.int64, device="cuda")
        self.same_numa_gsync = torch.zeros((1,), dtype=torch.int32, device="cuda")
        self.forward_stream = torch.cuda.Stream()
        # Rank-local combine: device address of K1's per-(source, token) route
        # counts (shared workspace, allocated after this transport compiles).
        self.rlc_counts = torch.zeros((1,), dtype=torch.int64, device="cuda")
        # t=0 FC1 weight L2 prefetch descriptor: [fc1_w_addr, fc1_w_nbytes].
        self.t0_pf_info = torch.zeros((2,), dtype=torch.int64, device="cuda")
        # Zero-copy scatter_index + scatter_k3 combine (Opt 2c): eliminates the
        # ret -> combine_output BF16 copy for large non-OC decode/prefill sizes
        # (default ON for T >= 128 when not RLC/OC; env 0/1 overrides).
        # self._fuse_scatter_k3 already resolved above via select_xnuma_fuse_scatter_k3.
        self._rlc_ready_addr = (
            int(tester.rank_combine_ready.data_ptr())
            if (layout.rlc and getattr(tester, "rank_combine_ready", None) is not None)
            else 0
        )
        self._fused_k3_output_ptr = 0
        self.ret_ptrs = (
            torch.zeros((layout.max_routes,), dtype=torch.int64, device="cuda")
            if self._fuse_scatter_k3
            else None
        )
        _sr_env = os.environ.get("MEGAMOE_XNUMA_STREAM_RET", "1").strip().lower()
        self._stream_ret = (
            _sr_env not in ("0", "false", "no", "off")
            and self.region is self.layout
            and self._fuse_scatter_k3
            and layout.rlc
            and layout.fsplit == 1
            and not layout.ocomb
            and not layout.direct_ret
            and layout.tokens_per_rank >= 512
        )
        self._sm_count = int(
            torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        )
        if self._stream_ret:
            self.tok_landed = torch.zeros(
                (layout.tokens_per_rank,), dtype=torch.int32, device="cuda"
            )
            self.ready_toks = torch.zeros(
                (layout.tokens_per_rank,), dtype=torch.int64, device="cuda"
            )
            self.ready_tail = torch.zeros((1,), dtype=torch.int32, device="cuda")
            self.idx_done_cnt = torch.zeros((1,), dtype=torch.int32, device="cuda")
            self.k3_work = torch.zeros((1,), dtype=torch.int32, device="cuda")
        else:
            self.tok_landed = None
            self.ready_toks = None
            self.ready_tail = None
            self.idx_done_cnt = None
            self.k3_work = None
        # Per-tile streaming return queue (Opt 2b): K2 pushes each completed
        # N-tile's cross-NUMA routes as soon as all hidden_tiles finish,
        # eliminating whole-expert waits and hot-expert end-of-K2 NIC bursts.
        self._tile_fwd = select_xnuma_tile_fwd(
            layout.world, layout.tokens_per_rank, layout.rlc, layout.ocomb
        )
        if layout.tile_fwd and not self._tile_fwd:
            raise RuntimeError("XnumaLayout.tile_fwd=True but forwarder_tile_kernel is disabled")
        if layout.direct_ret and not self._tile_fwd:
            raise RuntimeError("XnumaLayout.direct_ret=True requires forwarder_tile_kernel")
        if self._tile_fwd:
            self.tile_retq = torch.zeros(
                (layout.world, layout.max_routes), dtype=torch.int64, device="cuda"
            )
            self.tile_retq_cnt = torch.zeros(
                (layout.world,), dtype=torch.int32, device="cuda"
            )
            _k2_n = int(k2.mma_tiler[1])
            _pool_cap = int(
                getattr(
                    k2,
                    "pool_token_capacity",
                    layout.world * layout.max_routes + layout.experts_per_rank * _k2_n,
                )
            )
            self.tile_done_cnt = torch.zeros(
                (_pool_cap + 16,), dtype=torch.int32, device="cuda"
            )
        else:
            self.tile_retq = None
            self.tile_retq_cnt = None
            self.tile_done_cnt = None
        self._compile()

    # -- configs for the K1/K2 hooks ------------------------------------------
    def k1_config(self) -> XnumaK1Config:
        L = self.layout
        return XnumaK1Config(
            epoch_addr=int(self.epoch.data_ptr()), dsig_addr=self.addr["dsig"], inbox_addr=self.addr["inbox"],
            record_bytes=L.record_bytes, cross_sources=tuple(self.cross), experts_per_rank=L.experts_per_rank,
            tokens_per_rank=L.tokens_per_rank, k2tot_addr=self.addr["k2tot"], k2meta_addr=self.addr["k2meta"],
            cross_mask=sum(1 << p for p in self.cross),
            chunks=L.chunks, record_stride=self.region.record_stride,
            csig_addr=self.addr.get("csig", 0), map_off=L.record_bytes, aux_off=L.record_bytes + L.map_bytes,
            aux_row_bytes=L.aux_row_bytes,
            chunk_wait_all=False,
            rflags=L.rflags, frx_addr=self.addr.get("frx", 0), fstride=self.region.fstride if L.rflags else 0,
            aux_words=L.aux_row_bytes // 4,
            xwait_done_addr=int(self.xwait_done.data_ptr()),
            compact_rec=bool(L.compact_rec),
            same_numa_gsync_addr=int(self.same_numa_gsync.data_ptr()),
        )

    def set_rlc_counts(self, addr: int) -> None:
        """Rank-local combine: address of the int32 route counts
        ``[world * tokens_per_rank]`` (K1's ``rank_combine_route_count``).
        The K2 finalizer resets only same-NUMA sources' counts; ``bump``
        resets the cross-NUMA sources' ones before the next K1."""
        self.rlc_counts.fill_(int(addr))

    def set_t0_prefetch_weight(self, addr: int, nbytes: int) -> None:
        """Set the local FC1 weight base address and byte length for t=0
        L2 prefetching co-scheduled with the xnuma sender kernel."""
        self.t0_pf_info[0] = int(addr)
        self.t0_pf_info[1] = int(nbytes)

    def k2_head_pf_config(self, fc2_addr: int, fc2_bytes: int):
        """K2 idle-window active-expert FC2 weight L2 prefetch config.

        Default-on for non-chunked EP8 decode (``1 <= T <= 64``): uses a short
        wall-clock budget on a throttled CTA subset right after ``k1_dbar``
        publishes ``k2tot``, parking active FC2 weights in L2 without
        contending with K1's HBM-bound GEMM. Set ``MEGAMOE_K2_HEAD_PF_MB=0``
        to disable, or ``> 0`` to override."""
        L = self.layout
        if (
            L.world == 8
            and L.chunks == 0
            and 1 <= L.tokens_per_rank <= 64
            and getattr(getattr(self.tester, "kernel_config", None), "weight_eviction_policy", "default") == "evict_first"
        ):
            if L.tokens_per_rank <= 32:
                mb, default_us, default_ctas = 36.0, "12", "16"
            else:
                mb, default_us, default_ctas = 24.0, "6", "16"
        else:
            return None
        E = int(L.experts_per_rank)
        if mb <= 0.0 or E > 250 or int(fc2_bytes) <= 0:
            return None
        fc2_per = int(fc2_bytes) // E
        if fc2_per <= 0:
            return None
        max_bytes = (int(mb * 1024 * 1024) // 128) * 128
        budget_ns = int(float(default_us) * 1000.0)
        max_ctas = max(0, int(default_ctas))
        poll = 8
        return XnumaK2HeadPfConfig(
            epoch_addr=int(self.epoch.data_ptr()),
            k2meta_addr=int(self.addr["k2meta"]),
            k2tot_addr=int(self.addr["k2tot"]),
            fc2_addr=int(fc2_addr),
            fc2_per_exp=fc2_per,
            num_experts=E,
            max_bytes=max_bytes,
            max_ctas=max_ctas,
            budget_ns=budget_ns,
            check_stride=poll,
        )
    def k2_rlc_config(self):
        """K2 return-queue constants for rank-local combine (None if off)."""
        L = self.layout
        if not L.rlc:
            return None
        return XnumaK2RlcConfig(
            queue_addr=self.addr["rlcq"], count_addr=self.addr["rlcn"],
            epoch_addr=int(self.epoch.data_ptr()),
            cross_mask=sum(1 << p for p in self.cross), tokens_per_rank=L.tokens_per_rank,
            compact_shadow_co=self._compact_shadow_co,
            combine_k=self._combine_k,
            same_numa_slot=self._same_numa_slot,
        )

    def k2_tile_fwd_config(self):
        """K2 per-tile streaming return config (None when disabled)."""
        if not self._tile_fwd:
            return None
        L = self.layout
        return XnumaK2TileFwdConfig(
            queue_addr=int(self.tile_retq.data_ptr()),
            count_addr=int(self.tile_retq_cnt.data_ptr()),
            tile_done_addr=int(self.tile_done_cnt.data_ptr()),
            epoch_addr=int(self.epoch.data_ptr()),
            cross_mask=sum(1 << p for p in self.cross),
            hidden_tiles=self.hidden_tiles,
            max_routes=L.max_routes,
        )

    @property
    def k2_progress_addr(self) -> int:
        return self.addr["k2cnt"]

    # -- kernels ----------------------------------------------------------------
    def _compile(self) -> None:
        if self.layout.ocomb and (self.layout.row_bytes // 8) % 128:
            raise RuntimeError("xnuma owner combine needs hidden * 2 / 8 to be a multiple of 128")
        from .nccl import device as gin
        from .nccl import session as nccl_session

        L = self.layout
        RG = self.region  # control-region placement (== L unless shared)
        E, T, TOPK = L.experts_per_rank, L.tokens_per_rank, L.topk
        N, FS = L.n_cross, L.fsplit
        REC_I32, REC_B = L.record_i32, L.record_bytes  # record content
        COMPACT_REC = bool(L.compact_rec)
        REC_S = RG.record_stride  # inbox / txrec stride (record + map + aux if chunked)
        ROW, SLOT, MAXR = L.row_bytes, L.slot_bytes, L.max_routes
        FP8_COMBINE = bool(L.fp8_combine)
        FP8_SC_B = int(L.fp8_scale_bytes)
        COMPACT_SHADOW_CO = bool(self._compact_shadow_co)
        COMBINE_K = int(self._combine_k)
        SAME_MASK = ((1 << L.world) - 1) ^ sum(1 << p for p in self.cross)
        H = L.hidden
        FP8_NBLK = H // 32
        STRIDE = RG.ret_stride
        STAGE_STRIDE = RG.stage_stride
        STAGE_RING = L.effective_stage_ring_slots
        DIRECT_RET = bool(L.direct_ret)
        REGIONS = self.input_regions
        ACT_OFF = self.act_off
        HTNW = self.hidden_tiles * self.compute_warps
        A = dict(self.addr)
        TABLE = int(self.table.data_ptr())
        EPOCH = int(self.epoch.data_ptr())
        SPAN_LO, SPAN_B = self.span_lo, self.span_bytes
        import os

        # Sender GIN calls dominate it at decode sizes: flush the slot every
        # QUIET_EVERY calls and send the record with its commit in one put.
        QUIET_EVERY = 32
        FUSED_COMMIT = True
        WARP_SPEC_SENDER = (
            not L.pack
            and not L.rflags
            and L.chunks == 0
            and E <= 128
        )
        SMEM_RECORD = WARP_SPEC_SENDER
        FWD_FUSED_COMMIT = True
        FWD_SKIP_EMPTY = True
        PDL_SCATTER_K3 = True
        self._pdl_scatter_k3 = True
        # Co-schedule t=0 FC1 weight prefetch.global.L2 with non-chunked decode
        # sender (L.chunks == 0 and 4 <= T <= 64) to warm L2 before K1 starts.
        # Disabled for T <= 2 (few active experts) and chunked/prefill sizes.
        FUSE_BUMP = bool(self._fuse_bump)
        SCATTER_DONE = int(self.scatter_done_cnt.data_ptr())
        if (L.chunks == 0 and 1 <= L.tokens_per_rank <= 64) or (
            L.world >= 16 and 1 <= L.tokens_per_rank <= 64
        ):
            _l2_mb = float(torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size) / (1024.0 * 1024.0)
            _evict = getattr(getattr(self.tester, "kernel_config", None), "weight_eviction_policy", "default")
            if _l2_mb <= 0:
                _t0_pf_mb = 48.0
            elif _l2_mb >= 120.0:
                # Large-L2 SM120 (e.g. 128 MB RTX PRO 6000D, 192 MB RTX PRO 6000): scale at 75% of L2.
                _t0_pf_mb = 0.75 * _l2_mb
            elif L.tokens_per_rank >= 32 and _evict == "evict_first":
                _t0_pf_mb = 1.0 * _l2_mb
            else:
                _t0_pf_mb = 0.5 * _l2_mb
        else:
            _t0_pf_mb = 0.0
        T0_PF_BYTES = (int(_t0_pf_mb * 1024 * 1024) // 128) * 128
        T0_PF_CTAS = 48
        T0_PF_INFO = int(self.t0_pf_info.data_ptr())
        _t0_pf_mode = "active" if T <= 8 else ("active_fill" if (L.world >= 16 or T <= 16) else "linear")
        T0_PF_ACTIVE = bool(T0_PF_BYTES > 0 and E <= 64 and _t0_pf_mode != "linear")
        T0_PF_FILL = bool(_t0_pf_mode == "active_fill")
        ME_RANK = int(self.rank)
        from ..sm120_ptx_helpers import prefetch_global_l2 as _pf_l2
        TOPK_ADDR = int(self.tester.my_topk_idx.data_ptr())
        from .. import phase_stamps as _ps
        from ..split_timestamp import read_globaltimer as _gt

        @cute.jit
        def pstamp(tid, name: cutlass.Constexpr):
            if cutlass.const_expr(_ps.ENABLED):
                if tid == Int32(0):
                    _ps.stamp(name, _gt())
        CO = self.combine_addr
        RLC_COUNTS = int(self.rlc_counts.data_ptr())
        RLC = bool(L.rlc)
        OC = bool(L.ocomb)
        TILE_FWD = bool(self._tile_fwd)
        TILE_RETQ = int(self.tile_retq.data_ptr()) if TILE_FWD else 0
        TILE_RETQ_CNT = int(self.tile_retq_cnt.data_ptr()) if TILE_FWD else 0
        TILE_FWD_B = min(
            4 if (L.world <= 8 and L.tokens_per_rank <= 32) else 8,
            L.scratch_bytes // 4 - 2,
        )
        TL = L.ocomb_tokens
        CTL = (TL + 127) // 128
        OC_PAIR = 2  # ocomb tokens reduced per pass
        OC_B = L.scratch_bytes // 4 - 8  # ocomb batch: scr[0:2] done mask, [2:6] warp counts, [8:] batch
        WORLD = L.world
        RLC_B = L.scratch_bytes // 4 - 5  # rlc forwarder batch (entries per put) | count | 4 warp sums
        RLC_SMEM_B = min(RLC_B, 512)
        CH = (T * TOPK + 127) // 128  # sender: routes per thread
        ROW8 = ROW // 8
        UNROLL = ROW8 // 128 if ROW8 % 128 == 0 else 0
        half_masks_0 = [sum(1 << e for e in range(min(E, 48)) if e % FS != h) for h in range(FS)]
        half_masks_1 = [sum(1 << (e - 48) for e in range(48, min(E, 96)) if e % FS != h) for h in range(FS)]
        half_masks_2 = [sum(1 << (e - 96) for e in range(96, E) if e % FS != h) for h in range(FS)]
        full_mask_0 = (1 << min(E, 48)) - 1
        full_mask_1 = (1 << max(0, min(E, 96) - 48)) - 1
        full_mask_2 = (1 << max(0, E - 96)) - 1
        cross_mask = sum(1 << p for p in self.cross)

        class _Obj:
            pass

        tx, fw, rx = _Obj(), _Obj(), _Obj()
        for obj, role in ((tx, "dispatch_tx"), (fw, "return_tx"), (rx, "return_rx")):
            obj.hybrid_force_ibgda_mask = cross_mask
            gin.bind(obj, role, session=self.session)

        def ptr(dtype, addr, align):
            return cute.make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=align)

        def u8(addr, n):
            return cute.make_tensor(ptr(cutlass.Uint8, addr, 16), cute.make_layout(Int32(n)))

        @cute.jit
        def tbl(j, field: cutlass.Constexpr):
            t = cute.make_tensor(ptr(Int64, Int64(TABLE), 8), cute.make_layout(N * _TABLE_FIELDS))
            return t[j * Int32(_TABLE_FIELDS) + Int32(field)]

        @cute.jit
        def copy_row(dst, src, tid):
            d = cute.make_tensor(ptr(Int64, dst, 16), cute.make_layout(ROW8))
            s = cute.make_tensor(ptr(Int64, src, 16), cute.make_layout(ROW8))
            if cutlass.const_expr(UNROLL > 0):
                vals = [s[tid + Int32(128 * k)] for k in range(UNROLL)]
                for k in cutlass.range_constexpr(UNROLL):
                    d[tid + Int32(128 * k)] = vals[k]
            else:
                x = tid
                while x < Int32(ROW8):
                    d[x] = s[x]
                    x = x + Int32(128)

        # Rows in flight per CTA in the forwarder / scatter copies (all loads
        # of RB rows are issued before their stores). One 10 KB row per
        # 128-thread CTA leaves the copy latency bound at prefill sizes;
        # decode calls keep one row (4 rows measured +0.9 % at EP8 T64).
        # MEGAMOE_XNUMA_COPY_ROWS (diagnostic) overrides.
        RB_COPY = COPY_ROWS_PREFILL if T >= COPY_ROWS_MIN_TOKENS else 1
        RB_COPY = max(1, RB_COPY) if UNROLL > 0 else 1

        def copy_rows(dsts, srcs, tid):
            """Trace-time helper: copy len(srcs) rows (RB_COPY > 1 needs UNROLL)."""
            if len(srcs) == 1:
                copy_row(dsts[0], srcs[0], tid)
                return
            vals = []
            for s_addr in srcs:
                s = cute.make_tensor(ptr(Int64, s_addr, 16), cute.make_layout(ROW8))
                for k in range(UNROLL):
                    vals.append(s[tid + Int32(128 * k)])
            for r, d_addr in enumerate(dsts):
                d = cute.make_tensor(ptr(Int64, d_addr, 16), cute.make_layout(ROW8))
                for k in range(UNROLL):
                    d[tid + Int32(128 * k)] = vals[r * UNROLL + k]

        ROW16 = ROW // 16
        UNROLL16 = ROW16 // 128 if ROW16 % 128 == 0 else 0
        FWD_MIN_BATCH = 16


        @cute.jit
        def _load_fp8_sc_cg(addr):
            if cutlass.const_expr(FP8_SC_B == 2):
                return _load_bf16_scale_cg(addr)
            else:
                return _load_f32_cg(addr)

        @cute.jit
        def _store_fp8_sc_and_inv(addr, mx, lane4):
            sc = mx * Float32(1.0 / 448.0)
            inv = Float32(0.0)
            if mx > Float32(0.0):
                inv = Float32(448.0) * _rcp_approx_f32(mx)
            if lane4 == Int32(0):
                if cutlass.const_expr(FP8_SC_B == 2):
                    _store_bf16_scale(addr, sc)
                else:
                    _store_f32(addr, sc)
            return inv

        @cute.jit
        def quant_row_bf16_to_fp8(dst, src, tid):
            # 128 threads = 32 groups of 4 lanes; each 4-lane group quantizes
            # one 32-element block (8 BF16 elements per lane -> 8 E4M3 bytes,
            # plus 1 FP32 scale at dst + H + blk * 4).
            lane4 = tid & Int32(3)
            blk0 = tid >> Int32(2)
            elem0 = blk0 * Int32(32) + lane4 * Int32(8)
            if cutlass.const_expr(FP8_NBLK % 32 == 0):
                NSTEPS = FP8_NBLK // 32
                ws = []
                for step in cutlass.range_constexpr(NSTEPS):
                    elem = Int32(step * 1024) + elem0
                    ws.append(_load128_cg(src + Int64(elem) * Int64(2)))
                for step in cutlass.range_constexpr(NSTEPS):
                    blk = Int32(step * 32) + blk0
                    elem = Int32(step * 1024) + elem0
                    w0, w1, w2, w3 = ws[step]
                    f0, f1 = _bf16x2_to_f32x2(w0)
                    f2, f3 = _bf16x2_to_f32x2(w1)
                    f4, f5 = _bf16x2_to_f32x2(w2)
                    f6, f7 = _bf16x2_to_f32x2(w3)
                    m01 = _f32_abs_max2(f0, f1)
                    m23 = _f32_abs_max2(f2, f3)
                    m45 = _f32_abs_max2(f4, f5)
                    m67 = _f32_abs_max2(f6, f7)
                    mx = _f32_max2(_f32_max2(m01, m23), _f32_max2(m45, m67))
                    mx = _f32_max2(mx, _shfl_xor_f32(mx, Int32(1)))
                    mx = _f32_max2(mx, _shfl_xor_f32(mx, Int32(2)))
                    inv = _store_fp8_sc_and_inv(dst + Int64(H) + Int64(blk) * Int64(FP8_SC_B), mx, lane4)
                    p0 = _f32x4_to_e4m3x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv)
                    p1 = _f32x4_to_e4m3x4(f4 * inv, f5 * inv, f6 * inv, f7 * inv)
                    _store64(dst + Int64(elem), p0, p1)
            else:
                blk = blk0
                while blk < Int32(FP8_NBLK):
                    elem = blk * Int32(32) + lane4 * Int32(8)
                    w0, w1, w2, w3 = _load128_cg(src + Int64(elem) * Int64(2))
                    f0, f1 = _bf16x2_to_f32x2(w0)
                    f2, f3 = _bf16x2_to_f32x2(w1)
                    f4, f5 = _bf16x2_to_f32x2(w2)
                    f6, f7 = _bf16x2_to_f32x2(w3)
                    m01 = _f32_abs_max2(f0, f1)
                    m23 = _f32_abs_max2(f2, f3)
                    m45 = _f32_abs_max2(f4, f5)
                    m67 = _f32_abs_max2(f6, f7)
                    mx = _f32_max2(_f32_max2(m01, m23), _f32_max2(m45, m67))
                    mx = _f32_max2(mx, _shfl_xor_f32(mx, Int32(1)))
                    mx = _f32_max2(mx, _shfl_xor_f32(mx, Int32(2)))
                    inv = _store_fp8_sc_and_inv(dst + Int64(H) + Int64(blk) * Int64(FP8_SC_B), mx, lane4)
                    p0 = _f32x4_to_e4m3x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv)
                    p1 = _f32x4_to_e4m3x4(f4 * inv, f5 * inv, f6 * inv, f7 * inv)
                    _store64(dst + Int64(elem), p0, p1)
                    blk = blk + Int32(32)

        @cute.jit
        def _quant_store_step(d_addr, blk, elem, lane4, w0, w1, w2, w3):
            f0, f1 = _bf16x2_to_f32x2(w0)
            f2, f3 = _bf16x2_to_f32x2(w1)
            f4, f5 = _bf16x2_to_f32x2(w2)
            f6, f7 = _bf16x2_to_f32x2(w3)
            m01 = _f32_abs_max2(f0, f1)
            m23 = _f32_abs_max2(f2, f3)
            m45 = _f32_abs_max2(f4, f5)
            m67 = _f32_abs_max2(f6, f7)
            mx = _f32_max2(_f32_max2(m01, m23), _f32_max2(m45, m67))
            mx = _f32_max2(mx, _shfl_xor_f32(mx, Int32(1)))
            mx = _f32_max2(mx, _shfl_xor_f32(mx, Int32(2)))
            inv = _store_fp8_sc_and_inv(d_addr + Int64(H) + Int64(blk) * Int64(FP8_SC_B), mx, lane4)
            p0 = _f32x4_to_e4m3x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv)
            p1 = _f32x4_to_e4m3x4(f4 * inv, f5 * inv, f6 * inv, f7 * inv)
            _store64(d_addr + Int64(elem), p0, p1)

        def quant_rows_bf16_to_fp8(dsts, srcs, tid):
            """Trace-time helper: batch-quantize len(srcs) rows with hoisted loads for max MLP."""
            if len(srcs) == 1 or FP8_NBLK % 32 != 0:
                for d_addr, s_addr in zip(dsts, srcs):
                    quant_row_bf16_to_fp8(d_addr, s_addr, tid)
                return
            lane4 = tid & Int32(3)
            blk0 = tid >> Int32(2)
            elem0 = blk0 * Int32(32) + lane4 * Int32(8)
            NSTEPS = FP8_NBLK // 32
            all_ws = []
            for s_addr in srcs:
                for step in range(NSTEPS):
                    elem = Int32(step * 1024) + elem0
                    all_ws.append(_load128_cg(s_addr + Int64(elem) * Int64(2)))
            for r, d_addr in enumerate(dsts):
                for step in range(NSTEPS):
                    blk = Int32(step * 32) + blk0
                    elem = Int32(step * 1024) + elem0
                    w0, w1, w2, w3 = all_ws[r * NSTEPS + step]
                    _quant_store_step(d_addr, blk, elem, lane4, w0, w1, w2, w3)

        @cute.jit
        def dequant_row_fp8_to_bf16(dst, src, tid):
            copy_atom_out = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
            )
            out_regs = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            base_h = tid * Int32(8)
            while base_h < Int32(H):
                p0, p1 = _load64_cg(src + Int64(base_h))
                sc = _load_fp8_sc_cg(src + Int64(H) + Int64(base_h >> Int32(5)) * Int64(FP8_SC_B))
                f0, f1, f2, f3 = _e4m3x4_to_f32x4(p0)
                f4, f5, f6, f7 = _e4m3x4_to_f32x4(p1)
                out_regs[0] = (f0 * sc).to(cutlass.BFloat16)
                out_regs[1] = (f1 * sc).to(cutlass.BFloat16)
                out_regs[2] = (f2 * sc).to(cutlass.BFloat16)
                out_regs[3] = (f3 * sc).to(cutlass.BFloat16)
                out_regs[4] = (f4 * sc).to(cutlass.BFloat16)
                out_regs[5] = (f5 * sc).to(cutlass.BFloat16)
                out_regs[6] = (f6 * sc).to(cutlass.BFloat16)
                out_regs[7] = (f7 * sc).to(cutlass.BFloat16)
                out_t = cute.make_tensor(
                    ptr(cutlass.BFloat16, dst + Int64(base_h) * Int64(2), 16),
                    cute.make_layout(8),
                )
                cute.copy(copy_atom_out, out_regs, out_t)
                base_h = base_h + Int32(1024)

        @cute.jit
        def copy_row128(dst, src, tid):
            if cutlass.const_expr(UNROLL16 > 0):
                ws = []
                for k in cutlass.range_constexpr(UNROLL16):
                    off = Int64(tid + Int32(128 * k)) * Int64(16)
                    ws.append(load128(src + off))
                for k in cutlass.range_constexpr(UNROLL16):
                    off = Int64(tid + Int32(128 * k)) * Int64(16)
                    w0, w1, w2, w3 = ws[k]
                    store128(dst + off, w0, w1, w2, w3)
            else:
                copy_row(dst, src, tid)

        def copy_rows128(dsts, srcs, tid):
            if UNROLL16 > 0:
                ws = []
                for s_addr in srcs:
                    for k in range(UNROLL16):
                        off = Int64(tid + Int32(128 * k)) * Int64(16)
                        ws.append(load128(s_addr + off))
                for r, d_addr in enumerate(dsts):
                    for k in range(UNROLL16):
                        off = Int64(tid + Int32(128 * k)) * Int64(16)
                        w0, w1, w2, w3 = ws[r * UNROLL16 + k]
                        store128(d_addr + off, w0, w1, w2, w3)
            else:
                copy_rows(dsts, srcs, tid)

        @cute.kernel
        def bump_kernel():
            tid, _, _ = cute.arch.thread_idx()
            if tid == Int32(0):
                p = ptr(Int64, Int64(EPOCH), 8)
                v = cute.arch.load(p, Int64, sem="relaxed", scope="gpu")
                cute.arch.store(p, v + Int64(1), sem="release", scope="gpu")
            cnt = cute.make_tensor(ptr(Int32, Int64(A["k2cnt"]), 4), cute.make_layout(E))
            e = tid
            while e < Int32(E):
                cnt[e] = Int32(0)
                e = e + Int32(128)
            if cutlass.const_expr(RLC):
                qn = cute.make_tensor(ptr(Int32, Int64(A["rlcn"]), 4), cute.make_layout(WORLD))
                e = tid
                while e < Int32(WORLD):
                    qn[e] = Int32(0)
                    e = e + Int32(128)
                # Cross-NUMA sources' route counts (K1 installs them from the
                # record; the K2 finalizer leaves them for the forwarder).
                counts_base = cute.arch.load(ptr(Int64, Int64(RLC_COUNTS), 8), Int64, sem="relaxed", scope="gpu")
                for jj in cutlass.range_constexpr(N):
                    cc = cute.make_tensor(ptr(Int32, counts_base + Int64(self.cross[jj] * T * 4), 4),
                                          cute.make_layout(T))
                    e = tid
                    while e < Int32(T):
                        cc[e] = Int32(0)
                        e = e + Int32(128)
            if cutlass.const_expr(TILE_FWD):
                tqn = cute.make_tensor(
                    ptr(Int32, Int64(TILE_RETQ_CNT), 4), cute.make_layout(WORLD)
                )
                e = tid
                while e < Int32(WORLD):
                    tqn[e] = Int32(0)
                    e = e + Int32(128)
            cute.arch.fence_acq_rel_gpu()

        @cute.jit
        def bump(stream: cuda.CUstream):
            bump_kernel().launch(grid=[1, 1, 1], block=[128, 1, 1], stream=stream)

        # Chunked dispatch row staging constants (packed EP16 dispatch,
        # ``layout.pack``, is not ported to FlashInfer).
        CT = (T + 127) // 128  # 128-token scan rounds
        HB = L.hidden
        H8 = HB // 8
        WPT = H8 // 128
        H8_REM = H8 % 128
        RB = 8  # activation rows in flight per pass
        SFB = L.sf_row_bytes
        SF4 = SFB // 4
        SF_SRC, W_SRC = self.sf_addr, self.w_addr
        CSTAGE = _up4k(T * HB)

        @cute.jit
        def routed(t, owner):
            tk = cute.make_tensor(ptr(Int64, Int64(TOPK_ADDR), 8), cute.make_layout(T * TOPK))
            hit = Int32(0)
            for k in cutlass.range_constexpr(TOPK):
                ex = tk[t * Int32(TOPK) + Int32(k)]
                if ex >= Int64(0):
                    if Int32(ex // Int64(E)) == owner:
                        hit = Int32(1)
            return hit

        @cute.jit
        def build_record(j, tid, owner, epoch, smem_scr=None):
            """O(routes) record build into txrec[j]; ends with a sys fence and a CTA barrier.

            Flagged records (RF): txrec gets only the counts (the scatter's);
            ftx[j] gets offs[E + 1] and the expert-major lists[R] as tagged
            words (entry | local expert << 24), and fsc[j][CSMALL - 2] = R
            (fsc = cscr with the chunked dispatch, fsx with the span)."""
            rec_addr = Int64(A["txrec"]) + Int64(j) * Int64(REC_S)
            rec = cute.make_tensor(ptr(Int32, rec_addr, 4), cute.make_layout(REC_I32))
            topk = cute.make_tensor(ptr(Int64, Int64(TOPK_ADDR), 8), cute.make_layout(T * TOPK))
            # O(routes) record build. Thread t owns the contiguous route chunk
            # [t*CH, (t+1)*CH): per-thread counts per expert, an exclusive scan
            # over threads per expert, then in-order writes, so every expert
            # list is ascending in token*topk+slot (same as a serial build).
            # When SMEM_RECORD is enabled, use bank-conflict-free (E, 129) SMEM
            # scratch instead of GMEM A["sscr"].
            SCR_STRIDE = 129 if cutlass.const_expr(smem_scr is not None) else 128
            if cutlass.const_expr(smem_scr is not None):
                scr = smem_scr
            else:
                scr = cute.make_tensor(ptr(Int32, Int64(A["sscr"]) + Int64(j) * Int64(E * 128 * 4), 4),
                                       cute.make_layout(E * 128))
            for e in cutlass.range_constexpr(E):
                scr[Int32(e * SCR_STRIDE) + tid] = Int32(0)
            lo = tid * Int32(CH)
            hi = lo + Int32(CH)
            if hi > Int32(T * TOPK):
                hi = Int32(T * TOPK)
            i = lo
            while i < hi:
                ex = topk[i]
                if ex >= Int64(0):
                    if Int32(ex // Int64(E)) == owner:
                        slot_i = Int32(ex % Int64(E)) * Int32(SCR_STRIDE) + tid
                        scr[slot_i] = scr[slot_i] + Int32(1)
                i = i + Int32(1)
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            if tid < Int32(E):
                running = Int32(0)
                base = tid * Int32(SCR_STRIDE)
                t = Int32(0)
                while t < Int32(128):
                    v = scr[base + t]
                    scr[base + t] = running
                    running = running + v
                    t = t + Int32(1)
                rec[tid] = running
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            if cutlass.const_expr(RF):
                tagw = (epoch & Int64(0xFFFFFFFF)) << Int64(32)
                fw = cute.make_tensor(ptr(Int64, Int64(A["ftx"]) + Int64(j) * Int64(FSTR), 8), cute.make_layout(FWORDS))
                fsc = cute.make_tensor(ptr(Int32, Int64(FSC_BASE) + Int64(j) * Int64(FSC_STRIDE), 4),
                                       cute.make_layout(CSMALL))
                if tid <= Int32(E):
                    off = Int32(0)
                    for e in cutlass.range_constexpr(E):
                        if Int32(e) < tid:
                            off = off + rec[Int32(e)]
                    fw[tid] = tagw | Int64(off)
                    if tid < Int32(E):
                        fsc[tid] = off
                    else:
                        fsc[Int32(CSMALL - 2)] = off
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                i = lo
                while i < hi:
                    ex = topk[i]
                    if ex >= Int64(0):
                        if Int32(ex // Int64(E)) == owner:
                            le = Int32(ex % Int64(E))
                            slot_i = le * Int32(SCR_STRIDE) + tid
                            pos = scr[slot_i]
                            fw[Int32(E + 1) + fsc[le] + pos] = tagw | Int64(i | (le << Int32(24)))
                            scr[slot_i] = pos + Int32(1)
                    i = i + Int32(1)
            else:
                if cutlass.const_expr(COMPACT_REC):
                    if tid == Int32(0):
                        off = Int32(0)
                        for ee in cutlass.range_constexpr(E):
                            c_e = rec[Int32(ee)]
                            rec[Int32(E + ee)] = off
                            off = off + c_e
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                i = lo
                while i < hi:
                    ex = topk[i]
                    if ex >= Int64(0):
                        if Int32(ex // Int64(E)) == owner:
                            le = Int32(ex % Int64(E))
                            slot_i = le * Int32(SCR_STRIDE) + tid
                            pos = scr[slot_i]
                            if cutlass.const_expr(COMPACT_REC):
                                rec[Int32(2 * E) + rec[Int32(E) + le] + pos] = i
                            else:
                                rec[Int32(E) + le * Int32(T) + pos] = i
                            scr[slot_i] = pos + Int32(1)
                    i = i + Int32(1)
            cute.arch.fence_acq_rel_sys()
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            return rec_addr

        CH96 = (T * TOPK + 95) // 96

        @cute.jit
        def build_record_96(j, rtid, owner, epoch, smem_scr=None):
            """96-thread (warps 1..3) build_record running concurrently with
            warp 0 posting SPAN over IBGDA. Uses NamedBarrier 1 (96 threads)."""
            rec_addr = Int64(A["txrec"]) + Int64(j) * Int64(REC_S)
            rec = cute.make_tensor(ptr(Int32, rec_addr, 4), cute.make_layout(REC_I32))
            topk = cute.make_tensor(ptr(Int64, Int64(TOPK_ADDR), 8), cute.make_layout(T * TOPK))
            SCR_STRIDE = 97 if cutlass.const_expr(smem_scr is not None) else 128
            if cutlass.const_expr(smem_scr is not None):
                scr = smem_scr
            else:
                scr = cute.make_tensor(
                    ptr(Int32, Int64(A["sscr"]) + Int64(j) * Int64(E * 128 * 4), 4),
                    cute.make_layout(E * 128),
                )
            for e in cutlass.range_constexpr(E):
                scr[Int32(e * SCR_STRIDE) + rtid] = Int32(0)
            lo = rtid * Int32(CH96)
            hi = lo + Int32(CH96)
            if hi > Int32(T * TOPK):
                hi = Int32(T * TOPK)
            i = lo
            while i < hi:
                ex = topk[i]
                if ex >= Int64(0):
                    if Int32(ex // Int64(E)) == owner:
                        slot_i = Int32(ex % Int64(E)) * Int32(SCR_STRIDE) + rtid
                        scr[slot_i] = scr[slot_i] + Int32(1)
                i = i + Int32(1)
            cute.arch.barrier(barrier_id=1, number_of_threads=96)
            if rtid < Int32(E):
                running = Int32(0)
                base = rtid * Int32(SCR_STRIDE)
                t = Int32(0)
                while t < Int32(96):
                    v = scr[base + t]
                    scr[base + t] = running
                    running = running + v
                    t = t + Int32(1)
                rec[rtid] = running
            cute.arch.barrier(barrier_id=1, number_of_threads=96)
            i = lo
            while i < hi:
                ex = topk[i]
                if ex >= Int64(0):
                    if Int32(ex // Int64(E)) == owner:
                        le = Int32(ex % Int64(E))
                        slot_i = le * Int32(SCR_STRIDE) + rtid
                        pos = scr[slot_i]
                        rec[Int32(E) + le * Int32(T) + pos] = i
                        scr[slot_i] = pos + Int32(1)
                i = i + Int32(1)
            cute.arch.fence_acq_rel_sys()
            return rec_addr

        # Chunked dispatch constants (layout.chunks, scheme A).
        G = L.chunks
        CHUNK_PACE = G > 0 and not L.rflags and T >= 512
        # Latin-square 1-to-1 rotated peer order for CHUNK_PACE (zero incast across
        # symmetric numa / pxb / self topologies).
        _shadow = self.session.shadow
        _dom_members = {}
        for _r, _d in enumerate(_shadow.numa_nodes):
            _dom_members.setdefault(_d, []).append(_r)
        ME_RANK = int(self.rank)
        _dom_keys = sorted(_dom_members.keys())
        _my_dom_idx = _dom_keys.index(_shadow.numa_nodes[ME_RANK])
        _my_pos = _dom_members[_shadow.numa_nodes[ME_RANK]].index(ME_RANK)
        _D_cnt = len(_dom_keys)
        _S_cnt = len(_dom_members[_shadow.numa_nodes[ME_RANK]])
        _pace_order = []
        for _dd in range(1, _D_cnt):
            _td = _dom_keys[(_my_dom_idx + _dd) % _D_cnt]
            _tmem = _dom_members[_td]
            for _ss in range(len(_tmem)):
                _tr = _tmem[(_my_pos + _ss) % len(_tmem)]
                _pace_order.append(self.cross.index(_tr))
        PACE_ORDER = tuple(_pace_order)
        assert len(PACE_ORDER) == N, f"PACE_ORDER len {len(PACE_ORDER)} != {N}"
        SMEM_CHUNK_REC = G > 0 and E <= 128
        FRONT_CHUNKS = 1 if (WORLD == 4 and G >= 8 and E >= 24) else 0
        COALESCED_AUX = False
        MAPB = L.map_bytes
        AUXB = L.aux_row_bytes
        AUX4 = AUXB // 4
        CSCR_B = L.cscr_bytes
        CSMALL = CSCR_SMALL
        # Equal-row chunk partitioning for paced chunked dispatch: sorts each cross
        # owner's routed tokens by (min_local_expert, ascending token) into cscr[j]
        # and slices into G equal-row chunks in cscr[j][32..32+G], eliminating
        # fixed-expert-ID chunk skew under power-law routing (zero extra workspace).
        BALANCED_CHUNKS = (
            CHUNK_PACE and not L.rflags and E <= 128 and (32 + G) < CSMALL and not FRONT_CHUNKS
        )
        # Dispatch-before-return wire isolation for RLC early forwarder: CTA 0
        # retires the paced dispatch context (tx) before any forwarder CTA posts
        # return puts, preventing cold-rank return traffic from competing with
        # in-flight hot-rank dispatch chunks and triggering RoCE DCQCN backoff.
        # Split paced chunked sender into sender_stage (N * (1 + STAGE_G) CTAs on
        # k2_stream with aux-first staging so sender_rec_put fires immediately and
        # K2 launches without waiting for NIC pacing) + sender_pace (1 CTA on
        # forward_stream ahead of forwarder on the reserved forwarder SMs).
        SPLIT_SENDER_PACE = CHUNK_PACE and not L.rflags and RLC and FS == 1
        # Pack N cross peers (5..8) onto 4 forwarder CTAs (2 CTAs/SM -> 2 reserved
        # SMs instead of 3, giving K2 +1 full SM while keeping all peers live).
        # Gate default to T <= 2048: at T >= 4096, high per-peer return volume
        # benefits from dedicated 1-peer/CTA forwarder concurrency.
        PACKED_FWD = RLC and FS == 1 and 4 < N <= 8 and L.tokens_per_rank <= 2048
        PACKED_FWD_CTAS = max(1, min(N, 4)) if PACKED_FWD else (N * FS)
        self._has_split_sender = bool(SPLIT_SENDER_PACE)
        self._forwarder_ctas = int(PACKED_FWD_CTAS)
        self._packed_fwd = bool(PACKED_FWD)

        _fwdq_env = os.environ.get("MEGAMOE_XNUMA_FWD_WAIT_DISP_QUIET", "auto").strip().lower()
        if _fwdq_env in ("0", "false", "no", "off"):
            FWD_WAIT_DISP_QUIET = False
            FWD_DISP_QUIET_DYNAMIC = False
        elif _fwdq_env in ("1", "true", "yes", "on", "always"):
            FWD_WAIT_DISP_QUIET = bool(RLC and FS == 1 and CHUNK_PACE and not L.rflags)
            FWD_DISP_QUIET_DYNAMIC = False
        else:
            # Auto (topology- and routing-agnostic): skip the gin.quiet(tx) NIC
            # drain bubble when dispatch routing is balanced, and automatically
            # engage gin.quiet(tx) when local txrec shows skewed/power-law incast
            # (max_peer_routes > 1.35 * expected_uniform_peer_routes).
            FWD_WAIT_DISP_QUIET = (
                RLC and FS == 1 and CHUNK_PACE and not L.rflags
                and N >= 4 and not (N >= 8 and T != 1024)
            )
            FWD_DISP_QUIET_DYNAMIC = bool(FWD_WAIT_DISP_QUIET)
        AVG_PEER_ROUTES = max(1, (T * TOPK) // WORLD)
        STREAM_RET = bool(self._stream_ret)
        # Chunk CTAs wait up to this long for their owner's record put
        # (MEGAMOE_XNUMA_RECORD_FIRST_US, 0 = no ordering).
        # Flagged records (layout.rflags): word = tag << 32 | payload.
        RF = bool(L.rflags)
        _rf_us_env = os.environ.get("MEGAMOE_XNUMA_RECORD_FIRST_US", "").strip()
        _small_chunk_rf = bool(
            RF and not CHUNK_PACE and G > 0 and (T * TOPK) // max(1, WORLD * G) <= 2
        )
        RECORD_FIRST_NS = (
            int(_rf_us_env) * 1000
            if _rf_us_env
            else (0 if ((CHUNK_PACE and N <= 3) or _small_chunk_rf) else 30_000)
        )
        FSTR = RG.fstride if RF else 0
        FWORDS = RG.fwords if RF else 0
        # MEGAMOE_XNUMA_FLAG_REFRESH_LOG2 (diagnostic, tests the refresh path).
        REFRESH_MASK = (1 << FLAG_REFRESH_LOG2) - 1
        DIAG_ARRIVAL = False
        # build_record's flagged scratch (per-expert list offsets, R at CSMALL - 2).
        if RF and G == 0:
            FSC_BASE, FSC_STRIDE = A["fsx"], CSMALL * 4
        else:
            FSC_BASE, FSC_STRIDE = A.get("cscr", 0), CSCR_B

        @cute.jit
        def flag_refresh(j, tid, epoch):
            """Flagged records: every 2**REFRESH_LOG2 calls each word of ftx[j]
            gets a tag of this epoch or the previous one before a full put."""
            if (epoch & Int64(REFRESH_MASK)) == Int64(0):
                fwr = cute.make_tensor(ptr(Int64, Int64(A["ftx"]) + Int64(j) * Int64(FSTR), 8),
                                       cute.make_layout(FWORDS))
                stale = ((epoch - Int64(1)) & Int64(0xFFFFFFFF)) << Int64(32)
                x = tid
                while x < Int32(FWORDS):
                    fwr[x] = stale
                    x = x + Int32(128)
                cute.arch.barrier(barrier_id=0, number_of_threads=128)

        @cute.jit
        def chunk_of(t, owner):
            """Chunk of token ``t`` for ``owner``: that of its smallest
            owner-local expert (-1 if no route reaches the owner)."""
            tk = cute.make_tensor(ptr(Int64, Int64(TOPK_ADDR), 8), cute.make_layout(T * TOPK))
            m = Int32(E)
            for k in cutlass.range_constexpr(TOPK):
                ex = tk[t * Int32(TOPK) + Int32(k)]
                if ex >= Int64(0):
                    if Int32(ex // Int64(E)) == owner:
                        le = Int32(ex % Int64(E))
                        if le < m:
                            m = le
            c = Int32(-1)
            if m < Int32(E):
                if cutlass.const_expr(FRONT_CHUNKS >= 1 and G >= 8 and E >= 24):
                    if m < Int32(1):
                        c = Int32(0)
                    elif m < Int32(3):
                        c = Int32(1)
                    elif m < Int32(6):
                        c = Int32(2)
                    elif m < Int32(10):
                        c = Int32(3)
                    elif m < Int32(15):
                        c = Int32(4)
                    else:
                        c = Int32(5) + ((m - Int32(15)) * Int32(G - 5)) // Int32(E - 15)
                else:
                    c = (m * Int32(G)) // Int32(E)
            return c

        @cute.jit
        def record_send_chunked(j, tid, owner, epoch, smem_rec=None, s_sc=None, s_tok=None, s_dst=None):
            """Record CTA of owner j: the record, then map[token] (packed row |
            chunk << 24; rows ordered by chunk, then token) and the aux rows
            (scales | weights) by packed row, all put with one commit (dsig)."""
            if cutlass.const_expr(RF):
                flag_refresh(j, tid, epoch)
            rec_addr = build_record(j, tid, owner, epoch, smem_scr=smem_rec)
            if cutlass.const_expr(CHUNK_PACE and not RF):
                if cutlass.const_expr(BALANCED_CHUNKS):
                    g_sc_b = cute.make_tensor(
                        ptr(Int32, Int64(A["cscr"]) + Int64(j) * Int64(CSCR_B), 4),
                        cute.make_layout(CSMALL + T),
                    )
                    tk_b = cute.make_tensor(ptr(Int64, Int64(TOPK_ADDR), 8), cute.make_layout(T * TOPK))
                    SCR_STR_B = 129 if cutlass.const_expr(smem_rec is not None) else 128
                    if cutlass.const_expr(smem_rec is not None):
                        scr_b = smem_rec
                    else:
                        scr_b = cute.make_tensor(
                            ptr(Int32, Int64(A["sscr"]) + Int64(j) * Int64(E * 128 * 4), 4),
                            cute.make_layout(E * 128),
                        )
                    for e in cutlass.range_constexpr(E):
                        scr_b[Int32(e * SCR_STR_B) + tid] = Int32(0)
                    CT_TOK = (T + 127) // 128
                    t_lo = tid * Int32(CT_TOK)
                    t_hi = t_lo + Int32(CT_TOK)
                    if t_hi > Int32(T):
                        t_hi = Int32(T)
                    tt = t_lo
                    while tt < t_hi:
                        m = Int32(E)
                        for k in cutlass.range_constexpr(TOPK):
                            ex = tk_b[tt * Int32(TOPK) + Int32(k)]
                            if ex >= Int64(0):
                                if Int32(ex // Int64(E)) == owner:
                                    le = Int32(ex % Int64(E))
                                    if le < m:
                                        m = le
                        if m < Int32(E):
                            slot_m = m * Int32(SCR_STR_B) + tid
                            scr_b[slot_m] = scr_b[slot_m] + Int32(1)
                        tt = tt + Int32(1)
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    if tid < Int32(E):
                        run_b = Int32(0)
                        base_b = tid * Int32(SCR_STR_B)
                        u_b = Int32(0)
                        while u_b < Int32(128):
                            v_b = scr_b[base_b + u_b]
                            scr_b[base_b + u_b] = run_b
                            run_b = run_b + v_b
                            u_b = u_b + Int32(1)
                        s_sc[tid] = run_b
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    if tid == Int32(0):
                        r_tot = Int32(0)
                        for e in cutlass.range_constexpr(E):
                            ce_b = s_sc[Int32(e)]
                            s_sc[Int32(e)] = r_tot
                            r_tot = r_tot + ce_b
                        for gg in cutlass.range_constexpr(G + 1):
                            g_sc_b[Int32(32 + gg)] = (Int32(gg) * r_tot) // Int32(G)
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    tt = t_lo
                    while tt < t_hi:
                        m = Int32(E)
                        for k in cutlass.range_constexpr(TOPK):
                            ex = tk_b[tt * Int32(TOPK) + Int32(k)]
                            if ex >= Int64(0):
                                if Int32(ex // Int64(E)) == owner:
                                    le = Int32(ex % Int64(E))
                                    if le < m:
                                        m = le
                        if m < Int32(E):
                            slot_m = m * Int32(SCR_STR_B) + tid
                            pos_m = scr_b[slot_m]
                            g_sc_b[Int32(CSMALL) + s_sc[m] + pos_m] = tt
                            scr_b[slot_m] = pos_m + Int32(1)
                        tt = tt + Int32(1)
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                pstamp(tid, "sender_rec_built")
                if tid == Int32(0):
                    cute.arch.store(ptr(Int64, Int64(A["rflag"]) + Int64(j) * Int64(8), 8), epoch,
                                    sem="release", scope="gpu")
                return
            mp = cute.make_tensor(ptr(Int32, rec_addr + Int64(REC_B), 4), cute.make_layout(T))
            aux = cute.make_tensor(ptr(Int32, rec_addr + Int64(REC_B + MAPB), 4), cute.make_layout(T * AUX4))
            g_sc = cute.make_tensor(ptr(Int32, Int64(A["cscr"]) + Int64(j) * Int64(CSCR_B), 4), cute.make_layout(CSMALL + T))
            sc = s_sc if cutlass.const_expr(s_sc is not None) else g_sc
            sfs = cute.make_tensor(ptr(Int32, Int64(SF_SRC), 4), cute.make_layout(T * SF4))
            ws = cute.make_tensor(ptr(Int32, Int64(W_SRC), 4), cute.make_layout(T * TOPK))
            # Flagged records: map at word MW = E + 1 + R, then the rows per
            # chunk and the aux rows, all tagged.
            ftx = Int64(A["ftx"] if RF else 0) + Int64(j) * Int64(FSTR)
            fw = cute.make_tensor(ptr(Int64, ftx, 8), cute.make_layout(max(1, FWORDS)))
            tagw = (epoch & Int64(0xFFFFFFFF)) << Int64(32)
            MW = Int32(0)
            if cutlass.const_expr(RF):
                MW = Int32(E + 1) + g_sc[Int32(CSMALL - 2)]
            lane = tid % Int32(32)
            warp = tid // Int32(32)
            below_mask = (Int32(1) << lane) - Int32(1)
            # sc[w*G + g]: this round's count of chunk g in warp w;
            # sc[64 + g]: chunk totals; sc[96 + g]: rows placed so far.
            if tid < Int32(G):
                sc[Int32(64) + tid] = Int32(0)
                sc[Int32(96) + tid] = Int32(0)
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            # Pass A: compute chunk_of once, cache in g_sc[CSMALL + t], and accumulate totals in SMEM.
            r = Int32(0)
            while r < Int32(CT):
                t = r * Int32(128) + tid
                c = Int32(-1)
                if t < Int32(T):
                    c = chunk_of(t, owner)
                    g_sc[Int32(CSMALL) + t] = c
                for g in cutlass.range_constexpr(G):
                    mg = Int32(cute.arch.vote_ballot_sync(c == Int32(g)))
                    if lane == Int32(0):
                        sc[warp * Int32(G) + Int32(g)] = Int32(cute.arch.popc(mg))
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                if tid < Int32(G):
                    acc = sc[Int32(64) + tid]
                    for w in cutlass.range_constexpr(4):
                        acc = acc + sc[Int32(w * G) + tid]
                    sc[Int32(64) + tid] = acc
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                r = r + Int32(1)
            # Chunk bases (exclusive prefix) into sc[64 + g]; total in sc[127];
            # rows per chunk after the map.
            cnt = cute.make_tensor(ptr(Int32, rec_addr + Int64(REC_B + T * 4), 4), cute.make_layout(G))
            if tid == Int32(0):
                run = Int32(0)
                for g in cutlass.range_constexpr(G):
                    v = sc[Int32(64 + g)]
                    if cutlass.const_expr(RF):
                        fw[MW + Int32(T + g)] = tagw | Int64(v)
                    else:
                        cnt[Int32(g)] = v
                    sc[Int32(64 + g)] = run
                    run = run + v
                sc[Int32(CSMALL - 1)] = run
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            # Pass B: packed rows, map, and warp-coalesced aux rows.
            r = Int32(0)
            while r < Int32(CT):
                t = r * Int32(128) + tid
                c = Int32(-1)
                if t < Int32(T):
                    c = g_sc[Int32(CSMALL) + t]
                mymask = Int32(0)
                for g in cutlass.range_constexpr(G):
                    mg = Int32(cute.arch.vote_ballot_sync(c == Int32(g)))
                    if lane == Int32(0):
                        sc[warp * Int32(G) + Int32(g)] = Int32(cute.arch.popc(mg))
                    if c == Int32(g):
                        mymask = mg
                mhit = Int32(cute.arch.vote_ballot_sync(c >= Int32(0)))
                if cutlass.const_expr((not RF) and (s_tok is not None)):
                    if lane == Int32(0):
                        sc[Int32(112) + warp] = Int32(cute.arch.popc(mhit))
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                if c >= Int32(0):
                    woff = Int32(0)
                    for w in cutlass.range_constexpr(4):
                        if Int32(w) < warp:
                            woff = woff + sc[Int32(w * G) + c]
                    p = sc[Int32(64) + c] + sc[Int32(96) + c] + woff + Int32(cute.arch.popc(mymask & below_mask))
                    if cutlass.const_expr(RF):
                        fw[MW + t] = tagw | Int64(p | (c << Int32(24)))
                        abase = MW + Int32(T + G) + p * Int32(AUX4)
                        for k in cutlass.range_constexpr(SF4):
                            fw[abase + Int32(k)] = tagw | (Int64(sfs[t * Int32(SF4) + Int32(k)]) & Int64(0xFFFFFFFF))
                        for k in cutlass.range_constexpr(TOPK):
                            fw[abase + Int32(SF4 + k)] = tagw | (Int64(ws[t * Int32(TOPK) + Int32(k)]) & Int64(0xFFFFFFFF))
                    else:
                        mp[t] = p | (c << Int32(24))
                        if cutlass.const_expr(s_tok is not None):
                            ahoff = Int32(0)
                            for w in cutlass.range_constexpr(4):
                                if Int32(w) < warp:
                                    ahoff = ahoff + sc[Int32(112) + Int32(w)]
                            apos = ahoff + Int32(cute.arch.popc(mhit & below_mask))
                            s_tok[apos] = t
                            s_dst[apos] = p
                        else:
                            if cutlass.const_expr(SF4 % 2 == 0 and AUX4 % 2 == 0):
                                aux8 = cute.make_tensor(ptr(Int64, rec_addr + Int64(REC_B + MAPB), 8), cute.make_layout(T * (AUX4 // 2)))
                                sfs8 = cute.make_tensor(ptr(Int64, Int64(SF_SRC), 8), cute.make_layout(T * (SF4 // 2)))
                                for k in cutlass.range_constexpr(SF4 // 2):
                                    aux8[p * Int32(AUX4 // 2) + Int32(k)] = sfs8[t * Int32(SF4 // 2) + Int32(k)]
                            else:
                                for k in cutlass.range_constexpr(SF4):
                                    aux[p * Int32(AUX4) + Int32(k)] = sfs[t * Int32(SF4) + Int32(k)]
                            for k in cutlass.range_constexpr(TOPK):
                                aux[p * Int32(AUX4) + Int32(SF4 + k)] = ws[t * Int32(TOPK) + Int32(k)]
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                if cutlass.const_expr((not RF) and (s_tok is not None)):
                    # Warp-coalesced copy of AUX rows (1 warp per active token row!)
                    n_hit = (sc[Int32(112)] + sc[Int32(113)]) + (sc[Int32(114)] + sc[Int32(115)])
                    ai = warp
                    while ai < n_hit:
                        at = s_tok[ai]
                        ap = s_dst[ai]
                        k = lane
                        while k < Int32(SF4):
                            aux[ap * Int32(AUX4) + k] = sfs[at * Int32(SF4) + k]
                            k = k + Int32(32)
                        if lane < Int32(TOPK):
                            aux[ap * Int32(AUX4) + Int32(SF4) + lane] = ws[at * Int32(TOPK) + lane]
                        ai = ai + Int32(4)
                if tid < Int32(G):
                    acc = sc[Int32(96) + tid]
                    for w in cutlass.range_constexpr(4):
                        acc = acc + sc[Int32(w * G) + tid]
                    sc[Int32(96) + tid] = acc
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                r = r + Int32(1)
            n = sc[Int32(CSMALL - 1)]
            pstamp(tid, "sender_rec_built")
            if cutlass.const_expr(RF):
                # No commit: every word carries the epoch.
                cute.arch.fence_acq_rel_sys()
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                fbytes = (MW + Int32(T + G) + n * Int32(AUX4)) * Int32(8)
                if (epoch & Int64(REFRESH_MASK)) == Int64(0):
                    fbytes = Int32(FWORDS * 8)
                pstamp(tid, "sender_rec_put")
                gin.put_nbi_block(tx, u8(tbl(j, 8), fbytes), u8(ftx, fbytes), owner)
            elif cutlass.const_expr(CHUNK_PACE):
                # Hand off nbytes to the single ordered FIFO pacer CTA.
                nbytes = Int32(REC_B + MAPB) + n * Int32(AUXB)
                if tid == Int32(0):
                    g_sc[Int32(0)] = nbytes
                cute.arch.fence_acq_rel_sys()
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
            else:
                word = Int64(A["txd"]) + Int64(j) * Int64(8)
                if tid == Int32(0):
                    cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                cute.arch.fence_acq_rel_sys()
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                nbytes = Int32(REC_B + MAPB) + n * Int32(AUXB)
                pstamp(tid, "sender_rec_put")
                gin.put_commit_nbi_block(
                    tx, u8(tbl(j, 2), nbytes), u8(rec_addr, nbytes),
                    cute.make_tensor(ptr(Int64, tbl(j, 3), 8), cute.make_layout(1)),
                    cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                    owner,
                )
            # Let this owner's chunk CTAs / pacer CTA know the record is ready.
            if tid == Int32(0):
                cute.arch.store(ptr(Int64, Int64(A["rflag"]) + Int64(j) * Int64(8), 8), epoch,
                                sem="release", scope="gpu")
            if cutlass.const_expr(DIAG_ARRIVAL):
                # Diagnostic: observe the arrival of cross source j's record
                # from inside the sender (delays K1, which follows the sender).
                if tid == Int32(0):
                    if cutlass.const_expr(RF):
                        # Flagged: offs[E] (R) of source j's record.
                        sg = ptr(Int64, Int64(A["frx"]) + Int64(j) * Int64(FSTR) + Int64(E * 8), 8)
                        want = epoch & Int64(0xFFFFFFFF)
                        v = cute.arch.load(sg, Int64, sem="relaxed", scope="sys")
                        while (v >> Int64(32)) & Int64(0xFFFFFFFF) != want:
                            v = cute.arch.load(sg, Int64, sem="relaxed", scope="sys")
                    else:
                        sg = ptr(Int64, Int64(A["dsig"]) + Int64(j) * Int64(8), 8)
                        v = cute.arch.load(sg, Int64, sem="acquire", scope="sys")
                        while v < epoch:
                            v = cute.arch.load(sg, Int64, sem="acquire", scope="sys")
                    t_arr = _gt()
                    _ps.stamp("sender_arr_first", t_arr)
                    _ps.stamp("sender_arr_last", t_arr)

        @cute.jit
        def chunk_send(b, j, cc, tid, owner, epoch, s_sc=None):
            """Chunk CTA (owner j, chunk cc): stage the rows of chunk cc at their
            packed rows and put them with the chunk's commit (csig[.][cc])."""
            sc = cute.make_tensor(ptr(Int32, Int64(A["cscr"]) + Int64(b) * Int64(CSCR_B), 4),
                                  cute.make_layout(CSMALL + T))
            g_sc_j = cute.make_tensor(ptr(Int32, Int64(A["cscr"]) + Int64(j) * Int64(CSCR_B), 4),
                                      cute.make_layout(CSMALL + T))
            wsc = s_sc if cutlass.const_expr(s_sc is not None) else sc
            lane = tid % Int32(32)
            warp = tid // Int32(32)
            below_mask = (Int32(1) << lane) - Int32(1)
            n_eq = Int32(0)
            n_lt = Int32(0)
            if cutlass.const_expr(BALANCED_CHUNKS):
                if tid == Int32(0):
                    rf = ptr(Int64, Int64(A["rflag"]) + Int64(j) * Int64(8), 8)
                    v = cute.arch.load(rf, Int64, sem="acquire", scope="gpu")
                    while v < epoch:
                        v = cute.arch.load(rf, Int64, sem="acquire", scope="gpu")
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                n_lt = g_sc_j[Int32(32) + cc]
                n_eq = g_sc_j[Int32(33) + cc] - n_lt
            else:
                r = Int32(0)
                while r < Int32(CT):
                    t = r * Int32(128) + tid
                    c = Int32(-1)
                    if t < Int32(T):
                        c = chunk_of(t, owner)
                    eq = Int32(0)
                    if c == cc:
                        eq = Int32(1)
                    lt = Int32(0)
                    if c >= Int32(0):
                        if c < cc:
                            lt = Int32(1)
                    meq = Int32(cute.arch.vote_ballot_sync(eq == Int32(1)))
                    mlt = Int32(cute.arch.vote_ballot_sync(lt == Int32(1)))
                    if lane == Int32(0):
                        wsc[warp] = Int32(cute.arch.popc(meq))
                        wsc[Int32(4) + warp] = Int32(cute.arch.popc(mlt))
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    woff = Int32(0)
                    tot_eq = Int32(0)
                    tot_lt = Int32(0)
                    for w in cutlass.range_constexpr(4):
                        ce = wsc[Int32(w)]
                        if Int32(w) < warp:
                            woff = woff + ce
                        tot_eq = tot_eq + ce
                        tot_lt = tot_lt + wsc[Int32(4 + w)]
                    if eq == Int32(1):
                        sc[Int32(CSMALL) + n_eq + woff + Int32(cute.arch.popc(meq & below_mask))] = t
                    n_eq = n_eq + tot_eq
                    n_lt = n_lt + tot_lt
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    r = r + Int32(1)
            if cutlass.const_expr(CHUNK_PACE and not RF):
                rec_addr_c = Int64(A["txrec"]) + Int64(j) * Int64(REC_S)
                mp_c = cute.make_tensor(ptr(Int32, rec_addr_c + Int64(REC_B), 4), cute.make_layout(T))
                cnt_c = cute.make_tensor(ptr(Int32, rec_addr_c + Int64(REC_B + T * 4), 4), cute.make_layout(G))
                aux_c = cute.make_tensor(ptr(Int32, rec_addr_c + Int64(REC_B + MAPB), 4), cute.make_layout(T * AUX4))
                sfs_c = cute.make_tensor(ptr(Int32, Int64(SF_SRC), 4), cute.make_layout(T * SF4))
                ws_c = cute.make_tensor(ptr(Int32, Int64(W_SRC), 4), cute.make_layout(T * TOPK))
                if tid == Int32(0):
                    cnt_c[cc] = n_eq
                q = tid
                while q < n_eq:
                    tt = g_sc_j[Int32(CSMALL) + n_lt + q] if cutlass.const_expr(BALANCED_CHUNKS) else sc[Int32(CSMALL) + q]
                    mp_c[tt] = (n_lt + q) | (cc << Int32(24))
                    q = q + Int32(128)
                # Warp-coalesced AUX copy: 4 warps copy 4 rows concurrently (32 threads/row coalesced!)
                qi = warp
                while qi < n_eq:
                    tt = g_sc_j[Int32(CSMALL) + n_lt + qi] if cutlass.const_expr(BALANCED_CHUNKS) else sc[Int32(CSMALL) + qi]
                    pp = n_lt + qi
                    k = lane
                    while k < Int32(SF4):
                        aux_c[pp * Int32(AUX4) + k] = sfs_c[tt * Int32(SF4) + k]
                        k = k + Int32(32)
                    if lane < Int32(TOPK):
                        aux_c[pp * Int32(AUX4) + Int32(SF4) + lane] = ws_c[tt * Int32(TOPK) + lane]
                    qi = qi + Int32(4)
                cute.arch.fence_acq_rel_sys()
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                if tid == Int32(0):
                    cute.arch.store(
                        ptr(Int64, Int64(A["cscr"]) + Int64(b) * Int64(CSCR_B) + Int64(32), 8),
                        epoch, sem="release", scope="gpu",
                    )
            cst = Int64(A["cstage"]) + Int64(j) * Int64(CSTAGE)
            src = cute.make_tensor(ptr(Int64, Int64(SPAN_LO), 16), cute.make_layout(T * H8))
            dst = cute.make_tensor(ptr(Int64, cst, 16), cute.make_layout(T * H8))
            q0 = Int32(0)
            q = Int32(0)
            while q0 < n_eq:
                rows = []
                for rr in cutlass.range_constexpr(RB):
                    q = q0 + Int32(rr)
                    if q >= n_eq:
                        q = n_eq - Int32(1)
                    rows.append(q)
                vals = []
                for rr in cutlass.range_constexpr(RB):
                    ts = g_sc_j[Int32(CSMALL) + n_lt + rows[rr]] if cutlass.const_expr(BALANCED_CHUNKS) else sc[Int32(CSMALL) + rows[rr]]
                    for k in cutlass.range_constexpr(WPT):
                        vals.append(src[ts * Int32(H8) + tid + Int32(128 * k)])
                for rr in cutlass.range_constexpr(RB):
                    for k in cutlass.range_constexpr(WPT):
                        dst[(n_lt + rows[rr]) * Int32(H8) + tid + Int32(128 * k)] = vals[rr * WPT + k]
                q0 = q0 + Int32(RB)
            if cutlass.const_expr(CHUNK_PACE):
                # Hand off (n_lt, n_eq) to the single ordered FIFO pacer CTA.
                cute.arch.fence_acq_rel_sys()
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                if tid == Int32(0):
                    sc[Int32(0)] = n_lt
                    sc[Int32(1)] = n_eq
                    cute.arch.store(
                        ptr(Int64, Int64(A["cscr"]) + Int64(b) * Int64(CSCR_B) + Int64(16), 8),
                        epoch, sem="release", scope="gpu",
                    )
            else:
                if cutlass.const_expr(RECORD_FIRST_NS > 0):
                    # Issue after the owner's record put (bounded: ordering is a
                    # latency preference only, every commit stands alone).
                    if tid == Int32(0):
                        rf = ptr(Int64, Int64(A["rflag"]) + Int64(j) * Int64(8), 8)
                        w0 = _gt()
                        v = cute.arch.load(rf, Int64, sem="acquire", scope="gpu")
                        while v < epoch:
                            v = cute.arch.load(rf, Int64, sem="acquire", scope="gpu")
                            if _gt() - w0 > Int64(RECORD_FIRST_NS):
                                v = epoch
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                if n_eq > Int32(0):
                    word = Int64(A["txc"]) + (Int64(j) * Int64(G) + Int64(cc)) * Int64(8)
                    if tid == Int32(0):
                        cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    cute.arch.griddepcontrol_launch_dependents()
                    off = Int64(n_lt) * Int64(HB)
                    nbytes = n_eq * Int32(HB)
                    gin.put_commit_nbi_block(
                        tx, u8(tbl(j, 1) + Int64(ACT_OFF) + off, nbytes), u8(cst + off, nbytes),
                        cute.make_tensor(ptr(Int64, tbl(j, 7) + Int64(cc) * Int64(8), 8), cute.make_layout(1)),
                        cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                        owner,
                    )
                    pstamp(tid, "sender_chunk_put")
                else:
                    cute.arch.griddepcontrol_launch_dependents()

        @cute.jit
        def t0_prefetch_fc1(pf_bid, tid, pf_base: Int64, pf_bytes: Int64):
            base = pf_base
            total_b = pf_bytes
            if base == Int64(0):
                base = cute.arch.load(ptr(Int64, Int64(T0_PF_INFO), 8), Int64, sem="relaxed", scope="gpu")
                total_b = cute.arch.load(ptr(Int64, Int64(T0_PF_INFO) + Int64(8), 8), Int64, sem="relaxed", scope="gpu")
            if base != Int64(0):
                lim = Int64(T0_PF_BYTES)
                if total_b < lim:
                    lim = total_b
                stride = Int64(T0_PF_CTAS) * Int64(128 * 128)
                off = (Int64(pf_bid) * Int64(128) + Int64(tid)) * Int64(128)
                while off < lim:
                    _pf_l2(base + off)
                    off = off + stride

        @cute.kernel
        def sender_chunked_kernel(pf_base: Int64, pf_bytes: Int64):
            smem_rec = None
            s_sc = None
            s_tok = None
            s_dst = None
            _smem_c = cutlass.utils.SmemAllocator()
            if cutlass.const_expr(SMEM_CHUNK_REC):
                smem_rec = _smem_c.allocate_array(Int32, E * 129)
            s_sc = _smem_c.allocate_array(Int32, 128)
            if cutlass.const_expr(COALESCED_AUX):
                s_tok = _smem_c.allocate_array(Int32, 128)
                s_dst = _smem_c.allocate_array(Int32, 128)
            b, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            b = Int32(b)
            n_send_ctas = Int32(N * (1 + G) + (1 if CHUNK_PACE else 0))
            if cutlass.const_expr(T0_PF_BYTES > 0) and b >= n_send_ctas:
                t0_prefetch_fc1(b - n_send_ctas, tid, pf_base, pf_bytes)
                cute.arch.griddepcontrol_launch_dependents()
                pstamp(tid, "sender_pf_out")
            else:
                pstamp(tid, "sender_in")
                epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
                if cutlass.const_expr(CHUNK_PACE):
                    if b >= Int32(1) and b <= Int32(N):
                        rj = b - Int32(1)
                        record_send_chunked(
                            rj, tid, Int32(tbl(rj, 0)), epoch,
                            smem_rec=smem_rec, s_sc=s_sc, s_tok=(s_tok if COALESCED_AUX else None), s_dst=(s_dst if COALESCED_AUX else None),
                        )
                        pstamp(tid, "sender_rec_out")
                    elif b > Int32(N):
                        cidx = b - Int32(N + 1)
                        cc = cidx // Int32(N)
                        j = cidx - cc * Int32(N)
                        b_slot = Int32(N) + j * Int32(G) + cc
                        chunk_send(b_slot, j, cc, tid, Int32(tbl(j, 0)), epoch, s_sc=s_sc)
                    else:
                        # Single ordered FIFO pacer CTA: retire prior epoch, then post
                        # ALL N records first in Latin-square rotated peer order, then
                        # chunks cc = 0..G-1 in chunk-major Latin-square rotated order
                        # on ONE single GIN context (zero QP round-robin / zero incast!).
                        if cutlass.const_expr(QUIET_EVERY == 1):
                            gin.quiet(tx)
                        else:
                            if epoch % Int64(QUIET_EVERY) == Int64(0):
                                gin.quiet(tx)
                        for step in cutlass.range_constexpr(N):
                            jp = Int32(PACE_ORDER[step])
                            owner = Int32(tbl(jp, 0))
                            if tid == Int32(0):
                                rf = ptr(Int64, Int64(A["rflag"]) + Int64(jp) * Int64(8), 8)
                                v = cute.arch.load(rf, Int64, sem="acquire", scope="gpu")
                                while v < epoch:
                                    v = cute.arch.load(rf, Int64, sem="acquire", scope="gpu")
                                for cc_a in cutlass.range_constexpr(G):
                                    b_a = Int32(N) + jp * Int32(G) + Int32(cc_a)
                                    afp = ptr(Int64, Int64(A["cscr"]) + Int64(b_a) * Int64(CSCR_B) + Int64(32), 8)
                                    av = cute.arch.load(afp, Int64, sem="acquire", scope="gpu")
                                    while av < epoch:
                                        av = cute.arch.load(afp, Int64, sem="acquire", scope="gpu")
                            cute.arch.barrier(barrier_id=0, number_of_threads=128)
                            rec_addr = Int64(A["txrec"]) + Int64(jp) * Int64(REC_S)
                            cnt_p = cute.make_tensor(ptr(Int32, rec_addr + Int64(REC_B + T * 4), 4), cute.make_layout(G))
                            n_tot = Int32(0)
                            for gg in cutlass.range_constexpr(G):
                                n_tot = n_tot + cnt_p[Int32(gg)]
                            nbytes = Int32(REC_B + MAPB) + n_tot * Int32(AUXB)
                            word = Int64(A["txd"]) + Int64(jp) * Int64(8)
                            if tid == Int32(0):
                                cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                            cute.arch.fence_acq_rel_sys()
                            cute.arch.barrier(barrier_id=0, number_of_threads=128)
                            pstamp(tid, "sender_rec_put")
                            gin.put_commit_nbi_block(
                                tx, u8(tbl(jp, 2), nbytes), u8(rec_addr, nbytes),
                                cute.make_tensor(ptr(Int64, tbl(jp, 3), 8), cute.make_layout(1)),
                                cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                                owner,
                            )
                        for cc in cutlass.range_constexpr(G):
                            for step in cutlass.range_constexpr(N):
                                jp = Int32(PACE_ORDER[step])
                                owner = Int32(tbl(jp, 0))
                                b_st = Int32(N) + jp * Int32(G) + Int32(cc)
                                st_base = Int64(A["cscr"]) + Int64(b_st) * Int64(CSCR_B)
                                if tid == Int32(0):
                                    sfp = ptr(Int64, st_base + Int64(16), 8)
                                    v = cute.arch.load(sfp, Int64, sem="acquire", scope="gpu")
                                    while v < epoch:
                                        v = cute.arch.load(sfp, Int64, sem="acquire", scope="gpu")
                                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                                n_lt = cute.arch.load(ptr(Int32, st_base, 4), Int32, sem="relaxed", scope="gpu")
                                n_eq = cute.arch.load(ptr(Int32, st_base + Int64(4), 4), Int32, sem="relaxed", scope="gpu")
                                if n_eq > Int32(0):
                                    word = Int64(A["txc"]) + (Int64(jp) * Int64(G) + Int64(cc)) * Int64(8)
                                    if tid == Int32(0):
                                        cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                                    cute.arch.fence_acq_rel_sys()
                                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                                    cst = Int64(A["cstage"]) + Int64(jp) * Int64(CSTAGE)
                                    off = Int64(n_lt) * Int64(HB)
                                    cbytes = n_eq * Int32(HB)
                                    gin.put_commit_nbi_block(
                                        tx, u8(tbl(jp, 1) + Int64(ACT_OFF) + off, cbytes), u8(cst + off, cbytes),
                                        cute.make_tensor(ptr(Int64, tbl(jp, 7) + Int64(cc) * Int64(8), 8), cute.make_layout(1)),
                                        cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                                        owner,
                                    )
                                    pstamp(tid, "sender_chunk_put")
                else:
                    if cutlass.const_expr(QUIET_EVERY == 1):
                        gin.quiet(tx)
                    else:
                        if epoch % Int64(QUIET_EVERY) == Int64(0):
                            gin.quiet(tx)
                    if b < Int32(N):
                        record_send_chunked(
                            b, tid, Int32(tbl(b, 0)), epoch,
                            smem_rec=smem_rec, s_sc=s_sc, s_tok=(s_tok if COALESCED_AUX else None), s_dst=(s_dst if COALESCED_AUX else None),
                        )
                        cute.arch.griddepcontrol_launch_dependents()
                        pstamp(tid, "sender_rec_out")
                    else:
                        j = (b - Int32(N)) // Int32(G)
                        cc = (b - Int32(N)) - j * Int32(G)
                        chunk_send(b, j, cc, tid, Int32(tbl(j, 0)), epoch, s_sc=s_sc)
                pstamp(tid, "sender_out")

        @cute.kernel
        def sender_kernel(pf_base: Int64, pf_bytes: Int64):
            smem_scr = None
            if cutlass.const_expr(SMEM_RECORD):
                _smem = cutlass.utils.SmemAllocator()
                smem_scr = _smem.allocate_array(Int32, E * 129)
            j, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            j = Int32(j)
            if cutlass.const_expr(T0_PF_BYTES > 0) and j >= Int32(N):
                t0_prefetch_fc1(j - Int32(N), tid, pf_base, pf_bytes)
                pstamp(tid, "sender_pf_out")
            else:
                owner = Int32(tbl(j, 0))
                pstamp(tid, "sender_in")
                epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
                # Retire earlier calls' puts from this CTA's GIN slot (deferred
                # flush: by the time a call returns, every owner consumed them, so
                # only completion entries remain; QUIET_EVERY calls share one flush).
                if cutlass.const_expr(QUIET_EVERY == 1):
                    gin.quiet(tx)
                else:
                    if epoch % Int64(QUIET_EVERY) == Int64(0):
                        gin.quiet(tx)
                word = Int64(A["txd"]) + Int64(j) * Int64(8)
                if cutlass.const_expr(RF):
                    # Flagged record: the last input region put carries the dispatch
                    # commit (dsig), the record follows as tagged words without one.
                    if tid == Int32(0):
                        cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    for r in cutlass.range_constexpr(len(REGIONS) - 1):
                        gin.put_nbi_block(
                            tx, u8(tbl(j, 1) + Int64(REGIONS[r][1]), REGIONS[r][2]),
                            u8(Int64(REGIONS[r][0]), REGIONS[r][2]), owner,
                        )
                    gin.put_commit_nbi_block(
                        tx, u8(tbl(j, 1) + Int64(REGIONS[len(REGIONS) - 1][1]), REGIONS[len(REGIONS) - 1][2]),
                        u8(Int64(REGIONS[len(REGIONS) - 1][0]), REGIONS[len(REGIONS) - 1][2]),
                        cute.make_tensor(ptr(Int64, tbl(j, 3), 8), cute.make_layout(1)),
                        cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                        owner,
                    )
                    flag_refresh(j, tid, epoch)
                else:
                    if cutlass.const_expr(WARP_SPEC_SENDER):
                        # Warp 0 posts input regions over IBGDA while warps 1..3 build_record concurrently!
                        if tid < Int32(32):
                            for r in cutlass.range_constexpr(len(REGIONS)):
                                gin.put_nbi_thread0(
                                    tx, u8(tbl(j, 1) + Int64(REGIONS[r][1]), REGIONS[r][2]),
                                    u8(Int64(REGIONS[r][0]), REGIONS[r][2]), owner,
                                )
                        else:
                            build_record_96(j, tid - Int32(32), owner, epoch, smem_scr=smem_scr)
                        cute.arch.barrier(barrier_id=0, number_of_threads=128)
                        rec_addr = Int64(A["txrec"]) + Int64(j) * Int64(REC_S)
                    else:
                        # Data first; the record build overlaps the transfer.
                        for r in cutlass.range_constexpr(len(REGIONS)):
                            gin.put_nbi_block(
                                tx, u8(tbl(j, 1) + Int64(REGIONS[r][1]), REGIONS[r][2]),
                                u8(Int64(REGIONS[r][0]), REGIONS[r][2]), owner,
                            )
                if cutlass.const_expr(not WARP_SPEC_SENDER):
                    rec_addr = build_record(j, tid, owner, epoch, smem_scr=smem_scr)
                pstamp(tid, "sender_rec_built")
                if cutlass.const_expr(RF):
                    fsc = cute.make_tensor(ptr(Int32, Int64(FSC_BASE) + Int64(j) * Int64(FSC_STRIDE), 4),
                                           cute.make_layout(CSMALL))
                    fbytes = (Int32(E + 1) + fsc[Int32(CSMALL - 2)]) * Int32(8)
                    if (epoch & Int64(REFRESH_MASK)) == Int64(0):
                        fbytes = Int32(FWORDS * 8)
                    pstamp(tid, "sender_rec_put")
                    ftx = Int64(A["ftx"]) + Int64(j) * Int64(FSTR)
                    gin.put_nbi_block(tx, u8(tbl(j, 8), fbytes), u8(ftx, fbytes), owner)
                elif cutlass.const_expr(FUSED_COMMIT):
                    # One put carries the record and the commit: NCCL delivers the
                    # strong VA signal-add after the payload.
                    if tid == Int32(0):
                        cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    pstamp(tid, "sender_rec_put")
                    gin.put_commit_nbi_block(
                        tx, u8(tbl(j, 2), REC_B), u8(rec_addr, REC_B),
                        cute.make_tensor(ptr(Int64, tbl(j, 3), 8), cute.make_layout(1)),
                        cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                        owner,
                    )
                else:
                    gin.put_nbi_block(tx, u8(tbl(j, 2), REC_B), u8(rec_addr, REC_B), owner)
                    gin.fence()
                    if tid == Int32(0):
                        cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    gin.commit_nbi_block(
                        tx,
                        cute.make_tensor(ptr(Int64, tbl(j, 3), 8), cute.make_layout(1)),
                        cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                        owner,
                    )
                pstamp(tid, "sender_out")

        @cute.jit
        def sender(stream: cuda.CUstream, pf_base: Int64, pf_bytes: Int64):
            pf_g = T0_PF_CTAS if T0_PF_BYTES > 0 else 0
            if cutlass.const_expr(G > 0):
                sender_chunked_kernel(pf_base, pf_bytes).launch(grid=[N * (1 + G) + (1 if CHUNK_PACE else 0) + pf_g, 1, 1], block=[128, 1, 1], stream=stream)
            else:
                sender_kernel(pf_base, pf_bytes).launch(grid=[N + pf_g, 1, 1], block=[128, 1, 1], stream=stream)

        STAGE_G = min(G, 4) if G > 0 else 0

        @cute.kernel
        def sender_stage_kernel(pf_base: Int64, pf_bytes: Int64):
            s_pf = None
            smem_rec = None
            s_sc = None
            s_tok = None
            s_dst = None
            _smem_ss = cutlass.utils.SmemAllocator()
            if cutlass.const_expr(T0_PF_ACTIVE):
                s_pf = _smem_ss.allocate_array(Int32, 2 * E + 2)
            if cutlass.const_expr(SMEM_CHUNK_REC):
                smem_rec = _smem_ss.allocate_array(Int32, E * 129)
            s_sc = _smem_ss.allocate_array(Int32, 128)
            if cutlass.const_expr(COALESCED_AUX):
                s_tok = _smem_ss.allocate_array(Int32, 128)
                s_dst = _smem_ss.allocate_array(Int32, 128)
            b, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            b = Int32(b)
            n_stage_ctas = Int32(N * (1 + STAGE_G))
            if cutlass.const_expr(T0_PF_BYTES > 0) and b >= n_stage_ctas:
                t0_prefetch_fc1(b - n_stage_ctas, tid, pf_base, pf_bytes)
                pstamp(tid, "sender_pf_out")
            else:
                pstamp(tid, "sender_in")
                epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
                if b < Int32(N):
                    record_send_chunked(
                        b, tid, Int32(tbl(b, 0)), epoch,
                        smem_rec=smem_rec, s_sc=s_sc,
                        s_tok=(s_tok if COALESCED_AUX else None),
                        s_dst=(s_dst if COALESCED_AUX else None),
                    )
                    pstamp(tid, "sender_rec_out")
                else:
                    cidx = b - Int32(N)
                    c0 = cidx // Int32(N)
                    j = cidx - c0 * Int32(N)
                    owner = Int32(tbl(j, 0))
                    g_sc_j = cute.make_tensor(
                        ptr(Int32, Int64(A["cscr"]) + Int64(j) * Int64(CSCR_B), 4),
                        cute.make_layout(CSMALL + T),
                    )
                    lane = tid % Int32(32)
                    warp = tid // Int32(32)
                    below_mask = (Int32(1) << lane) - Int32(1)
                    if cutlass.const_expr(BALANCED_CHUNKS):
                        if tid == Int32(0):
                            rf = ptr(Int64, Int64(A["rflag"]) + Int64(j) * Int64(8), 8)
                            v = cute.arch.load(rf, Int64, sem="acquire", scope="gpu")
                            while v < epoch:
                                v = cute.arch.load(rf, Int64, sem="acquire", scope="gpu")
                        cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    # Pass 1: build AUX metadata & bump adp for ALL chunks owned by this CTA
                    # BEFORE copying cstage hidden payloads so sender_rec_put fires immediately.
                    rec_addr_c = Int64(A["txrec"]) + Int64(j) * Int64(REC_S)
                    mp_c = cute.make_tensor(ptr(Int32, rec_addr_c + Int64(REC_B), 4), cute.make_layout(T))
                    cnt_c = cute.make_tensor(ptr(Int32, rec_addr_c + Int64(REC_B + T * 4), 4), cute.make_layout(G))
                    aux_c = cute.make_tensor(ptr(Int32, rec_addr_c + Int64(REC_B + MAPB), 4), cute.make_layout(T * AUX4))
                    sfs_c = cute.make_tensor(ptr(Int32, Int64(SF_SRC), 4), cute.make_layout(T * SF4))
                    ws_c = cute.make_tensor(ptr(Int32, Int64(W_SRC), 4), cute.make_layout(T * TOPK))
                    cc = c0
                    while cc < Int32(G):
                        b_slot = Int32(N) + j * Int32(G) + cc
                        sc = cute.make_tensor(
                            ptr(Int32, Int64(A["cscr"]) + Int64(b_slot) * Int64(CSCR_B), 4),
                            cute.make_layout(CSMALL + T),
                        )
                        n_lt = Int32(0)
                        n_eq = Int32(0)
                        if cutlass.const_expr(BALANCED_CHUNKS):
                            n_lt = g_sc_j[Int32(32) + cc]
                            n_eq = g_sc_j[Int32(33) + cc] - n_lt
                        else:
                            r = Int32(0)
                            while r < Int32(CT):
                                t = r * Int32(128) + tid
                                c = Int32(-1)
                                if t < Int32(T):
                                    c = chunk_of(t, owner)
                                eq = Int32(0)
                                if c == cc:
                                    eq = Int32(1)
                                lt = Int32(0)
                                if c >= Int32(0):
                                    if c < cc:
                                        lt = Int32(1)
                                meq = Int32(cute.arch.vote_ballot_sync(eq == Int32(1)))
                                mlt = Int32(cute.arch.vote_ballot_sync(lt == Int32(1)))
                                if lane == Int32(0):
                                    s_sc[warp] = Int32(cute.arch.popc(meq))
                                    s_sc[Int32(4) + warp] = Int32(cute.arch.popc(mlt))
                                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                                woff = Int32(0)
                                tot_eq = Int32(0)
                                tot_lt = Int32(0)
                                for w in cutlass.range_constexpr(4):
                                    ce = s_sc[Int32(w)]
                                    if Int32(w) < warp:
                                        woff = woff + ce
                                    tot_eq = tot_eq + ce
                                    tot_lt = tot_lt + s_sc[Int32(4 + w)]
                                if eq == Int32(1):
                                    sc[Int32(CSMALL) + n_eq + woff + Int32(cute.arch.popc(meq & below_mask))] = t
                                n_eq = n_eq + tot_eq
                                n_lt = n_lt + tot_lt
                                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                                r = r + Int32(1)
                        if tid == Int32(0):
                            sc[Int32(0)] = n_lt
                            sc[Int32(1)] = n_eq
                            cnt_c[cc] = n_eq
                        q = tid
                        while q < n_eq:
                            tt = g_sc_j[Int32(CSMALL) + n_lt + q] if cutlass.const_expr(BALANCED_CHUNKS) else sc[Int32(CSMALL) + q]
                            mp_c[tt] = (n_lt + q) | (cc << Int32(24))
                            q = q + Int32(128)
                        qi = warp
                        while qi < n_eq:
                            tt = g_sc_j[Int32(CSMALL) + n_lt + qi] if cutlass.const_expr(BALANCED_CHUNKS) else sc[Int32(CSMALL) + qi]
                            pp = n_lt + qi
                            k = lane
                            while k < Int32(SF4):
                                aux_c[pp * Int32(AUX4) + k] = sfs_c[tt * Int32(SF4) + k]
                                k = k + Int32(32)
                            if lane < Int32(TOPK):
                                aux_c[pp * Int32(AUX4) + Int32(SF4) + lane] = ws_c[tt * Int32(TOPK) + lane]
                            qi = qi + Int32(4)
                        cute.arch.fence_acq_rel_sys()
                        cute.arch.barrier(barrier_id=0, number_of_threads=128)
                        if tid == Int32(0):
                            cute.arch.store(
                                ptr(Int64, Int64(A["cscr"]) + Int64(b_slot) * Int64(CSCR_B) + Int64(32), 8),
                                epoch, sem="release", scope="gpu",
                            )
                        cc = cc + Int32(STAGE_G)
                    # Pass 2: stage hidden rows into cstage in chunk order (0..3 first, then 4..7)
                    cst = Int64(A["cstage"]) + Int64(j) * Int64(CSTAGE)
                    src = cute.make_tensor(ptr(Int64, Int64(SPAN_LO), 16), cute.make_layout(T * H8))
                    dst = cute.make_tensor(ptr(Int64, cst, 16), cute.make_layout(T * H8))
                    cc = c0
                    while cc < Int32(G):
                        b_slot = Int32(N) + j * Int32(G) + cc
                        sc = cute.make_tensor(
                            ptr(Int32, Int64(A["cscr"]) + Int64(b_slot) * Int64(CSCR_B), 4),
                            cute.make_layout(CSMALL + T),
                        )
                        n_lt = sc[Int32(0)]
                        n_eq = sc[Int32(1)]
                        q0 = Int32(0)
                        while q0 < n_eq:
                            rows = []
                            for rr in cutlass.range_constexpr(RB):
                                q = q0 + Int32(rr)
                                if q >= n_eq:
                                    q = n_eq - Int32(1)
                                rows.append(q)
                            vals = []
                            for rr in cutlass.range_constexpr(RB):
                                ts = g_sc_j[Int32(CSMALL) + n_lt + rows[rr]] if cutlass.const_expr(BALANCED_CHUNKS) else sc[Int32(CSMALL) + rows[rr]]
                                for k in cutlass.range_constexpr(WPT):
                                    vals.append(src[ts * Int32(H8) + tid + Int32(128 * k)])
                            for rr in cutlass.range_constexpr(RB):
                                for k in cutlass.range_constexpr(WPT):
                                    dst[(n_lt + rows[rr]) * Int32(H8) + tid + Int32(128 * k)] = vals[rr * WPT + k]
                            if cutlass.const_expr(H8_REM > 0):
                                if tid < Int32(H8_REM):
                                    tvals = []
                                    for rr in cutlass.range_constexpr(RB):
                                        ts = g_sc_j[Int32(CSMALL) + n_lt + rows[rr]] if cutlass.const_expr(BALANCED_CHUNKS) else sc[Int32(CSMALL) + rows[rr]]
                                        tvals.append(src[ts * Int32(H8) + Int32(128 * WPT) + tid])
                                    for rr in cutlass.range_constexpr(RB):
                                        dst[(n_lt + rows[rr]) * Int32(H8) + Int32(128 * WPT) + tid] = tvals[rr]
                            q0 = q0 + Int32(RB)
                        cute.arch.fence_acq_rel_sys()
                        cute.arch.barrier(barrier_id=0, number_of_threads=128)
                        if tid == Int32(0):
                            cute.arch.store(
                                ptr(Int64, Int64(A["cscr"]) + Int64(b_slot) * Int64(CSCR_B) + Int64(16), 8),
                                epoch, sem="release", scope="gpu",
                            )
                        cc = cc + Int32(STAGE_G)

        @cute.kernel
        def sender_pace_kernel():
            tid, _, _ = cute.arch.thread_idx()
            epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
            if cutlass.const_expr(QUIET_EVERY == 1):
                gin.quiet(tx)
            else:
                if epoch % Int64(QUIET_EVERY) == Int64(0):
                    gin.quiet(tx)
            for jp in cutlass.range_constexpr(N):
                jp_i = Int32(PACE_ORDER[jp])
                owner = Int32(tbl(jp_i, 0))
                if tid == Int32(0):
                    rf = ptr(Int64, Int64(A["rflag"]) + Int64(jp_i) * Int64(8), 8)
                    v = cute.arch.load(rf, Int64, sem="acquire", scope="gpu")
                    while v < epoch:
                        v = cute.arch.load(rf, Int64, sem="acquire", scope="gpu")
                    for cc_a in cutlass.range_constexpr(G):
                        b_a = Int32(N) + jp_i * Int32(G) + Int32(cc_a)
                        afp = ptr(Int64, Int64(A["cscr"]) + Int64(b_a) * Int64(CSCR_B) + Int64(32), 8)
                        av = cute.arch.load(afp, Int64, sem="acquire", scope="gpu")
                        while av < epoch:
                            av = cute.arch.load(afp, Int64, sem="acquire", scope="gpu")
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                rec_addr = Int64(A["txrec"]) + Int64(jp_i) * Int64(REC_S)
                cnt_p = cute.make_tensor(ptr(Int32, rec_addr + Int64(REC_B + T * 4), 4), cute.make_layout(G))
                n_tot = Int32(0)
                for gg in cutlass.range_constexpr(G):
                    n_tot = n_tot + cnt_p[Int32(gg)]
                nbytes = Int32(REC_B + MAPB) + n_tot * Int32(AUXB)
                word = Int64(A["txd"]) + Int64(jp_i) * Int64(8)
                if tid == Int32(0):
                    cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                cute.arch.fence_acq_rel_sys()
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                pstamp(tid, "sender_rec_put")
                gin.put_commit_nbi_block(
                    tx, u8(tbl(jp_i, 2), nbytes), u8(rec_addr, nbytes),
                    cute.make_tensor(ptr(Int64, tbl(jp_i, 3), 8), cute.make_layout(1)),
                    cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                    owner,
                )
            for cc in cutlass.range_constexpr(G):
                for jp in cutlass.range_constexpr(N):
                    jp_i = Int32(PACE_ORDER[jp])
                    owner = Int32(tbl(jp_i, 0))
                    b_st = Int32(N) + jp_i * Int32(G) + Int32(cc)
                    st_base = Int64(A["cscr"]) + Int64(b_st) * Int64(CSCR_B)
                    if tid == Int32(0):
                        sfp = ptr(Int64, st_base + Int64(16), 8)
                        v = cute.arch.load(sfp, Int64, sem="acquire", scope="gpu")
                        while v < epoch:
                            v = cute.arch.load(sfp, Int64, sem="acquire", scope="gpu")
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    n_lt = cute.arch.load(ptr(Int32, st_base, 4), Int32, sem="relaxed", scope="gpu")
                    n_eq = cute.arch.load(ptr(Int32, st_base + Int64(4), 4), Int32, sem="relaxed", scope="gpu")
                    if n_eq > Int32(0):
                        word = Int64(A["txc"]) + (Int64(jp_i) * Int64(G) + Int64(cc)) * Int64(8)
                        if tid == Int32(0):
                            cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                        cute.arch.fence_acq_rel_sys()
                        cute.arch.barrier(barrier_id=0, number_of_threads=128)
                        cst = Int64(A["cstage"]) + Int64(jp_i) * Int64(CSTAGE)
                        off = Int64(n_lt) * Int64(HB)
                        cbytes = n_eq * Int32(HB)
                        gin.put_commit_nbi_block(
                            tx, u8(tbl(jp_i, 1) + off, cbytes), u8(cst + off, cbytes),
                            cute.make_tensor(ptr(Int64, tbl(jp_i, 7) + Int64(cc) * Int64(8), 8), cute.make_layout(1)),
                            cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                            owner,
                        )
                        pstamp(tid, "sender_chunk_put")
            pstamp(tid, "sender_out")

        @cute.jit
        def sender_stage(stream: cuda.CUstream, pf_base: Int64, pf_bytes: Int64):
            pf_g = T0_PF_CTAS if T0_PF_BYTES > 0 else 0
            sender_stage_kernel(pf_base, pf_bytes).launch(
                grid=[N * (1 + STAGE_G) + pf_g, 1, 1], block=[128, 1, 1], stream=stream
            )

        @cute.jit
        def sender_pace(stream: cuda.CUstream):
            sender_pace_kernel().launch(grid=[1, 1, 1], block=[128, 1, 1], stream=stream)

        @cute.kernel
        def forwarder_kernel():
            _smem_fwd = cutlass.utils.SmemAllocator()
            s_scr = _smem_fwd.allocate_array(Int32, E + 2) if cutlass.const_expr(FWD_SKIP_EMPTY) else None
            b, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            b = Int32(b)
            j = b // Int32(FS)
            h = b % Int32(FS)
            source = Int32(tbl(j, 0))
            epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
            gin.quiet(fw)  # previous call's puts from this CTA's stage are retired before reuse
            if tid == Int32(0):
                mp = ptr(Int64, Int64(A["k2meta"]), 8)
                m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
                while m < epoch:
                    m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            rec = cute.make_tensor(ptr(Int32, Int64(A["inbox"]) + Int64(j) * Int64(REC_S), 4), cute.make_layout(REC_I32))
            tot = cute.make_tensor(ptr(Int32, Int64(A["k2tot"]), 4), cute.make_layout(E))
            if cutlass.const_expr(FWD_SKIP_EMPTY):
                scr = s_scr
            else:
                scr = cute.make_tensor(ptr(Int32, Int64(A["fscr"]) + Int64(b) * Int64(L.scratch_bytes), 4), cute.make_layout(E + 2))
            shadow_comb = tbl(j, 4)
            stage = Int64(A["stage"]) + Int64(b) * Int64(STAGE_STRIDE)
            ret_base = tbl(j, 5) + Int64(h) * Int64(STRIDE)
            sent0 = Int64(half_masks_0[0])
            sent1 = Int64(half_masks_1[0])
            sent2 = Int64(half_masks_2[0])
            for hh in cutlass.range_constexpr(1, FS):
                if h == Int32(hh):
                    sent0 = Int64(half_masks_0[hh])
                    if cutlass.const_expr(E > 48):
                        sent1 = Int64(half_masks_1[hh])
                    if cutlass.const_expr(E > 96):
                        sent2 = Int64(half_masks_2[hh])
            if cutlass.const_expr(FWD_SKIP_EMPTY):
                if tid == Int32(0):
                    for e in cutlass.range_constexpr(E):
                        if cutlass.const_expr(e < 48):
                            if (sent0 >> Int64(e)) & Int64(1) == Int64(0):
                                if rec[e] == Int32(0):
                                    sent0 = sent0 | Int64(1 << e)
                        elif cutlass.const_expr(e < 96):
                            if (sent1 >> Int64(e - 48)) & Int64(1) == Int64(0):
                                if rec[e] == Int32(0):
                                    sent1 = sent1 | Int64(1 << (e - 48))
                        else:
                            if (sent2 >> Int64(e - 96)) & Int64(1) == Int64(0):
                                if rec[e] == Int32(0):
                                    sent2 = sent2 | Int64(1 << (e - 96))
            go = Int32(1)
            wpos = Int32(0)
            committed = Int32(0)
            word = Int64(A["txf"]) + Int64(b) * Int64(8)
            while go == Int32(1):
                if tid == Int32(0):
                    nnew = Int32(0)
                    for e in cutlass.range_constexpr(E):
                        f = Int32(0)
                        if cutlass.const_expr(e < 48):
                            if (sent0 >> Int64(e)) & Int64(1) == Int64(0):
                                c = cute.arch.load(ptr(Int32, Int64(A["k2cnt"] + 4 * e), 4), Int32, sem="acquire", scope="gpu")
                                if c >= tot[e] * Int32(HTNW):
                                    f = Int32(1)
                                    sent0 = sent0 | Int64(1 << e)
                                    nnew = nnew + Int32(1)
                        elif cutlass.const_expr(e < 96):
                            if (sent1 >> Int64(e - 48)) & Int64(1) == Int64(0):
                                c = cute.arch.load(ptr(Int32, Int64(A["k2cnt"] + 4 * e), 4), Int32, sem="acquire", scope="gpu")
                                if c >= tot[e] * Int32(HTNW):
                                    f = Int32(1)
                                    sent1 = sent1 | Int64(1 << (e - 48))
                                    nnew = nnew + Int32(1)
                        else:
                            if (sent2 >> Int64(e - 96)) & Int64(1) == Int64(0):
                                c = cute.arch.load(ptr(Int32, Int64(A["k2cnt"] + 4 * e), 4), Int32, sem="acquire", scope="gpu")
                                if c >= tot[e] * Int32(HTNW):
                                    f = Int32(1)
                                    sent2 = sent2 | Int64(1 << (e - 96))
                                    nnew = nnew + Int32(1)
                        scr[e] = f
                    scr[E] = nnew
                    done_all = Int32(1)
                    if sent0 != Int64(full_mask_0):
                        done_all = Int32(0)
                    if cutlass.const_expr(E > 48):
                        if sent1 != Int64(full_mask_1):
                            done_all = Int32(0)
                    if cutlass.const_expr(E > 96):
                        if sent2 != Int64(full_mask_2):
                            done_all = Int32(0)
                    scr[E + 1] = done_all
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                nnew_all = scr[E]
                done_all = scr[E + 1]
                if nnew_all > Int32(0):
                    w0 = wpos
                    for e in cutlass.range_constexpr(E):
                        if scr[e] == Int32(1):
                            ne = rec[e]
                            pos = Int32(0)
                            while pos < ne:
                                # RB_COPY rows per pass; rows past the end
                                # repeat row ``pos`` (identical rewrite).
                                srcs = []
                                dsts = []
                                for r in cutlass.range_constexpr(RB_COPY):
                                    pr = pos + Int32(r)
                                    if pr >= ne:
                                        pr = pos
                                    v = Int64(rec[Int32(E + e * T) + pr])
                                    slot = stage + Int64(wpos + pr - pos) * Int64(SLOT)
                                    if tid == Int32(0):
                                        cute.arch.store(ptr(Int64, slot, 8), v, sem="relaxed", scope="gpu")
                                    srcs.append(shadow_comb + v * Int64(ROW))
                                    dsts.append(slot + Int64(16))
                                copy_rows(dsts, srcs, tid)
                                nb = ne - pos
                                if nb > Int32(RB_COPY):
                                    nb = Int32(RB_COPY)
                                wpos = wpos + nb
                                pos = pos + nb
                    if cutlass.const_expr(FWD_FUSED_COMMIT):
                        if done_all == Int32(1):
                            if wpos > w0:
                                if tid == Int32(0):
                                    cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    if wpos > w0:
                        pstamp(tid, "fwd_first_put")
                        pstamp(tid, "fwd_last_put")
                        nbytes = Int64(wpos - w0) * Int64(SLOT)
                        if cutlass.const_expr(FWD_FUSED_COMMIT):
                            if done_all == Int32(1):
                                gin.put_commit_nbi_block(
                                    fw,
                                    u8(ret_base + Int64(w0) * Int64(SLOT), nbytes),
                                    u8(stage + Int64(w0) * Int64(SLOT), nbytes),
                                    cute.make_tensor(ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)),
                                    cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                                    source,
                                )
                                committed = Int32(1)
                            else:
                                gin.put_nbi_block(fw, u8(ret_base + Int64(w0) * Int64(SLOT), nbytes),
                                                  u8(stage + Int64(w0) * Int64(SLOT), nbytes), source)
                        else:
                            gin.put_nbi_block(fw, u8(ret_base + Int64(w0) * Int64(SLOT), nbytes),
                                              u8(stage + Int64(w0) * Int64(SLOT), nbytes), source)
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                go = Int32(1) - done_all
            if committed == Int32(0):
                gin.fence()
                if tid == Int32(0):
                    cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                cute.arch.fence_acq_rel_sys()
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                gin.commit_nbi_block(
                    fw,
                    cute.make_tensor(ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)),
                    cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                    source,
                )
            pstamp(tid, "fwd_out")

        @cute.kernel
        def forwarder_rlc_kernel():
            # Opt 11: SMEM scratch + 128-bit batched copy_rows128 + fused final put+commit
            _smem_frlc3 = cutlass.utils.SmemAllocator()
            s_scr = _smem_frlc3.allocate_array(Int32, RLC_SMEM_B + 5)
            b, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            b = Int32(b)
            j = b // Int32(FS)
            h = b % Int32(FS)
            source = Int32(tbl(j, 0))
            epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
            if epoch > Int64(1):
                gin.quiet(fw)
            if cutlass.const_expr(FWD_WAIT_DISP_QUIET):
                dq_flag = ptr(Int64, Int64(A["k2meta"]) + Int64(8), 8)
                if b == Int32(0):
                    do_quiet = Int32(1)
                    if cutlass.const_expr(FWD_DISP_QUIET_DYNAMIC):
                        if tid == Int32(0):
                            mx_r = Int32(0)
                            for jj in cutlass.range_constexpr(N):
                                rec_j = cute.make_tensor(
                                    ptr(Int32, Int64(A["txrec"]) + Int64(jj) * Int64(REC_S), 4),
                                    cute.make_layout(E),
                                )
                                s_r = Int32(0)
                                for ee in cutlass.range_constexpr(E):
                                    s_r = s_r + rec_j[ee]
                                if s_r > mx_r:
                                    mx_r = s_r
                            s_scr[Int32(0)] = Int32(1) if (mx_r * Int32(100) > Int32(135 * AVG_PEER_ROUTES)) else Int32(0)
                        cute.arch.barrier(barrier_id=0, number_of_threads=128)
                        do_quiet = s_scr[Int32(0)]
                    if do_quiet != Int32(0):
                        gin.quiet(tx)
                    if tid == Int32(0):
                        cute.arch.store(dq_flag, epoch, sem="release", scope="gpu")
                else:
                    if tid == Int32(0):
                        dv = cute.arch.load(dq_flag, Int64, sem="acquire", scope="gpu")
                        while dv < epoch:
                            dv = cute.arch.load(dq_flag, Int64, sem="acquire", scope="gpu")
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
            if tid == Int32(0):
                mp = ptr(Int64, Int64(A["k2meta"]), 8)
                m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
                while m < epoch:
                    m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            shadow_comb = tbl(j, 4)
            stage = Int64(A["stage"]) + Int64(b) * Int64(STAGE_STRIDE)
            ret_base = tbl(j, 5) + Int64(h) * Int64(STRIDE)
            tag = epoch & Int64(0xFFFFFFFF)
            counts_base = cute.arch.load(ptr(Int64, Int64(RLC_COUNTS), 8), Int64, sem="relaxed", scope="gpu")
            counts = cute.make_tensor(ptr(Int32, counts_base + Int64(source) * Int64(T * 4), 4),
                                      cute.make_layout(T))
            dc = Int32(0)
            r = Int32(0)
            while r < Int32(CT):
                t = r * Int32(128) + tid
                hit = Int32(0)
                if t < Int32(T):
                    if counts[t] > Int32(0):
                        hit = Int32(1)
                dc = dc + Int32(cute.arch.popc(Int32(cute.arch.vote_ballot_sync(hit == Int32(1)))))
                r = r + Int32(1)
            if tid % Int32(32) == Int32(0):
                s_scr[Int32(RLC_SMEM_B + 1) + tid // Int32(32)] = dc
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            D = (s_scr[RLC_SMEM_B + 1] + s_scr[RLC_SMEM_B + 2]) + (s_scr[RLC_SMEM_B + 3] + s_scr[RLC_SMEM_B + 4])
            nmine = Int32(0)
            if D > h:
                nmine = (D - h + Int32(FS - 1)) // Int32(FS)
            word = Int64(A["txf"]) + Int64(b) * Int64(8)
            i = Int32(0)
            rpos = Int32(0)
            committed = Int32(0)
            sr_m0 = (nmine * Int32(3)) // Int32(4)
            sr_m1 = (nmine * Int32(7)) // Int32(8)
            sr_m2 = (nmine * Int32(19)) // Int32(20)
            sr_stage = Int32(0)
            sr_next = sr_m0
            if sr_next < Int32(32):
                sr_next = Int32(32)
            while i < nmine:
                if cutlass.const_expr(STAGE_RING > 0):
                    if rpos >= Int32(STAGE_RING):
                        gin.quiet(fw)
                        cute.arch.barrier(barrier_id=0, number_of_threads=128)
                        rpos = Int32(0)
                if tid == Int32(0):
                    n = Int32(0)
                    max_n = Int32(RLC_SMEM_B)
                    if cutlass.const_expr(STAGE_RING > 0):
                        rem_r = Int32(STAGE_RING) - rpos
                        if rem_r < max_n:
                            max_n = rem_r
                    go = Int32(1)
                    while go == Int32(1):
                        e = cute.arch.load(
                            ptr(Int64, Int64(A["rlcq"]) + (Int64(source) * Int64(T)
                                + Int64(h + Int32(FS) * (i + n))) * Int64(8), 8),
                            Int64, sem="acquire", scope="gpu")
                        if (e >> Int64(32)) == tag:
                            s_scr[n] = Int32(e & Int64(0xFFFFFFFF))
                            n = n + Int32(1)
                            if i + n >= nmine:
                                go = Int32(0)
                            if n >= max_n:
                                go = Int32(0)
                        else:
                            go = Int32(0)
                    s_scr[RLC_SMEM_B] = n
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                n_all = s_scr[RLC_SMEM_B]
                st_base = rpos if cutlass.const_expr(STAGE_RING > 0) else i
                k = Int32(0)
                if cutlass.const_expr(FP8_COMBINE):
                    if cutlass.const_expr(RB_COPY > 1):
                        while k + Int32(RB_COPY) <= n_all:
                            dsts = []
                            srcs = []
                            for rr in cutlass.range_constexpr(RB_COPY):
                                v = Int64(s_scr[k + Int32(rr)])
                                slot = stage + Int64(st_base + k + Int32(rr)) * Int64(SLOT)
                                if tid == Int32(0):
                                    cute.arch.store(ptr(Int64, slot, 8), v, sem="relaxed", scope="gpu")
                                dsts.append(slot + Int64(16))
                                row_idx = (v // Int64(TOPK)) if cutlass.const_expr(COMPACT_SHADOW_CO) else v
                                srcs.append(shadow_comb + row_idx * Int64(ROW))
                            quant_rows_bf16_to_fp8(dsts, srcs, tid)
                            k = k + Int32(RB_COPY)
                    while k < n_all:
                        v = Int64(s_scr[k])
                        slot = stage + Int64(st_base + k) * Int64(SLOT)
                        if tid == Int32(0):
                            cute.arch.store(ptr(Int64, slot, 8), v, sem="relaxed", scope="gpu")
                        row_idx = (v // Int64(TOPK)) if cutlass.const_expr(COMPACT_SHADOW_CO) else v
                        quant_row_bf16_to_fp8(slot + Int64(16), shadow_comb + row_idx * Int64(ROW), tid)
                        k = k + Int32(1)
                else:
                    if cutlass.const_expr(RB_COPY > 1):
                        while k + Int32(RB_COPY) <= n_all:
                            dsts = []
                            srcs = []
                            for rr in cutlass.range_constexpr(RB_COPY):
                                v = Int64(s_scr[k + Int32(rr)])
                                slot = stage + Int64(st_base + k + Int32(rr)) * Int64(SLOT)
                                if tid == Int32(0):
                                    cute.arch.store(ptr(Int64, slot, 8), v, sem="relaxed", scope="gpu")
                                dsts.append(slot + Int64(16))
                                row_idx = (v // Int64(TOPK)) if cutlass.const_expr(COMPACT_SHADOW_CO) else v
                                srcs.append(shadow_comb + row_idx * Int64(ROW))
                            copy_rows128(dsts, srcs, tid)
                            k = k + Int32(RB_COPY)
                    while k < n_all:
                        v = Int64(s_scr[k])
                        slot = stage + Int64(st_base + k) * Int64(SLOT)
                        if tid == Int32(0):
                            cute.arch.store(ptr(Int64, slot, 8), v, sem="relaxed", scope="gpu")
                        row_idx = (v // Int64(TOPK)) if cutlass.const_expr(COMPACT_SHADOW_CO) else v
                        copy_row128(slot + Int64(16), shadow_comb + row_idx * Int64(ROW), tid)
                        k = k + Int32(1)
                if n_all > Int32(0):  # CTA-uniform
                    nbytes = Int64(n_all) * Int64(SLOT)
                    if cutlass.const_expr(STREAM_RET):
                        if i + n_all == nmine:
                            if tid == Int32(0):
                                cute.arch.store(
                                    ptr(Int64, word, 8),
                                    (epoch << Int64(32)) | Int64(0x7FFFFFFF),
                                    sem="relaxed",
                                    scope="gpu",
                                )
                            cute.arch.fence_acq_rel_sys()
                            cute.arch.barrier(barrier_id=0, number_of_threads=128)
                            pstamp(tid, "fwd_first_put")
                            pstamp(tid, "fwd_last_put")
                            gin.put_commit_nbi_block(
                                fw,
                                u8(ret_base + Int64(i) * Int64(SLOT), nbytes),
                                u8(stage + Int64(st_base) * Int64(SLOT), nbytes),
                                cute.make_tensor(ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)),
                                cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                                source,
                            )
                            committed = Int32(1)
                        elif i + n_all >= sr_next:
                            if tid == Int32(0):
                                cute.arch.store(
                                    ptr(Int64, word, 8),
                                    (epoch << Int64(32)) | Int64(i + n_all),
                                    sem="relaxed",
                                    scope="gpu",
                                )
                            cute.arch.fence_acq_rel_sys()
                            cute.arch.barrier(barrier_id=0, number_of_threads=128)
                            pstamp(tid, "fwd_first_put")
                            pstamp(tid, "fwd_last_put")
                            gin.put_commit_nbi_block(
                                fw,
                                u8(ret_base + Int64(i) * Int64(SLOT), nbytes),
                                u8(stage + Int64(st_base) * Int64(SLOT), nbytes),
                                cute.make_tensor(ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)),
                                cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                                source,
                            )
                            if sr_stage == Int32(0):
                                sr_stage = Int32(1)
                                sr_next = sr_m1
                            elif sr_stage == Int32(1):
                                sr_stage = Int32(2)
                                sr_next = sr_m2
                            else:
                                sr_stage = Int32(3)
                                sr_next = nmine + Int32(1)
                        else:
                            cute.arch.fence_acq_rel_sys()
                            cute.arch.barrier(barrier_id=0, number_of_threads=128)
                            pstamp(tid, "fwd_first_put")
                            pstamp(tid, "fwd_last_put")
                            gin.put_nbi_block(fw, u8(ret_base + Int64(i) * Int64(SLOT), nbytes),
                                              u8(stage + Int64(st_base) * Int64(SLOT), nbytes), source)
                    elif cutlass.const_expr(FWD_FUSED_COMMIT):
                        if i + n_all == nmine:
                            if tid == Int32(0):
                                cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                            cute.arch.fence_acq_rel_sys()
                            cute.arch.barrier(barrier_id=0, number_of_threads=128)
                            pstamp(tid, "fwd_first_put")
                            pstamp(tid, "fwd_last_put")
                            gin.put_commit_nbi_block(
                                fw,
                                u8(ret_base + Int64(i) * Int64(SLOT), nbytes),
                                u8(stage + Int64(st_base) * Int64(SLOT), nbytes),
                                cute.make_tensor(ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)),
                                cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                                source,
                            )
                            committed = Int32(1)
                        else:
                            cute.arch.fence_acq_rel_sys()
                            cute.arch.barrier(barrier_id=0, number_of_threads=128)
                            pstamp(tid, "fwd_first_put")
                            pstamp(tid, "fwd_last_put")
                            gin.put_nbi_block(fw, u8(ret_base + Int64(i) * Int64(SLOT), nbytes),
                                              u8(stage + Int64(st_base) * Int64(SLOT), nbytes), source)
                    else:
                        cute.arch.fence_acq_rel_sys()
                        cute.arch.barrier(barrier_id=0, number_of_threads=128)
                        pstamp(tid, "fwd_first_put")
                        pstamp(tid, "fwd_last_put")
                        gin.put_nbi_block(fw, u8(ret_base + Int64(i) * Int64(SLOT), nbytes),
                                          u8(stage + Int64(st_base) * Int64(SLOT), nbytes), source)
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                i = i + n_all
                if cutlass.const_expr(STAGE_RING > 0):
                    rpos = rpos + n_all
            if committed == Int32(0):
                gin.fence()
                if tid == Int32(0):
                    sig_end = (
                        (epoch << Int64(32)) | Int64(0x7FFFFFFF)
                        if cutlass.const_expr(STREAM_RET)
                        else epoch
                    )
                    cute.arch.store(ptr(Int64, word, 8), sig_end, sem="relaxed", scope="gpu")
                cute.arch.fence_acq_rel_sys()
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                gin.commit_nbi_block(
                    fw,
                    cute.make_tensor(ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)),
                    cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                    source,
                )
            pstamp(tid, "fwd_out")

        PACKED_MAX_P = (N + PACKED_FWD_CTAS - 1) // PACKED_FWD_CTAS

        @cute.kernel
        def forwarder_rlc_packed_kernel():
            # Pack N cross peers (5..8) onto PACKED_FWD_CTAS (=4) CTAs (2 CTAs/SM ->
            # 2 reserved SMs instead of 3, giving K2 +1 full SM).
            _smem_fp = cutlass.utils.SmemAllocator()
            s_scr = _smem_fp.allocate_array(Int32, RLC_SMEM_B + 5)
            s_i = _smem_fp.allocate_array(Int32, PACKED_MAX_P)
            s_nm = _smem_fp.allocate_array(Int32, PACKED_MAX_P)
            s_cm = _smem_fp.allocate_array(Int32, PACKED_MAX_P)
            s_j = _smem_fp.allocate_array(Int32, PACKED_MAX_P)
            s_ns = _smem_fp.allocate_array(Int32, PACKED_MAX_P)
            s_st = _smem_fp.allocate_array(Int32, PACKED_MAX_P)
            s_rp = _smem_fp.allocate_array(Int32, PACKED_MAX_P)
            b, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            b = Int32(b)
            epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
            if epoch > Int64(1):
                gin.quiet(fw)
            if cutlass.const_expr(FWD_WAIT_DISP_QUIET):
                dq_flag = ptr(Int64, Int64(A["k2meta"]) + Int64(8), 8)
                if b == Int32(0):
                    do_quiet = Int32(1)
                    if cutlass.const_expr(FWD_DISP_QUIET_DYNAMIC):
                        if tid == Int32(0):
                            mx_r = Int32(0)
                            for jj in cutlass.range_constexpr(N):
                                rec_j = cute.make_tensor(
                                    ptr(Int32, Int64(A["txrec"]) + Int64(jj) * Int64(REC_S), 4),
                                    cute.make_layout(E),
                                )
                                s_r = Int32(0)
                                for ee in cutlass.range_constexpr(E):
                                    s_r = s_r + rec_j[ee]
                                if s_r > mx_r:
                                    mx_r = s_r
                            s_scr[Int32(0)] = Int32(1) if (mx_r * Int32(100) > Int32(135 * AVG_PEER_ROUTES)) else Int32(0)
                        cute.arch.barrier(barrier_id=0, number_of_threads=128)
                        do_quiet = s_scr[Int32(0)]
                    if do_quiet != Int32(0):
                        gin.quiet(tx)
                    if tid == Int32(0):
                        cute.arch.store(dq_flag, epoch, sem="release", scope="gpu")
                else:
                    if tid == Int32(0):
                        dv = cute.arch.load(dq_flag, Int64, sem="acquire", scope="gpu")
                        while dv < epoch:
                            dv = cute.arch.load(dq_flag, Int64, sem="acquire", scope="gpu")
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
            if tid == Int32(0):
                mp = ptr(Int64, Int64(A["k2meta"]), 8)
                m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
                while m < epoch:
                    m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            tag = epoch & Int64(0xFFFFFFFF)
            counts_base = cute.arch.load(ptr(Int64, Int64(RLC_COUNTS), 8), Int64, sem="relaxed", scope="gpu")
            for p in cutlass.range_constexpr(PACKED_MAX_P):
                idx_a = b + Int32(p * PACKED_FWD_CTAS)
                jp = idx_a if idx_a < Int32(N) else Int32(-1)
                if tid == Int32(0):
                    s_j[Int32(p)] = jp
                    s_i[Int32(p)] = Int32(0)
                    s_nm[Int32(p)] = Int32(0)
                    s_cm[Int32(p)] = Int32(1) if jp < Int32(0) else Int32(0)
                if jp >= Int32(0):
                    source_p = Int32(tbl(jp, 0))
                    counts = cute.make_tensor(
                        ptr(Int32, counts_base + Int64(source_p) * Int64(T * 4), 4),
                        cute.make_layout(T),
                    )
                    dc = Int32(0)
                    r = Int32(0)
                    while r < Int32(CT):
                        t = r * Int32(128) + tid
                        hit = Int32(0)
                        if t < Int32(T):
                            if counts[t] > Int32(0):
                                hit = Int32(1)
                        dc = dc + Int32(cute.arch.popc(Int32(cute.arch.vote_ballot_sync(hit == Int32(1)))))
                        r = r + Int32(1)
                    if tid % Int32(32) == Int32(0):
                        s_scr[Int32(RLC_SMEM_B + 1) + tid // Int32(32)] = dc
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    if tid == Int32(0):
                        nmp0 = (s_scr[RLC_SMEM_B + 1] + s_scr[RLC_SMEM_B + 2]) + (s_scr[RLC_SMEM_B + 3] + s_scr[RLC_SMEM_B + 4])
                        s_nm[Int32(p)] = nmp0
                        s_st[Int32(p)] = Int32(0)
                        s_rp[Int32(p)] = Int32(0)
                        m0p = (nmp0 * Int32(3)) // Int32(4)
                        if m0p < Int32(32):
                            m0p = Int32(32)
                        s_ns[Int32(p)] = m0p
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
            cute.arch.barrier(barrier_id=0, number_of_threads=128)

            active = Int32(0)
            for p in cutlass.range_constexpr(PACKED_MAX_P):
                if s_j[Int32(p)] >= Int32(0) and s_i[Int32(p)] < s_nm[Int32(p)]:
                    active = active + Int32(1)

            while active > Int32(0):
                for p in cutlass.range_constexpr(PACKED_MAX_P):
                    jp = s_j[Int32(p)]
                    ip = s_i[Int32(p)]
                    nmp = s_nm[Int32(p)]
                    if jp >= Int32(0) and ip < nmp:
                        source_p = Int32(tbl(jp, 0))
                        shadow_comb = tbl(jp, 4)
                        ret_base = tbl(jp, 5)
                        stage = Int64(A["stage"]) + Int64(jp) * Int64(STAGE_STRIDE)
                        word = Int64(A["txf"]) + Int64(jp) * Int64(8)
                        rpos_p = s_rp[Int32(p)]
                        if cutlass.const_expr(STAGE_RING > 0):
                            if rpos_p >= Int32(STAGE_RING):
                                gin.quiet(fw)
                                if tid == Int32(0):
                                    s_rp[Int32(p)] = Int32(0)
                                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                                rpos_p = Int32(0)
                        if tid == Int32(0):
                            n = Int32(0)
                            max_n = Int32(RLC_SMEM_B)
                            if cutlass.const_expr(STAGE_RING > 0):
                                rem_r = Int32(STAGE_RING) - rpos_p
                                if rem_r < max_n:
                                    max_n = rem_r
                            go = Int32(1)
                            while go == Int32(1):
                                e = cute.arch.load(
                                    ptr(Int64, Int64(A["rlcq"]) + (Int64(source_p) * Int64(T) + Int64(ip + n)) * Int64(8), 8),
                                    Int64, sem="acquire", scope="gpu",
                                )
                                if (e >> Int64(32)) == tag:
                                    s_scr[n] = Int32(e & Int64(0xFFFFFFFF))
                                    n = n + Int32(1)
                                    if ip + n >= nmp:
                                        go = Int32(0)
                                    if n >= max_n:
                                        go = Int32(0)
                                else:
                                    go = Int32(0)
                            s_scr[RLC_SMEM_B] = n
                        cute.arch.barrier(barrier_id=0, number_of_threads=128)
                        n_all = s_scr[RLC_SMEM_B]
                        st_base_p = rpos_p if cutlass.const_expr(STAGE_RING > 0) else ip
                        if n_all > Int32(0):
                            k = Int32(0)
                            if cutlass.const_expr(FP8_COMBINE):
                                if cutlass.const_expr(RB_COPY > 1):
                                    while k + Int32(RB_COPY) <= n_all:
                                        dsts = []
                                        srcs = []
                                        for rr in cutlass.range_constexpr(RB_COPY):
                                            v = Int64(s_scr[k + Int32(rr)])
                                            slot = stage + Int64(st_base_p + k + Int32(rr)) * Int64(SLOT)
                                            if tid == Int32(0):
                                                cute.arch.store(ptr(Int64, slot, 8), v, sem="relaxed", scope="gpu")
                                            dsts.append(slot + Int64(16))
                                            row_idx = (v // Int64(TOPK)) if cutlass.const_expr(COMPACT_SHADOW_CO) else v
                                            srcs.append(shadow_comb + row_idx * Int64(ROW))
                                        quant_rows_bf16_to_fp8(dsts, srcs, tid)
                                        k = k + Int32(RB_COPY)
                                while k < n_all:
                                    v = Int64(s_scr[k])
                                    slot = stage + Int64(st_base_p + k) * Int64(SLOT)
                                    if tid == Int32(0):
                                        cute.arch.store(ptr(Int64, slot, 8), v, sem="relaxed", scope="gpu")
                                    row_idx = (v // Int64(TOPK)) if cutlass.const_expr(COMPACT_SHADOW_CO) else v
                                    quant_row_bf16_to_fp8(slot + Int64(16), shadow_comb + row_idx * Int64(ROW), tid)
                                    k = k + Int32(1)
                            else:
                                if cutlass.const_expr(RB_COPY > 1):
                                    while k + Int32(RB_COPY) <= n_all:
                                        dsts = []
                                        srcs = []
                                        for rr in cutlass.range_constexpr(RB_COPY):
                                            v = Int64(s_scr[k + Int32(rr)])
                                            slot = stage + Int64(st_base_p + k + Int32(rr)) * Int64(SLOT)
                                            if tid == Int32(0):
                                                cute.arch.store(ptr(Int64, slot, 8), v, sem="relaxed", scope="gpu")
                                            dsts.append(slot + Int64(16))
                                            row_idx = (v // Int64(TOPK)) if cutlass.const_expr(COMPACT_SHADOW_CO) else v
                                            srcs.append(shadow_comb + row_idx * Int64(ROW))
                                        copy_rows128(dsts, srcs, tid)
                                        k = k + Int32(RB_COPY)
                                while k < n_all:
                                    v = Int64(s_scr[k])
                                    slot = stage + Int64(st_base_p + k) * Int64(SLOT)
                                    if tid == Int32(0):
                                        cute.arch.store(ptr(Int64, slot, 8), v, sem="relaxed", scope="gpu")
                                    row_idx = (v // Int64(TOPK)) if cutlass.const_expr(COMPACT_SHADOW_CO) else v
                                    copy_row128(slot + Int64(16), shadow_comb + row_idx * Int64(ROW), tid)
                                    k = k + Int32(1)
                            nbytes = Int64(n_all) * Int64(SLOT)
                            if cutlass.const_expr(STREAM_RET):
                                if ip + n_all == nmp:
                                    if tid == Int32(0):
                                        cute.arch.store(
                                            ptr(Int64, word, 8),
                                            (epoch << Int64(32)) | Int64(0x7FFFFFFF),
                                            sem="relaxed",
                                            scope="gpu",
                                        )
                                    cute.arch.fence_acq_rel_sys()
                                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                                    pstamp(tid, "fwd_first_put")
                                    pstamp(tid, "fwd_last_put")
                                    gin.put_commit_nbi_block(
                                        fw,
                                        u8(ret_base + Int64(ip) * Int64(SLOT), nbytes),
                                        u8(stage + Int64(st_base_p) * Int64(SLOT), nbytes),
                                        cute.make_tensor(ptr(Int64, tbl(jp, 6), 8), cute.make_layout(1)),
                                        cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                                        source_p,
                                    )
                                    if tid == Int32(0):
                                        s_cm[Int32(p)] = Int32(1)
                                elif ip + n_all >= s_ns[Int32(p)]:
                                    if tid == Int32(0):
                                        cute.arch.store(
                                            ptr(Int64, word, 8),
                                            (epoch << Int64(32)) | Int64(ip + n_all),
                                            sem="relaxed",
                                            scope="gpu",
                                        )
                                        stg = s_st[Int32(p)]
                                        if stg == Int32(0):
                                            s_st[Int32(p)] = Int32(1)
                                            s_ns[Int32(p)] = (nmp * Int32(7)) // Int32(8)
                                        elif stg == Int32(1):
                                            s_st[Int32(p)] = Int32(2)
                                            s_ns[Int32(p)] = (nmp * Int32(19)) // Int32(20)
                                        else:
                                            s_st[Int32(p)] = Int32(3)
                                            s_ns[Int32(p)] = nmp + Int32(1)
                                    cute.arch.fence_acq_rel_sys()
                                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                                    pstamp(tid, "fwd_first_put")
                                    pstamp(tid, "fwd_last_put")
                                    gin.put_commit_nbi_block(
                                        fw,
                                        u8(ret_base + Int64(ip) * Int64(SLOT), nbytes),
                                        u8(stage + Int64(st_base_p) * Int64(SLOT), nbytes),
                                        cute.make_tensor(ptr(Int64, tbl(jp, 6), 8), cute.make_layout(1)),
                                        cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                                        source_p,
                                    )
                                else:
                                    cute.arch.fence_acq_rel_sys()
                                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                                    pstamp(tid, "fwd_first_put")
                                    pstamp(tid, "fwd_last_put")
                                    gin.put_nbi_block(
                                        fw,
                                        u8(ret_base + Int64(ip) * Int64(SLOT), nbytes),
                                        u8(stage + Int64(st_base_p) * Int64(SLOT), nbytes),
                                        source_p,
                                    )
                            elif cutlass.const_expr(FWD_FUSED_COMMIT) and ip + n_all == nmp:
                                if tid == Int32(0):
                                    cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                                cute.arch.fence_acq_rel_sys()
                                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                                pstamp(tid, "fwd_first_put")
                                pstamp(tid, "fwd_last_put")
                                gin.put_commit_nbi_block(
                                    fw,
                                    u8(ret_base + Int64(ip) * Int64(SLOT), nbytes),
                                    u8(stage + Int64(st_base_p) * Int64(SLOT), nbytes),
                                    cute.make_tensor(ptr(Int64, tbl(jp, 6), 8), cute.make_layout(1)),
                                    cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                                    source_p,
                                )
                                if tid == Int32(0):
                                    s_cm[Int32(p)] = Int32(1)
                            else:
                                cute.arch.fence_acq_rel_sys()
                                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                                pstamp(tid, "fwd_first_put")
                                pstamp(tid, "fwd_last_put")
                                gin.put_nbi_block(
                                    fw,
                                    u8(ret_base + Int64(ip) * Int64(SLOT), nbytes),
                                    u8(stage + Int64(st_base_p) * Int64(SLOT), nbytes),
                                    source_p,
                                )
                            if tid == Int32(0):
                                s_i[Int32(p)] = ip + n_all
                                if cutlass.const_expr(STAGE_RING > 0):
                                    s_rp[Int32(p)] = rpos_p + n_all
                            cute.arch.barrier(barrier_id=0, number_of_threads=128)
                active = Int32(0)
                for p in cutlass.range_constexpr(PACKED_MAX_P):
                    if s_j[Int32(p)] >= Int32(0) and s_i[Int32(p)] < s_nm[Int32(p)]:
                        active = active + Int32(1)

            for p in cutlass.range_constexpr(PACKED_MAX_P):
                jp = s_j[Int32(p)]
                if jp >= Int32(0) and s_cm[Int32(p)] == Int32(0):
                    source_p = Int32(tbl(jp, 0))
                    word = Int64(A["txf"]) + Int64(jp) * Int64(8)
                    gin.fence()
                    if tid == Int32(0):
                        sig_end = (
                            (epoch << Int64(32)) | Int64(0x7FFFFFFF)
                            if cutlass.const_expr(STREAM_RET)
                            else epoch
                        )
                        cute.arch.store(ptr(Int64, word, 8), sig_end, sem="relaxed", scope="gpu")
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    gin.commit_nbi_block(
                        fw,
                        cute.make_tensor(ptr(Int64, tbl(jp, 6), 8), cute.make_layout(1)),
                        cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                        source_p,
                    )
            pstamp(tid, "fwd_out")

        @cute.jit
        def reduce_rows(dsts, srcs, press, tid):
            """dst[:] = bf16(sum_s fp32(src + s * ROW)) over present slots s
            (ascending) for len(dsts) tokens at once (trace-time list).

            Per present slot all of this thread's words are loaded before any
            is used, and the tokens' loads are interleaved (one memory latency
            per slot round, not per word or token)."""
            NR = len(dsts)
            raws = [cute.make_rmem_tensor((UNROLL,), Int64) for _ in range(NR)]
            accs = [cute.make_rmem_tensor((UNROLL * 4,), cutlass.Float32) for _ in range(NR)]
            for r in cutlass.range_constexpr(NR):
                accs[r].fill(cutlass.Float32(0.0))
            for sl in cutlass.range_constexpr(TOPK):
                for r in cutlass.range_constexpr(NR):
                    if press[r][sl] != Int32(0):
                        srow = cute.make_tensor(ptr(Int64, srcs[r] + Int64(sl * ROW), 16), cute.make_layout(ROW8))
                        for k in cutlass.range_constexpr(UNROLL):
                            raws[r][k] = srow[tid + Int32(128 * k)]
                for r in cutlass.range_constexpr(NR):
                    if press[r][sl] != Int32(0):
                        raw_bf = cute.recast_tensor(raws[r], cutlass.BFloat16)
                        for x in cutlass.range_constexpr(UNROLL * 4):
                            accs[r][x] = accs[r][x] + cutlass.Float32(raw_bf[x])
            for r in cutlass.range_constexpr(NR):
                out = cute.make_rmem_tensor((UNROLL * 4,), cutlass.BFloat16)
                out_w = cute.recast_tensor(out, Int64)
                for x in cutlass.range_constexpr(UNROLL * 4):
                    out[x] = accs[r][x].to(cutlass.BFloat16)
                d = cute.make_tensor(ptr(Int64, dsts[r], 16), cute.make_layout(ROW8))
                for k in cutlass.range_constexpr(UNROLL):
                    d[tid + Int32(128 * k)] = out_w[k]

        @cute.jit
        def oc_has_route(es, i):
            hit = Int32(0)
            if i < Int32(TL):
                for sl in cutlass.range_constexpr(TOPK):
                    if es[i * Int32(TOPK) + Int32(sl)] >= Int32(0):
                        hit = Int32(1)
            return hit

        @cute.kernel
        def forwarder_oc_kernel():
            b, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            b = Int32(b)
            j = b // Int32(FS)
            h = b % Int32(FS)
            source = Int32(tbl(j, 0))
            lane = tid % Int32(32)
            warp = tid // Int32(32)
            below_mask = (Int32(1) << lane) - Int32(1)
            epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
            gin.quiet(fw)
            es = cute.make_tensor(ptr(Int32, Int64(A["oslot"]) + Int64(b) * Int64(TL * TOPK * 4), 4),
                                  cute.make_layout(TL * TOPK))
            st = cute.make_tensor(ptr(Int32, Int64(A["ostate"]) + Int64(b) * Int64(TL * 4), 4),
                                  cute.make_layout(TL))
            x = tid
            while x < Int32(TL * TOPK):
                es[x] = Int32(-1)
                x = x + Int32(128)
            x = tid
            while x < Int32(TL):
                st[x] = Int32(0)
                x = x + Int32(128)
            if tid == Int32(0):
                mp = ptr(Int64, Int64(A["k2meta"]), 8)
                m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
                while m < epoch:
                    m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            rec = cute.make_tensor(ptr(Int32, Int64(A["inbox"]) + Int64(j) * Int64(REC_S), 4), cute.make_layout(REC_I32))
            tot = cute.make_tensor(ptr(Int32, Int64(A["k2tot"]), 4), cute.make_layout(E))
            scr = cute.make_tensor(ptr(Int32, Int64(A["fscr"]) + Int64(b) * Int64(L.scratch_bytes), 4),
                                   cute.make_layout(OC_B + 8))
            shadow_comb = tbl(j, 4)
            stage = Int64(A["stage"]) + Int64(b) * Int64(STAGE_STRIDE)
            ret_base = tbl(j, 5) + Int64(h) * Int64(STRIDE)
            # Expert of every local route of my tokens (unique per (token, slot)).
            for e in cutlass.range_constexpr(E):
                ne = rec[e]
                e_base = Int32(2 * E) + rec[Int32(E + e)] if cutlass.const_expr(COMPACT_REC) else Int32(E + e * T)
                pos = tid
                while pos < ne:
                    v = rec[e_base + pos]
                    t = v // Int32(TOPK)
                    if t % Int32(FS) == h:
                        es[(t // Int32(FS)) * Int32(TOPK) + v % Int32(TOPK)] = Int32(e)
                    pos = pos + Int32(128)
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            cnt = Int32(0)
            r = Int32(0)
            while r < Int32(CTL):
                cnt = cnt + Int32(cute.arch.popc(Int32(cute.arch.vote_ballot_sync(
                    oc_has_route(es, r * Int32(128) + tid) == Int32(1)))))
                r = r + Int32(1)
            if lane == Int32(0):
                scr[Int32(4) + warp] = cnt
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            total = (scr[4] + scr[5]) + (scr[6] + scr[7])
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            press = [cute.make_rmem_tensor((TOPK,), Int32) for _ in range(OC_PAIR)]
            done_lo = Int64(0)
            done_hi = Int64(0)
            wpos = Int32(0)
            committed = Int32(0)
            word = Int64(A["txf"]) + Int64(b) * Int64(8)
            while wpos < total:
                if tid == Int32(0):
                    for e in cutlass.range_constexpr(min(E, 64)):
                        if (done_lo >> Int64(e)) & Int64(1) == Int64(0):
                            c = cute.arch.load(ptr(Int32, Int64(A["k2cnt"] + 4 * e), 4), Int32, sem="acquire", scope="gpu")
                            if c >= tot[e] * Int32(HTNW):
                                done_lo = done_lo | Int64(1 << e)
                    for e in cutlass.range_constexpr(64, E):
                        eb = e - 64
                        if (done_hi >> Int64(eb)) & Int64(1) == Int64(0):
                            c = cute.arch.load(ptr(Int32, Int64(A["k2cnt"] + 4 * e), 4), Int32, sem="acquire", scope="gpu")
                            if c >= tot[e] * Int32(HTNW):
                                done_hi = done_hi | Int64(1 << eb)
                    scr[0] = Int32(done_lo & Int64(0xFFFFFFFF))
                    scr[1] = Int32(done_lo >> Int64(32))
                    scr[2] = Int32(done_hi & Int64(0xFFFFFFFF))
                    scr[3] = Int32(done_hi >> Int64(32))
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                done_lo = (Int64(scr[1]) << Int64(32)) | (Int64(scr[0]) & Int64(0xFFFFFFFF))
                done_hi = (Int64(scr[3]) << Int64(32)) | (Int64(scr[2]) & Int64(0xFFFFFFFF))
                # Claim ready tokens (every expert of their local routes done),
                # compacted in token order into scr[8:8+n].
                n = Int32(0)
                r = Int32(0)
                while r < Int32(CTL):
                    i = r * Int32(128) + tid
                    ready = Int32(0)
                    if i < Int32(TL):
                        if st[i] == Int32(0):
                            anyr = Int32(0)
                            ok = Int32(1)
                            for sl in cutlass.range_constexpr(TOPK):
                                e = es[i * Int32(TOPK) + Int32(sl)]
                                if e >= Int32(0):
                                    anyr = Int32(1)
                                    if cutlass.const_expr(E <= 64):
                                        if (done_lo >> Int64(e)) & Int64(1) == Int64(0):
                                            ok = Int32(0)
                                    else:
                                        if e < Int32(64):
                                            if (done_lo >> Int64(e)) & Int64(1) == Int64(0):
                                                ok = Int32(0)
                                        else:
                                            if (done_hi >> Int64(e - Int32(64))) & Int64(1) == Int64(0):
                                                ok = Int32(0)
                            ready = anyr & ok
                    mask = Int32(cute.arch.vote_ballot_sync(ready == Int32(1)))
                    if lane == Int32(0):
                        scr[Int32(4) + warp] = Int32(cute.arch.popc(mask))
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    woff = Int32(0)
                    rt = Int32(0)
                    for w in cutlass.range_constexpr(4):
                        cw = scr[4 + w]
                        if Int32(w) < warp:
                            woff = woff + cw
                        rt = rt + cw
                    if ready == Int32(1):
                        q = n + woff + Int32(cute.arch.popc(mask & below_mask))
                        if q < Int32(OC_B):
                            scr[Int32(8) + q] = i
                            st[i] = Int32(1)
                    n = n + rt
                    if n > Int32(OC_B):
                        n = Int32(OC_B)
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    r = r + Int32(1)
                k = Int32(0)
                while k < n:
                    # OC_PAIR tokens per pass; past the end repeat token k
                    # (identical rewrite of its slot).
                    dsts = []
                    srcs = []
                    for rr in cutlass.range_constexpr(OC_PAIR):
                        kk = k + Int32(rr)
                        if kk >= n:
                            kk = k
                        i = scr[Int32(8) + kk]
                        t = h + Int32(FS) * i
                        first = Int32(TOPK)
                        for rsl in cutlass.range_constexpr(TOPK):
                            sl = TOPK - 1 - rsl
                            press[rr][sl] = Int32(0)
                            if es[i * Int32(TOPK) + Int32(sl)] >= Int32(0):
                                press[rr][sl] = Int32(1)
                                first = Int32(sl)
                        slot = stage + Int64(wpos + kk) * Int64(SLOT)
                        if tid == Int32(0):
                            cute.arch.store(ptr(Int64, slot, 8), Int64(t * Int32(TOPK) + first), sem="relaxed", scope="gpu")
                        dsts.append(slot + Int64(16))
                        srcs.append(shadow_comb + Int64(t * Int32(TOPK)) * Int64(ROW))
                    reduce_rows(dsts, srcs, press, tid)
                    k = k + Int32(OC_PAIR)
                if n > Int32(0):  # CTA-uniform
                    if cutlass.const_expr(FWD_FUSED_COMMIT):
                        if wpos + n == total:
                            if tid == Int32(0):
                                cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    pstamp(tid, "fwd_first_put")
                    pstamp(tid, "fwd_last_put")
                    nbytes = Int64(n) * Int64(SLOT)
                    if cutlass.const_expr(FWD_FUSED_COMMIT):
                        if wpos + n == total:
                            gin.put_commit_nbi_block(
                                fw,
                                u8(ret_base + Int64(wpos) * Int64(SLOT), nbytes),
                                u8(stage + Int64(wpos) * Int64(SLOT), nbytes),
                                cute.make_tensor(ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)),
                                cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                                source,
                            )
                            committed = Int32(1)
                        else:
                            gin.put_nbi_block(fw, u8(ret_base + Int64(wpos) * Int64(SLOT), nbytes),
                                              u8(stage + Int64(wpos) * Int64(SLOT), nbytes), source)
                    else:
                        gin.put_nbi_block(fw, u8(ret_base + Int64(wpos) * Int64(SLOT), nbytes),
                                          u8(stage + Int64(wpos) * Int64(SLOT), nbytes), source)
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                wpos = wpos + n
            if committed == Int32(0):
                gin.fence()
                if tid == Int32(0):
                    cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                cute.arch.fence_acq_rel_sys()
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                gin.commit_nbi_block(
                    fw,
                    cute.make_tensor(ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)),
                    cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                    source,
                )
            pstamp(tid, "fwd_out")

        @cute.kernel
        def forwarder_tile_kernel():
            # Opt 2b: per-tile streaming return. K2 pushes each completed N-tile's
            # cross-NUMA routes into tile_retq[source] with an epoch tag as soon as
            # all hidden_tiles finish; CTA (j, h) drains stripe h + FS * i in
            # batches up to TILE_FWD_B rows and issues non-blocking GIN puts
            # immediately without waiting for whole experts.
            b, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            b = Int32(b)
            j = b // Int32(FS)
            h = b % Int32(FS)
            source = Int32(tbl(j, 0))
            epoch = cute.arch.load(
                ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu"
            )
            if epoch > Int64(1):
                gin.quiet(fw)
            if tid == Int32(0):
                mp = ptr(Int64, Int64(A["k2meta"]), 8)
                m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
                while m < epoch:
                    m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            rec = cute.make_tensor(
                ptr(Int32, Int64(A["inbox"]) + Int64(j) * Int64(REC_S), 4),
                cute.make_layout(REC_I32),
            )
            D = Int32(0)
            for e in cutlass.range_constexpr(E):
                D = D + rec[e]
            nmine = Int32(0)
            if D > h:
                nmine = (D - h + Int32(FS - 1)) // Int32(FS)
            scr = cute.make_tensor(
                ptr(Int32, Int64(A["fscr"]) + Int64(b) * Int64(L.scratch_bytes), 4),
                cute.make_layout(TILE_FWD_B + 2),
            )
            shadow_comb = tbl(j, 4)
            stage = Int64(A["stage"]) + Int64(b) * Int64(STAGE_STRIDE)
            ret_base = tbl(j, 5) + Int64(h) * Int64(STRIDE)
            word = Int64(A["txf"]) + Int64(b) * Int64(8)
            tag = epoch & Int64(0xFFFFFFFF)
            i = Int32(0)
            committed = Int32(0)
            if cutlass.const_expr(DIRECT_RET):
                if tid == Int32(0):
                    sent_cnt = Int32(0)
                    while i < nmine:
                        n = Int32(0)
                        go = Int32(1)
                        while go == Int32(1):
                            qidx = h + Int32(FS) * (i + n)
                            ev = cute.arch.load(
                                ptr(
                                    Int64,
                                    Int64(TILE_RETQ)
                                    + (Int64(source) * Int64(MAXR) + Int64(qidx))
                                    * Int64(8),
                                    8,
                                ),
                                Int64,
                                sem="acquire",
                                scope="gpu",
                            )
                            if (ev >> Int64(32)) == tag:
                                scr[n] = Int32(ev & Int64(0xFFFFFFFF))
                                n = n + Int32(1)
                                if i + n >= nmine:
                                    go = Int32(0)
                                if n >= Int32(TILE_FWD_B):
                                    go = Int32(0)
                            else:
                                go = Int32(0)
                        if n > Int32(0):
                            is_final = Int32(0)
                            if i + n == nmine:
                                is_final = Int32(1)
                            if cutlass.const_expr(FWD_FUSED_COMMIT):
                                if is_final == Int32(1):
                                    cute.arch.store(
                                        ptr(Int64, word, 8),
                                        epoch,
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                            cute.arch.fence_acq_rel_sys()
                            pstamp(tid, "fwd_first_put")
                            pstamp(tid, "fwd_last_put")
                            pr = Int32(0)
                            while pr < n:
                                v = Int64(scr[pr])
                                is_last_row = Int32(0)
                                if is_final == Int32(1):
                                    if pr + Int32(1) == n:
                                        is_last_row = Int32(1)
                                if cutlass.const_expr(FWD_FUSED_COMMIT):
                                    if is_last_row == Int32(1):
                                        gin.put_commit_nbi_thread0(
                                            fw,
                                            u8(Int64(CO) + v * Int64(ROW), Int64(ROW)),
                                            u8(shadow_comb + v * Int64(ROW), Int64(ROW)),
                                            cute.make_tensor(
                                                ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)
                                            ),
                                            cute.make_tensor(
                                                ptr(Int64, word, 8), cute.make_layout(1)
                                            ),
                                            source,
                                        )
                                        committed = Int32(1)
                                    else:
                                        gin.put_nbi_thread0(
                                            fw,
                                            u8(Int64(CO) + v * Int64(ROW), Int64(ROW)),
                                            u8(shadow_comb + v * Int64(ROW), Int64(ROW)),
                                            source,
                                        )
                                else:
                                    gin.put_nbi_thread0(
                                        fw,
                                        u8(Int64(CO) + v * Int64(ROW), Int64(ROW)),
                                        u8(shadow_comb + v * Int64(ROW), Int64(ROW)),
                                        source,
                                    )
                                sent_cnt = sent_cnt + Int32(1)
                                if (sent_cnt & Int32(255)) == Int32(0):
                                    if is_last_row == Int32(0):
                                        gin.quiet_thread0(fw)
                                pr = pr + Int32(1)
                            i = i + n
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                if tid == Int32(0):
                    scr[0] = committed
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                committed = scr[0]
            else:
                while i < nmine:
                    if tid == Int32(0):
                        n = Int32(0)
                        go = Int32(1)
                        while go == Int32(1):
                            qidx = h + Int32(FS) * (i + n)
                            ev = cute.arch.load(
                                ptr(
                                    Int64,
                                    Int64(TILE_RETQ)
                                    + (Int64(source) * Int64(MAXR) + Int64(qidx))
                                    * Int64(8),
                                    8,
                                ),
                                Int64,
                                sem="acquire",
                                scope="gpu",
                            )
                            if (ev >> Int64(32)) == tag:
                                scr[n] = Int32(ev & Int64(0xFFFFFFFF))
                                n = n + Int32(1)
                                if i + n >= nmine:
                                    go = Int32(0)
                                if n >= Int32(TILE_FWD_B):
                                    go = Int32(0)
                            else:
                                go = Int32(0)
                        scr[TILE_FWD_B] = n
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    n_all = scr[TILE_FWD_B]
                    if n_all > Int32(0):
                        pos = Int32(0)
                        while pos < n_all:
                            srcs = []
                            dsts = []
                            for r in cutlass.range_constexpr(RB_COPY):
                                pr = pos + Int32(r)
                                if pr >= n_all:
                                    pr = pos
                                v = Int64(scr[pr])
                                slot = stage + Int64(i + pr) * Int64(SLOT)
                                if tid == Int32(0):
                                    cute.arch.store(
                                        ptr(Int64, slot, 8),
                                        v,
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                                srcs.append(shadow_comb + v * Int64(ROW))
                                dsts.append(slot + Int64(16))
                            copy_rows(dsts, srcs, tid)
                            nb = n_all - pos
                            if nb > Int32(RB_COPY):
                                nb = Int32(RB_COPY)
                            pos = pos + nb
                        is_final = Int32(0)
                        if i + n_all == nmine:
                            is_final = Int32(1)
                        if cutlass.const_expr(FWD_FUSED_COMMIT):
                            if is_final == Int32(1):
                                if tid == Int32(0):
                                    cute.arch.store(
                                        ptr(Int64, word, 8),
                                        epoch,
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                        cute.arch.fence_acq_rel_sys()
                        cute.arch.barrier(barrier_id=0, number_of_threads=128)
                        pstamp(tid, "fwd_first_put")
                        pstamp(tid, "fwd_last_put")
                        nbytes = Int64(n_all) * Int64(SLOT)
                        if cutlass.const_expr(FWD_FUSED_COMMIT):
                            if is_final == Int32(1):
                                gin.put_commit_nbi_block(
                                    fw,
                                    u8(ret_base + Int64(i) * Int64(SLOT), nbytes),
                                    u8(stage + Int64(i) * Int64(SLOT), nbytes),
                                    cute.make_tensor(
                                        ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)
                                    ),
                                    cute.make_tensor(
                                        ptr(Int64, word, 8), cute.make_layout(1)
                                    ),
                                    source,
                                )
                                committed = Int32(1)
                            else:
                                gin.put_nbi_block(
                                    fw,
                                    u8(ret_base + Int64(i) * Int64(SLOT), nbytes),
                                    u8(stage + Int64(i) * Int64(SLOT), nbytes),
                                    source,
                                )
                        else:
                            gin.put_nbi_block(
                                fw,
                                u8(ret_base + Int64(i) * Int64(SLOT), nbytes),
                                u8(stage + Int64(i) * Int64(SLOT), nbytes),
                                source,
                            )
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    i = i + n_all
            if committed == Int32(0):
                gin.fence()
                if tid == Int32(0):
                    cute.arch.store(
                        ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu"
                    )
                cute.arch.fence_acq_rel_sys()
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                gin.commit_nbi_block(
                    fw,
                    cute.make_tensor(ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)),
                    cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                    source,
                )
            pstamp(tid, "fwd_out")

        @cute.jit
        def forwarder(stream: cuda.CUstream):
            if cutlass.const_expr(OC):
                forwarder_oc_kernel().launch(grid=[N * FS, 1, 1], block=[128, 1, 1], stream=stream)
            elif cutlass.const_expr(PACKED_FWD):
                forwarder_rlc_packed_kernel().launch(grid=[PACKED_FWD_CTAS, 1, 1], block=[128, 1, 1], min_blocks_per_mp=3, stream=stream)
            elif cutlass.const_expr(RLC):
                forwarder_rlc_kernel().launch(grid=[N * FS, 1, 1], block=[128, 1, 1], min_blocks_per_mp=3, stream=stream)
            elif cutlass.const_expr(TILE_FWD):
                forwarder_tile_kernel().launch(grid=[N * FS, 1, 1], block=[128, 1, 1], stream=stream)
            else:
                forwarder_kernel().launch(grid=[N * FS, 1, 1], block=[128, 1, 1], stream=stream)

        @cute.kernel
        def scatter_kernel():
            b, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            j = Int32(b) // Int32(4)
            q4 = Int32(b) % Int32(4)
            pstamp(tid, "scatter_in")
            # Branch-local names (s_*): the plain path's copy loop below must
            # not see variables first bound only inside these compile-time
            # branches.
            D = Int32(0)
            DH = [Int32(0) for _ in range(FS)]
            if cutlass.const_expr(OC):
                # Partials owner j returns per forwarder CTA hh = this rank's
                # tokens t % FS == hh routed to it.
                s_owner = Int32(tbl(j, 0))
                s_lane = tid % Int32(32)
                s_rs = cute.make_tensor(ptr(Int32, Int64(A["rscr"]) + Int64(b) * Int64(64), 4), cute.make_layout(16))
                for hh in cutlass.range_constexpr(FS):
                    s_cnt = Int32(0)
                    s_r = Int32(0)
                    while s_r < Int32(CT):
                        s_t = s_r * Int32(128) + tid
                        s_hit = Int32(0)
                        if s_t < Int32(T):
                            if s_t % Int32(FS) == Int32(hh):
                                s_hit = routed(s_t, s_owner)
                        s_cnt = s_cnt + Int32(cute.arch.popc(Int32(cute.arch.vote_ballot_sync(s_hit == Int32(1)))))
                        s_r = s_r + Int32(1)
                    if s_lane == Int32(0):
                        s_rs[Int32(hh * 4) + tid // Int32(32)] = s_cnt
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                for hh in cutlass.range_constexpr(FS):
                    DH[hh] = (s_rs[hh * 4] + s_rs[hh * 4 + 1]) + (s_rs[hh * 4 + 2] + s_rs[hh * 4 + 3])
            if cutlass.const_expr(RLC):
                # Partials owner j returns = this rank's tokens routed to it
                # (computed before the wait, overlapping the return).
                s_owner = Int32(tbl(j, 0))
                s_lane = tid % Int32(32)
                s_cnt = Int32(0)
                s_r = Int32(0)
                while s_r < Int32(CT):
                    s_t = s_r * Int32(128) + tid
                    s_hit = Int32(0)
                    if s_t < Int32(T):
                        s_hit = routed(s_t, s_owner)
                    s_cnt = s_cnt + Int32(cute.arch.popc(Int32(cute.arch.vote_ballot_sync(s_hit == Int32(1)))))
                    s_r = s_r + Int32(1)
                s_rs = cute.make_tensor(ptr(Int32, Int64(A["rscr"]) + Int64(b) * Int64(64), 4), cute.make_layout(4))
                if s_lane == Int32(0):
                    s_rs[tid // Int32(32)] = s_cnt
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                D = s_rs[0] + s_rs[1] + s_rs[2] + s_rs[3]
            epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
            if tid == Int32(0):
                gin.wait_owner_signal(rx, ptr(Int64, Int64(A["done"]) + Int64(j) * Int64(8), 8), Int64(FS) * epoch)
            pstamp(tid, "scatter_wait")
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            cute.arch.fence_acq_rel_sys()
            if cutlass.const_expr(not DIRECT_RET):
                rec = cute.make_tensor(ptr(Int32, Int64(A["txrec"]) + Int64(j) * Int64(REC_S), 4), cute.make_layout(REC_I32))
                for hh in cutlass.range_constexpr(FS):
                    n = Int32(0)
                    if cutlass.const_expr(OC):
                        n = DH[hh]
                    elif cutlass.const_expr(RLC):
                        if D > Int32(hh):
                            n = (D - Int32(hh) + Int32(FS - 1)) // Int32(FS)
                    elif cutlass.const_expr(TILE_FWD):
                        tot_r = Int32(0)
                        for e in cutlass.range_constexpr(E):
                            tot_r = tot_r + rec[e]
                        if tot_r > Int32(hh):
                            n = (tot_r - Int32(hh) + Int32(FS - 1)) // Int32(FS)
                    else:
                        for e in cutlass.range_constexpr(E):
                            if cutlass.const_expr(e % FS == hh):
                                n = n + rec[e]
                    ret = Int64(A["ret"]) + (Int64(j) * Int64(FS) + Int64(hh)) * Int64(STRIDE)
                    k = q4
                    if cutlass.const_expr(FP8_COMBINE):
                        while k < n:
                            rslot = ret + Int64(k) * Int64(SLOT)
                            vv = cute.arch.load(ptr(Int64, rslot, 8), Int64, sem="relaxed", scope="gpu")
                            dequant_row_fp8_to_bf16(Int64(CO) + vv * Int64(ROW), rslot + Int64(16), tid)
                            k = k + Int32(4)
                    else:
                        while k < n:
                            # RB_COPY rows (k, k+4, ...) per pass; rows past the end
                            # repeat row k (identical rewrite).
                            srcs = []
                            dsts = []
                            for r in cutlass.range_constexpr(RB_COPY):
                                kk = k + Int32(4 * r)
                                if kk >= n:
                                    kk = k
                                rslot = ret + Int64(kk) * Int64(SLOT)
                                vv = cute.arch.load(ptr(Int64, rslot, 8), Int64, sem="relaxed", scope="gpu")
                                srcs.append(rslot + Int64(16))
                                dsts.append(Int64(CO) + vv * Int64(ROW))
                            copy_rows(dsts, srcs, tid)
                            k = k + Int32(4 * RB_COPY)
            cute.arch.fence_acq_rel_gpu()
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            if cutlass.const_expr(FUSE_BUMP):
                is_last = Int32(0)
                if tid == Int32(0):
                    old_d = cute.arch.atomic_add(
                        ptr(Int32, Int64(SCATTER_DONE), 4), Int32(1), sem="acq_rel", scope="gpu"
                    )
                    if old_d == Int32(N * 4 - 1):
                        cute.arch.store(ptr(Int32, Int64(SCATTER_DONE), 4), Int32(0), sem="relaxed", scope="gpu")
                        is_last = Int32(1)
                if tid < Int32(32):
                    is_last = cute.arch.shuffle_sync(is_last, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31)
                    if is_last != Int32(0):
                        cnt = cute.make_tensor(ptr(Int32, Int64(A["k2cnt"]), 4), cute.make_layout(E))
                        ee = tid
                        while ee < Int32(E):
                            cnt[ee] = Int32(0)
                            ee = ee + Int32(32)
                        if cutlass.const_expr(RLC):
                            qn = cute.make_tensor(ptr(Int32, Int64(A["rlcn"]), 4), cute.make_layout(WORLD))
                            ee = tid
                            while ee < Int32(WORLD):
                                qn[ee] = Int32(0)
                                ee = ee + Int32(32)
                            counts_base = cute.arch.load(ptr(Int64, Int64(RLC_COUNTS), 8), Int64, sem="relaxed", scope="gpu")
                            for jj in cutlass.range_constexpr(N):
                                cc = cute.make_tensor(ptr(Int32, counts_base + Int64(self.cross[jj] * T * 4), 4),
                                                      cute.make_layout(T))
                                ee = tid
                                while ee < Int32(T):
                                    cc[ee] = Int32(0)
                                    ee = ee + Int32(32)
                        if cutlass.const_expr(TILE_FWD):
                            tqn = cute.make_tensor(
                                ptr(Int32, Int64(TILE_RETQ_CNT), 4),
                                cute.make_layout(WORLD),
                            )
                            ee = tid
                            while ee < Int32(WORLD):
                                tqn[ee] = Int32(0)
                                ee = ee + Int32(32)
                        cute.arch.sync_warp()
                        cute.arch.fence_acq_rel_gpu()
                        if tid == Int32(0):
                            cute.arch.store(ptr(Int64, Int64(EPOCH), 8), epoch + Int64(1), sem="release", scope="gpu")
            pstamp(tid, "scatter_out")

        @cute.jit
        def scatter(stream: cuda.CUstream):
            scatter_kernel().launch(grid=[N * 4, 1, 1], block=[128, 1, 1], stream=stream)

        FUSE_SCATTER_K3 = bool(self._fuse_scatter_k3)
        self._scatter_index = None
        self._scatter_k3 = None
        if FUSE_SCATTER_K3:
            H = L.hidden
            K3_THREADS = (
                320
                if H % (320 * 8) == 0
                else (256 if H % (256 * 8) == 0 else 512)
            )
            H_BLOCKS = (H + K3_THREADS * 8 - 1) // (K3_THREADS * 8)
            K3_GRID = T * H_BLOCKS
            K3S_VEC = 16 if (H % (K3_THREADS * 16) == 0) else 8
            K3S_H_BLOCKS = (H + K3_THREADS * K3S_VEC - 1) // (K3_THREADS * K3S_VEC)
            K3S_GRID = T * K3S_H_BLOCKS
            K3_CTA_MULT = max(
                1, int(os.environ.get("MEGAMOE_XNUMA_K3_CTA_MULT", "2"))
            )
            RET_PTRS = int(self.ret_ptrs.data_ptr())
            TOK_LANDED = int(self.tok_landed.data_ptr()) if STREAM_RET else 0
            READY_TOKS = int(self.ready_toks.data_ptr()) if STREAM_RET else 0
            READY_TAIL = int(self.ready_tail.data_ptr()) if STREAM_RET else 0
            IDX_DONE_CNT = int(self.idx_done_cnt.data_ptr()) if STREAM_RET else 0
            K3_WORK = int(self.k3_work.data_ptr()) if STREAM_RET else 0
            # Persistent K3 worker count under STREAM_RET: 2 CTAs/SM saturates
            # GDDR7 bandwidth while scatter_index stays resident on its N SMs.
            K3_WORKERS = (
                min(K3S_GRID, K3_CTA_MULT * max(1, int(self._sm_count) - N))
                if STREAM_RET
                else K3_GRID
            )
            HAS_SCORE = (not OC) and (
                getattr(
                    getattr(self.tester, "misc", None),
                    "ref_compute_graph",
                    "deepgemm",
                )
                == "transformers"
            )
            SCORE_ADDR = self.w_addr
            RLC_READY_ADDR = int(self._rlc_ready_addr)

            @cute.jit
            def _count_cross_owners(topk_t, tok: Int32) -> Int32:
                """Count distinct cross-NUMA owners for ``tok`` (works for any WORLD)."""
                need = Int32(0)
                for s1 in cutlass.range_constexpr(TOPK):
                    ex1 = Int32(topk_t[tok, Int32(s1)])
                    if ex1 >= Int32(0):
                        o1 = ex1 // Int32(E)
                        is_cr = Int32(0)
                        if cutlass.const_expr(WORLD <= 64):
                            if ((Int64(cross_mask) >> Int64(o1)) & Int64(1)) != Int64(0):
                                is_cr = Int32(1)
                        else:
                            for jj in cutlass.range_constexpr(N):
                                if o1 == Int32(self.cross[jj]):
                                    is_cr = Int32(1)
                        if is_cr != Int32(0):
                            dup = Int32(0)
                            for s0 in cutlass.range_constexpr(s1):
                                ex0 = Int32(topk_t[tok, Int32(s0)])
                                if ex0 >= Int32(0):
                                    if (ex0 // Int32(E)) == o1:
                                        dup = Int32(1)
                            if dup == Int32(0):
                                need = need + Int32(1)
                return need

            @cute.kernel
            def scatter_index_kernel():
                # N CTAs (one per cross owner): wait for NIC return commit and
                # index each returned row's address in ret_ptrs[vv] without
                # copying the 10 KB BF16 payloads into combine_output.
                b, _, _ = cute.arch.block_idx()
                tid, _, _ = cute.arch.thread_idx()
                j = Int32(b)
                pstamp(tid, "scatter_in")
                if cutlass.const_expr(PDL_SCATTER_K3):
                    # Allow scatter_k3 to overlap same-NUMA combine_output reads
                    # while scatter_index polls cross-NUMA NIC completions.
                    cute.arch.griddepcontrol_launch_dependents()
                DH = [Int32(0) for _ in range(FS)]
                D = Int32(0)
                if cutlass.const_expr(OC):
                    s_owner = Int32(tbl(j, 0))
                    s_lane = tid % Int32(32)
                    s_rs = cute.make_tensor(
                        ptr(Int32, Int64(A["rscr"]) + Int64(b) * Int64(64), 4),
                        cute.make_layout(16),
                    )
                    for hh in cutlass.range_constexpr(FS):
                        s_cnt = Int32(0)
                        s_r = Int32(0)
                        while s_r < Int32(CT):
                            s_t = s_r * Int32(128) + tid
                            s_hit = Int32(0)
                            if s_t < Int32(T):
                                if s_t % Int32(FS) == Int32(hh):
                                    s_hit = routed(s_t, s_owner)
                            s_cnt = s_cnt + Int32(
                                cute.arch.popc(
                                    Int32(
                                        cute.arch.vote_ballot_sync(
                                            s_hit == Int32(1)
                                        )
                                    )
                                )
                            )
                            s_r = s_r + Int32(1)
                        if s_lane == Int32(0):
                            s_rs[Int32(hh * 4) + tid // Int32(32)] = s_cnt
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    for hh in cutlass.range_constexpr(FS):
                        DH[hh] = (s_rs[hh * 4] + s_rs[hh * 4 + 1]) + (
                            s_rs[hh * 4 + 2] + s_rs[hh * 4 + 3]
                        )
                elif cutlass.const_expr(RLC):
                    s_owner = Int32(tbl(j, 0))
                    s_lane = tid % Int32(32)
                    s_cnt = Int32(0)
                    s_r = Int32(0)
                    while s_r < Int32(CT):
                        s_t = s_r * Int32(128) + tid
                        s_hit = Int32(0)
                        if s_t < Int32(T):
                            s_hit = routed(s_t, s_owner)
                        s_cnt = s_cnt + Int32(
                            cute.arch.popc(
                                Int32(
                                    cute.arch.vote_ballot_sync(
                                        s_hit == Int32(1)
                                    )
                                )
                            )
                        )
                        s_r = s_r + Int32(1)
                    s_rs = cute.make_tensor(
                        ptr(Int32, Int64(A["rscr"]) + Int64(b) * Int64(64), 4),
                        cute.make_layout(4),
                    )
                    if s_lane == Int32(0):
                        s_rs[tid // Int32(32)] = s_cnt
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    D = (s_rs[0] + s_rs[1]) + (s_rs[2] + s_rs[3])
                epoch = cute.arch.load(
                    ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu"
                )
                if cutlass.const_expr(STREAM_RET):
                    _smem_si = cutlass.utils.SmemAllocator()
                    s_avail = _smem_si.allocate_array(Int32, 1)
                    topk_si = cute.make_tensor(
                        ptr(Int64, Int64(TOPK_ADDR), 8),
                        cute.make_layout((T, TOPK), stride=(TOPK, 1)),
                    )
                    ret_ptrs_w = cute.make_tensor(
                        ptr(Int64, Int64(RET_PTRS), 8), cute.make_layout(MAXR)
                    )
                    # CTA 0 immediately pushes tokens with 0 cross-NUMA routes
                    if j == Int32(0):
                        t0_base = Int32(0)
                        while t0_base < Int32(T):
                            t0 = t0_base + tid
                            zero_hit = Int32(0)
                            if t0 < Int32(T):
                                if _count_cross_owners(topk_si, t0) == Int32(0):
                                    zero_hit = Int32(1)
                            m_z = Int32(cute.arch.vote_ballot_sync(zero_hit == Int32(1)))
                            cnt_z = Int32(cute.arch.popc(m_z))
                            if cnt_z > Int32(0):
                                bpos0 = Int32(0)
                                if (tid & Int32(31)) == Int32(0):
                                    bpos0 = cute.arch.atomic_add(
                                        ptr(Int32, Int64(READY_TAIL), 4),
                                        cnt_z,
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                                bpos0 = cute.arch.shuffle_sync(
                                    bpos0, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31
                                )
                                if zero_hit == Int32(1):
                                    pos0 = bpos0 + Int32(cute.arch.popc(m_z & _lanemask_lt()))
                                    cute.arch.store(
                                        ptr(Int64, Int64(READY_TOKS) + Int64(pos0) * Int64(8), 8),
                                        (epoch << Int64(32)) | Int64(t0),
                                        sem="release",
                                        scope="gpu",
                                    )
                            t0_base = t0_base + Int32(128)
                    ret = Int64(A["ret"]) + Int64(j) * Int64(STRIDE)
                    sig_addr = Int64(A["done"]) + Int64(j) * Int64(8)
                    indexed = Int32(0)
                    while indexed < D:
                        if tid == Int32(0):
                            av = indexed
                            while av <= indexed:
                                sv = gin.read_signal64(rx, sig_addr)
                                if (sv >> Int64(32)) == epoch:
                                    c = Int32(sv & Int64(0x7FFFFFFF))
                                    if c > D:
                                        c = D
                                    av = c
                            s_avail[Int32(0)] = av
                        cute.arch.barrier(barrier_id=0, number_of_threads=128)
                        avail = s_avail[Int32(0)]
                        cute.arch.fence_acq_rel_sys()
                        kk_base = indexed
                        while kk_base < avail:
                            kk = kk_base + tid
                            tok_done = Int32(0)
                            tok_val = Int32(0)
                            if kk < avail:
                                rslot = ret + Int64(kk) * Int64(SLOT)
                                vv = _load_i64_cg(rslot)
                                vvi = Int32(vv)
                                cute.arch.store(
                                    ptr(Int64, Int64(RET_PTRS) + Int64(vvi) * Int64(8), 8),
                                    rslot + Int64(16),
                                    sem="release",
                                    scope="gpu",
                                )
                                tok_val = vvi // Int32(TOPK)
                                need = _count_cross_owners(topk_si, tok_val)
                                prev = cute.arch.atomic_add(
                                    ptr(Int32, Int64(TOK_LANDED) + Int64(tok_val) * Int64(4), 4),
                                    Int32(1),
                                    sem="acq_rel",
                                    scope="gpu",
                                )
                                if prev + Int32(1) == need:
                                    tok_done = Int32(1)
                            m_d = Int32(cute.arch.vote_ballot_sync(tok_done == Int32(1)))
                            cnt_d = Int32(cute.arch.popc(m_d))
                            if cnt_d > Int32(0):
                                bpos = Int32(0)
                                if (tid & Int32(31)) == Int32(0):
                                    bpos = cute.arch.atomic_add(
                                        ptr(Int32, Int64(READY_TAIL), 4),
                                        cnt_d,
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                                bpos = cute.arch.shuffle_sync(
                                    bpos, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31
                                )
                                if tok_done == Int32(1):
                                    pos = bpos + Int32(cute.arch.popc(m_d & _lanemask_lt()))
                                    cute.arch.store(
                                        ptr(Int64, Int64(READY_TOKS) + Int64(pos) * Int64(8), 8),
                                        (epoch << Int64(32)) | Int64(tok_val),
                                        sem="release",
                                        scope="gpu",
                                    )
                            kk_base = kk_base + Int32(128)
                        cute.arch.barrier(barrier_id=0, number_of_threads=128)
                        indexed = avail
                    if tid == Int32(0):
                        gin.wait_owner_signal(
                            rx,
                            ptr(Int64, sig_addr, 8),
                            (epoch << Int64(32)) | Int64(0x7FFFFFFF),
                        )
                    pstamp(tid, "scatter_wait")
                    if tid == Int32(0):
                        cute.arch.atomic_add(
                            ptr(Int32, Int64(IDX_DONE_CNT), 4),
                            Int32(1),
                            sem="release",
                            scope="gpu",
                        )
                else:
                    if tid == Int32(0):
                        gin.wait_owner_signal(
                            rx,
                            ptr(Int64, Int64(A["done"]) + Int64(j) * Int64(8), 8),
                            Int64(FS) * epoch,
                        )
                    pstamp(tid, "scatter_wait")
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    cute.arch.fence_acq_rel_sys()
                    if cutlass.const_expr(not DIRECT_RET):
                        rec = cute.make_tensor(
                            ptr(Int32, Int64(A["txrec"]) + Int64(j) * Int64(REC_S), 4),
                            cute.make_layout(REC_I32),
                        )
                        ret_ptrs_w = cute.make_tensor(
                            ptr(Int64, Int64(RET_PTRS), 8), cute.make_layout(MAXR)
                        )
                        for hh in cutlass.range_constexpr(FS):
                            n = Int32(0)
                            if cutlass.const_expr(OC):
                                n = DH[hh]
                            elif cutlass.const_expr(RLC):
                                if D > Int32(hh):
                                    n = (D - Int32(hh) + Int32(FS - 1)) // Int32(FS)
                            elif cutlass.const_expr(TILE_FWD):
                                tot_r = Int32(0)
                                for e in cutlass.range_constexpr(E):
                                    tot_r = tot_r + rec[e]
                                if tot_r > Int32(hh):
                                    n = (tot_r - Int32(hh) + Int32(FS - 1)) // Int32(FS)
                            else:
                                for e in cutlass.range_constexpr(E):
                                    if cutlass.const_expr(e % FS == hh):
                                        n = n + rec[e]
                            ret = (
                                Int64(A["ret"])
                                + (Int64(j) * Int64(FS) + Int64(hh)) * Int64(STRIDE)
                            )
                            kk = tid
                            while kk < n:
                                rslot = ret + Int64(kk) * Int64(SLOT)
                                vv = cute.arch.load(
                                    ptr(Int64, rslot, 8),
                                    Int64,
                                    sem="relaxed",
                                    scope="gpu",
                                )
                                ret_ptrs_w[Int32(vv)] = rslot + Int64(16)
                                kk = kk + Int32(128)

            @cute.jit
            def scatter_index(stream: cuda.CUstream):
                scatter_index_kernel().launch(
                    grid=[N, 1, 1], block=[128, 1, 1], stream=stream
                )

            @cute.kernel
            def scatter_k3_kernel(reduced_addr: Int64):
                # Pure CuTeDSL (no GIN linkage, high occupancy 512-thread CTAs):
                # directly combine same-NUMA rows from combine_output and
                # cross-NUMA rows from ret_ptrs[slot_idx] into reduced_output,
                # then fuse k2cnt reset + epoch bump in the last retiring CTA.
                h_block, token_idx, _ = cute.arch.block_idx()
                tid, _, _ = cute.arch.thread_idx()
                base_h = (Int32(h_block) * Int32(K3_THREADS) + tid) * Int32(8)
                if cutlass.const_expr(RLC and RLC_READY_ADDR != 0):
                    # Wait for same-NUMA owners to publish their rank-local BF16 partial
                    # into combine_output (overlaps with scatter_index NIC wait under PDL).
                    if tid == Int32(0):
                        topk_r0 = cute.make_tensor(
                            ptr(Int64, Int64(TOPK_ADDR), 8),
                            cute.make_layout((T, TOPK), stride=(TOPK, 1)),
                        )
                        ready_t = cute.make_tensor(
                            ptr(Int32, Int64(RLC_READY_ADDR), 4),
                            cute.make_layout((T + 1, WORLD), stride=(WORLD, 1)),
                        )
                        exp_ep = cute.arch.load(
                            ptr(Int32, Int64(RLC_READY_ADDR) + Int64(T * WORLD) * Int64(4), 4),
                            Int32, sem="acquire", scope="gpu",
                        )
                        present_mask = Int32(0)
                        for sl in cutlass.range_constexpr(TOPK):
                            ex0 = Int32(topk_r0[token_idx, Int32(sl)])
                            if ex0 >= Int32(0):
                                present_mask = present_mask | (Int32(1) << (ex0 // Int32(E)))
                        for rk in cutlass.range_constexpr(WORLD):
                            if cutlass.const_expr(not ((cross_mask >> rk) & 1)):
                                if ((present_mask >> Int32(rk)) & Int32(1)) != Int32(0):
                                    rfp = ptr(
                                        Int32,
                                        Int64(RLC_READY_ADDR) + Int64(token_idx * Int32(WORLD) + Int32(rk)) * Int64(4),
                                        4,
                                    )
                                    rv = cute.arch.load(rfp, Int32, sem="acquire", scope="sys")
                                    while rv != exp_ep:
                                        rv = cute.arch.load(rfp, Int32, sem="acquire", scope="sys")
                    cute.arch.barrier(barrier_id=0, number_of_threads=K3_THREADS)
                if base_h < Int32(H):
                    copy_atom_bf16 = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(),
                        cutlass.BFloat16,
                        num_bits_per_copy=128,
                    )
                    topk_t = cute.make_tensor(
                        ptr(Int64, Int64(TOPK_ADDR), 8),
                        cute.make_layout((T, TOPK), stride=(TOPK, 1)),
                    )
                    ret_ptrs_r = cute.make_tensor(
                        ptr(Int64, Int64(RET_PTRS), 8), cute.make_layout(MAXR)
                    )
                    acc = cute.make_rmem_tensor((8,), cutlass.Float32)
                    for ii in cutlass.range_constexpr(8):
                        acc[ii] = Float32(0.0)

                    if cutlass.const_expr(OC):
                        owner_slot = cute.make_rmem_tensor((WORLD,), Int32)
                        slot_owner = cute.make_rmem_tensor((TOPK,), Int32)
                        for rk in cutlass.range_constexpr(WORLD):
                            owner_slot[rk] = Int32(-1)
                        for rslot in cutlass.range_constexpr(TOPK):
                            sl = TOPK - 1 - rslot
                            slot_owner[sl] = Int32(-1)
                            exp = Int32(topk_t[token_idx, Int32(sl)])
                            if exp >= Int32(0):
                                own = exp // Int32(E)
                                slot_owner[sl] = own
                                for rk in cutlass.range_constexpr(WORLD):
                                    if own == Int32(rk):
                                        owner_slot[rk] = Int32(sl)

                        in_regs_c = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                        in_regs_l = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                        if cutlass.const_expr(PDL_SCATTER_K3):
                            for rk in cutlass.range_constexpr(WORLD):
                                if cutlass.const_expr(not ((cross_mask >> rk) & 1)):
                                    if owner_slot[rk] >= Int32(0):
                                        part = cute.make_rmem_tensor(
                                            (8,), cutlass.Float32
                                        )
                                        for ii in cutlass.range_constexpr(8):
                                            part[ii] = Float32(0.0)
                                        for sl in cutlass.range_constexpr(TOPK):
                                            if slot_owner[sl] == Int32(rk):
                                                saddr = (
                                                    Int64(CO)
                                                    + Int64(
                                                        token_idx * Int32(TOPK)
                                                        + Int32(sl)
                                                    )
                                                    * Int64(ROW)
                                                )
                                                in_t_l = cute.make_tensor(
                                                    ptr(
                                                        cutlass.BFloat16,
                                                        saddr
                                                        + Int64(base_h) * Int64(2),
                                                        16,
                                                    ),
                                                    cute.make_layout(8),
                                                )
                                                cute.copy(
                                                    copy_atom_bf16, in_t_l, in_regs_l
                                                )
                                                for ii in cutlass.range_constexpr(8):
                                                    part[ii] = part[ii] + Float32(
                                                        in_regs_l[ii]
                                                    )
                                        for ii in cutlass.range_constexpr(8):
                                            acc[ii] = acc[ii] + Float32(
                                                part[ii].to(cutlass.BFloat16)
                                            )
                            cute.arch.griddepcontrol_wait()
                            for rk in cutlass.range_constexpr(WORLD):
                                if cutlass.const_expr((cross_mask >> rk) & 1):
                                    if owner_slot[rk] >= Int32(0):
                                        sidx_o = token_idx * Int32(TOPK) + owner_slot[rk]
                                        raddr = (
                                            Int64(CO) + Int64(sidx_o) * Int64(ROW)
                                            if cutlass.const_expr(DIRECT_RET)
                                            else ret_ptrs_r[sidx_o]
                                        )
                                        in_t = cute.make_tensor(
                                            ptr(
                                                cutlass.BFloat16,
                                                raddr + Int64(base_h) * Int64(2),
                                                16,
                                            ),
                                            cute.make_layout(8),
                                        )
                                        cute.copy(copy_atom_bf16, in_t, in_regs_c)
                                        for ii in cutlass.range_constexpr(8):
                                            acc[ii] = acc[ii] + Float32(in_regs_c[ii])
                        else:
                            for rk in cutlass.range_constexpr(WORLD):
                                if owner_slot[rk] >= Int32(0):
                                    if cutlass.const_expr((cross_mask >> rk) & 1):
                                        sidx_o = token_idx * Int32(TOPK) + owner_slot[rk]
                                        raddr = (
                                            Int64(CO) + Int64(sidx_o) * Int64(ROW)
                                            if cutlass.const_expr(DIRECT_RET)
                                            else ret_ptrs_r[sidx_o]
                                        )
                                        in_t = cute.make_tensor(
                                            ptr(
                                                cutlass.BFloat16,
                                                raddr + Int64(base_h) * Int64(2),
                                                16,
                                            ),
                                            cute.make_layout(8),
                                        )
                                        cute.copy(copy_atom_bf16, in_t, in_regs_c)
                                        for ii in cutlass.range_constexpr(8):
                                            acc[ii] = acc[ii] + Float32(in_regs_c[ii])
                                    else:
                                        part = cute.make_rmem_tensor(
                                            (8,), cutlass.Float32
                                        )
                                        for ii in cutlass.range_constexpr(8):
                                            part[ii] = Float32(0.0)
                                        for sl in cutlass.range_constexpr(TOPK):
                                            if slot_owner[sl] == Int32(rk):
                                                saddr = (
                                                    Int64(CO)
                                                    + Int64(
                                                        token_idx * Int32(TOPK)
                                                        + Int32(sl)
                                                    )
                                                    * Int64(ROW)
                                                )
                                                in_t_l = cute.make_tensor(
                                                    ptr(
                                                        cutlass.BFloat16,
                                                        saddr
                                                        + Int64(base_h) * Int64(2),
                                                        16,
                                                    ),
                                                    cute.make_layout(8),
                                                )
                                                cute.copy(
                                                    copy_atom_bf16, in_t_l, in_regs_l
                                                )
                                                for ii in cutlass.range_constexpr(8):
                                                    part[ii] = part[ii] + Float32(
                                                        in_regs_l[ii]
                                                    )
                                        for ii in cutlass.range_constexpr(8):
                                            acc[ii] = acc[ii] + Float32(
                                                part[ii].to(cutlass.BFloat16)
                                            )
                    elif cutlass.const_expr(RLC):
                        # General TOPK-compacted parallel loads (MLP = TOPK) for ANY WORLD
                        # (EP4/8/16/32/64): compact active owners in ascending rk order so
                        # FP32 reduction order is bit-exact while using only TOPK register
                        # slots regardless of WORLD.
                        owner_slot = cute.make_rmem_tensor((WORLD,), Int32)
                        for rk in cutlass.range_constexpr(WORLD):
                            owner_slot[rk] = Int32(-1)
                        for rslot in cutlass.range_constexpr(TOPK):
                            sl = TOPK - 1 - rslot
                            exp = Int32(topk_t[token_idx, Int32(sl)])
                            if exp >= Int32(0):
                                own = exp // Int32(E)
                                for rk in cutlass.range_constexpr(WORLD):
                                    if own == Int32(rk):
                                        owner_slot[rk] = Int32(sl)
                        act_slot = cute.make_rmem_tensor((TOPK,), Int32)
                        act_cross = cute.make_rmem_tensor((TOPK,), Int32)
                        nact = Int32(0)
                        for rk in cutlass.range_constexpr(WORLD):
                            sl_rk = owner_slot[rk]
                            if sl_rk >= Int32(0):
                                _is_c = 1 if ((cross_mask >> rk) & 1) else 0
                                _same_idx = bin(SAME_MASK & ((1 << rk) - 1)).count("1")
                                for ci in cutlass.range_constexpr(TOPK):
                                    if Int32(ci) == nact:
                                        if cutlass.const_expr(COMBINE_K < TOPK and _is_c == 0):
                                            act_slot[ci] = Int32(_same_idx)
                                        else:
                                            act_slot[ci] = sl_rk
                                        act_cross[ci] = Int32(_is_c)
                                nact = nact + Int32(1)
                        if cutlass.const_expr(FP8_COMBINE):
                            rk_regs = [
                                cute.make_rmem_tensor((8,), cutlass.BFloat16)
                                for _ in range(TOPK)
                            ]
                            fp8_w0 = cute.make_rmem_tensor((TOPK,), Int32)
                            fp8_w1 = cute.make_rmem_tensor((TOPK,), Int32)
                            fp8_sc = cute.make_rmem_tensor((TOPK,), cutlass.Float32)
                            off_fp8 = Int64(base_h)
                            off_sf = Int64(H) + Int64(base_h >> Int32(5)) * Int64(FP8_SC_B)
                            if cutlass.const_expr(PDL_SCATTER_K3):
                                for ci in cutlass.range_constexpr(TOPK):
                                    if Int32(ci) < nact and act_cross[ci] == Int32(0):
                                        raddr = (
                                            Int64(CO)
                                            + Int64(token_idx * Int32(COMBINE_K) + act_slot[ci])
                                            * Int64(ROW)
                                        )
                                        in_t = cute.make_tensor(
                                            ptr(cutlass.BFloat16, raddr + Int64(base_h) * Int64(2), 16),
                                            cute.make_layout(8),
                                        )
                                        cute.copy(copy_atom_bf16, in_t, rk_regs[ci])
                                cute.arch.griddepcontrol_wait()
                                for ci in cutlass.range_constexpr(TOPK):
                                    if Int32(ci) < nact and act_cross[ci] != Int32(0):
                                        raddr = ret_ptrs_r[token_idx * Int32(TOPK) + act_slot[ci]]
                                        v0, v1 = _load64_cg(raddr + off_fp8)
                                        fp8_w0[ci] = v0
                                        fp8_w1[ci] = v1
                                        fp8_sc[ci] = _load_fp8_sc_cg(raddr + off_sf)
                            else:
                                for ci in cutlass.range_constexpr(TOPK):
                                    if Int32(ci) < nact:
                                        if act_cross[ci] != Int32(0):
                                            raddr = ret_ptrs_r[token_idx * Int32(TOPK) + act_slot[ci]]
                                            v0, v1 = _load64_cg(raddr + off_fp8)
                                            fp8_w0[ci] = v0
                                            fp8_w1[ci] = v1
                                            fp8_sc[ci] = _load_fp8_sc_cg(raddr + off_sf)
                                        else:
                                            raddr = (
                                                Int64(CO)
                                                + Int64(token_idx * Int32(COMBINE_K) + act_slot[ci])
                                                * Int64(ROW)
                                            )
                                            in_t = cute.make_tensor(
                                                ptr(cutlass.BFloat16, raddr + Int64(base_h) * Int64(2), 16),
                                                cute.make_layout(8),
                                            )
                                            cute.copy(copy_atom_bf16, in_t, rk_regs[ci])
                            for ci in cutlass.range_constexpr(TOPK):
                                if Int32(ci) < nact:
                                    if act_cross[ci] != Int32(0):
                                        f0, f1, f2, f3 = _e4m3x4_to_f32x4(fp8_w0[ci])
                                        f4, f5, f6, f7 = _e4m3x4_to_f32x4(fp8_w1[ci])
                                        sc = fp8_sc[ci]
                                        sp = (sc, sc)
                                        q0 = cute.arch.fma_packed_f32x2((f0, f1), sp, (acc[0], acc[1]))
                                        q1 = cute.arch.fma_packed_f32x2((f2, f3), sp, (acc[2], acc[3]))
                                        q2 = cute.arch.fma_packed_f32x2((f4, f5), sp, (acc[4], acc[5]))
                                        q3 = cute.arch.fma_packed_f32x2((f6, f7), sp, (acc[6], acc[7]))
                                        acc[0], acc[1] = q0[0], q0[1]
                                        acc[2], acc[3] = q1[0], q1[1]
                                        acc[4], acc[5] = q2[0], q2[1]
                                        acc[6], acc[7] = q3[0], q3[1]
                                    else:
                                        for pi in cutlass.range_constexpr(4):
                                            vp = (
                                                Float32(rk_regs[ci][2 * pi]),
                                                Float32(rk_regs[ci][2 * pi + 1]),
                                            )
                                            op = (acc[2 * pi], acc[2 * pi + 1])
                                            np = cute.arch.add_packed_f32x2(vp, op)
                                            acc[2 * pi] = np[0]
                                            acc[2 * pi + 1] = np[1]
                        else:
                            rk_regs = [
                                cute.make_rmem_tensor((8,), cutlass.BFloat16)
                                for _ in range(TOPK)
                            ]
                            if cutlass.const_expr(PDL_SCATTER_K3):
                                for ci in cutlass.range_constexpr(TOPK):
                                    if Int32(ci) < nact and act_cross[ci] == Int32(0):
                                        raddr = (
                                            Int64(CO)
                                            + Int64(token_idx * Int32(COMBINE_K) + act_slot[ci])
                                            * Int64(ROW)
                                        )
                                        in_t = cute.make_tensor(
                                            ptr(
                                                cutlass.BFloat16,
                                                raddr + Int64(base_h) * Int64(2),
                                                16,
                                            ),
                                            cute.make_layout(8),
                                        )
                                        cute.copy(copy_atom_bf16, in_t, rk_regs[ci])
                                cute.arch.griddepcontrol_wait()
                                for ci in cutlass.range_constexpr(TOPK):
                                    if Int32(ci) < nact and act_cross[ci] != Int32(0):
                                        raddr = ret_ptrs_r[
                                            token_idx * Int32(TOPK) + act_slot[ci]
                                        ]
                                        in_t = cute.make_tensor(
                                            ptr(
                                                cutlass.BFloat16,
                                                raddr + Int64(base_h) * Int64(2),
                                                16,
                                            ),
                                            cute.make_layout(8),
                                        )
                                        cute.copy(copy_atom_bf16, in_t, rk_regs[ci])
                            else:
                                for ci in cutlass.range_constexpr(TOPK):
                                    if Int32(ci) < nact:
                                        if act_cross[ci] != Int32(0):
                                            raddr = ret_ptrs_r[
                                                token_idx * Int32(TOPK) + act_slot[ci]
                                            ]
                                        else:
                                            raddr = (
                                                Int64(CO)
                                                + Int64(token_idx * Int32(COMBINE_K) + act_slot[ci])
                                                * Int64(ROW)
                                            )
                                        in_t = cute.make_tensor(
                                            ptr(
                                                cutlass.BFloat16,
                                                raddr + Int64(base_h) * Int64(2),
                                                16,
                                            ),
                                            cute.make_layout(8),
                                        )
                                        cute.copy(copy_atom_bf16, in_t, rk_regs[ci])
                            for ci in cutlass.range_constexpr(TOPK):
                                if Int32(ci) < nact:
                                    for pi in cutlass.range_constexpr(4):
                                        vp = (
                                            Float32(rk_regs[ci][2 * pi]),
                                            Float32(rk_regs[ci][2 * pi + 1]),
                                        )
                                        op = (acc[2 * pi], acc[2 * pi + 1])
                                        np = cute.arch.add_packed_f32x2(vp, op)
                                        acc[2 * pi] = np[0]
                                        acc[2 * pi + 1] = np[1]
                    else:
                        in_regs = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                        if cutlass.const_expr(PDL_SCATTER_K3):
                            for k in cutlass.range_constexpr(TOPK):
                                exp = Int32(topk_t[token_idx, Int32(k)])
                                if exp >= Int32(0):
                                    own = exp // Int32(E)
                                    if (
                                        (Int32(cross_mask) >> own) & Int32(1)
                                    ) == Int32(0):
                                        sidx = token_idx * Int32(TOPK) + Int32(k)
                                        raddr = Int64(CO) + Int64(sidx) * Int64(ROW)
                                        in_t = cute.make_tensor(
                                            ptr(
                                                cutlass.BFloat16,
                                                raddr + Int64(base_h) * Int64(2),
                                                16,
                                            ),
                                            cute.make_layout(8),
                                        )
                                        cute.copy(copy_atom_bf16, in_t, in_regs)
                                        if cutlass.const_expr(HAS_SCORE):
                                            sc_t = cute.make_tensor(
                                                ptr(Float32, Int64(SCORE_ADDR), 4),
                                                cute.make_layout(
                                                    (T, TOPK), stride=(TOPK, 1)
                                                ),
                                            )
                                            sv = sc_t[token_idx, Int32(k)]
                                            sp = (sv, sv)
                                            for pi in cutlass.range_constexpr(4):
                                                vp = (
                                                    Float32(in_regs[2 * pi]),
                                                    Float32(in_regs[2 * pi + 1]),
                                                )
                                                op = (acc[2 * pi], acc[2 * pi + 1])
                                                np = cute.arch.fma_packed_f32x2(vp, sp, op)
                                                acc[2 * pi] = np[0]
                                                acc[2 * pi + 1] = np[1]
                                        else:
                                            for pi in cutlass.range_constexpr(4):
                                                vp = (
                                                    Float32(in_regs[2 * pi]),
                                                    Float32(in_regs[2 * pi + 1]),
                                                )
                                                op = (acc[2 * pi], acc[2 * pi + 1])
                                                np = cute.arch.add_packed_f32x2(vp, op)
                                                acc[2 * pi] = np[0]
                                                acc[2 * pi + 1] = np[1]
                            cute.arch.griddepcontrol_wait()
                            for k in cutlass.range_constexpr(TOPK):
                                exp = Int32(topk_t[token_idx, Int32(k)])
                                if exp >= Int32(0):
                                    own = exp // Int32(E)
                                    if (
                                        (Int32(cross_mask) >> own) & Int32(1)
                                    ) != Int32(0):
                                        sidx = token_idx * Int32(TOPK) + Int32(k)
                                        raddr = (Int64(CO) + Int64(sidx) * Int64(ROW)) if cutlass.const_expr(DIRECT_RET) else ret_ptrs_r[sidx]
                                        in_t = cute.make_tensor(
                                            ptr(
                                                cutlass.BFloat16,
                                                raddr + Int64(base_h) * Int64(2),
                                                16,
                                            ),
                                            cute.make_layout(8),
                                        )
                                        cute.copy(copy_atom_bf16, in_t, in_regs)
                                        if cutlass.const_expr(HAS_SCORE):
                                            sc_t = cute.make_tensor(
                                                ptr(Float32, Int64(SCORE_ADDR), 4),
                                                cute.make_layout(
                                                    (T, TOPK), stride=(TOPK, 1)
                                                ),
                                            )
                                            sv = sc_t[token_idx, Int32(k)]
                                            sp = (sv, sv)
                                            for pi in cutlass.range_constexpr(4):
                                                vp = (
                                                    Float32(in_regs[2 * pi]),
                                                    Float32(in_regs[2 * pi + 1]),
                                                )
                                                op = (acc[2 * pi], acc[2 * pi + 1])
                                                np = cute.arch.fma_packed_f32x2(vp, sp, op)
                                                acc[2 * pi] = np[0]
                                                acc[2 * pi + 1] = np[1]
                                        else:
                                            for pi in cutlass.range_constexpr(4):
                                                vp = (
                                                    Float32(in_regs[2 * pi]),
                                                    Float32(in_regs[2 * pi + 1]),
                                                )
                                                op = (acc[2 * pi], acc[2 * pi + 1])
                                                np = cute.arch.add_packed_f32x2(vp, op)
                                                acc[2 * pi] = np[0]
                                                acc[2 * pi + 1] = np[1]
                        else:
                            for k in cutlass.range_constexpr(TOPK):
                                exp = Int32(topk_t[token_idx, Int32(k)])
                                if exp >= Int32(0):
                                    own = exp // Int32(E)
                                    sidx = token_idx * Int32(TOPK) + Int32(k)
                                    raddr = Int64(CO) + Int64(sidx) * Int64(ROW)
                                    if (
                                        (Int32(cross_mask) >> own) & Int32(1)
                                    ) != Int32(0):
                                        raddr = (Int64(CO) + Int64(sidx) * Int64(ROW)) if cutlass.const_expr(DIRECT_RET) else ret_ptrs_r[sidx]
                                    in_t = cute.make_tensor(
                                        ptr(
                                            cutlass.BFloat16,
                                            raddr + Int64(base_h) * Int64(2),
                                            16,
                                        ),
                                        cute.make_layout(8),
                                    )
                                    cute.copy(copy_atom_bf16, in_t, in_regs)
                                    if cutlass.const_expr(HAS_SCORE):
                                        sc_t = cute.make_tensor(
                                            ptr(Float32, Int64(SCORE_ADDR), 4),
                                            cute.make_layout(
                                                (T, TOPK), stride=(TOPK, 1)
                                            ),
                                        )
                                        sv = sc_t[token_idx, Int32(k)]
                                        sp = (sv, sv)
                                        for pi in cutlass.range_constexpr(4):
                                            vp = (
                                                Float32(in_regs[2 * pi]),
                                                Float32(in_regs[2 * pi + 1]),
                                            )
                                            op = (acc[2 * pi], acc[2 * pi + 1])
                                            np = cute.arch.fma_packed_f32x2(vp, sp, op)
                                            acc[2 * pi] = np[0]
                                            acc[2 * pi + 1] = np[1]
                                    else:
                                        for pi in cutlass.range_constexpr(4):
                                            vp = (
                                                Float32(in_regs[2 * pi]),
                                                Float32(in_regs[2 * pi + 1]),
                                            )
                                            op = (acc[2 * pi], acc[2 * pi + 1])
                                            np = cute.arch.add_packed_f32x2(vp, op)
                                            acc[2 * pi] = np[0]
                                            acc[2 * pi + 1] = np[1]

                    out_regs = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                    for ii in cutlass.range_constexpr(8):
                        out_regs[ii] = acc[ii].to(cutlass.BFloat16)
                    out_t = cute.make_tensor(
                        ptr(
                            cutlass.BFloat16,
                            reduced_addr
                            + (Int64(token_idx) * Int64(H) + Int64(base_h))
                            * Int64(2),
                            16,
                        ),
                        cute.make_layout(8),
                    )
                    cute.copy(copy_atom_bf16, out_regs, out_t)
                else:
                    if cutlass.const_expr(PDL_SCATTER_K3):
                        cute.arch.griddepcontrol_wait()

                if cutlass.const_expr(FUSE_BUMP):
                    cute.arch.fence_acq_rel_gpu()
                    cute.arch.barrier(barrier_id=0, number_of_threads=K3_THREADS)
                    is_last = Int32(0)
                    if tid == Int32(0):
                        old_d = cute.arch.atomic_add(
                            ptr(Int32, Int64(SCATTER_DONE), 4),
                            Int32(1),
                            sem="acq_rel",
                            scope="gpu",
                        )
                        if old_d == Int32(K3_GRID - 1):
                            cute.arch.store(
                                ptr(Int32, Int64(SCATTER_DONE), 4),
                                Int32(0),
                                sem="relaxed",
                                scope="gpu",
                            )
                            is_last = Int32(1)
                    if tid < Int32(32):
                        is_last = cute.arch.shuffle_sync(
                            is_last,
                            offset=0,
                            mask=0xFFFFFFFF,
                            mask_and_clamp=31,
                        )
                        if is_last != Int32(0):
                            epoch = cute.arch.load(
                                ptr(Int64, Int64(EPOCH), 8),
                                Int64,
                                sem="relaxed",
                                scope="gpu",
                            )
                            cnt = cute.make_tensor(
                                ptr(Int32, Int64(A["k2cnt"]), 4),
                                cute.make_layout(E),
                            )
                            ee = tid
                            while ee < Int32(E):
                                cnt[ee] = Int32(0)
                                ee = ee + Int32(32)
                            if cutlass.const_expr(RLC):
                                qn = cute.make_tensor(
                                    ptr(Int32, Int64(A["rlcn"]), 4),
                                    cute.make_layout(WORLD),
                                )
                                ee = tid
                                while ee < Int32(WORLD):
                                    qn[ee] = Int32(0)
                                    ee = ee + Int32(32)
                                counts_base = cute.arch.load(
                                    ptr(Int64, Int64(RLC_COUNTS), 8),
                                    Int64, sem="relaxed", scope="gpu",
                                )
                                for jj in cutlass.range_constexpr(N):
                                    cc = cute.make_tensor(
                                        ptr(Int32, counts_base + Int64(self.cross[jj] * T * 4), 4),
                                        cute.make_layout(T),
                                    )
                                    ee = tid
                                    while ee < Int32(T):
                                        cc[ee] = Int32(0)
                                        ee = ee + Int32(32)
                            if cutlass.const_expr(TILE_FWD):
                                tqn = cute.make_tensor(
                                    ptr(Int32, Int64(TILE_RETQ_CNT), 4),
                                    cute.make_layout(WORLD),
                                )
                                ee = tid
                                while ee < Int32(WORLD):
                                    tqn[ee] = Int32(0)
                                    ee = ee + Int32(32)
                            cute.arch.sync_warp()
                            cute.arch.fence_acq_rel_gpu()
                            if tid == Int32(0):
                                cute.arch.store(
                                    ptr(Int64, Int64(EPOCH), 8),
                                    epoch + Int64(1),
                                    sem="release",
                                    scope="gpu",
                                )
                pstamp(tid, "scatter_out")

            @cute.kernel
            def scatter_k3_stream_kernel(reduced_addr: Int64):
                # Persistent streaming K3 workers co-resident with scatter_index
                # under PDL: H_BLOCKS=1 (16 elems/thread when H % (320*16)==0),
                # warp-0 parallel metadata & RET_PTRS/rlc_ready resolution,
                # branchless intra-BF16 / cross-FP8 128-bit L1-bypass loads,
                # and cache-streaming 128-bit BF16 stores.
                _smem_ks = cutlass.utils.SmemAllocator()
                s_work = _smem_ks.allocate_array(Int32, 5)   # [w, tok, n_intra/nact, nact, is_last]
                s_topk = _smem_ks.allocate_array(Int32, TOPK)
                s_raddr = _smem_ks.allocate_array(Int64, TOPK)
                tid, _, _ = cute.arch.thread_idx()
                epoch = cute.arch.load(
                    ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu"
                )
                topk_t = cute.make_tensor(
                    ptr(Int64, Int64(TOPK_ADDR), 8),
                    cute.make_layout((T, TOPK), stride=(TOPK, 1)),
                )
                exp_ep = Int32(0)
                if cutlass.const_expr(RLC_READY_ADDR != 0):
                    exp_ep = cute.arch.load(
                        ptr(Int32, Int64(RLC_READY_ADDR) + Int64(T * WORLD) * Int64(4), 4),
                        Int32,
                        sem="acquire",
                        scope="gpu",
                    )
                go = Int32(1)
                while go == Int32(1):
                    if cutlass.const_expr(WORLD <= 32):
                        if tid < Int32(32):
                            w_loc = Int32(0)
                            tok_loc = Int32(0)
                            if tid == Int32(0):
                                w_loc = cute.arch.atomic_add(
                                    ptr(Int32, Int64(K3_WORK), 4),
                                    Int32(1),
                                    sem="relaxed",
                                    scope="gpu",
                                )
                                if w_loc < Int32(K3S_GRID):
                                    qpos = (
                                        w_loc
                                        if cutlass.const_expr(K3S_H_BLOCKS == 1)
                                        else (w_loc // Int32(K3S_H_BLOCKS))
                                    )
                                    rp = ptr(
                                        Int64,
                                        Int64(READY_TOKS) + Int64(qpos) * Int64(8),
                                        8,
                                    )
                                    ent = cute.arch.load(
                                        rp, Int64, sem="acquire", scope="gpu"
                                    )
                                    while (ent >> Int64(32)) != epoch:
                                        ent = cute.arch.load(
                                            rp, Int64, sem="acquire", scope="gpu"
                                        )
                                    tok_loc = Int32(ent & Int64(0xFFFFFFFF))
                            w_loc = cute.arch.shuffle_sync(
                                w_loc, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31
                            )
                            tok_loc = cute.arch.shuffle_sync(
                                tok_loc, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31
                            )
                            if w_loc < Int32(K3S_GRID):
                                if tid < Int32(TOPK):
                                    s_topk[tid] = Int32(topk_t[tok_loc, tid])
                                cute.arch.sync_warp()
                                sl_rk = Int32(-1)
                                raddr_rk = Int64(0)
                                is_cross_rk = Int32(0)
                                if tid < Int32(WORLD):
                                    for rslot in cutlass.range_constexpr(TOPK):
                                        sl = TOPK - 1 - rslot
                                        ex = s_topk[Int32(sl)]
                                        if ex >= Int32(0):
                                            if (ex // Int32(E)) == tid:
                                                sl_rk = Int32(sl)
                                    if sl_rk >= Int32(0):
                                        is_cross_rk = (Int32(cross_mask) >> tid) & Int32(1)
                                        if is_cross_rk != Int32(0):
                                            raddr_rk = cute.arch.load(
                                                ptr(
                                                    Int64,
                                                    Int64(RET_PTRS)
                                                    + Int64(tok_loc * Int32(TOPK) + sl_rk)
                                                    * Int64(8),
                                                    8,
                                                ),
                                                Int64,
                                                sem="acquire",
                                                scope="gpu",
                                            )
                                        else:
                                            if cutlass.const_expr(RLC_READY_ADDR != 0):
                                                rfp = ptr(
                                                    Int32,
                                                    Int64(RLC_READY_ADDR)
                                                    + Int64(tok_loc * Int32(WORLD) + tid)
                                                    * Int64(4),
                                                    4,
                                                )
                                                rv = cute.arch.load(
                                                    rfp, Int32, sem="acquire", scope="sys"
                                                )
                                                while rv != exp_ep:
                                                    rv = cute.arch.load(
                                                        rfp,
                                                        Int32,
                                                        sem="acquire",
                                                        scope="sys",
                                                    )
                                            if cutlass.const_expr(COMBINE_K == 1):
                                                raddr_rk = Int64(CO) + Int64(tok_loc) * Int64(ROW)
                                            elif cutlass.const_expr(COMBINE_K < TOPK):
                                                same_sl = Int32(
                                                    cute.arch.popc(
                                                        Int32(SAME_MASK)
                                                        & ((Int32(1) << tid) - Int32(1))
                                                    )
                                                )
                                                raddr_rk = (
                                                    Int64(CO)
                                                    + Int64(tok_loc * Int32(COMBINE_K) + same_sl)
                                                    * Int64(ROW)
                                                )
                                            else:
                                                raddr_rk = (
                                                    Int64(CO)
                                                    + Int64(tok_loc * Int32(TOPK) + sl_rk)
                                                    * Int64(ROW)
                                                )
                                if cutlass.const_expr(FP8_COMBINE):
                                    hit_i = Int32(0)
                                    hit_c = Int32(0)
                                    if sl_rk >= Int32(0):
                                        if is_cross_rk == Int32(0):
                                            hit_i = Int32(1)
                                        else:
                                            hit_c = Int32(1)
                                    m_i = Int32(cute.arch.vote_ballot_sync(hit_i == Int32(1)))
                                    m_c = Int32(cute.arch.vote_ballot_sync(hit_c == Int32(1)))
                                    n_i = Int32(cute.arch.popc(m_i))
                                    n_c = Int32(cute.arch.popc(m_c))
                                    if hit_i == Int32(1):
                                        pos_i = Int32(cute.arch.popc(m_i & _lanemask_lt()))
                                        s_raddr[pos_i] = raddr_rk
                                    elif hit_c == Int32(1):
                                        pos_c = n_i + Int32(
                                            cute.arch.popc(m_c & _lanemask_lt())
                                        )
                                        s_raddr[pos_c] = raddr_rk
                                    if tid == Int32(0):
                                        s_work[Int32(0)] = w_loc
                                        s_work[Int32(1)] = tok_loc
                                        s_work[Int32(2)] = n_i
                                        s_work[Int32(3)] = n_i + n_c
                                else:
                                    m_a = Int32(
                                        cute.arch.vote_ballot_sync(sl_rk >= Int32(0))
                                    )
                                    n_a = Int32(cute.arch.popc(m_a))
                                    if sl_rk >= Int32(0):
                                        pos_a = Int32(cute.arch.popc(m_a & _lanemask_lt()))
                                        s_raddr[pos_a] = raddr_rk
                                    if tid == Int32(0):
                                        s_work[Int32(0)] = w_loc
                                        s_work[Int32(1)] = tok_loc
                                        s_work[Int32(2)] = n_a
                                        s_work[Int32(3)] = n_a
                            else:
                                if tid == Int32(0):
                                    s_work[Int32(0)] = w_loc
                    else:
                        if tid == Int32(0):
                            w_loc = cute.arch.atomic_add(
                                ptr(Int32, Int64(K3_WORK), 4),
                                Int32(1),
                                sem="relaxed",
                                scope="gpu",
                            )
                            s_work[Int32(0)] = w_loc
                            if w_loc < Int32(K3S_GRID):
                                qpos = (
                                    w_loc
                                    if cutlass.const_expr(K3S_H_BLOCKS == 1)
                                    else (w_loc // Int32(K3S_H_BLOCKS))
                                )
                                rp = ptr(
                                    Int64,
                                    Int64(READY_TOKS) + Int64(qpos) * Int64(8),
                                    8,
                                )
                                ent = cute.arch.load(rp, Int64, sem="acquire", scope="gpu")
                                while (ent >> Int64(32)) != epoch:
                                    ent = cute.arch.load(
                                        rp, Int64, sem="acquire", scope="gpu"
                                    )
                                tok_loc = Int32(ent & Int64(0xFFFFFFFF))
                                s_work[Int32(1)] = tok_loc
                                owner_slot = cute.make_rmem_tensor((WORLD,), Int32)
                                for rk in cutlass.range_constexpr(WORLD):
                                    owner_slot[rk] = Int32(-1)
                                for rslot in cutlass.range_constexpr(TOPK):
                                    sl = TOPK - 1 - rslot
                                    ex = Int32(topk_t[tok_loc, Int32(sl)])
                                    if ex >= Int32(0):
                                        own = ex // Int32(E)
                                        for rk in cutlass.range_constexpr(WORLD):
                                            if own == Int32(rk):
                                                owner_slot[rk] = Int32(sl)
                                n_i = Int32(0)
                                for rk in cutlass.range_constexpr(WORLD):
                                    sl_rk = owner_slot[rk]
                                    if sl_rk >= Int32(0):
                                        if cutlass.const_expr(
                                            (not FP8_COMBINE)
                                            or (((cross_mask >> rk) & 1) == 0)
                                        ):
                                            if cutlass.const_expr((cross_mask >> rk) & 1):
                                                ra = cute.arch.load(
                                                    ptr(
                                                        Int64,
                                                        Int64(RET_PTRS)
                                                        + Int64(
                                                            tok_loc * Int32(TOPK) + sl_rk
                                                        )
                                                        * Int64(8),
                                                        8,
                                                    ),
                                                    Int64,
                                                    sem="acquire",
                                                    scope="gpu",
                                                )
                                            else:
                                                if cutlass.const_expr(RLC_READY_ADDR != 0):
                                                    rfp = ptr(
                                                        Int32,
                                                        Int64(RLC_READY_ADDR)
                                                        + Int64(
                                                            tok_loc * Int32(WORLD)
                                                            + Int32(rk)
                                                        )
                                                        * Int64(4),
                                                        4,
                                                    )
                                                    rv = cute.arch.load(
                                                        rfp,
                                                        Int32,
                                                        sem="acquire",
                                                        scope="sys",
                                                    )
                                                    while rv != exp_ep:
                                                        rv = cute.arch.load(
                                                            rfp,
                                                            Int32,
                                                            sem="acquire",
                                                            scope="sys",
                                                        )
                                                if cutlass.const_expr(COMBINE_K == 1):
                                                    ra = Int64(CO) + Int64(tok_loc) * Int64(ROW)
                                                elif cutlass.const_expr(COMBINE_K < TOPK):
                                                    same_sl2 = Int32(
                                                        bin(SAME_MASK & ((1 << rk) - 1)).count("1")
                                                    )
                                                    ra = (
                                                        Int64(CO)
                                                        + Int64(
                                                            tok_loc * Int32(COMBINE_K) + same_sl2
                                                        )
                                                        * Int64(ROW)
                                                    )
                                                else:
                                                    ra = (
                                                        Int64(CO)
                                                        + Int64(
                                                            tok_loc * Int32(TOPK) + sl_rk
                                                        )
                                                        * Int64(ROW)
                                                    )
                                            s_raddr[n_i] = ra
                                            n_i = n_i + Int32(1)
                                n_tot = n_i
                                if cutlass.const_expr(FP8_COMBINE):
                                    for rk in cutlass.range_constexpr(WORLD):
                                        if cutlass.const_expr((cross_mask >> rk) & 1):
                                            sl_rk = owner_slot[rk]
                                            if sl_rk >= Int32(0):
                                                ra = cute.arch.load(
                                                    ptr(
                                                        Int64,
                                                        Int64(RET_PTRS)
                                                        + Int64(
                                                            tok_loc * Int32(TOPK) + sl_rk
                                                        )
                                                        * Int64(8),
                                                        8,
                                                    ),
                                                    Int64,
                                                    sem="acquire",
                                                    scope="gpu",
                                                )
                                                s_raddr[n_tot] = ra
                                                n_tot = n_tot + Int32(1)
                                s_work[Int32(2)] = n_i
                                s_work[Int32(3)] = n_tot
                    cute.arch.barrier(barrier_id=0, number_of_threads=K3_THREADS)
                    w = s_work[Int32(0)]
                    if w >= Int32(K3S_GRID):
                        go = Int32(0)
                    else:
                        token_idx = s_work[Int32(1)]
                        n_intra = s_work[Int32(2)]
                        nact = s_work[Int32(3)]
                        if cutlass.const_expr(K3S_VEC == 16):
                            h_block = (
                                Int32(0)
                                if cutlass.const_expr(K3S_H_BLOCKS == 1)
                                else (w - (w // Int32(K3S_H_BLOCKS)) * Int32(K3S_H_BLOCKS))
                            )
                            base_h = (
                                tid * Int32(16)
                                if cutlass.const_expr(K3S_H_BLOCKS == 1)
                                else (h_block * Int32(K3_THREADS) + tid) * Int32(16)
                            )
                            if base_h < Int32(H):
                                off_b = Int64(base_h) * Int64(2)
                                acc = cute.make_rmem_tensor((16,), cutlass.Float32)
                                for ii in cutlass.range_constexpr(16):
                                    acc[ii] = Float32(0.0)
                                ci = Int32(0)
                                while ci < n_intra:
                                    ra = s_raddr[ci]
                                    v0, v1, v2, v3 = _load128_cg(ra + off_b)
                                    v4, v5, v6, v7 = _load128_cg(ra + off_b + Int64(16))
                                    f0, f1 = _bf16x2_to_f32x2(v0)
                                    f2, f3 = _bf16x2_to_f32x2(v1)
                                    f4, f5 = _bf16x2_to_f32x2(v2)
                                    f6, f7 = _bf16x2_to_f32x2(v3)
                                    f8, f9 = _bf16x2_to_f32x2(v4)
                                    f10, f11 = _bf16x2_to_f32x2(v5)
                                    f12, f13 = _bf16x2_to_f32x2(v6)
                                    f14, f15 = _bf16x2_to_f32x2(v7)
                                    p0 = cute.arch.add_packed_f32x2((f0, f1), (acc[0], acc[1]))
                                    p1 = cute.arch.add_packed_f32x2((f2, f3), (acc[2], acc[3]))
                                    p2 = cute.arch.add_packed_f32x2((f4, f5), (acc[4], acc[5]))
                                    p3 = cute.arch.add_packed_f32x2((f6, f7), (acc[6], acc[7]))
                                    p4 = cute.arch.add_packed_f32x2((f8, f9), (acc[8], acc[9]))
                                    p5 = cute.arch.add_packed_f32x2((f10, f11), (acc[10], acc[11]))
                                    p6 = cute.arch.add_packed_f32x2((f12, f13), (acc[12], acc[13]))
                                    p7 = cute.arch.add_packed_f32x2((f14, f15), (acc[14], acc[15]))
                                    acc[0], acc[1] = p0[0], p0[1]
                                    acc[2], acc[3] = p1[0], p1[1]
                                    acc[4], acc[5] = p2[0], p2[1]
                                    acc[6], acc[7] = p3[0], p3[1]
                                    acc[8], acc[9] = p4[0], p4[1]
                                    acc[10], acc[11] = p5[0], p5[1]
                                    acc[12], acc[13] = p6[0], p6[1]
                                    acc[14], acc[15] = p7[0], p7[1]
                                    ci = ci + Int32(1)
                                if cutlass.const_expr(FP8_COMBINE):
                                    off_fp8 = Int64(base_h)
                                    off_sf = Int64(H) + Int64(base_h >> Int32(5)) * Int64(FP8_SC_B)
                                    while ci < nact:
                                        ra = s_raddr[ci]
                                        v0, v1, v2, v3 = _load128_cg(ra + off_fp8)
                                        sc = _load_fp8_sc_cg(ra + off_sf)
                                        sp = (sc, sc)
                                        f0, f1, f2, f3 = _e4m3x4_to_f32x4(v0)
                                        f4, f5, f6, f7 = _e4m3x4_to_f32x4(v1)
                                        f8, f9, f10, f11 = _e4m3x4_to_f32x4(v2)
                                        f12, f13, f14, f15 = _e4m3x4_to_f32x4(v3)
                                        p0 = cute.arch.fma_packed_f32x2((f0, f1), sp, (acc[0], acc[1]))
                                        p1 = cute.arch.fma_packed_f32x2((f2, f3), sp, (acc[2], acc[3]))
                                        p2 = cute.arch.fma_packed_f32x2((f4, f5), sp, (acc[4], acc[5]))
                                        p3 = cute.arch.fma_packed_f32x2((f6, f7), sp, (acc[6], acc[7]))
                                        p4 = cute.arch.fma_packed_f32x2((f8, f9), sp, (acc[8], acc[9]))
                                        p5 = cute.arch.fma_packed_f32x2((f10, f11), sp, (acc[10], acc[11]))
                                        p6 = cute.arch.fma_packed_f32x2((f12, f13), sp, (acc[12], acc[13]))
                                        p7 = cute.arch.fma_packed_f32x2((f14, f15), sp, (acc[14], acc[15]))
                                        acc[0], acc[1] = p0[0], p0[1]
                                        acc[2], acc[3] = p1[0], p1[1]
                                        acc[4], acc[5] = p2[0], p2[1]
                                        acc[6], acc[7] = p3[0], p3[1]
                                        acc[8], acc[9] = p4[0], p4[1]
                                        acc[10], acc[11] = p5[0], p5[1]
                                        acc[12], acc[13] = p6[0], p6[1]
                                        acc[14], acc[15] = p7[0], p7[1]
                                        ci = ci + Int32(1)
                                o0 = _f32x2_to_bf16x2(acc[0], acc[1])
                                o1 = _f32x2_to_bf16x2(acc[2], acc[3])
                                o2 = _f32x2_to_bf16x2(acc[4], acc[5])
                                o3 = _f32x2_to_bf16x2(acc[6], acc[7])
                                o4 = _f32x2_to_bf16x2(acc[8], acc[9])
                                o5 = _f32x2_to_bf16x2(acc[10], acc[11])
                                o6 = _f32x2_to_bf16x2(acc[12], acc[13])
                                o7 = _f32x2_to_bf16x2(acc[14], acc[15])
                                out_base = (
                                    reduced_addr
                                    + (Int64(token_idx) * Int64(H) + Int64(base_h))
                                    * Int64(2)
                                )
                                _store128_cs(out_base, o0, o1, o2, o3)
                                _store128_cs(out_base + Int64(16), o4, o5, o6, o7)
                        else:
                            h_block = (
                                Int32(0)
                                if cutlass.const_expr(K3S_H_BLOCKS == 1)
                                else (w - (w // Int32(K3S_H_BLOCKS)) * Int32(K3S_H_BLOCKS))
                            )
                            base_h = (h_block * Int32(K3_THREADS) + tid) * Int32(8)
                            if base_h < Int32(H):
                                off_b = Int64(base_h) * Int64(2)
                                acc = cute.make_rmem_tensor((8,), cutlass.Float32)
                                for ii in cutlass.range_constexpr(8):
                                    acc[ii] = Float32(0.0)
                                ci = Int32(0)
                                while ci < n_intra:
                                    ra = s_raddr[ci]
                                    v0, v1, v2, v3 = _load128_cg(ra + off_b)
                                    f0, f1 = _bf16x2_to_f32x2(v0)
                                    f2, f3 = _bf16x2_to_f32x2(v1)
                                    f4, f5 = _bf16x2_to_f32x2(v2)
                                    f6, f7 = _bf16x2_to_f32x2(v3)
                                    p0 = cute.arch.add_packed_f32x2((f0, f1), (acc[0], acc[1]))
                                    p1 = cute.arch.add_packed_f32x2((f2, f3), (acc[2], acc[3]))
                                    p2 = cute.arch.add_packed_f32x2((f4, f5), (acc[4], acc[5]))
                                    p3 = cute.arch.add_packed_f32x2((f6, f7), (acc[6], acc[7]))
                                    acc[0], acc[1] = p0[0], p0[1]
                                    acc[2], acc[3] = p1[0], p1[1]
                                    acc[4], acc[5] = p2[0], p2[1]
                                    acc[6], acc[7] = p3[0], p3[1]
                                    ci = ci + Int32(1)
                                if cutlass.const_expr(FP8_COMBINE):
                                    off_fp8 = Int64(base_h)
                                    off_sf = Int64(H) + Int64(base_h >> Int32(5)) * Int64(FP8_SC_B)
                                    while ci < nact:
                                        ra = s_raddr[ci]
                                        v0, v1 = _load64_cg(ra + off_fp8)
                                        sc = _load_fp8_sc_cg(ra + off_sf)
                                        sp = (sc, sc)
                                        f0, f1, f2, f3 = _e4m3x4_to_f32x4(v0)
                                        f4, f5, f6, f7 = _e4m3x4_to_f32x4(v1)
                                        p0 = cute.arch.fma_packed_f32x2((f0, f1), sp, (acc[0], acc[1]))
                                        p1 = cute.arch.fma_packed_f32x2((f2, f3), sp, (acc[2], acc[3]))
                                        p2 = cute.arch.fma_packed_f32x2((f4, f5), sp, (acc[4], acc[5]))
                                        p3 = cute.arch.fma_packed_f32x2((f6, f7), sp, (acc[6], acc[7]))
                                        acc[0], acc[1] = p0[0], p0[1]
                                        acc[2], acc[3] = p1[0], p1[1]
                                        acc[4], acc[5] = p2[0], p2[1]
                                        acc[6], acc[7] = p3[0], p3[1]
                                        ci = ci + Int32(1)
                                o0 = _f32x2_to_bf16x2(acc[0], acc[1])
                                o1 = _f32x2_to_bf16x2(acc[2], acc[3])
                                o2 = _f32x2_to_bf16x2(acc[4], acc[5])
                                o3 = _f32x2_to_bf16x2(acc[6], acc[7])
                                out_base = (
                                    reduced_addr
                                    + (Int64(token_idx) * Int64(H) + Int64(base_h))
                                    * Int64(2)
                                )
                                _store128_cs(out_base, o0, o1, o2, o3)
                    cute.arch.barrier(barrier_id=0, number_of_threads=K3_THREADS)

                if cutlass.const_expr(FUSE_BUMP):
                    cute.arch.fence_acq_rel_gpu()
                    cute.arch.barrier(barrier_id=0, number_of_threads=K3_THREADS)
                    if tid == Int32(0):
                        s_work[Int32(4)] = Int32(0)
                        old_d = cute.arch.atomic_add(
                            ptr(Int32, Int64(SCATTER_DONE), 4),
                            Int32(1),
                            sem="acq_rel",
                            scope="gpu",
                        )
                        if old_d == Int32(K3_WORKERS - 1):
                            cute.arch.store(
                                ptr(Int32, Int64(SCATTER_DONE), 4),
                                Int32(0),
                                sem="relaxed",
                                scope="gpu",
                            )
                            cute.arch.store(
                                ptr(Int32, Int64(K3_WORK), 4),
                                Int32(0),
                                sem="relaxed",
                                scope="gpu",
                            )
                            cute.arch.store(
                                ptr(Int32, Int64(READY_TAIL), 4),
                                Int32(0),
                                sem="relaxed",
                                scope="gpu",
                            )
                            # Ensure all N scatter_index CTAs (including zero-count peers) retired
                            want_idx = Int32(N) * Int32(epoch)
                            id_ptr = ptr(Int32, Int64(IDX_DONE_CNT), 4)
                            id_v = cute.arch.load(id_ptr, Int32, sem="acquire", scope="gpu")
                            while id_v < want_idx:
                                id_v = cute.arch.load(id_ptr, Int32, sem="acquire", scope="gpu")
                            s_work[Int32(4)] = Int32(1)
                    cute.arch.barrier(barrier_id=0, number_of_threads=K3_THREADS)
                    if s_work[Int32(4)] != Int32(0):
                        cnt = cute.make_tensor(
                            ptr(Int32, Int64(A["k2cnt"]), 4),
                            cute.make_layout(E),
                        )
                        ee = tid
                        while ee < Int32(E):
                            cnt[ee] = Int32(0)
                            ee = ee + Int32(K3_THREADS)
                        qn = cute.make_tensor(
                            ptr(Int32, Int64(A["rlcn"]), 4),
                            cute.make_layout(WORLD),
                        )
                        ee = tid
                        while ee < Int32(WORLD):
                            qn[ee] = Int32(0)
                            ee = ee + Int32(K3_THREADS)
                        tl = cute.make_tensor(
                            ptr(Int32, Int64(TOK_LANDED), 4),
                            cute.make_layout(T),
                        )
                        ee = tid
                        while ee < Int32(T):
                            tl[ee] = Int32(0)
                            ee = ee + Int32(K3_THREADS)
                        counts_base = cute.arch.load(
                            ptr(Int64, Int64(RLC_COUNTS), 8),
                            Int64,
                            sem="relaxed",
                            scope="gpu",
                        )
                        for jj in cutlass.range_constexpr(N):
                            cc = cute.make_tensor(
                                ptr(Int32, counts_base + Int64(self.cross[jj] * T * 4), 4),
                                cute.make_layout(T),
                            )
                            ee = tid
                            while ee < Int32(T):
                                cc[ee] = Int32(0)
                                ee = ee + Int32(K3_THREADS)
                        cute.arch.barrier(barrier_id=0, number_of_threads=K3_THREADS)
                        cute.arch.fence_acq_rel_gpu()
                        if tid == Int32(0):
                            cute.arch.store(
                                ptr(Int64, Int64(EPOCH), 8),
                                epoch + Int64(1),
                                sem="release",
                                scope="gpu",
                            )
                pstamp(tid, "scatter_out")

            @cute.jit
            def scatter_k3(stream: cuda.CUstream, reduced_addr: Int64):
                if cutlass.const_expr(STREAM_RET):
                    scatter_k3_stream_kernel(reduced_addr).launch(
                        grid=[K3_WORKERS, 1, 1], block=[K3_THREADS, 1, 1], stream=stream
                    )
                else:
                    scatter_k3_kernel(reduced_addr).launch(
                        grid=[H_BLOCKS, T, 1], block=[K3_THREADS, 1, 1], stream=stream
                    )

        stream0 = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        link = f"--link-libraries={gin.link_libraries()}"
        self._bump = cute.compile(bump, stream0)
        self._sender = cute.compile(sender, stream0, Int64(0), Int64(0), options=link)
        self._sender_stage = None
        self._sender_pace = None
        if SPLIT_SENDER_PACE:
            self._sender_stage = cute.compile(sender_stage, stream0, Int64(0), Int64(0))
            self._sender_pace = cute.compile(sender_pace, stream0, options=link)
        self._forwarder = cute.compile(forwarder, stream0, options=link)
        self._scatter = cute.compile(scatter, stream0, options=link)
        to_preload = [self._bump, self._sender, self._forwarder, self._scatter]
        if SPLIT_SENDER_PACE:
            to_preload.extend((self._sender_stage, self._sender_pace))
        if FUSE_SCATTER_K3:
            self._scatter_index = cute.compile(scatter_index, stream0, options=link)
            self._scatter_k3 = cute.compile(scatter_k3, stream0, Int64(0))
            to_preload.extend((self._scatter_index, self._scatter_k3))
        nccl_session.preload_kernels(tuple(to_preload))

    # -- debugging ------------------------------------------------------------------
    def debug_snapshot(self) -> dict:
        """Read the control region on a separate non-blocking stream (works
        while a transport wait is stuck): epoch, signals, per-expert K2
        progress versus the K1 totals the forwarder waits for."""
        L = self.region
        device = self.epoch.device
        # Copy-engine transfers only: a stuck transport keeps the SMs busy, so
        # nothing here may launch a kernel.
        with torch.cuda.device(device):
            stream = torch.cuda.Stream(device=device)
            src = self.session.reserved_view(0, L.offsets["ret"])
            raw = torch.empty(src.numel(), dtype=src.dtype, pin_memory=True)
            epoch_host = torch.empty(1, dtype=torch.int64, pin_memory=True)
            with torch.cuda.stream(stream):
                raw.copy_(src, non_blocking=True)
                epoch_host.copy_(self.epoch, non_blocking=True)
            stream.synchronize()
        epoch = epoch_host
        off = L.offsets

        def i64(name, n):
            return raw[off[name]:off[name] + 8 * n].view(torch.int64).tolist()

        def i32(name, n):
            return raw[off[name]:off[name] + 4 * n].view(torch.int32).tolist()

        E = L.experts_per_rank
        cnt, tot = i32("k2cnt", E), i32("k2tot", E)
        need = [t * self.hidden_tiles * self.compute_warps for t in tot]
        return dict(
            epoch=int(epoch[0]), dsig=i64("dsig", L.world), done=i64("done", L.world),
            txd=i64("txd", L.world), txf=i64("txf", L.n_cross * L.fsplit), k2meta=i64("k2meta", 1)[0],
            k2tot=tot, k2cnt=cnt, k2cnt_needed=need,
            unfinished_experts=[e for e in range(E) if cnt[e] < need[e]],
        )

    def start_debug_watchdog(self, seconds: float) -> None:
        """Debug only (MEGAMOE_XNUMA_WATCHDOG=seconds): if the process is still
        running after ``seconds``, print a snapshot every 10 s."""
        import json
        import sys
        import threading
        import time

        def watch():
            time.sleep(seconds)
            while True:
                try:
                    snap = self.debug_snapshot()
                except Exception as exc:  # noqa: BLE001 - debugging aid
                    snap = dict(error=repr(exc))
                print(f"[xnuma watchdog rank {self.rank}] {json.dumps(snap)}", file=sys.stderr, flush=True)
                time.sleep(10)

        threading.Thread(target=watch, daemon=True).start()

    # -- orchestration ------------------------------------------------------------
    @staticmethod
    def _raw(stream):
        return cuda.CUstream(stream.cuda_stream)

    def launch_bump(self, stream: torch.cuda.Stream) -> None:
        if not self._fuse_bump:
            self._bump(self._raw(stream))

    def launch_sender(
        self,
        stream: torch.cuda.Stream,
        t0_pf: tuple[int, int] | None = None,
    ) -> None:
        pf_base, pf_bytes = t0_pf if t0_pf is not None else (0, 0)
        self._sender(self._raw(stream), Int64(pf_base), Int64(pf_bytes))

    @property
    def forwarder_ctas(self) -> int:
        return int(getattr(self, "_forwarder_ctas", self.layout.n_cross * self.layout.fsplit))

    @property
    def forwarder_ctas_per_sm(self) -> int:
        return 2 if getattr(self, "_packed_fwd", False) else 3

    @property
    def compiled_sender(self):
        return self._sender

    @property
    def has_split_sender(self) -> bool:
        return bool(getattr(self, "_has_split_sender", False) and self._sender_stage is not None and self._sender_pace is not None)

    @property
    def compiled_sender_stage(self):
        return self._sender_stage

    @property
    def compiled_sender_pace(self):
        return self._sender_pace

    def launch_sender_stage(
        self,
        stream: torch.cuda.Stream,
        t0_pf: tuple[int, int] | None = None,
    ) -> None:
        pf_base, pf_bytes = t0_pf if t0_pf is not None else (0, 0)
        self._sender_stage(self._raw(stream), Int64(pf_base), Int64(pf_bytes))

    def launch_sender_pace_and_forwarder_from(self, ready: torch.cuda.Event) -> torch.cuda.Event:
        """Run sender_pace followed immediately by forwarder on forward_stream."""
        self.forward_stream.wait_event(ready)
        self._sender_pace(self._raw(self.forward_stream))
        self._forwarder(self._raw(self.forward_stream))
        done = torch.cuda.Event()
        done.record(self.forward_stream)
        return done

    def before_compute(
        self,
        stream: torch.cuda.Stream,
        t0_pf: tuple[int, int] | None = None,
    ) -> None:
        """Epoch bump, then the sender, both in ``stream`` order *before* the
        compute graph: K1 spins until every cross source's record arrived,
        and persistent K1/K2 CTAs could otherwise occupy every SM before an
        unordered sender is scheduled (observed as a deadlock)."""
        self.launch_bump(stream)
        self.launch_sender(stream, t0_pf=t0_pf)

    def launch_forwarder_from(self, ready: torch.cuda.Event) -> torch.cuda.Event:
        """Early forwarder: fork it from ``ready`` (graph start) instead of after
        K1; the caller binds it to K2's Green Context, where it co-resides with
        the K2 workers, so cross-NUMA returns overlap K1."""
        self.forward_stream.wait_event(ready)
        self._forwarder(self._raw(self.forward_stream))
        done = torch.cuda.Event()
        done.record(self.forward_stream)
        return done

    @property
    def compiled_forwarder(self):
        return self._forwarder

    def launch_forwarder_after(self, k1_stream: torch.cuda.Stream) -> torch.cuda.Event:
        """Fork the forwarder from the K1 stream (call right after K1's launch)."""
        k1_launched = torch.cuda.Event()
        k1_launched.record(k1_stream)
        self.forward_stream.wait_event(k1_launched)
        self._forwarder(self._raw(self.forward_stream))
        done = torch.cuda.Event()
        done.record(self.forward_stream)
        return done

    @property
    def can_fuse_k3(self) -> bool:
        return bool(
            self._fuse_scatter_k3
            and self._scatter_index is not None
            and self._scatter_k3 is not None
        )

    @property
    def fused_k3_enabled(self) -> bool:
        return bool(self.can_fuse_k3 and self._fused_k3_output_ptr != 0)

    def bind_fused_k3(self, reduced_output: torch.Tensor) -> None:
        if not self.can_fuse_k3:
            raise RuntimeError("xnuma fused scatter+K3 is not compiled")
        if reduced_output.dtype != torch.bfloat16:
            raise TypeError("xnuma fused scatter+K3 expects a BF16 reduced_output")
        self._fused_k3_output_ptr = int(reduced_output.data_ptr())

    def before_k3(
        self, stream: torch.cuda.Stream, *, fused_k3_out_addr: int = 0
    ) -> None:
        """Scatter returned rows into combine_output (or zero-copy index + K3)."""
        out_addr = fused_k3_out_addr or self._fused_k3_output_ptr
        if (
            out_addr != 0
            and self._scatter_index is not None
            and self._scatter_k3 is not None
        ):
            raw = self._raw(stream)
            self._scatter_index(raw)
            if self._pdl_scatter_k3 and hasattr(
                cuda, "CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC"
            ):
                err_cap, cap_status = cuda.cuStreamIsCapturing(raw)
                if (
                    int(err_cap) == 0
                    and cap_status
                    == cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
                ):
                    err_ci, _, _, _, deps, _, n_deps = cuda.cuStreamGetCaptureInfo(raw)
                    if int(err_ci) == 0 and n_deps > 0:
                        edge = cuda.CUgraphEdgeData()
                        edge.type = (
                            cuda.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
                        )
                        edge.from_port = cuda.CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC
                        edge.to_port = 0
                        cuda.cuStreamUpdateCaptureDependencies(
                            raw,
                            deps,
                            [edge] * int(n_deps),
                            n_deps,
                            cuda.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES,
                        )
            self._scatter_k3(raw, Int64(out_addr))
        else:
            self._scatter(self._raw(stream))


__all__ = ["XnumaK1Config", "XnumaK2HeadPfConfig", "XnumaK2TileFwdConfig", "XnumaTransport"]
