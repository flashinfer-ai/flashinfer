# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Caller-built work table (float8_e4m3fn state only; optional): the request order and, in the record form,
every per-request metadata word the kernels would otherwise gather and derive, built ONCE PER STEP by the caller (like
TRT-LLM's mamba-2 replay_work_items) and shared by every GDN layer of the step (all layers have the same metadata).

Forms (the kernels tell them apart by the table's shape; both int32, contiguous, on the op's device):

  "perm"  int32 [B]: work_table[rank] = request, a flush-first permutation. The fused / separate GDP copy it into
          their path-order table instead of building it (W0's pre-barrier build). The per-T caps of the in-kernel
          build do not apply; only the table's capacity does: the separate GDP holds 4096 requests at T1..T4 and
          2048 at T5..T8, the fused kernel 4096 (where it takes a table, see Use below). ABOVE ITS
          CAPACITY A GDP RUNS WITHOUT AN ORDER: the table is not read, nothing is raised or logged, the bytes are
          identical (any order gives the same bytes) and the time is that of no table (separate T8 H8 B2112 perm vs
          no table +0.04 %). The conv ignores it.
  "rec"   int32 [8, B] records in claim (rank) order, word-major (WT_* words):
            0 WT_REQUEST  the request (row of x / out / the workspace)
            1 WT_SLOT     state_indices[request] (K / U / g ring and checkpoint pool slot; padding <= null_block_id)
            2 WT_LENS     hist_len | valid_len << 16
            3 WT_ORIGIN   the GDP's history origin: banked S * ring_bank, canonical base mod R
            4 WT_LINE     conv_state_indices[request]
            5 WT_ROW0     the conv-state row of x_0: ((base + hist_len) mod R_c + 3) mod R_c
            6 WT_WSLOT    the K-ring slot of window token 0: banked flush ? S (bank ^ 1) : S bank + hist_len,
                          canonical (base + hist_len) mod R
            7 (zero)
          Per claimed item the GDPs load words 0..3 (separate) or 0..5 (fused), one 4-B global load each, indexed by the
          rank, instead of the order-table LDS + 4..6 gathers + ring arithmetic; the conv CTAs (item = rank * H +
          head) load words 0..6 instead of 5..6 gathers + modulo arithmetic (and process the requests in rank order).
          Word-major keeps 32 ranks per 128-B line, as the metadata arrays.
  "rec_aos"  int32 [B, 8], B != 8: the same records record-major (32 B per rank: one 16-B global load of words 0..3
          per claim in the separate GDP, two in the fused kernel and the conv). faster than "rec" for the separate pair
          at H8 large B (the conv), slower in the fused kernel and the separate pair at H80 (measured; the caller /
          dispatch picks). At B == 8 the two shapes coincide: the table is then "rec" (build_work_table writes the
          word-major form for B == 8 whatever it is asked).

The order (build_work_table(order=)): "two_ended" (default; the in-kernel rolled build's): flush requests
(hist_len >= flush_min) take ranks 0, 1, .. and the others B - 1, B - 2, .., each in request order; "stable": flush
requests first, then the others, each in request order (the fused kernel's T8 lane build up to 1280 requests);
"request": rank = request (no reordering: the kernels' order-off form, e.g. above their order caps). Any bijection
gives the same bytes (items are independent); only the grouping of the flush / non-flush paths matters for speed.

Use: gdp_conv_replay passes the table to the separate pair at every T and B, and to the fused kernel only
where dispatch.FP8_FUSED_WORK_TABLE has a row (B200, T1..T5 at B * H <= 40960, T7 <= 57920,
T6 / T8 at every item count, the measured wins); elsewhere the fused
kernel runs as without a table (the op still checks it).

Contract: the table must describe exactly this call's metadata (hist_len, valid_len, state_indices,
conv_state_indices, base, ring_bank, and the geometry T / R / R_c / ring layout / flush_min). The kernels do not check
it. build_work_table writes it with one single-CTA kernel launch; work_table_reference is the torch reference.

WT_LENS packs hist_len into 16 bits: a record form needs 0 <= hist_len < 65536 on every active request
(state_indices > null_block_id; padding rows' hist_len is masked and never read). The op's contract
(hist_len <= min(16, R - T)) implies it. Host checks, no device sync by default: both functions reject
ring_slots > 65536 (hist_len < R then fits 16 bits); build_work_table(check_lens=True) also reads the active hist_len
values (one device sync; refused during CUDA-graph capture); work_table_reference checks the values unless the stream
is capturing."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from .ops import gstore

WT_WORDS = 8
ORDERS = ("two_ended", "stable", "request")
REC_FORMS = ("rec", "rec_aos")


def rec_form(form, batch_size):
    """The record form actually built for `form` at this B (rec_aos is rec at B == 8: the shapes coincide)."""
    return "rec" if form == "rec_aos" and batch_size == WT_WORDS else form


def rec_shape(batch_size, form="rec"):
    return (batch_size, WT_WORDS) if rec_form(form, batch_size) == "rec_aos" else (WT_WORDS, batch_size)
WT_REQUEST, WT_SLOT, WT_LENS, WT_ORIGIN, WT_LINE, WT_ROW0, WT_WSLOT = range(7)
FORMS = ("perm", "rec", "rec_aos")
WT_HIST_LEN_LIMIT = 1 << 16     # WT_LENS: hist_len in bits 0..15, valid_len in bits 16..31


def check_record_lens(hist_len, state_indices, ring_slots, *, values=False, null_block_id=-1):
    """Host check of the record's 16-bit hist_len field (open issue 4). ValueError when ring_slots >
    WT_HIST_LEN_LIMIT (hist_len < R must fit 16 bits) or, with values=True, when an active request (state_indices >
    null_block_id, the op's padding rule) has hist_len outside 0..65535 (one device sync; refused while the current
    stream is capturing a CUDA graph)."""
    if int(ring_slots) > WT_HIST_LEN_LIMIT:
        raise ValueError(f"work_table: ring_slots {int(ring_slots)} > {WT_HIST_LEN_LIMIT} (WT_LENS holds hist_len in "
                         "16 bits)")
    if values:
        if hist_len.is_cuda and torch.cuda.is_current_stream_capturing():
            raise ValueError("work_table: check_lens=True needs a device sync (not allowed during graph capture)")
        active = state_indices > int(null_block_id)
        bad = active & ((hist_len < 0) | (hist_len >= WT_HIST_LEN_LIMIT))
        if bool(bad.any()):
            raise ValueError(f"work_table: an active request's hist_len is outside 0..{WT_HIST_LEN_LIMIT - 1} "
                             "(WT_LENS holds it in 16 bits)")


def work_table_form(work_table, batch_size, device, fp8):
    """None, "perm" or "rec" from the table's shape (ValueError on a malformed table)."""
    if work_table is None:
        return None
    if not fp8:
        raise ValueError("work_table: float8_e4m3fn state only")
    if not isinstance(work_table, torch.Tensor) or work_table.dtype != torch.int32 \
            or not work_table.is_contiguous() or work_table.device != device or work_table.data_ptr() % 16:
        raise ValueError("work_table: a contiguous 16-B aligned int32 tensor on the op's device")
    if tuple(work_table.shape) == (batch_size,):
        return "perm"
    if tuple(work_table.shape) == (WT_WORDS, batch_size):
        return "rec"
    if tuple(work_table.shape) == (batch_size, WT_WORDS):
        return "rec_aos"
    raise ValueError(f"work_table: int32 [B] (perm), [8, B] (rec) or [B, 8] (rec_aos), B = {batch_size}")


def _ranks(hist_len, flush_min, order="two_ended"):
    B = hist_len.numel()
    flush = hist_len >= flush_min
    f_rank = torch.cumsum(flush.to(torch.int32), 0) - 1
    n_rank = torch.cumsum((~flush).to(torch.int32), 0) - 1
    if order == "stable":
        return torch.where(flush, f_rank, int(flush.sum()) + n_rank).to(torch.int64)
    if order == "request":
        return torch.arange(B, dtype=torch.int64, device=hist_len.device)
    return torch.where(flush, f_rank, B - 1 - n_rank).to(torch.int64)


def work_table_reference(hist_len, valid_len, state_indices, conv_state_indices, base, ring_bank=None, *, ring_slots,
                         conv_rows, ring_layout="banked", flush_min=9, form="rec", order="two_ended",
                         null_block_id=-1):
    """The work table in torch (reference; several small launches, about 70 us of kernel time). Same words as
    build_work_table."""
    if form not in FORMS or order not in ORDERS:
        raise ValueError(f"form: one of {FORMS}; order: one of {ORDERS}")
    B = hist_len.numel()
    dev = hist_len.device
    rank = _ranks(hist_len, flush_min, order)
    request = torch.arange(B, dtype=torch.int32, device=dev)
    if form == "perm":
        table = torch.empty(B, dtype=torch.int32, device=dev)
        table[rank] = request
        return table
    check_record_lens(hist_len, state_indices, ring_slots,
                      values=not (hist_len.is_cuda and torch.cuda.is_current_stream_capturing()),
                      null_block_id=null_block_id)
    R, R_c = int(ring_slots), int(conv_rows)
    pos = (base + hist_len).to(torch.int64)
    words = torch.zeros(B, WT_WORDS, dtype=torch.int32, device=dev)
    words[:, WT_REQUEST] = request
    words[:, WT_SLOT] = state_indices
    words[:, WT_LENS] = (hist_len & 0xFFFF) | (valid_len << 16)
    if ring_layout == "banked":
        S = R // 2
        flush = hist_len >= flush_min
        words[:, WT_ORIGIN] = S * ring_bank
        words[:, WT_WSLOT] = torch.where(flush, (ring_bank ^ 1) * S, ring_bank * S + hist_len)
    else:
        words[:, WT_ORIGIN] = (base.to(torch.int64) % R).to(torch.int32)
        words[:, WT_WSLOT] = (pos % R).to(torch.int32)
    words[:, WT_LINE] = conv_state_indices
    words[:, WT_ROW0] = ((pos % R_c + 3) % R_c).to(torch.int32)
    table = torch.empty_like(words)
    table[rank] = words
    return table if rec_form(form, B) == "rec_aos" else table.t().contiguous()


# ------------------------------------------------------------------------------------------- single-CTA builder kernel
_BUILDERS = {}
BUILDER_THREADS = 1024


@dsl_user_op
def _fence_gpu(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "fence.acq_rel.gpu;", "~{memory}", has_side_effects=True, is_align_stack=False,
                    loc=loc, ip=ip)


def _sel(p, a, b):
    return Int32(cutlass.select_(p, Int32(a), Int32(b)))


class WorkTableBuild:
    """One CTA of 1024 threads: chunk c holds requests 1024 c + t (request order); per chunk one ballot per warp,
    a 32-warp shuffle scan of the flush counts (SMEM, two barriers) and the two-ended ranks; each thread stores
    its request's 32-B record (two STG.128) or its permutation entry. pdl: launch_dependents after every store
    (fence.acq_rel.gpu + barrier: a dependent may read the table before its own griddepcontrol.wait), then
    griddepcontrol.wait (this grid completes after its predecessor: the chain stays transitive)."""

    def __init__(self, batch, ring_slots, conv_rows, banked, form, pdl, order="two_ended"):
        self.B, self.R, self.R_c = int(batch), int(ring_slots), int(conv_rows)
        self.banked, self.form, self.pdl, self.order = bool(banked), form, bool(pdl), order

    @cute.jit
    def __call__(self, hist_len: cute.Tensor, valid_len: cute.Tensor, state_indices: cute.Tensor,
                 conv_state_indices: cute.Tensor, base: cute.Tensor, bank: cute.Tensor, table: cute.Tensor,
                 flush_min: Int32, stream):
        self.kernel(hist_len, valid_len, state_indices, conv_state_indices, base, bank, table, flush_min).launch(
            grid=(1, 1, 1), block=(BUILDER_THREADS, 1, 1), stream=stream, use_pdl=self.pdl)

    @cute.kernel
    def kernel(self, hist_len: cute.Tensor, valid_len: cute.Tensor, state_indices: cute.Tensor,
               conv_state_indices: cute.Tensor, base: cute.Tensor, bank: cute.Tensor, table: cute.Tensor,
               flush_min: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        B, R, R_c = self.B, self.R, self.R_c
        S = R // 2
        smem = utils.SmemAllocator()
        counts = smem.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)
        below = cute.arch.lanemask_lt()
        f_total = Int32(0)
        n_total = Int32(0)
        chunks = -(-B // BUILDER_THREADS)
        flushes = Int32(0)
        if cutlass.const_expr(self.order == "stable"):
            # stable order: the flush total first (non-flush ranks start at it).
            total = smem.allocate_tensor(Int32, cute.make_layout((1,)), byte_alignment=16)
            if tidx == 0:
                total[0] = Int32(0)
            cute.arch.barrier()
            mine = Int32(0)
            for c in cutlass.range(chunks, unroll=1):
                r = c * BUILDER_THREADS + tidx
                hl = Int32(hist_len[_sel(r < B, r, B - 1)])
                mine = mine + _sel((r < B) & (hl >= flush_min), 1, 0)
            for d in (16, 8, 4, 2, 1):
                mine = mine + cute.arch.shuffle_sync_bfly(mine, d)
            if lane == 0:
                cute.arch.atomic_add(total.iterator, mine)
            cute.arch.barrier()
            flushes = total[0]
        for c in cutlass.range(chunks, unroll=1):
            r = c * BUILDER_THREADS + tidx
            live = r < B
            rr = _sel(live, r, B - 1)
            hl = Int32(hist_len[rr])
            f = live & (hl >= flush_min)
            ballot = Uint32(cute.arch.vote_ballot_sync(f))
            if lane == 0:
                counts[warp] = Int32(cute.arch.popc(ballot))
            cute.arch.barrier()
            cnt = counts[lane]
            incl = cnt
            for d in (1, 2, 4, 8, 16):
                up = cute.arch.shuffle_sync(incl, _sel(lane >= d, lane - d, lane))
                incl = incl + _sel(lane >= d, up, 0)
            warp_f_before = cute.arch.shuffle_sync(incl - cnt, warp)
            chunk_f = cute.arch.shuffle_sync(incl, 31)
            fb = Int32(cute.arch.popc(ballot & below))
            f_before = warp_f_before + fb                       # flushes before r in this chunk
            n_before = warp * 32 + lane - f_before               # non-flush requests before r in this chunk
            if cutlass.const_expr(self.order == "request"):
                rank = r
            elif cutlass.const_expr(self.order == "stable"):
                rank = _sel(f, f_total + f_before, flushes + n_total + n_before)
            else:
                rank = _sel(f, f_total + f_before, Int32(B - 1) - (n_total + n_before))
            if live:
                if cutlass.const_expr(self.form == "perm"):
                    table[rank] = r
                else:
                    vl = Int32(valid_len[r])
                    b = Int32(base[r])
                    pos = Uint32(b + hl)
                    row0 = Int32(pos % Uint32(R_c)) + 3
                    row0 = _sel(row0 >= R_c, row0 - R_c, row0)
                    if cutlass.const_expr(self.banked):
                        k = Int32(bank[r])
                        origin = k * S
                        wslot = _sel(hl >= flush_min, (k ^ 1) * S, k * S + hl)
                    else:
                        origin = Int32(Uint32(b) % Uint32(R))
                        wslot = Int32(pos % Uint32(R))
                    words = [Uint32(r), Uint32(Int32(state_indices[r])), Uint32((hl & Int32(0xFFFF)) | (vl << 16)),
                             Uint32(origin), Uint32(Int32(conv_state_indices[r])), Uint32(row0), Uint32(wslot),
                             Uint32(0)]
                    if cutlass.const_expr(self.form == "rec_aos"):
                        address = table.iterator.toint() + Int64(rank) * 32
                        gstore(address, words[:4])
                        gstore(address + 16, words[4:])
                    else:
                        for w in cutlass.range_constexpr(WT_WORDS):
                            table[w, rank] = Int32(words[w])
            n_chunk = _sel(B - c * BUILDER_THREADS < BUILDER_THREADS, B - c * BUILDER_THREADS, BUILDER_THREADS)
            f_total = f_total + chunk_f
            n_total = n_total + n_chunk - chunk_f
            cute.arch.barrier()
        if cutlass.const_expr(self.pdl):
            _fence_gpu()
            cute.arch.barrier()
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()



def build_work_table(hist_len, valid_len, state_indices, conv_state_indices, base, ring_bank=None, *, ring_slots,
                     conv_rows, ring_layout="banked", flush_min=9, form="rec", out=None, pdl=False,
                     order="two_ended", check_lens=False, null_block_id=-1):
    """The work table (module docstring) from one single-CTA kernel launch on the current stream (compiled on first use
    per (B, R, R_c, layout, form, pdl, order)). out: an int32 [B] (perm) / rec_shape(B) (rec) tensor to write (else
    allocated). pdl=True launches
    it as a PDL dependent of the preceding kernel (inside a graph between in_proj and the op: a per-launch
    "prep-once" form; the op's kernels may then read the table before their PDL wait). Record forms: ring_slots must be
    <= 65536 (16-bit hist_len field); check_lens=True also checks every active hist_len < 65536 on the host (one device
    sync, not during graph capture; check_record_lens; null_block_id: the op's padding rule, only for that check)."""
    from .host import compile_arch, compile_ffi, env_stream, ffi_views
    if form not in FORMS or order not in ORDERS:
        raise ValueError(f"form: one of {FORMS}; order: one of {ORDERS}")
    B = hist_len.numel()
    banked = ring_layout == "banked"
    if form != "perm":
        check_record_lens(hist_len, state_indices, ring_slots, values=check_lens, null_block_id=null_block_id)
    if out is None:
        out = torch.empty((B,) if form == "perm" else rec_shape(B, form), dtype=torch.int32, device=hist_len.device)
    form = rec_form(form, B)
    bank = ring_bank if banked else base
    tensors = (hist_len, valid_len, state_indices, conv_state_indices, base, bank, out)
    key = (B, int(ring_slots), int(conv_rows), banked, form, bool(pdl), order,
           torch.cuda.get_device_capability(out.device))
    if key not in _BUILDERS:
        kernel = WorkTableBuild(B, ring_slots, conv_rows, banked, form, pdl, order)
        _BUILDERS[key] = compile_ffi(kernel, compile_arch(key[-1]), *ffi_views(tensors), Int32(flush_min), env_stream(),
                                     cache_key=("work_table", key))
    _BUILDERS[key](*tensors, int(flush_min))
    return out
