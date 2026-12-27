# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Score the final request-local indices without materializing dense logits."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from .native_lowp_math import (
    e4m3x4_shift9,
    fp16_drain_finish,
    fp16_drain_pair,
    native_add,
    native_fma,
    native_fp8_pack,
    native_fp8_pack_relu,
    native_hi,
    native_lo,
    native_pack,
    native_pack_relu,
    native_sum_fp32,
)
from cutlass import testing
from ..mqa_logits_util import KernelLaunch
from ..api import DTYPES
from ..pdl import pdl_prologue
from .sparse.compile import compile_call
from .bank_local_index import bank_index, store_row_vectors
from .selection import float32, candidate_score


@dsl_user_op
def _mma(a, b, c, *, loc=None, ip=None):
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(f32,f32,f32,f32)>"),
        [v.ir_value(loc=loc, ip=ip) for v in (*a, *b, *c)],
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(
            llvm.extractvalue(
                cutlass.Float32.mlir_type,
                result,
                [i],
                loc=loc,
                ip=ip,
            )
        )
        for i in range(4)
    )


@dsl_user_op
def _mma_half(a, b, c, *, loc=None, ip=None):
    v2f16 = ir.VectorType.get([2], cutlass.Float16.mlir_type)
    ret_ty = ir.Type.parse("!llvm.struct<(vector<2xf16>, vector<2xf16>)>")
    operands = [
        *(cutlass.Uint32(v).ir_value(loc=loc, ip=ip) for v in (*a, *b)),
        *(
            llvm.bitcast(
                v2f16, cutlass.Uint32(v).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
            )
            for v in c
        ),
    ]
    result = llvm.call_intrinsic(
        ret_ty,
        "llvm.nvvm.mma.m16n8k32.row.col.f16.e4m3.e4m3.f16",
        operands,
        [],
        [],
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(
            llvm.bitcast(
                cutlass.Uint32.mlir_type,
                llvm.extractvalue(v2f16, result, [i], loc=loc, ip=ip),
                loc=loc,
                ip=ip,
            )
        )
        for i in range(2)
    )


@dsl_user_op
def _expand_fp4(word, *, loc=None, ip=None):
    value = llvm.inline_asm(
        cutlass.Int32.mlir_type,
        [word.ir_value(loc=loc, ip=ip)],
        """{ .reg .b32 ix, sign, mag;
        and.b32 ix,$1,0x7777;
        prmt.b32 mag,0x3c383000,0x4c484440,ix;
        shr.u32 sign,$1,3;
        and.b32 sign,sign,0x1111;
        prmt.b32 sign,0x00008000,0,sign;
        or.b32 $0,mag,sign; }""",
        "=r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(value)


@cute.jit
def _word(words, row, offset, fp4: cutlass.Constexpr):
    if cutlass.const_expr(fp4):
        result = _expand_fp4(words[row, offset // 8] >> ((offset % 8) * 4))
    else:
        result = words[row, offset // 4]
    return result


@cute.jit
def _scaled_dot(dot, q_scale, k_scale, block):
    q = (cutlass.Uint32(q_scale) >> (8 * block)) & 255
    k = (cutlass.Uint32(k_scale) >> (8 * block)) & 255
    exponent = cutlass.Int32(q + k) - 254
    result = cutlass.Float32(0)
    if q == 255 or k == 255:
        result = cutlass.Float32(float("nan"))
    elif exponent < -126 or exponent > 127:
        # The product can be representable even when the scale alone is not.
        bits = cutlass.Uint64(exponent + 1023) << 52
        factor = cutlass.Float64(
            llvm.bitcast(cutlass.Float64.mlir_type, bits.ir_value())
        )
        result = cutlass.Float32(cutlass.Float64(dot) * factor)
    else:
        result = dot * float32(cutlass.Uint32(exponent + 127) << 23)
    return result


@dsl_user_op
def _claim(pointer, pos, *, loc=None, ip=None):
    result = llvm.inline_asm(
        cutlass.Int32.mlir_type,
        [
            pointer.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            pos.ir_value(loc=loc, ip=ip),
        ],
        "atom.shared.cas.b32 $0,[$1],-1,$2;",
        "=r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(result)


class CandidateScores:
    """Read K2 records while the candidate arena still belongs to K3."""

    def __init__(self, k, dtype, banks, header, local, sparse, pdl):
        self.pdl = pdl
        self.k, self.dtype, self.banks = k, dtype, banks
        self.header, self.local, self.sparse = header, local, sparse

    @cute.jit
    def __call__(
        self,
        entries,
        counts,
        starts,
        ends,
        blocks,
        ids,
        scores,
        ready,
        stream: cuda.CUstream,
    ):
        self.kernel(entries, counts, starts, ends, blocks, ids, scores, ready).launch(
            grid=(ids.shape[0], 1, 1),
            block=(256, 1, 1),
            use_pdl=self.pdl,
            stream=stream,
        )

    @cute.jit
    def slot(self, key):
        bits = cutlass.Uint32(key)
        bits = (bits ^ (bits >> 16)) * cutlass.Uint32(0x7FEB352D)
        return cutlass.Int32((bits ^ (bits >> 15)) & (2 * self.k - 1))

    @cute.kernel
    def kernel(self, entries, counts, starts, ends, blocks, ids, scores, ready):
        row, tid = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
        pdl_prologue(self.pdl)
        n = counts[row]
        capacity = entries.shape[1] - self.header
        visible = (
            ends[row] if cutlass.const_expr(self.sparse) else ends[row] - starts[row]
        )
        if n >= self.k and n <= capacity and visible > self.k:
            mem = cutlass.utils.SmemAllocator()
            missing = mem.allocate_tensor(cutlass.Int32, cute.make_layout(1))
            if tid == 0:
                missing[0] = 0
            table = mem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * self.k))
            winners = mem.allocate_tensor(
                cutlass.Int32, cute.make_layout(self.k), byte_alignment=16
            )
            atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128
            )
            for col in cutlass.range(tid * 4, self.k, 256 * 4):
                base = ids.iterator + cutlass.Int64(row) * ids.stride[0] + col
                src = cute.make_tensor(base.align(16), cute.make_layout(4))
                dst = cute.make_tensor(
                    (winners.iterator + col).align(16), cute.make_layout(4)
                )
                cute.copy(atom, src, dst)
            values = mem.allocate_tensor(
                scores.element_type, cute.make_layout(self.k), byte_alignment=16
            )
            for i in cutlass.range_constexpr(self.k // 256):
                pos = i * 256 + tid
                table[pos] = -1
                table[pos + self.k] = -1
                values[pos] = scores.element_type(float("nan"))
            cute.arch.barrier()
            for i in cutlass.range_constexpr(self.k // 256):
                pos = i * 256 + tid
                slot = self.slot(winners[pos])
                while _claim(table.iterator + slot, pos) != -1:
                    slot = (slot + 1) & (2 * self.k - 1)
            cute.arch.barrier()
            workers = 256 // self.banks
            # Assign contiguous lanes to the same bank for coalesced record loads.
            bank = tid // workers
            span = capacity // self.banks
            limit = (
                n
                if cutlass.const_expr(self.header == 0)
                else min(span, cutlass.Int32(entries[cutlass.Int64(row), bank]))
            )
            for offset in cutlass.range(tid % workers, limit, workers):
                entry = entries[cutlass.Int64(row), self.header + bank * span + offset]
                packed = cutlass.const_expr(entries.element_type == cutlass.Int32)
                key = bank_index(entry, packed, bank, self.local)
                if cutlass.const_expr(self.sparse):
                    key = blocks[row, key // 8] * 8 + key % 8
                slot = self.slot(key)
                pos = table[slot]
                while pos >= 0 and winners[max(pos, 0)] != key:
                    slot = (slot + 1) & (2 * self.k - 1)
                    pos = table[slot]
                if pos >= 0:
                    value = candidate_score(entry, self.dtype, packed)
                    values[pos] = scores.element_type(
                        value if value == value else cutlass.Float32(-float("inf"))
                    )
            cute.arch.barrier()
            all_found = True
            for i in cutlass.range_constexpr(self.k // 256):
                pos = i * 256 + tid
                v = values[pos]
                all_found = all_found and v == v
            store_row_vectors(values, scores, row, tid, self.k, 256)
            if cute.arch.vote_ballot_sync(not all_found) != 0 and tid % 32 == 0:
                cute.arch.atomic_or(
                    missing.iterator.llvm_ptr,
                    cutlass.Int32(1),
                    sem="relaxed",
                    scope="cta",
                )
            cute.arch.barrier()
            if tid == 0:
                ready[row] = 1 - missing[0]
        elif tid == 0:
            ready[row] = 0


def attach_candidate_scores(engine, starts, ends, scores, ready):
    sparse = engine.candidate_k_block_ids is not None
    banks = (32 if engine._packed_consumer else 1) if sparse else engine.candidate_banks
    header = (32 if engine._packed_consumer else 0) if sparse else 8
    blocks = engine.candidate_k_block_ids if sparse else engine.output
    if sparse:
        ends = engine.candidate_valid_lens
    args = (
        engine.candidates,
        engine.counts,
        starts,
        ends,
        blocks,
        engine.output,
        scores,
        ready,
    )
    fn = compile_call(
        CandidateScores,
        args,
        scores.shape[1],
        DTYPES[engine.effective_logits_dtype],
        banks,
        header,
        getattr(engine, "bank_local_candidates", False),
        sparse,
        engine.pdl,
    )
    index = next(i for i, (name, _) in enumerate(engine.stages) if name == "K3")
    engine.stages.insert(
        index + 1,
        (
            "K3.scores",
            KernelLaunch(
                fn, testing.JitArguments(*args), scores, 4 if sparse else None
            ),
        ),
    )


class SelectedScores:
    def __init__(
        self,
        heads,
        encoding,
        mode,
        pdl,
        page_size=0,
        next_n=1,
        *,
        uniform_weight=None,
        fp16_rescale=None,
    ):
        self.pdl = pdl
        self.heads = heads
        self.mx = encoding != "fp8"
        self.fp4 = encoding == "mxfp4"
        self.page_size, self.next_n = page_size, next_n
        self.uniform_weight = uniform_weight
        self.fp16_rescale = fp16_rescale
        self.fast_relu = mode == "relu_fast"
        self.native = {
            "native_fp16": cutlass.Float16,
            "native_bf16": cutlass.BFloat16,
        }.get(mode)

    @cute.jit
    def __call__(
        self, q, k, qs, ks, w, req, prefix, ready, ids, out, stream: cuda.CUstream
    ):
        self.kernel(q, k, qs, ks, w, req, prefix, ready, ids, out).launch(
            grid=(
                min(cute.ceil_div(out.shape[0], 32), max(1, self.sms // 2)),
                4,
                1,
            ),
            block=(128, 1, 1),
            use_pdl=self.pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, q, k, qs, ks, w, req, prefix, ready, ids, out):
        pdl_prologue(self.pdl)
        bid, tile, _ = cute.arch.block_idx()
        for group in cutlass.range(
            bid, cute.ceil_div(out.shape[0], 32), cute.arch.grid_dim()[0]
        ):
            first = group * 32
            probe = first + cute.arch.lane_idx()
            missing = False
            if probe < out.shape[0]:
                missing = ready[probe] == 0
            mask = cute.arch.vote_ballot_sync(missing)
            while mask != 0:
                bit = cutlass.Int32(
                    cute.arch.popc((mask & (~mask + cutlass.Uint32(1))) - 1)
                )
                row = first + bit
                mask = mask & (mask - 1)
                for tile_id in cutlass.range(
                    tile, out.shape[1] // 64, cute.arch.grid_dim()[1]
                ):
                    self.score_tile(
                        q, k, qs, ks, w, req, prefix, ids, out, row, tile_id
                    )

    @cute.jit
    def score_tile(self, q, k, qs, ks, w, req, prefix, ids, out, row, tile):
        tid = cute.arch.thread_idx()[0]
        group, lane = (tid % 32) // 4, tid % 4
        slot = tile * 64 + (tid // 32) * 16 + group
        idx0, idx1 = ids[row, slot], ids[row, slot + 8]
        offset0, offset1 = cutlass.Int32(0), cutlass.Int32(0)
        if cutlass.const_expr(self.page_size):
            request = row // self.next_n
            key0, key1 = cutlass.Int32(0), cutlass.Int32(0)
            if idx0 >= 0:
                key0 = req[request, idx0 // self.page_size]
                offset0 = idx0 % self.page_size
            if idx1 >= 0:
                key1 = req[request, idx1 // self.page_size]
                offset1 = idx1 % self.page_size
        else:
            request = min(prefix.shape[0] - 2, max(0, req[row]))
            base = cutlass.Int64(prefix[request])
            key0 = min(k.shape[0] - 1, base + max(0, idx0))
            key1 = min(k.shape[0] - 1, base + max(0, idx1))
        # Each warp scores sixteen selected keys against eight query heads per MMA tile.
        keys = cute.make_rmem_tensor(16, cutlass.Int32)
        for block in cutlass.range_constexpr(4):
            d = block * 32 + lane * 4
            keys[4 * block] = _word(k, key0, offset0 * 128 + d, self.fp4)
            keys[4 * block + 1] = _word(k, key1, offset1 * 128 + d, self.fp4)
            keys[4 * block + 2] = _word(k, key0, offset0 * 128 + d + 16, self.fp4)
            keys[4 * block + 3] = _word(k, key1, offset1 * 128 + d + 16, self.fp4)
        sums = cute.make_rmem_tensor(4, cutlass.Float32)
        sums.fill(0)
        native = cute.make_rmem_tensor(2, cutlass.Uint32)
        native.fill(0)
        aligned_weight = None
        if cutlass.const_expr(self.fp16_rescale is not None):
            if cutlass.const_expr(self.uniform_weight is not None):
                aligned_weight = cutlass.Float32(self.uniform_weight)
            elif cutlass.const_expr(not isinstance(w, cute.Tensor)):
                aligned_weight = cutlass.Float32(w)
        for chunk in cutlass.range_constexpr((self.heads + 7) // 8):
            h = chunk * 8
            qrow = cutlass.Int64(row) * self.heads + (h + group) % self.heads
            head = (h + lane * 2) % self.heads
            if cutlass.const_expr(
                self.uniform_weight is None and isinstance(w, cute.Tensor)
            ):
                wa = cutlass.Float32(w[row, head])
                wb = cutlass.Float32(w[row, head + 1])
            elif cutlass.const_expr(self.fp16_rescale is not None):
                wa, wb = aligned_weight, aligned_weight
            else:
                wa, wb = cutlass.Float32(1), cutlass.Float32(1)
            dots = cute.make_rmem_tensor(4, cutlass.Float32)
            dots.fill(0)
            if cutlass.const_expr(self.fp16_rescale is not None):
                half_dots = cute.make_rmem_tensor(2, cutlass.Uint32)
                half_dots.fill(0)
            for block in cutlass.range_constexpr(4):
                d = block * 32 + lane * 4
                b = (_word(q, qrow, d, self.fp4), _word(q, qrow, d + 16, self.fp4))
                a = (
                    keys[4 * block],
                    keys[4 * block + 1],
                    keys[4 * block + 2],
                    keys[4 * block + 3],
                )
                if cutlass.const_expr(self.fp16_rescale is not None):
                    # Match K2's E4M3 rounding and four FP16 MMAs.
                    if cutlass.const_expr(self.fp16_rescale):
                        b = (e4m3x4_shift9(b[0]), e4m3x4_shift9(b[1]))
                    half_dots[0], half_dots[1] = _mma_half(
                        a, b, (half_dots[0], half_dots[1])
                    )
                elif cutlass.const_expr(self.mx):
                    z = cutlass.Float32(0)
                    partial = _mma(a, b, (z, z, z, z))
                    for i in cutlass.range_constexpr(4):
                        key = key0 if cutlass.const_expr(i < 2) else key1
                        dots[i] += _scaled_dot(
                            partial[i], qs[row, head + i % 2], ks[key], block
                        )
                else:
                    values = _mma(a, b, (dots[0], dots[1], dots[2], dots[3]))
                    for i in cutlass.range_constexpr(4):
                        dots[i] = values[i]
            if cutlass.const_expr(self.fp16_rescale is not None):
                for pair in cutlass.range_constexpr(2):
                    dots[2 * pair] = native_lo(cutlass.Float16, half_dots[pair])
                    dots[2 * pair + 1] = native_hi(cutlass.Float16, half_dots[pair])
            for pair in cutlass.range_constexpr(2):
                x, y = dots[pair * 2], dots[pair * 2 + 1]
                if cutlass.const_expr(self.fp16_rescale is not None):
                    if cutlass.const_expr(not self.fp16_rescale):
                        assert self.heads == 4, "unit-scale FP16 score mirror assumes H4"
                    # Match K2's four FP16 chains across the lanes.
                    native[pair] = fp16_drain_pair(
                        x, y, wa, wb, native[pair], self.fp16_rescale, self.heads
                    )
                    if cutlass.const_expr(self.heads >= 8):
                        native[pair] = fp16_drain_pair(
                            cute.arch.shuffle_sync_bfly(x, 2),
                            cute.arch.shuffle_sync_bfly(y, 2),
                            cute.arch.shuffle_sync_bfly(wa, 2),
                            cute.arch.shuffle_sync_bfly(wb, 2),
                            native[pair],
                            self.fp16_rescale,
                            self.heads,
                        )
                elif cutlass.const_expr(self.native is not None):
                    if cutlass.const_expr(self.mx):
                        xx, ww = (
                            native_pack_relu(self.native, x, y),
                            native_pack(self.native, wa, wb),
                        )
                    else:
                        xx, ww = (
                            native_fp8_pack_relu(self.native, x, y),
                            native_fp8_pack(self.native, wa, wb),
                        )
                    native[pair] = native_fma(self.native, xx, ww, native[pair])
                    if cutlass.const_expr(self.heads >= 8):
                        native[pair] = native_fma(
                            self.native,
                            cute.arch.shuffle_sync_bfly(xx, 2),
                            cute.arch.shuffle_sync_bfly(ww, 2),
                            native[pair],
                        )
                else:
                    for j in cutlass.range_constexpr(2):
                        v = dots[2 * pair + j]
                        v = v if v != v or v > 0 else cutlass.Float32(0)
                        weight = wa if cutlass.const_expr(j == 0) else wb
                        sums[2 * pair + j] += v * weight
                        if cutlass.const_expr(self.heads >= 8):
                            sums[2 * pair + j] += cute.arch.shuffle_sync_bfly(
                                v, 2
                            ) * cute.arch.shuffle_sync_bfly(weight, 2)
        for pair in cutlass.range_constexpr(2):
            if cutlass.const_expr(self.fp16_rescale is not None):
                reduced = native_add(
                    cutlass.Float16,
                    native[pair],
                    cute.arch.shuffle_sync_bfly(native[pair], 1),
                )
            elif cutlass.const_expr(self.native is not None):
                value = native_sum_fp32(
                    self.native,
                    native_add(
                        self.native,
                        native[pair],
                        cute.arch.shuffle_sync_bfly(native[pair], 1),
                    ),
                )
            else:
                a, b = sums[2 * pair], sums[2 * pair + 1]
                value = (
                    a
                    + b
                    + cute.arch.shuffle_sync_bfly(a, 1)
                    + cute.arch.shuffle_sync_bfly(b, 1)
                )
            key = key0 if cutlass.const_expr(pair == 0) else key1
            # Contiguous MX already applied its block scales in _scaled_dot.
            scale = None
            if cutlass.const_expr(self.page_size):
                offset = offset0 if cutlass.const_expr(pair == 0) else offset1
                scale = ks[key, self.page_size * 32 + offset]
            elif cutlass.const_expr(not self.mx):
                scale = ks[key]
            if cutlass.const_expr(self.fp16_rescale is not None):
                # Match K2's half tree, then scale or restore the sign.
                value = fp16_drain_finish(
                    reduced, scale, aligned_weight, self.fp16_rescale
                )
            else:
                if cutlass.const_expr(
                    self.uniform_weight is not None or not isinstance(w, cute.Tensor)
                ):
                    weight = cutlass.Float32(
                        self.uniform_weight
                        if cutlass.const_expr(self.uniform_weight is not None)
                        else w
                    )
                    # Recompute uses ordinary ReLU. Reproduce K2's rounded
                    # coefficient, including its fast-mode factor of two.
                    if cutlass.const_expr(self.fast_relu):
                        value += value
                        weight *= 0.5
                    scale = weight if cutlass.const_expr(scale is None) else scale * weight
                if cutlass.const_expr(scale is not None):
                    value *= scale
            if lane == 0:
                idx = idx0 if cutlass.const_expr(pair == 0) else idx1
                if idx < 0 or value != value:
                    value = cutlass.Float32(-float("inf"))
                out[row, slot + pair * 8] = out.element_type(value)


def _score_weights(weights, placeholder):
    return (placeholder, 1.0) if weights is None else (weights, None)


def bind_paged_scores(operands, ready, ids, scores, sms, math_mode):
    """Bind FP8 score recomputation to the decode page table and output."""
    inputs = operands.inputs
    q, weights, pages = inputs.q, inputs.weights, inputs.pages
    page_size = pages.shape[1]
    pool = pages.reshape(pages.shape[0], -1)
    if isinstance(weights, torch.Tensor):
        weights = operands.view(weights, weights.reshape(-1, q.shape[-2]))
    w_arg, uniform_weight = _score_weights(weights, ids)
    args = (
        operands.view(q, q.view(torch.int32).reshape(-1, 32)),
        operands.view(pages, pool.view(torch.int32)),
        ids,
        operands.view(pages, pool.view(torch.float32)),
        w_arg,
        inputs.block_table,
        ids,
        ready,
        ids,
        scores,
    )
    return compile_call(
        SelectedScores,
        args,
        q.shape[-2],
        "fp8",
        math_mode,
        False,
        sms=sms,
        page_size=page_size,
        next_n=q.shape[1],
        uniform_weight=uniform_weight,
    ), args


def bind_scores(
    state,
    keys,
    scale,
    q_scale,
    indices,
    scores,
    encoding,
    mode,
    ready,
    pdl,
    *,
    uniform_weight=None,
    fp16_rescale=None,
):
    q = state.q.view(torch.int32).flatten(0, 1)
    w_arg, static_uniform_weight = _score_weights(
        state.weights if uniform_weight is None else uniform_weight, indices
    )
    args = (
        q,
        keys.view(torch.int32),
        q_scale if q_scale is not None else indices,
        scale.view(torch.int32).flatten() if q_scale is not None else scale,
        w_arg,
        state.row_requests,
        state.physical_kv_indptr,
        ready,
    )
    return compile_call(
        SelectedScores,
        (*args, indices, scores),
        state.capacity.num_heads,
        encoding,
        mode,
        pdl,
        uniform_weight=static_uniform_weight,
        sms=torch.cuda.get_device_properties(keys.device).multi_processor_count,
        **({"fp16_rescale": fp16_rescale} if fp16_rescale is not None else {}),
    ), args
