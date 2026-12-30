# SPDX-License-Identifier: Apache-2.0
"""Native SM120 Q64/K64 GQA with blocked Q/K lengths and compact KV storage."""

import inspect
import math
from functools import cache

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr
import torch
from cutlass import Constexpr, Float32, Int32, Int64
from torch.nn.functional import pad

from flashinfer.cute_dsl.attention.deco_attention.constants import (
    HEAD_DIM,
    QK_ROW_BYTES,
    QK_SCALE_ATOMS,
)
from flashinfer.cute_dsl.attention.deco_attention.inputs import hadamard, sample_rows
from flashinfer.cute_dsl.attention.deco_attention.runtime import (
    current_stream,
    gmem_ptr,
    not_under_capture,
    num_sms,
)

from ._gqa_prep.encode import encode_kernel
from ._gqa_prep.gqa_basis import GQANativeBasis
from ._gqa_prep.qk_pass import qk_kernel
from ._gqa_prep.v_pass import scan_blocked_v, v_kernel
from .cake.support import gqa_unsupported_reason, use_cake
from .prep.basis_stacked import EIG_THREADS
from .prep.encode import ENCODE_THREADS, TILE_CHUNKS
from .prep.layout import K_BYTES, MIN_SCORE_LOG2, V_PAYLOAD_BYTES
from .prep.qk_pass import QK_THREADS, TILE_SCALES, make_input_map
from .prep.v_pass import V_THREADS


@cute.jit
def _pack(
    q: Int64,
    k: Int64,
    v: Int64,
    rotation: Int64,
    basis: Int64,
    q4: Int64,
    k4: Int64,
    q_sf: Int64,
    score: Int64,
    v8: Int64,
    v_scale: Int64,
    flags: Int64,
    prov: Int64,
    maxima: Int64,
    v_maxima: Int64,
    q_sizes: cute.Pointer,
    kv_sizes: cute.Pointer,
    batch: Int32,
    sq: Int32,
    sk: Int32,
    hq: Int32,
    hkv: Int32,
    q_ctas: Int32,
    k_ctas: Int32,
    v_ctas: Int32,
    enc_ctas: Int32,
    stream: cuda.CUstream,
    skip_v_mean_compensation: Constexpr,
):
    tq, tk = sq // 128, sk // 128
    group = hq // hkv
    qmap = make_input_map(q, batch, sq, hq, 256 * hq, 256)
    kmap = make_input_map(k, batch, sk, hkv, 256 * hkv, 256)
    scan_blocked_v(
        v,
        v_maxima,
        batch,
        sk,
        hkv,
        256 * hkv,
        256,
        v_ctas,
        kv_sizes,
        skip_v_mean_compensation,
    ).launch(
        grid=(v_ctas, 1, 1),
        block=(EIG_THREADS, 1, 1),
        stream=stream,
    )
    v_kernel(
        v,
        v_maxima,
        v8,
        v8,
        v_scale,
        flags,
        sk,
        hkv,
        256 * hkv,
        256,
        tk,
        v_ctas,
        batch * hkv * tk,
        v_ctas,
        None,
        kv_sizes,
        skip_v_mean_compensation,
    ).launch(
        grid=(v_ctas, 1, 1),
        block=(V_THREADS, 1, 1),
        stream=stream,
    )
    qk_kernel(
        qmap,
        kmap,
        rotation,
        basis,
        q4,
        k4,
        prov,
        maxima,
        batch,
        sq,
        hq,
        tq,
        q_ctas,
        None,
        compact_k64=True,
        single_side=0,
        gqa=(hkv, group, q_sizes),
    ).launch(
        grid=(q_ctas, 1, 1),
        block=(QK_THREADS, 1, 1),
        stream=stream,
    )
    q_prov_bytes = Int64(batch * hq * tq) * (2 * TILE_SCALES)
    q_max_bytes = Int64(q_ctas) * 12
    qk_kernel(
        qmap,
        kmap,
        rotation,
        basis,
        q4,
        k4,
        prov + q_prov_bytes,
        maxima + q_max_bytes,
        batch,
        sk,
        hkv,
        tk,
        k_ctas,
        None,
        compact_k64=True,
        single_side=1,
        gqa=(hkv, group, kv_sizes),
    ).launch(
        grid=(k_ctas, 1, 1),
        block=(QK_THREADS, 1, 1),
        stream=stream,
    )
    shape = (
        q_ctas,
        k_ctas,
        batch * hq * tq * TILE_CHUNKS,
        batch * hkv * tk * TILE_CHUNKS,
    )
    encode_kernel(
        prov,
        maxima,
        q_sf,
        k4,
        score,
        batch,
        hq,
        tq,
        q_ctas + k_ctas,
        Int32(MIN_SCORE_LOG2),
        enc_ctas,
        compact_k64=True,
        gqa=shape,
    ).launch(
        grid=(enc_ctas, 1, 1),
        block=(ENCODE_THREADS, 1, 1),
        stream=stream,
    )


@cache
def _compile_pack(device, skip_v_mean_compensation=False):
    not_under_capture(torch.device("cuda", device), "GQA quantization kernel")
    args = []
    for parameter in inspect.signature(_pack).parameters.values():
        annotation = parameter.annotation
        if annotation in (Int32, Int64):
            args.append(annotation(1))
        elif annotation is cute.Pointer:
            args.append(make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4))
        elif annotation is Constexpr:
            args.append(skip_v_mean_compensation)
        else:
            args.append(cute.runtime.make_fake_stream())
    return cute.compile(_pack, *args)


def _block_sizes(x, sizes, valid_tokens=None):
    batch, seq, _, _ = x.shape
    blocks = (seq + 63) // 64
    padded_blocks = (seq + 127) // 128 * 2
    if valid_tokens is not None:
        offsets = torch.arange(0, seq, 64, device=x.device, dtype=torch.int32)
        sizes = (valid_tokens - offsets).clamp_(0, 64).expand(batch, -1)
    elif sizes is None:
        sizes = torch.full((batch, blocks), 64, dtype=torch.int32, device=x.device)
        if seq % 64:
            sizes[:, -1] = seq % 64
    else:
        if sizes.ndim == 1:
            sizes = sizes.unsqueeze(0).expand(batch, -1)
        if (
            sizes.shape != (batch, blocks)
            or sizes.dtype != torch.int32
            or sizes.device != x.device
        ):
            raise ValueError("block sizes must be device int32 [K64] or [B, K64]")
    sizes = sizes.contiguous()
    if padded_blocks != blocks:
        sizes = pad(sizes, (0, padded_blocks - blocks))
    return sizes


def _pad_input(x):
    seq = x.shape[1]
    padded = (seq + 127) // 128 * 128
    if padded != seq:
        x = pad(x, (0, 0, 0, 0, 0, padded - seq))
    x = x.contiguous()
    # A contiguous view can still have a storage offset that TMA cannot use.
    if x.data_ptr() % 16:
        x = x.clone()
    return x


def _sampling_lengths(q_sizes, kv_sizes, sq, sk, validate_q, validate_kv):
    specs = ((q_sizes, sq, validate_q), (kv_sizes, sk, validate_kv))
    supplied = [sizes.flatten() for sizes, _, validate in specs if validate]
    if not supplied:
        return [[sq] * q_sizes.shape[0], [sk] * kv_sizes.shape[0]]

    packed = supplied[0] if len(supplied) == 1 else torch.cat(supplied)
    # Basis sampling already needs CPU-visible lengths. Read both sides
    # together and check the compact block metadata without GPU reductions.
    host_sizes = packed.cpu()
    lengths = []
    offset = 0
    for sizes, sequence_length, validate in specs:
        if not validate:
            lengths.append([sequence_length] * sizes.shape[0])
            continue

        numel = sizes.numel()
        blocks = host_sizes[offset : offset + numel].view_as(sizes)
        offset += numel
        low, high = torch.aminmax(blocks)
        if int(low) < 0 or int(high) > 64:
            raise ValueError("block sizes must be within [0, physical block length]")
        tail = sequence_length % 64
        if tail and (blocks[:, sequence_length // 64] > tail).any():
            raise ValueError("block sizes must be within [0, physical block length]")
        lengths.append(blocks.sum(-1, dtype=torch.int32).tolist())
    return lengths


def _sample_valid(sizes, lengths):
    """Map sampled dense row numbers back to the valid prefixes of blocked rows."""
    endpoints = sizes.cumsum(-1, dtype=torch.int32)
    rows = []
    for counts, ends, length in zip(
        sizes.unbind(), endpoints.unbind(), lengths, strict=True
    ):
        if length == 0:
            rows.append(torch.empty(0, dtype=torch.long, device=sizes.device))
            continue
        sample = sample_rows(length, sizes.device).to(torch.int32)
        tile = torch.searchsorted(ends, sample, right=True)
        rows.append((tile * 64 + sample - (ends[tile] - counts[tile])).long())
    return rows


def _normalized_gram(rows, d):
    if rows.shape[-2] == 0:
        return rows.new_zeros((*rows.shape[:-2], d, d))
    gram = rows.transpose(-1, -2) @ rows
    trace = gram.diagonal(dim1=-2, dim2=-1).sum(-1)
    divisor = torch.where(trace > 0, trace, torch.ones_like(trace))
    return gram / divisor[..., None, None]


class GQABlockPlan:
    """Snapshot of valid block prefixes and basis sampling rows on one device."""

    def __init__(self, q, k, q_block_sizes, kv_block_sizes):
        self.device = q.device
        self.q_shape = q.shape
        self.k_shape = k.shape
        with torch.cuda.device(q.device):
            not_under_capture(q.device, "GQA block-length plan")
            self.q_sizes = _block_sizes(q, q_block_sizes).clone()
            self.kv_sizes = _block_sizes(k, kv_block_sizes).clone()
            lengths = _sampling_lengths(
                self.q_sizes,
                self.kv_sizes,
                q.shape[1],
                k.shape[1],
                q_block_sizes is not None,
                kv_block_sizes is not None,
            )
            self.q_rows = _sample_valid(self.q_sizes, lengths[0])
            self.k_rows = _sample_valid(self.kv_sizes, lengths[1])
            self.ready = torch.cuda.current_stream(q.device).record_event()

    def metadata(self, q, k):
        if (
            q.device != self.device
            or k.device != self.device
            or q.shape != self.q_shape
            or k.shape != self.k_shape
        ):
            raise ValueError("GQA block plan must match Q and K shapes and device")
        # Eager warm-up orders any plan creation done on another stream.
        if not torch.cuda.is_current_stream_capturing():
            torch.cuda.current_stream(q.device).wait_event(self.ready)
        return self.q_sizes, self.kv_sizes, self.q_rows, self.k_rows


class GQAPrep:
    """Compact native GQA workspace. Block lengths count valid prefix rows in each K64.

    Native basis is opt-in. It uses the same normalized Gram matrices and the
    native rank-32 solver, so its quantized output can differ from torch.linalg.eigh.
    """

    def __init__(
        self,
        q,
        k,
        v,
        *,
        q_block_sizes=None,
        kv_block_sizes=None,
        valid_tokens=None,
        gqa_block_plan=None,
        native_basis=False,
        skip_v_mean_compensation=False,
    ):
        if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
            raise ValueError("expected Q [B,Sq,Hq,128] and K/V [B,Sk,Hkv,128]")
        b, sq, hq, d = q.shape
        bk, sk, hkv, dk = k.shape
        if (
            b != bk
            or d != HEAD_DIM
            or dk != d
            or not min(b, sq, sk, hq, hkv)
            or hq % hkv
        ):
            raise ValueError(
                "positive lengths, D=128 and Hq divisible by Hkv are required"
            )
        if not q.is_cuda or any(
            x.device != q.device or x.dtype != torch.bfloat16 for x in (q, k, v)
        ):
            raise ValueError("Q/K/V must be BF16 tensors on the same CUDA device")

        self.sq, self.sk = sq, sk
        self.skip_v_mean_compensation = skip_v_mean_compensation
        if gqa_block_plan is None:
            self.q_sizes = _block_sizes(q, q_block_sizes, valid_tokens)
            self.kv_sizes = _block_sizes(k, kv_block_sizes, valid_tokens)
            if valid_tokens is None:
                q_lengths, kv_lengths = _sampling_lengths(
                    self.q_sizes,
                    self.kv_sizes,
                    sq,
                    sk,
                    q_block_sizes is not None,
                    kv_block_sizes is not None,
                )
            else:
                q_lengths = kv_lengths = [valid_tokens] * b
            self.q_rows = _sample_valid(self.q_sizes, q_lengths)
            self.k_rows = _sample_valid(self.kv_sizes, kv_lengths)
        else:
            self.q_sizes, self.kv_sizes, self.q_rows, self.k_rows = (
                gqa_block_plan.metadata(q, k)
            )

        q, k, v = _pad_input(q), _pad_input(k), _pad_input(v)
        spk = k.shape[1]
        self.q, self.k, self.v = q, k, v
        self._native_basis = GQANativeBasis(b, hkv, q.device) if native_basis else None

        sqp = q.shape[1]
        tq, tk = sqp // 128, spk // 128
        sms = num_sms(q.device)
        self.q_ctas = b * hq * min(sqp // 64, max(1, 2 * sms // (b * hq)))
        self.k_ctas = b * hkv * min(spk // 64, max(1, 2 * sms // (b * hkv)))
        self.v_ctas = min(b * hkv * tk, sms)
        self.enc_ctas = min(
            2 * sms, max(1, (b * (hq * tq + hkv * tk) * 192 + 255) // 256)
        )

        def space(shape, dtype=torch.uint8):
            return torch.empty(shape, device=q.device, dtype=dtype)

        self.buffers = {
            "q4": space((b, sqp, hq, QK_ROW_BYTES)),
            "q_sf": space((b, hq, tq, QK_SCALE_ATOMS, 512)),
            "k4": space((b, hkv, spk // 64, K_BYTES)),
            "v8": space((b, hkv, spk // 64, V_PAYLOAD_BYTES)),
            "score_scale": space((1,), torch.float32),
            "v8_scale": space((1,), torch.float32),
            "v_flags": space((b, hkv, tk), torch.int32),
        }
        self.prov = space((b * (hq * tq + hkv * tk) * TILE_SCALES,), torch.bfloat16)
        self.maxima = space((3 * (self.q_ctas + self.k_ctas),), torch.float32)
        self.v_maxima = space((self.v_ctas,), torch.float32)

    def _gram(self):
        matrices = []
        hq, hkv = self.q.shape[2], self.k.shape[2]
        for b, (qrows, krows) in enumerate(zip(self.q_rows, self.k_rows, strict=True)):
            q = self.q[b].index_select(0, qrows).float().permute(1, 0, 2)
            k = self.k[b].index_select(0, krows).float().permute(1, 0, 2)
            gq = (
                _normalized_gram(q, HEAD_DIM)
                .reshape(hkv, hq // hkv, HEAD_DIM, HEAD_DIM)
                .mean(1)
            )
            gk = _normalized_gram(k, HEAD_DIM)
            matrices.append(gq + gk)
        return torch.stack(matrices)

    def _basis(self):
        gram = self._gram()
        if self._native_basis is not None:
            return self._native_basis(gram)
        _, vectors = torch.linalg.eigh(gram)
        rotation = hadamard(self.q.device).float().transpose(-1, -2) / math.sqrt(
            HEAD_DIM
        )
        return (
            (rotation @ vectors[..., -32:])
            .transpose(-1, -2)
            .to(torch.bfloat16)
            .contiguous()
        )

    def run(self, softmax_scale=HEAD_DIM**-0.5):
        q, k, v = self.q, self.k, self.v
        batch, sq, hq, _ = q.shape
        _, sk, hkv, _ = k.shape
        bf = self.buffers
        basis = self._basis()
        arrays = [
            q,
            k,
            v,
            hadamard(q.device),
            basis,
            *(
                bf[key]
                for key in (
                    "q4",
                    "k4",
                    "q_sf",
                    "score_scale",
                    "v8",
                    "v8_scale",
                    "v_flags",
                )
            ),
            self.prov,
            self.maxima,
            self.v_maxima,
        ]
        _compile_pack(q.device.index, self.skip_v_mean_compensation)(
            *(x.data_ptr() for x in arrays),
            gmem_ptr(Int32, self.q_sizes, 4),
            gmem_ptr(Int32, self.kv_sizes, 4),
            batch,
            sq,
            sk,
            hq,
            hkv,
            self.q_ctas,
            self.k_ctas,
            self.v_ctas,
            self.enc_ctas,
            current_stream(q.device),
        )
        if softmax_scale != HEAD_DIM**-0.5:
            bf["score_scale"].mul_(softmax_scale / (HEAD_DIM**-0.5))
        return bf


def run(
    q,
    k,
    v,
    indices,
    counts,
    *,
    q_block_sizes,
    kv_block_sizes,
    valid_tokens=None,
    gqa_block_plan=None,
    softmax_scale,
    out,
    backend,
    return_lse=False,
    pv_mass_skip=False,
    skip_v_mean_compensation=False,
):
    batch, q_len, q_heads, _ = q.shape
    k_blocks = (k.shape[1] + 63) // 64
    q_blocks = (q_len + 63) // 64
    if (
        indices.ndim != 4
        or indices.shape[:3] != (batch, q_heads, q_blocks)
        or counts.shape != (batch, q_heads, q_blocks)
    ):
        raise ValueError(
            "GQA indices/counts require [B, Hq, ceil(Sq/64)] leading dimensions"
        )
    if any(x.dtype != torch.int32 or x.device != q.device for x in (indices, counts)):
        raise ValueError("indices/counts must be int32 on the Q device")
    cap = indices.shape[-1]
    if not 1 <= cap <= min(4096, k_blocks):
        raise ValueError(
            "GQA index capacity must fit in the KV grid and be at most 4096"
        )

    if use_cake(backend, gqa_unsupported_reason, k.shape[1], cap):
        from .cake.launch import run_gqa as launch
    else:
        launch = _launch_prepared

    prep = GQAPrep(
        q,
        k,
        v,
        q_block_sizes=q_block_sizes,
        kv_block_sizes=kv_block_sizes,
        valid_tokens=valid_tokens,
        gqa_block_plan=gqa_block_plan,
        native_basis=True,
        skip_v_mean_compensation=skip_v_mean_compensation,
    )
    b = prep.run(softmax_scale)
    sq = prep.q.shape[1]
    pad_blocks = sq // 64 - q_blocks
    if pad_blocks:
        indices = pad(indices, (0, 0, 0, pad_blocks))
        counts = pad(counts, (0, pad_blocks))
    storage = out if out is not None and q_len == sq else torch.empty_like(prep.q)
    lse = (
        torch.full(
            (batch, q_heads, sq), -math.inf, device=q.device, dtype=torch.float32
        )
        if return_lse
        else None
    )
    launch(
        b,
        storage,
        indices.contiguous(),
        counts.contiguous(),
        prep.q_sizes,
        prep.kv_sizes,
        pv_mass_skip=pv_mass_skip,
        skip_v_mean_compensation=skip_v_mean_compensation,
        lse=lse,
    )
    result = storage if storage is out else storage[:, :q_len]
    if out is not None and storage is not out:
        out.copy_(result)
        result = out
    return (result, lse[..., :q_len].contiguous()) if return_lse else result


def _launch_prepared(
    buffers,
    out,
    indices,
    counts,
    q_sizes,
    kv_sizes,
    *,
    pv_mass_skip=False,
    skip_v_mean_compensation=False,
    lse=None,
):
    from .gqa_kernel.gqa_core import (
        CACHE_CAP,
        CACHE_TILES,
        _compile_attention,
        _pointer_types,
    )

    q4, k4 = buffers["q4"], buffers["k4"]
    batch, sq, q_heads, _ = q4.shape
    _, kv_heads, k_tiles, _ = k4.shape
    cap = indices.shape[-1]
    arrays = (
        q4,
        buffers["q_sf"],
        buffers["score_scale"],
        buffers["v8_scale"],
        out,
        buffers["v_flags"],
        k4,
        buffers["v8"],
        indices,
        counts,
        q_sizes,
        kv_sizes,
    )
    pointers = [
        gmem_ptr(kind, tensor, 4 if i >= 8 else 16)
        for i, (kind, tensor) in enumerate(zip(_pointer_types, arrays, strict=True))
    ]
    launch = _compile_attention(
        q4.device.index,
        cap <= CACHE_CAP and k_tiles <= CACHE_TILES,
        pv_mass_skip,
        skip_v_mean_compensation,
        lse is not None,
    )
    launch(
        *pointers,
        sq,
        k_tiles * 64,
        q_heads,
        kv_heads,
        cap,
        batch * q_heads * (sq // 64),
        current_stream(q4.device),
        None if lse is None else gmem_ptr(Float32, lse, 4),
    )
