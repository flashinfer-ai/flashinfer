# Copyright (c) 2026 by FlashInfer team. Licensed under Apache-2.0.
import triton
import triton.language as tl

# Triton lowers a 16-row tile to FP16 MMA on Blackwell, even for FP8 inputs.
TILE_M, TILE_N = 64, 64


@triton.jit
def _expand_v(v16, scale, N: tl.constexpr, D: tl.constexpr):
    # One uint16 contains four consecutive E2M1 channels, low nibble first.
    word = tl.inline_asm_elementwise(
        asm="mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 $0, $1, $2;",
        constraints="=r,h,r",
        args=[v16, scale.to(tl.uint32) * 0x01010101],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    even = tl.join(word.to(tl.uint8), (word >> 16).to(tl.uint8))
    odd = tl.join((word >> 8).to(tl.uint8), (word >> 24).to(tl.uint8))
    return tl.reshape(tl.join(even, odd), (N, D)).to(tl.float8e4nv, bitcast=True)


@triton.jit(
    do_not_specialize=["batch_size"], do_not_specialize_on_alignment=["batch_size"]
)
def _paged_mixed_qmul_fmha(
    Q,
    K,
    V16,
    SF,
    TABLE,
    LENS,
    INDPTR,
    OUT,
    q_str: tl.constexpr,
    k_str: tl.constexpr,
    v_str: tl.constexpr,
    sf_str: tl.constexpr,
    table_str: tl.constexpr,
    o_str: tl.constexpr,
    qk_scale,
    v_scale,
    GROUP: tl.constexpr,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    batch_size=0,
    COMPACT: tl.constexpr = False,
    COMPENSATE_P: tl.constexpr = False,
):
    tile, kv_head, req = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if COMPACT:
        # Row r starts at r + floor(qo_indptr[r] * GROUP / M). One extra
        # slot per row covers tile rounding without a separate prefix scan.
        # The dispatcher caps this grid at 64 rows. Keep the live batch size
        # dynamic so growing the batch does not JIT a kernel per request count.
        for i in tl.static_range(6):
            probe = req + (32 >> i)
            off = tl.load(INDPTR + probe, probe < batch_size, 0).to(tl.int64)
            fits = probe + off * GROUP // M <= tile
            req = tl.where((probe < batch_size) & fits, probe, req)
    start = tl.load(INDPTR + req)
    if COMPACT:
        tile = (tile - req - start.to(tl.int64) * GROUP // M).to(tl.int32)
    qlen = tl.load(INDPTR + req + 1) - start
    if tile * M >= qlen * GROUP:
        return
    seqlen = tl.load(LENS + req)
    row = tile * M + tl.arange(0, M)
    t = row // GROUP
    h = kv_head * GROUP + row % GROUP
    d = tl.arange(0, D)
    qtoken = (start + t).to(tl.int64)
    q = tl.load(
        Q + (qtoken * q_str[0] + h * q_str[1])[:, None] + d[None, :],
        t[:, None] < qlen,
        0.0,
    )
    acc = tl.full((M, D), 0, tl.float32)
    denom = tl.full((M,), 0, tl.float32)
    m = tl.full((M,), -float("inf"), tl.float32)
    pos = seqlen - qlen + t
    limit = tl.minimum(seqlen, seqlen - qlen + ((tile + 1) * M - 1) // GROUP + 1)
    for block in range(tl.cdiv(limit, N)):
        n = block * N + tl.arange(0, N)
        page = tl.load(TABLE + req * table_str + n // PAGE, n < limit, 0).to(tl.int64)
        token = n % PAGE
        kb = page * k_str[0] + kv_head * k_str[1] + token * k_str[2]
        k = tl.load(K + kb[:, None] + d[None, :], n[:, None] < limit, 0.0)
        logits = tl.dot(q, tl.trans(k)) * qk_scale
        valid = (n[None, :] < limit) & (n[None, :] <= pos[:, None])
        logits = tl.where(valid, logits, -float("inf"))
        new_m = tl.maximum(m, tl.max(logits, 1))
        safe_m = tl.where(new_m == -float("inf"), 0.0, new_m)
        alpha = tl.exp(m - safe_m)
        p = tl.exp(logits - safe_m[:, None])
        denom = denom * alpha + tl.sum(p, 1)

        quartet = tl.arange(0, D // 4)
        vb = page * v_str[0] + kv_head * v_str[1] + token * v_str[2]
        v16 = tl.load(V16 + vb[:, None] + quartet[None, :], n[:, None] < limit, 0)
        # The packed writer stores [token//4, scale_hi, scale_lo, token%4].
        # Preserve the physical token stride for NHD as well as HND pages.
        group = quartet // 4
        tile_t = (token // 4 * 4)[:, None] + (group // (D // 64))[None, :]
        tile_s = (group % (D // 64) * 4)[None, :] + (token % 4)[:, None]
        sb = page * sf_str[0] + kv_head * sf_str[1]
        sf = tl.load(
            SF + sb[:, None] + tile_t * sf_str[2] + tile_s, n[:, None] < limit, 0
        )
        v = _expand_v(v16, sf, N, D)
        p_scaled = p * 448.0
        hi = p_scaled.to(tl.float8e4nv)
        pv = tl.dot(hi, v)
        if COMPENSATE_P:
            # Reuse V to accumulate the FP8 rounding residual for SM100 prefill.
            lo = ((p_scaled - hi.to(tl.float32)) * 16.0).to(tl.float8e4nv)
            pv += tl.dot(lo, v) * (1.0 / 16.0)
        acc = acc * alpha[:, None] + pv * (1.0 / 448.0)
        m = new_m

    result = acc * (v_scale / tl.where(denom > 0, denom, 1.0))[:, None]
    tl.store(
        OUT + (qtoken * o_str[0] + h * o_str[1])[:, None] + d[None, :],
        result,
        t[:, None] < qlen,
    )


def _compact_context_grid(batch, qlen, tokens, group):
    size = batch + tokens * group // TILE_M
    if (
        8 <= batch <= 64
        and qlen > 1
        and size * 4 <= batch * triton.cdiv(qlen * group, TILE_M)
    ):
        return size
    return 0


def _normalize_packed_v_strides(v):
    # view(uint16) checks every outer stride, even on an axis with no offset.
    # Keep the storage offset and all strides that can affect an address.
    if v.size(1) == 1 and v.stride(1) % 2:
        v = v.squeeze(1).unsqueeze(1)
    if v.size(0) == 1 and v.stride(0) % 2:
        v = v.squeeze(0).unsqueeze(0)
    return v


def run(q, k, v, sf, table, seq_lens, qo_indptr, max_q_len, out, qk_scale, v_scale):
    import torch

    capability = torch.cuda.get_device_capability(q.device) if q.is_cuda else None
    if capability not in ((10, 0), (10, 3)):
        raise NotImplementedError(
            "packed QMUL requires SM100a or SM103a and ptxas >= 13.4"
        )
    if any(x.device != q.device for x in (k, v, sf, table, seq_lens, qo_indptr, out)):
        raise ValueError("all mixed FMHA tensors must be on the query device")
    fp8 = torch.float8_e4m3fn
    if (q.dtype, k.dtype, v.dtype, sf.dtype, out.dtype) != (
        fp8,
        fp8,
        torch.uint8,
        fp8,
        torch.bfloat16,
    ):
        raise ValueError(
            "expected E4M3 Q/K, uint8 packed V, E4M3 V scales, BF16 output"
        )
    if q.ndim != 3 or k.ndim != 4 or q.shape != out.shape:
        raise ValueError("expected Q/output [T,Hq,D] and cache [pages,Hkv,page_size,D]")
    pages, hkv, page_size, d = k.shape
    if (
        min(pages, hkv, page_size, q.shape[1]) < 1
        or page_size % 4
        or d not in (128, 256)
        or q.shape[2] != d
        or q.shape[1] % hkv
        or v.shape != (*k.shape[:3], d // 2)
        or sf.shape != (*k.shape[:3], d // 16)
    ):
        raise ValueError("incompatible logical cache dimensions or GQA head counts")
    if any(x.stride(-1) != 1 for x in (q, k, v, sf, out, table, seq_lens, qo_indptr)):
        raise ValueError("mixed FMHA requires unit innermost strides")
    if any(x.dtype != torch.int32 for x in (table, seq_lens, qo_indptr)):
        raise ValueError(
            "block table, sequence lengths and query offsets must be int32"
        )
    if (
        table.ndim != 2
        or seq_lens.shape != (table.shape[0],)
        or qo_indptr.shape != (table.shape[0] + 1,)
        or max_q_len < 0
    ):
        raise ValueError("incompatible ragged batch metadata")
    if not q.shape[0]:
        return out
    if max_q_len == 0 or not table.numel():
        raise ValueError(
            "nonempty queries require a positive launch bound and page table"
        )
    v = _normalize_packed_v_strides(v)
    if max_q_len == 1:
        from . import mixed_kv_bulk_decode

        if mixed_kv_bulk_decode.supported(q, k, v, sf, table):
            with torch.cuda.device(q.device):
                return mixed_kv_bulk_decode.run(
                    q, k, v, sf, table, seq_lens, qo_indptr, out, qk_scale, v_scale
                )
    # A serial KV scan underfills the GPU for narrow, rank-local GQA.
    batch, width = table.shape
    split_h128 = (
        d == 128
        and (q.shape[1], hkv) == (8, 2)
        and ((batch <= 4 and width <= 512) or (batch <= 64 and width <= 160))
    )
    split_h256 = (
        capability == (10, 3)
        and d == 256
        and (q.shape[1], hkv) in ((4, 1), (8, 1), (16, 2))
        and q.shape[0] <= batch <= 32
        and 32 < width <= 512
    )
    if max_q_len == 1 and page_size == 64 and (split_h128 or split_h256):
        from .mixed_kv_decode import run_decode

        return run_decode(
            q, k, v, sf, table, seq_lens, qo_indptr, out, qk_scale, v_scale
        )
    # The dtype views preserve storage offsets and physical page/row strides.
    v16 = v.view(torch.uint16)
    group = q.shape[1] // hkv
    compact = 0
    if (
        capability == (10, 3)
        and hkv == 1
        and group == 8
        and d == 128
        and page_size == 64
        and 32 < table.shape[1] <= 168
    ):
        compact = _compact_context_grid(batch, max_q_len, q.shape[0], group)
    grid = (
        (compact, hkv, 1)
        if compact
        else (triton.cdiv(max_q_len * group, TILE_M), hkv, batch)
    )
    with torch.cuda.device(q.device):
        _paged_mixed_qmul_fmha[grid](
            q,
            k,
            v16,
            sf.view(torch.uint8),
            table,
            seq_lens,
            qo_indptr,
            out,
            q.stride(),
            k.stride(),
            v16.stride(),
            sf.stride(),
            table.stride(0),
            out.stride(),
            qk_scale,
            v_scale,
            group,
            page_size,
            d,
            TILE_M,
            TILE_N,
            batch,
            bool(compact),
            capability == (10, 0) and max_q_len > 1,
            num_warps=4,
            num_stages=1,
            ptx_version=94,
        )
    return out
