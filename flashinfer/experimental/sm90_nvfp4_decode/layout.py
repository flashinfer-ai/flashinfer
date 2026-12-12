"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

# Page layout contract of the SM90 NVFP4 paged decode, as executable torch code (CPU or GPU, no kernels).
#
# A page holds 64 tokens of one kv head: K codes 4096 B | K scales 512 B | V codes 4096 B | V scales 512 B
# (9216 B, the stable NVFP4 cache's footprint). Numbers are standard NVFP4 (E2M1 codes, one E4M3 scale per 16
# values, an fp32 global scale per tensor); the byte positions are permuted at write time so that each decode
# thread loads its wgmma register fragment with one 128-bit shared-memory load (see csrc/sm90_nvfp4_decode.cuh).
#
# The functions below define the permutation (``_k_layout``, ``_v_layout``, ``_k_scale_perm``, ``_v_scale_perm``,
# ported from kv4-hopper kv4/cuda/decode_fp4.py), derive page-local position tables from it (``page_tables``),
# write pages from codes and scale bytes (``pack_pages``, a reference packer; ``quantize`` gives the codes) and
# invert the layout (``unpack_pages``) so tests can compare a page with the stable NHD cache.

from __future__ import annotations

import functools
from typing import Tuple

import torch

HEAD_DIM = 128
PAGE_SIZE = 64
STAGE = 256  # tokens per decode pipeline stage (four pages)
NUM_SCALE_GROUPS = HEAD_DIM // 16  # 8 E4M3 scales per token row
K_CODE_OFF, K_SCALE_OFF, V_CODE_OFF, V_SCALE_OFF = 0, 4096, 4608, 8704
PAGE_BYTES = 9216
# page_tables(): [K word of dim d (128) | K bit positions of dim d (128) | V word of (offset, dim) (8192) |
#                V bit positions (8192) | K scale byte of (offset, group) (512) | V scale byte (512)]; a bit-position
#                entry packs the FP16 positions of (m, e0, e1, sign) as 4 x 5 bits.
TABLE_SIZE = 17664

# FP16 bit positions of (m, e0, e1) and of the sign for the four slots of a 32-bit word (low half; high half +16)
_SLOTS = {
    "A": ((9, 10, 11), 15),
    "B": ((6, 7, 8), 12),
    "C": ((0, 1, 2), 13),
    "D": ((3, 4, 5), 14),
}
E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _word_bits(entries):
    """entries: (slot, half, flat index) for the 8 values of one word -> (indices, [m, e0, e1, s] positions)."""
    idx, bits = [], []
    for slot, half, f in entries:
        (p0, p1, p2), ps = _SLOTS[slot]
        off = 16 * half
        idx.append(f)
        bits.append([p0 + off, p1 + off, p2 + off, ps + off])
    return idx, bits


def _k_layout():
    """Per token row: 16 words (lane t = word // 4, word i = word % 4) -> (idx (16, 8) dims, bits (16, 8, 4))."""
    idx, bits = [], []
    for t in range(4):
        for i in range(4):
            e = [
                ("A", 0, 32 * i + 2 * t),
                ("A", 1, 32 * i + 2 * t + 1),
                ("B", 0, 32 * i + 2 * t + 8),
                ("B", 1, 32 * i + 2 * t + 9),
                ("C", 0, 32 * i + 16 + 2 * t),
                ("C", 1, 32 * i + 17 + 2 * t),
                ("D", 0, 32 * i + 24 + 2 * t),
                ("D", 1, 32 * i + 25 + 2 * t),
            ]
            a, b = _word_bits(e)
            idx.append(a)
            bits.append(b)
    idx_t, bits_t = torch.tensor(idx), torch.tensor(bits)
    assert sorted(idx_t.flatten().tolist()) == list(range(HEAD_DIM))
    return idx_t, bits_t


def _v_layout():
    """Per 256-token stage: 4096 words of flat index token * 128 + dim -> (idx (4096, 8), bits (4096, 8, 4))."""
    idx, bits = [], []
    for wg in range(2):
        for kh in range(2):
            for mt in range(2):
                for w in range(4):
                    for lane in range(32):
                        g, t = lane // 4, lane % 4
                        for kk in range(4):
                            T, Dm = 128 * wg + 16 * (4 * kh + kk), 64 * mt + 16 * w

                            def f(tok, dim):
                                return tok * HEAD_DIM + dim

                            e = [
                                ("A", 0, f(T + 2 * t, Dm + g)),
                                ("A", 1, f(T + 2 * t + 1, Dm + g)),
                                ("B", 0, f(T + 2 * t, Dm + g + 8)),
                                ("B", 1, f(T + 2 * t + 1, Dm + g + 8)),
                                ("C", 0, f(T + 2 * t + 8, Dm + g)),
                                ("C", 1, f(T + 2 * t + 9, Dm + g)),
                                ("D", 0, f(T + 2 * t + 8, Dm + g + 8)),
                                ("D", 1, f(T + 2 * t + 9, Dm + g + 8)),
                            ]
                            a, b = _word_bits(e)
                            idx.append(a)
                            bits.append(b)
    idx_t, bits_t = torch.tensor(idx), torch.tensor(bits)
    assert sorted(idx_t.flatten().tolist()) == list(range(STAGE * HEAD_DIM))
    return idx_t, bits_t


def _k_scale_perm():
    """Per 256-token stage: 2048 K scale byte positions -> flat index token * 8 + group."""
    out = []
    for wg in range(2):
        for sub in range(2):
            for w in range(4):
                for g in range(8):
                    r0 = 128 * wg + 64 * sub + 16 * w + g
                    for k in range(4):
                        out += [
                            r0 * 8 + 2 * k,
                            (r0 + 8) * 8 + 2 * k,
                            r0 * 8 + 2 * k + 1,
                            (r0 + 8) * 8 + 2 * k + 1,
                        ]
    out_t = torch.tensor(out)
    assert torch.equal(out_t.sort().values, torch.arange(STAGE * 8))
    return out_t


def _v_scale_perm():
    """Per 256-token stage: 2048 V scale byte positions -> flat index token * 8 + group."""
    out = []
    for wg in range(2):
        for kh in range(2):
            for mt in range(2):
                for w in range(4):
                    for t in range(4):
                        for kk in range(4):
                            for j in range(2):
                                for e in range(2):
                                    tok = (
                                        128 * wg
                                        + 16 * (4 * kh + kk)
                                        + 2 * t
                                        + 8 * j
                                        + e
                                    )
                                    out.append(tok * 8 + 4 * mt + w)
    out_t = torch.tensor(out)
    assert torch.equal(out_t.sort().values, torch.arange(STAGE * 8))
    return out_t


def _pack_bits(b) -> int:
    return int(b[0]) | int(b[1]) << 5 | int(b[2]) << 10 | int(b[3]) << 15


@functools.cache
def _page_tables_cpu() -> torch.Tensor:
    kidx, kb = _k_layout()
    kword, kbits = [0] * HEAD_DIM, [0] * HEAD_DIM
    for w in range(16):
        for j in range(8):
            d = int(kidx[w, j])
            kword[d], kbits[d] = w, _pack_bits(kb[w, j])
    vidx, vb = _v_layout()
    vloc = {}
    for w in range(4096):
        for j in range(8):
            tok, d = divmod(int(vidx[w, j]), HEAD_DIM)
            q, o = divmod(tok, PAGE_SIZE)
            # each page of a stage owns a contiguous quarter of the V words
            assert w // 1024 == q
            vloc[(q, o, d)] = (w % 1024, _pack_bits(vb[w, j]))
    # all four pages of a stage share one page-local layout, which is what makes 64-token pages possible
    assert all(
        vloc[(q, o, d)] == vloc[(0, o, d)]
        for q in range(4)
        for o in range(PAGE_SIZE)
        for d in range(HEAD_DIM)
    )
    vword = [vloc[(0, o, d)][0] for o in range(PAGE_SIZE) for d in range(HEAD_DIM)]
    vbits = [vloc[(0, o, d)][1] for o in range(PAGE_SIZE) for d in range(HEAD_DIM)]

    def scale_pos(perm):
        inv = {}
        for pos, v in enumerate(perm.tolist()):
            tok, g = divmod(v, NUM_SCALE_GROUPS)
            q, o = divmod(tok, PAGE_SIZE)
            assert pos // (PAGE_SIZE * NUM_SCALE_GROUPS) == q
            inv[(q, o, g)] = pos % (PAGE_SIZE * NUM_SCALE_GROUPS)
        assert all(
            inv[(q, o, g)] == inv[(0, o, g)]
            for q in range(4)
            for o in range(PAGE_SIZE)
            for g in range(NUM_SCALE_GROUPS)
        )
        return [
            inv[(0, o, g)] for o in range(PAGE_SIZE) for g in range(NUM_SCALE_GROUPS)
        ]

    tab = (
        kword
        + kbits
        + vword
        + vbits
        + scale_pos(_k_scale_perm())
        + scale_pos(_v_scale_perm())
    )
    assert len(tab) == TABLE_SIZE
    return torch.tensor(tab, dtype=torch.int32)


def page_tables(device: torch.device | str = "cpu") -> torch.Tensor:
    """Page-local position tables of the layout (see ``TABLE_SIZE``), int32 [17664] on ``device``."""
    # a copy: callers must not alter the cached table
    return _page_tables_cpu().to(device, copy=True)


def _split_tables(tab: torch.Tensor):
    o = [0, 128, 256, 256 + 8192, 256 + 2 * 8192, 256 + 2 * 8192 + 512, TABLE_SIZE]
    return [tab[o[i] : o[i + 1]].long() for i in range(6)]


def _codes_from_words(words: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """words (..., n) int64 (32-bit values), bits (n) packed positions -> E2M1 codes (..., n) int64 in 0..15."""
    c = torch.zeros_like(words)
    for i in range(4):
        pos = (bits >> (5 * i)) & 31
        c |= ((words >> pos) & 1) << i
    return c


def unpack_pages(
    kv_cache: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse of the layout: kv_cache [num_pages, num_kv_heads, 9216] uint8 ->
    (k_codes, k_sf, v_codes, v_sf): codes [num_pages, num_kv_heads, 64, 128] uint8 (E2M1, 0..15) and scale bytes
    [num_pages, num_kv_heads, 64, 8] uint8 (E4M3 bits), indexed by (page, head, offset in page, dim / group)."""
    assert (
        kv_cache.dtype == torch.uint8
        and kv_cache.dim() == 3
        and kv_cache.shape[2] == PAGE_BYTES
    )
    kword, kbits, vword, vbits, kspos, vspos = _split_tables(
        page_tables(kv_cache.device)
    )
    P, H = kv_cache.shape[:2]
    # clone: fresh, aligned storage (a view may start at any byte, and .view(int32) needs 4)
    kw = (
        kv_cache[..., K_CODE_OFF:K_SCALE_OFF]
        .clone(memory_format=torch.contiguous_format)
        .view(torch.int32)
        .long()
        & 0xFFFFFFFF
    )
    kw = kw.reshape(P, H, PAGE_SIZE, 16)
    k_codes = _codes_from_words(
        torch.gather(kw, 3, kword.view(1, 1, 1, -1).expand(P, H, PAGE_SIZE, -1)), kbits
    )
    k_sf = kv_cache[..., K_SCALE_OFF:V_CODE_OFF][..., kspos].reshape(
        P, H, PAGE_SIZE, NUM_SCALE_GROUPS
    )
    vw = (
        kv_cache[..., V_CODE_OFF:V_SCALE_OFF]
        .clone(memory_format=torch.contiguous_format)
        .view(torch.int32)
        .long()
    )
    vw = vw & 0xFFFFFFFF  # (P, H, 1024)
    v_codes = _codes_from_words(
        torch.gather(vw, 2, vword.view(1, 1, -1).expand(P, H, -1)), vbits
    )
    v_codes = v_codes.reshape(P, H, PAGE_SIZE, HEAD_DIM)
    v_sf = kv_cache[..., V_SCALE_OFF:][..., vspos].reshape(
        P, H, PAGE_SIZE, NUM_SCALE_GROUPS
    )
    return (
        k_codes.to(torch.uint8),
        k_sf.contiguous(),
        v_codes.to(torch.uint8),
        v_sf.contiguous(),
    )


def dequantize(
    codes: torch.Tensor, sf: torch.Tensor, global_scale: float
) -> torch.Tensor:
    """E2M1 codes (..., 128) uint8 and E4M3 scale bytes (..., 8) uint8 -> fp32 values (..., 128)."""
    grid = torch.tensor(E2M1_GRID, dtype=torch.float32, device=codes.device)
    c = codes.long()
    mag = grid[c & 7]
    val = torch.where((c & 8) != 0, -mag, mag)
    scale = sf.view(torch.float8_e4m3fn).float() * float(global_scale)
    return (val.view(*val.shape[:-1], NUM_SCALE_GROUPS, 16) * scale[..., None]).reshape(
        val.shape
    )


def _words_from_codes(
    codes: torch.Tensor, word: torch.Tensor, bits: torch.Tensor, num_words: int
) -> torch.Tensor:
    """codes (..., n) in 0..15, word (n) word index, bits (n) packed positions -> words (..., num_words) int32."""
    c = codes.long()
    w = torch.zeros(*c.shape[:-1], num_words, dtype=torch.long, device=c.device)
    idx = word.expand(*c.shape[:-1], -1)
    for i in range(
        4
    ):  # the 4 x n bit positions of a word set are disjoint, so a scatter-add is an OR
        w.scatter_add_(-1, idx, ((c >> i) & 1) << ((bits >> (5 * i)) & 31))
    return torch.where(w >= 2**31, w - 2**32, w).to(torch.int32)


def pack_pages(
    k_codes: torch.Tensor, k_sf: torch.Tensor, v_codes: torch.Tensor, v_sf: torch.Tensor
) -> torch.Tensor:
    """Reference packer, the inverse of :func:`unpack_pages`: codes [num_pages, num_kv_heads, 64, 128] uint8 (E2M1,
    0..15) and E4M3 scale bytes [num_pages, num_kv_heads, 64, 8] uint8 -> kv_cache [num_pages, num_kv_heads, 9216]
    uint8. Pure torch (CPU or GPU); writes whole pages. A token whose codes are all 15 and whose scale bytes are all
    0xFF packs to the same bytes as an unwritten 0xFF-filled slot."""
    P, H = k_codes.shape[:2]
    assert k_codes.shape == v_codes.shape == (P, H, PAGE_SIZE, HEAD_DIM)
    assert k_sf.shape == v_sf.shape == (P, H, PAGE_SIZE, NUM_SCALE_GROUPS)
    kword, kbits, vword, vbits, kspos, vspos = _split_tables(
        page_tables(k_codes.device)
    )
    out = torch.empty(P, H, PAGE_BYTES, dtype=torch.uint8, device=k_codes.device)
    out[..., K_CODE_OFF:K_SCALE_OFF] = (
        _words_from_codes(k_codes, kword, kbits, 16)
        .view(torch.uint8)
        .reshape(P, H, K_SCALE_OFF - K_CODE_OFF)  # explicit sizes: P may be 0
    )
    out[..., K_SCALE_OFF + kspos] = k_sf.reshape(P, H, kspos.numel())
    v_words = _words_from_codes(
        v_codes.reshape(P, H, PAGE_SIZE * HEAD_DIM), vword, vbits, 1024
    )
    out[..., V_CODE_OFF:V_SCALE_OFF] = v_words.view(torch.uint8).reshape(
        P, H, V_SCALE_OFF - V_CODE_OFF
    )
    out[..., V_SCALE_OFF + vspos] = v_sf.reshape(P, H, vspos.numel())
    return out


def quantize(x: torch.Tensor, global_scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference NVFP4 quantizer (exact division, round to nearest even, signed zero kept): x (..., 128) ->
    (codes (..., 128) uint8, E4M3 scale bytes (..., 8) uint8) with ``sf = e4m3(amax16 / (6 global_scale))`` and
    ``code = e2m1(x / (sf * global_scale))``. The rule of FlashInfer's NVFP4 append; that kernel uses a fast-math
    reciprocal, so the two can differ in rare codes on a rounding boundary."""
    xf = x.float().reshape(*x.shape[:-1], NUM_SCALE_GROUPS, 16)
    sf = (
        (xf.abs().amax(-1) / (6.0 * float(global_scale)))
        .clamp(max=448.0)
        .to(torch.float8_e4m3fn)
    )
    scale = sf.float() * float(global_scale)
    y = xf / torch.where(scale > 0, scale, torch.ones_like(scale))[..., None]
    m = y.abs()
    mag = (
        (m > 0.25).int()
        + (m >= 0.75)
        + (m > 1.25)
        + (m >= 1.75)
        + (m > 2.5)
        + (m >= 3.5)
        + (m > 5.0)
    )
    codes = (mag | (torch.signbit(y).int() << 3)).to(torch.uint8).reshape(x.shape)
    return codes, sf.view(torch.uint8)
