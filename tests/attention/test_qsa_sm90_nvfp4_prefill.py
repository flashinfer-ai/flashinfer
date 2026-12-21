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

import math
from pathlib import Path

import pytest
import torch
from torch.utils.cpp_extension import load_inline

import flashinfer
from flashinfer.sparse import qsa_sparse_paged_attention
from flashinfer.utils import is_sm90a_supported

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm90a_supported(torch.device("cuda")),
    reason="Requires SM90a (Hopper) GPU",
)

HEAD_DIM = 256
WIDTH = 2051
_E2M1_TABLE = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def _make_nvfp4_cache(
    num_blocks: int,
    page_size: int,
    num_kv_heads: int,
    layout: str,
    seed: int,
    k_scale: float | None = None,
    v_scale: float | None = None,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    slots = num_blocks * page_size
    k_raw = torch.randn(
        slots,
        num_kv_heads,
        HEAD_DIM,
        dtype=torch.bfloat16,
        device="cuda",
        generator=gen,
    )
    v_raw = (
        torch.randn(
            slots,
            num_kv_heads,
            HEAD_DIM,
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        * 1.5
    )
    ks = float(k_raw.abs().max().item() / (6.0 * 448.0)) if k_scale is None else k_scale
    vs = float(v_raw.abs().max().item() / (6.0 * 448.0)) if v_scale is None else v_scale
    row_bytes = HEAD_DIM // 2 + HEAD_DIM // 16
    if layout == "NHD_INTERLEAVED":
        buf = torch.empty(
            num_blocks,
            page_size,
            num_kv_heads,
            2 * row_bytes,
            dtype=torch.uint8,
            device="cuda",
        )
        k_full, v_full = buf.split(row_bytes, dim=-1)
        k_data = k_full[..., : HEAD_DIM // 2]
        v_data = v_full[..., : HEAD_DIM // 2]
        k_sf = k_full[..., HEAD_DIM // 2 :].view(torch.float8_e4m3fn)
        v_sf = v_full[..., HEAD_DIM // 2 :].view(torch.float8_e4m3fn)
        flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
            k_raw,
            v_raw,
            torch.arange(slots, device="cuda"),
            (k_data, v_data),
            (k_sf, v_sf),
            ks,
            vs,
            kv_layout="NHD",
        )
        return k_data, v_data, k_sf, v_sf, ks, vs

    dims = (num_kv_heads, page_size) if layout == "HND" else (page_size, num_kv_heads)
    buf = torch.empty(num_blocks, 2, *dims, row_bytes, dtype=torch.uint8, device="cuda")
    k_data = buf[:, 0, ..., : HEAD_DIM // 2]
    v_data = buf[:, 1, ..., : HEAD_DIM // 2]
    k_sf = buf[:, 0, ..., HEAD_DIM // 2 :].view(torch.float8_e4m3fn)
    v_sf = buf[:, 1, ..., HEAD_DIM // 2 :].view(torch.float8_e4m3fn)
    flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
        k_raw,
        v_raw,
        torch.arange(slots, device="cuda"),
        (k_data, v_data),
        (k_sf, v_sf),
        ks,
        vs,
        kv_layout=layout,
    )
    if layout == "HND":
        k_data, v_data = k_data.transpose(1, 2), v_data.transpose(1, 2)
        k_sf, v_sf = k_sf.transpose(1, 2), v_sf.transpose(1, 2)
    return k_data, v_data, k_sf, v_sf, ks, vs


def _run_pair(
    monkeypatch,
    q,
    k_c,
    v_c,
    k_sf,
    v_sf,
    indices,
    table,
    t2r,
    gate,
    k_scale,
    v_scale,
    *,
    use_prefill_config=True,
    out=None,
):
    monkeypatch.delenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", raising=False)
    got = qsa_sparse_paged_attention(
        q,
        k_c,
        v_c,
        indices,
        table,
        t2r,
        use_prefill_config,
        out,
        k_scale,
        v_scale,
        output_gate=gate,
        k_sf=k_sf,
        v_sf=v_sf,
        backend="default",
    )
    monkeypatch.setenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", "1")
    ref = qsa_sparse_paged_attention(
        q,
        k_c,
        v_c,
        indices,
        table,
        t2r,
        use_prefill_config,
        None,
        k_scale,
        v_scale,
        output_gate=gate,
        k_sf=k_sf,
        v_sf=v_sf,
        backend="default",
    )
    monkeypatch.delenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", raising=False)
    return got, ref


def _used_sm90_fast_path(fn) -> bool:
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    return any(
        "qsa_sparse_paged_sm90" in e.key
        for e in prof.events()
        if getattr(e, "device_type", None) == torch.profiler.DeviceType.CUDA
    )


def _assert_close_to_generic(got: torch.Tensor, ref: torch.Tensor) -> None:
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert torch.isfinite(got).all()
    cos = torch.nn.functional.cosine_similarity(
        got.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos >= 0.9999, f"cosine similarity {cos:.6f} < 0.9999"
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


def test_12bit_intermediate_exhaustive_4064_finite_combinations():
    """Verify all 4,064 finite E2M1 x E4M3 pairs round-trip bit-exactly through the
    12-bit K and V intermediate encodings in qsa_sparse_paged_sm90_nvfp4.cuh.

    Mathematical justification:
    - Finite E2M1 values have magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} (2-bit significand).
    - Finite E4M3 values have magnitudes in [2^-9, 448] (4-bit significand, 254 finite codes).
    - Every finite nonzero E2M1 * E4M3 product has at most 5 fraction bits and exponent in
      [-10, 11]. Multiplying by 2^-112 maps every nonzero product to a normal BF16 value with
      biased exponent in [5, 26], so BF16 bits [14:12] and [1:0] are identically zero.
    - Signed zeros (+0.0 = 0x0000, -0.0 = 0x8000) also have bits [14:12] and [1:0] zero.
    - Global k_scale / v_scale are applied outside this 12-bit representation and are not
      part of the lossless packing claim.
    - E4M3 NaN encodings (0x7f, 0xff) are outside the finite-scale contract (matching
      e4m3x4_to_bf16x4_x2m120 in qsa_sparse_paged.cuh).
    """
    include_dir = str(Path(flashinfer.__file__).resolve().parent.parent / "include")
    cuda_src = r"""
    #include <torch/extension.h>
    #include <flashinfer/attention/qsa_sparse_paged_sm90_nvfp4.cuh>

    using namespace flashinfer::qsa_sparse_paged_sm90;

    // Each warp tests 16 pairs (4 quads for K; 2 groups of 8 lanes for V) at once.
    __global__ void test_roundtrip_kernel(
        const uint8_t* e2m1_codes,
        const uint8_t* e4m3_codes,
        uint16_t* k_out_unscaled,
        uint16_t* k_out_scaled_q,
        uint16_t* v_out,
        int n_groups) {
      const int g = blockIdx.x;
      if (g >= n_groups) return;
      const int lane = threadIdx.x;
      const int idx = g * 32 + lane;
      const uint8_t nib = e2m1_codes[idx] & 0x0f;
      const uint8_t sf = e4m3_codes[idx];

      // Build one BF16x2 pair with identical halves from (nib, sf) using the exact
      // device decode4 + scale_pair<true> helpers.
      u32 packed_nibs = static_cast<u32>(nib) | (static_cast<u32>(nib) << 4);
      uint2 dec = decode4(packed_nibs, scale_pair<true>(sf));
      u32 val = dec.x;  // BF16x2 holding (product * 2^-112, product * 2^-112)

      // 1. K encoding: 4 quads (lanes 0..3, 4..7, 8..11, 12..15) pack into 3 quads.
      u32 k_enc = encode(val, lane);
      int qid = (lane / 4) % 4;
      int base_lane = (lane & ~15) + (lane % 4);
      u32 ka = __shfl_sync(FULL, k_enc, base_lane);
      u32 kb = __shfl_sync(FULL, k_enc, base_lane + 4);
      u32 kc = __shfl_sync(FULL, k_enc, base_lane + 8);
      u32 k_dec_unscaled = (qid == 3) ? fourth<false>(ka, kb, kc)
                                      : restore<false>(k_enc);
      u32 k_dec_scaled_raw = (qid == 3) ? fourth<true>(ka, kb, kc)
                                        : restore<true>(k_enc);
      u32 k_dec_scaled = shift_pair(k_dec_scaled_raw, 0x77807780u);  // * 2^112
      k_out_unscaled[idx] = static_cast<uint16_t>(k_dec_unscaled & 0xffffu);
      k_out_scaled_q[idx] = static_cast<uint16_t>(k_dec_scaled & 0xffffu);

      // 2. V encoding: 4 pairs of lanes (lane/2 % 4 = 0..3) pack into 3 pairs.
      u32 v_enc = encode_v(val, lane);
      int vid = (lane / 2) % 4;
      int vbase = (lane & ~7) + (lane % 2);
      u32 va = __shfl_sync(FULL, v_enc, vbase);
      u32 vb = __shfl_sync(FULL, v_enc, vbase + 2);
      u32 vc = __shfl_sync(FULL, v_enc, vbase + 4);
      u32 v_raw = (vid == 3) ? fourth_v(va, vb, vc) : (v_enc & payload);
      u32 v_dec = shift_pair(v_raw, 0x77807780u);  // matches P * 2^112 in add_compact_pv
      v_out[idx] = static_cast<uint16_t>(v_dec & 0xffffu);
    }

    std::vector<torch::Tensor> run_12bit_roundtrip(
        torch::Tensor e2m1_codes, torch::Tensor e4m3_codes) {
      int total = e2m1_codes.numel();
      TORCH_CHECK(total % 32 == 0);
      auto opts = torch::TensorOptions().dtype(torch::kUInt16).device(e2m1_codes.device());
      auto k0 = torch::empty({total}, opts);
      auto k1 = torch::empty({total}, opts);
      auto v0 = torch::empty({total}, opts);
      test_roundtrip_kernel<<<total / 32, 32>>>(
          e2m1_codes.data_ptr<uint8_t>(),
          e4m3_codes.data_ptr<uint8_t>(),
          k0.data_ptr<uint16_t>(),
          k1.data_ptr<uint16_t>(),
          v0.data_ptr<uint16_t>(),
          total / 32);
      return {k0, k1, v0};
    }
    """
    mod = load_inline(
        name="test_qsa_sm90_12bit_roundtrip",
        cpp_sources="std::vector<torch::Tensor> run_12bit_roundtrip(torch::Tensor, torch::Tensor);",
        cuda_sources=cuda_src,
        functions=["run_12bit_roundtrip"],
        extra_include_paths=[include_dir],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        verbose=False,
    )

    # All 254 finite E4M3 codes (excluding 0x7f and 0xff NaN encodings) x all 16 E2M1 codes = 4,064 pairs.
    finite_e4m3 = [b for b in range(256) if (b & 0x7F) != 0x7F]
    assert len(finite_e4m3) == 254
    pairs_e2m1 = []
    pairs_e4m3 = []
    for sf_byte in finite_e4m3:
        for nib in range(16):
            pairs_e2m1.append(nib)
            pairs_e4m3.append(sf_byte)
    assert len(pairs_e2m1) == 4064

    # Test with two different lane permutations so every pair lands in both
    # direct slots (qid/vid 0..2) and reconstructed 4th slots (qid/vid == 3).
    for shift in (0, 3):
        e2m1_t = torch.tensor(
            pairs_e2m1[shift:] + pairs_e2m1[:shift], dtype=torch.uint8, device="cuda"
        )
        e4m3_t = torch.tensor(
            pairs_e4m3[shift:] + pairs_e4m3[:shift], dtype=torch.uint8, device="cuda"
        )
        k_unscaled, k_scaled, v_dec = mod.run_12bit_roundtrip(e2m1_t, e4m3_t)
        torch.cuda.synchronize()

        # Independent FP64 mathematical product cast to BF16 (exact for all 4,064 pairs).
        sf_vals = e4m3_t.view(torch.float8_e4m3fn).double()
        e2m1_lut = torch.tensor(_E2M1_TABLE, dtype=torch.float64, device="cuda")
        e2m1_vals = e2m1_lut[e2m1_t.long()]
        exact_fp64 = e2m1_vals * sf_vals
        ref_bf16 = exact_fp64.bfloat16()
        ref_bits = ref_bf16.view(torch.uint16)

        # Verify zero rounding error between FP64 product and BF16 representation.
        assert torch.equal(ref_bf16.double(), exact_fp64)

        # Verify bit-for-bit equality (including signed zero +0.0/-0.0 and subnormals)
        # for K unscaled, K with hoisted Q scaling, and V.
        assert torch.equal(k_unscaled, ref_bits), f"K unscaled mismatch (shift={shift})"
        assert torch.equal(k_scaled, ref_bits), f"K scaled-Q mismatch (shift={shift})"
        assert torch.equal(v_dec, ref_bits), f"V mismatch (shift={shift})"

    # Explicitly document and check E4M3 NaN (0x7f, 0xff) contract: neither this
    # 12-bit encoding nor e4m3x4_to_bf16x4_x2m120 in qsa_sparse_paged.cuh preserves
    # E4M3 NaN; both assume finite block scales produced by NVFP4 quantization.
    nan_e2m1 = torch.zeros(32, dtype=torch.uint8, device="cuda")
    nan_e2m1[0] = 2  # +1.0
    nan_e4m3 = torch.full((32,), 0x7F, dtype=torch.uint8, device="cuda")
    k_nan, _, v_nan = mod.run_12bit_roundtrip(nan_e2m1, nan_e4m3)
    torch.cuda.synchronize()
    # Masking BF16 NaN (0x7fc0) with payload 0x8ffc clears bits 14..12, so output is finite.
    assert torch.isfinite(k_nan.view(torch.bfloat16)).all()
    assert torch.isfinite(v_nan.view(torch.bfloat16)).all()


@pytest.mark.parametrize(
    "rows,page_size,layout,k_scale,v_scale,width",
    [
        (128, 16, "NHD", 1.0, 1.0, 512),
        (193, 16, "NHD_INTERLEAVED", 1.0, 1.0, 2051),
        (256, 64, "NHD_INTERLEAVED", 0.0019, 0.0034, 2051),
        (512, 2112, "NHD_INTERLEAVED", 1.0, 1.0, 2051),
        (512, 32, "HND", 0.0014, 0.0029, 2051),
        (256, 1, "NHD", 1.0, 1.0, 128),
        (2048, 2112, "NHD_INTERLEAVED", 1.0, 1.0, 2051),
    ],
)
def test_prefill_matches_generic_across_layouts_and_scales(
    monkeypatch, rows, page_size, layout, k_scale, v_scale, width
):
    num_reqs = 2
    seq_len = max(width, page_size * 2)
    tw = math.ceil(seq_len / page_size)
    nb = num_reqs * tw + 4
    seed = 2000 + rows + page_size * 7
    k_c, v_c, k_sf, v_sf, ks, vs = _make_nvfp4_cache(
        nb, page_size, 2, layout, seed, k_scale=k_scale, v_scale=v_scale
    )
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    q = torch.randn(
        rows, 16, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
    )
    gate = torch.randn_like(q) * 1.5
    table = (
        torch.randperm(nb, device="cuda", generator=g)[: num_reqs * tw]
        .view(num_reqs, tw)
        .int()
    )
    t2r = torch.randint(
        0, num_reqs, (rows,), dtype=torch.int32, device="cuda", generator=g
    )
    indices = torch.full((rows, width + 1), -1, dtype=torch.int32, device="cuda")
    counts = torch.randint(
        0, width + 1, (rows,), dtype=torch.int32, device="cuda", generator=g
    )
    counts[0] = 0
    counts[1] = 1
    counts[2] = min(width, seq_len)
    cols = torch.arange(width, dtype=torch.int32, device="cuda")[None, :]
    toks = torch.randint(
        0, seq_len, (rows, width), dtype=torch.int32, device="cuda", generator=g
    )
    indices[:, :width] = torch.where(cols < counts[:, None], toks, -1)
    indices[:, -1] = counts

    out_buf = torch.full_like(q, float("nan"))
    got, ref = _run_pair(
        monkeypatch,
        q,
        k_c,
        v_c,
        k_sf,
        v_sf,
        indices,
        table,
        t2r,
        gate,
        ks,
        vs,
        out=out_buf,
    )
    assert got.data_ptr() == out_buf.data_ptr()
    assert not got[0].any()
    _assert_close_to_generic(got, ref)
    assert _used_sm90_fast_path(
        lambda: qsa_sparse_paged_attention(
            q,
            k_c,
            v_c,
            indices,
            table,
            t2r,
            True,
            out_buf,
            ks,
            vs,
            output_gate=gate,
            k_sf=k_sf,
            v_sf=v_sf,
            backend="default",
        )
    )


def test_dispatch_guards_and_fallbacks(monkeypatch):
    """Verify unsupported configs and the env opt-out fall back cleanly without error."""
    rows, ps, width = 256, 64, 512
    nb = 16
    k_c, v_c, k_sf, v_sf, ks, vs = _make_nvfp4_cache(nb, ps, 2, "NHD_INTERLEAVED", 3001)
    g = torch.Generator(device="cuda").manual_seed(3002)
    q = torch.randn(
        rows, 16, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
    )
    gate = torch.randn_like(q)
    table = torch.arange(8, dtype=torch.int32, device="cuda").view(2, 4)
    t2r = torch.randint(0, 2, (rows,), dtype=torch.int32, device="cuda", generator=g)
    indices = torch.randint(
        0, 4 * ps, (rows, width + 1), dtype=torch.int32, device="cuda", generator=g
    )
    indices[:, -1] = width

    # 1. Decode fallback (use_prefill_config=False)
    assert not _used_sm90_fast_path(
        lambda: qsa_sparse_paged_attention(
            q,
            k_c,
            v_c,
            indices,
            table,
            t2r,
            False,
            None,
            ks,
            vs,
            output_gate=gate,
            k_sf=k_sf,
            v_sf=v_sf,
            backend="default",
        )
    )

    # 2. Explicit opt-out env var
    monkeypatch.setenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", "1")
    assert not _used_sm90_fast_path(
        lambda: qsa_sparse_paged_attention(
            q,
            k_c,
            v_c,
            indices,
            table,
            t2r,
            True,
            None,
            ks,
            vs,
            output_gate=gate,
            k_sf=k_sf,
            v_sf=v_sf,
            backend="default",
        )
    )
    monkeypatch.delenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", raising=False)

    # 3. Rows < 128 fallback
    assert not _used_sm90_fast_path(
        lambda: qsa_sparse_paged_attention(
            q[:64],
            k_c,
            v_c,
            indices[:64],
            table,
            t2r[:64],
            True,
            None,
            ks,
            vs,
            output_gate=gate[:64],
            k_sf=k_sf,
            v_sf=v_sf,
            backend="default",
        )
    )

    # 4. Non-G=8 fallback (G=12)
    q12 = torch.randn(
        rows, 24, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
    )
    g12 = torch.randn_like(q12)
    assert not _used_sm90_fast_path(
        lambda: qsa_sparse_paged_attention(
            q12,
            k_c,
            v_c,
            indices,
            table,
            t2r,
            True,
            None,
            ks,
            vs,
            output_gate=g12,
            k_sf=k_sf,
            v_sf=v_sf,
            backend="default",
        )
    )

    # 5. Workspace-cap (>160K token-heads) fallback
    k_big, v_big, ksf_big, vsf_big, ks_b, vs_b = _make_nvfp4_cache(
        100, 2112, 2, "NHD_INTERLEAVED", 3009
    )
    bt_big = torch.arange(90, dtype=torch.int32, device="cuda").view(1, 90)
    t2r_big = torch.zeros(rows, dtype=torch.int32, device="cuda")
    assert not _used_sm90_fast_path(
        lambda: qsa_sparse_paged_attention(
            q,
            k_big,
            v_big,
            indices,
            bt_big,
            t2r_big,
            True,
            None,
            ks_b,
            vs_b,
            output_gate=gate,
            k_sf=ksf_big,
            v_sf=vsf_big,
            backend="default",
        )
    )
    got_big, ref_big = _run_pair(
        monkeypatch,
        q,
        k_big,
        v_big,
        ksf_big,
        vsf_big,
        indices,
        bt_big,
        t2r_big,
        gate,
        ks_b,
        vs_b,
    )
    torch.testing.assert_close(got_big, ref_big, rtol=0, atol=0)


def test_large_pool_prefix_sharing_and_invalid_mappings(monkeypatch):
    """Exercise logical table-order expansion (table.numel() < num_blocks) with
    shared physical blocks (prefix caching) and invalid (-1 / OOB) entries."""
    rows, ps, width = 256, 64, 512
    nb = 96  # larger pool triggers logical=True (table.numel()=16 < 96)
    k_c, v_c, k_sf, v_sf, ks, vs = _make_nvfp4_cache(nb, ps, 2, "NHD_INTERLEAVED", 4001)
    g = torch.Generator(device="cuda").manual_seed(4002)
    q = torch.randn(
        rows, 16, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
    )
    gate = torch.randn_like(q)
    table = torch.tensor(
        [
            [3, 7, 11, -1, 15, 19, 23, 27],
            [3, 7, 31, 150, 35, 39, -1, 43],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    t2r = torch.cat(
        [torch.zeros(128, dtype=torch.int32), torch.ones(128, dtype=torch.int32)]
    ).cuda()
    t2r[5] = -1
    t2r[130] = 5
    indices = torch.randint(
        0, 8 * ps + 16, (rows, width + 1), dtype=torch.int32, device="cuda", generator=g
    )
    indices[:, -1] = width
    indices[0, :width] = torch.arange(width, dtype=torch.int32, device="cuda")

    got, ref = _run_pair(
        monkeypatch, q, k_c, v_c, k_sf, v_sf, indices, table, t2r, gate, ks, vs
    )
    assert not got[5].any() and not got[130].any()
    _assert_close_to_generic(got, ref)
    assert _used_sm90_fast_path(
        lambda: qsa_sparse_paged_attention(
            q,
            k_c,
            v_c,
            indices,
            table,
            t2r,
            True,
            None,
            ks,
            vs,
            output_gate=gate,
            k_sf=k_sf,
            v_sf=v_sf,
            backend="default",
        )
    )


def test_causal_prefix_false_positive_and_extreme_q_guard(monkeypatch):
    """Verify: (a) single-index mutation inside a causal prefix rejects the prefix
    fast path on-device; (b) |q| > 2^16 triggers the Q-rebias overflow guard."""
    rows, ps, width = 512, 2112, 2051
    nb = 20
    k_c, v_c, k_sf, v_sf, ks, vs = _make_nvfp4_cache(nb, ps, 2, "NHD_INTERLEAVED", 5001)
    g = torch.Generator(device="cuda").manual_seed(5002)
    q = torch.randn(
        rows, 16, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
    )
    # Half rows have |q| > 2^16 to stress both guarded and unguarded warp paths
    q[:256] = (q[:256].float() * 1e5).clamp(-1e20, 1e20).to(torch.bfloat16)
    gate = torch.randn_like(q)
    table = torch.tensor(
        [[2, 5, 8, 11, 14, 17, 1, 4]], dtype=torch.int32, device="cuda"
    )
    t2r = torch.zeros(rows, dtype=torch.int32, device="cuda")

    indices = torch.full((rows, width + 1), -1, dtype=torch.int32, device="cuda")
    cols = torch.arange(width, dtype=torch.int32, device="cuda")[None, :]
    counts = torch.arange(1, rows + 1, dtype=torch.int32, device="cuda")
    indices[:, :width] = torch.where(cols < counts[:, None], cols, -1)
    indices[:, -1] = counts
    indices[127, 63] = 200  # corrupt one entry inside a paired prefix group

    got, ref = _run_pair(
        monkeypatch, q, k_c, v_c, k_sf, v_sf, indices, table, t2r, gate, ks, vs
    )
    _assert_close_to_generic(got, ref)


def test_cuda_graph_replay_mutated_inputs_and_kv(monkeypatch):
    """Capture the SM90 fast path in a CUDA graph, then mutate Q, gate, indices,
    and K/V cache bytes in-place to prove workspace is recomputed every replay."""
    rows, ps, width = 512, 2112, 2051
    nb = 8
    k_c, v_c, k_sf, v_sf, ks, vs = _make_nvfp4_cache(nb, ps, 2, "NHD_INTERLEAVED", 6001)
    g = torch.Generator(device="cuda").manual_seed(6002)
    q = torch.randn(
        rows, 16, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
    )
    gate = torch.randn_like(q)
    table = torch.arange(4, dtype=torch.int32, device="cuda").view(2, 2)
    t2r = torch.randint(0, 2, (rows,), dtype=torch.int32, device="cuda", generator=g)
    indices = torch.randint(
        0, 2 * ps, (rows, width + 1), dtype=torch.int32, device="cuda", generator=g
    )
    indices[:, -1] = width
    out = torch.empty_like(q)

    monkeypatch.delenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", raising=False)
    for _ in range(2):
        qsa_sparse_paged_attention(
            q,
            k_c,
            v_c,
            indices,
            table,
            t2r,
            True,
            out,
            ks,
            vs,
            output_gate=gate,
            k_sf=k_sf,
            v_sf=v_sf,
            backend="default",
        )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        qsa_sparse_paged_attention(
            q,
            k_c,
            v_c,
            indices,
            table,
            t2r,
            True,
            out,
            ks,
            vs,
            output_gate=gate,
            k_sf=k_sf,
            v_sf=v_sf,
            backend="default",
        )
    torch.cuda.synchronize()

    # Mutate all inputs AND K/V cache in-place before replay
    q.copy_(torch.randn_like(q))
    gate.copy_(torch.randn_like(gate))
    indices[:, :width].copy_(
        torch.randint(0, 2 * ps, (rows, width), dtype=torch.int32, device="cuda")
    )
    k_c.bitwise_xor_(0x11)
    v_c.bitwise_xor_(0x22)
    graph.replay()
    torch.cuda.synchronize()

    eager, generic_ref = _run_pair(
        monkeypatch, q, k_c, v_c, k_sf, v_sf, indices, table, t2r, gate, ks, vs
    )
    torch.testing.assert_close(out, eager, rtol=0, atol=0)
    _assert_close_to_generic(out, generic_ref)


def test_concurrent_streams_isolation(monkeypatch):
    """Verify two concurrent CUDA streams produce exact outputs without workspace interference."""
    monkeypatch.delenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", raising=False)
    rows, ps, width = 512, 64, 512
    nb = 16
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    inputs = []
    for seed in (7001, 7009):
        k_c, v_c, k_sf, v_sf, ks, vs = _make_nvfp4_cache(
            nb, ps, 2, "NHD_INTERLEAVED", seed
        )
        g = torch.Generator(device="cuda").manual_seed(seed + 1)
        q = torch.randn(
            rows, 16, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
        )
        gate = torch.randn_like(q)
        table = torch.arange(8, dtype=torch.int32, device="cuda").view(2, 4)
        t2r = torch.randint(
            0, 2, (rows,), dtype=torch.int32, device="cuda", generator=g
        )
        indices = torch.randint(
            0, 4 * ps, (rows, width + 1), dtype=torch.int32, device="cuda", generator=g
        )
        indices[:, -1] = width
        inputs.append((q, k_c, v_c, k_sf, v_sf, indices, table, t2r, gate, ks, vs))

    torch.cuda.synchronize()
    with torch.cuda.stream(s1):
        out1 = qsa_sparse_paged_attention(
            inputs[0][0],
            inputs[0][1],
            inputs[0][2],
            inputs[0][5],
            inputs[0][6],
            inputs[0][7],
            True,
            None,
            inputs[0][9],
            inputs[0][10],
            output_gate=inputs[0][8],
            k_sf=inputs[0][3],
            v_sf=inputs[0][4],
            backend="default",
        )
    with torch.cuda.stream(s2):
        out2 = qsa_sparse_paged_attention(
            inputs[1][0],
            inputs[1][1],
            inputs[1][2],
            inputs[1][5],
            inputs[1][6],
            inputs[1][7],
            True,
            None,
            inputs[1][9],
            inputs[1][10],
            output_gate=inputs[1][8],
            k_sf=inputs[1][3],
            v_sf=inputs[1][4],
            backend="default",
        )
    torch.cuda.synchronize()

    for out, inp in ((out1, inputs[0]), (out2, inputs[1])):
        _, ref = _run_pair(monkeypatch, *inp)
        _assert_close_to_generic(out, ref)


def test_ineligible_configs_do_not_initialize_sm90_jit_module(monkeypatch):
    """Clearly unsupported configurations must fall back before loading or
    compiling the specialized SM90 JIT module."""
    import flashinfer.sparse as fi_sparse

    def _fail_if_loaded():
        raise AssertionError(
            "SM90 JIT module must not be initialized for ineligible calls"
        )

    monkeypatch.setattr(
        fi_sparse, "get_qsa_sparse_paged_sm90_nvfp4_module", _fail_if_loaded
    )
    monkeypatch.delenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", raising=False)

    rows, ps, width = 256, 64, 512
    nb = 16
    k_c, v_c, k_sf, v_sf, ks, vs = _make_nvfp4_cache(nb, ps, 2, "NHD_INTERLEAVED", 8001)
    g = torch.Generator(device="cuda").manual_seed(8002)
    q = torch.randn(
        rows, 16, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
    )
    gate = torch.randn_like(q)
    table = torch.arange(8, dtype=torch.int32, device="cuda").view(2, 4)
    t2r = torch.randint(0, 2, (rows,), dtype=torch.int32, device="cuda", generator=g)
    indices = torch.randint(
        0, 4 * ps, (rows, width + 1), dtype=torch.int32, device="cuda", generator=g
    )
    indices[:, -1] = width

    # 1. Decode (use_prefill_config=False)
    out = qsa_sparse_paged_attention(
        q,
        k_c,
        v_c,
        indices,
        table,
        t2r,
        False,
        None,
        ks,
        vs,
        output_gate=gate,
        k_sf=k_sf,
        v_sf=v_sf,
        backend="default",
    )
    assert torch.isfinite(out).all()

    # 2. Rows < 128
    out = qsa_sparse_paged_attention(
        q[:64],
        k_c,
        v_c,
        indices[:64],
        table,
        t2r[:64],
        True,
        None,
        ks,
        vs,
        output_gate=gate[:64],
        k_sf=k_sf,
        v_sf=v_sf,
        backend="default",
    )
    assert torch.isfinite(out).all()

    # 3. Non-G=8 (G=12)
    q12 = torch.randn(
        rows, 24, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
    )
    g12 = torch.randn_like(q12)
    out = qsa_sparse_paged_attention(
        q12,
        k_c,
        v_c,
        indices,
        table,
        t2r,
        True,
        None,
        ks,
        vs,
        output_gate=g12,
        k_sf=k_sf,
        v_sf=v_sf,
        backend="default",
    )
    assert torch.isfinite(out).all()

    # 4. Non-contiguous q
    q_padded = torch.randn(
        rows, 17, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
    )
    q_noncontig = q_padded[:, :16, :]
    assert not q_noncontig.is_contiguous()
    out = qsa_sparse_paged_attention(
        q_noncontig,
        k_c,
        v_c,
        indices,
        table,
        t2r,
        True,
        None,
        ks,
        vs,
        output_gate=gate,
        k_sf=k_sf,
        v_sf=v_sf,
        backend="default",
    )
    assert torch.isfinite(out).all()

    # 5. out aliasing q
    q_alias = q.clone()
    out = qsa_sparse_paged_attention(
        q_alias,
        k_c,
        v_c,
        indices,
        table,
        t2r,
        True,
        q_alias,
        ks,
        vs,
        output_gate=gate,
        k_sf=k_sf,
        v_sf=v_sf,
        backend="default",
    )
    assert out.data_ptr() == q_alias.data_ptr() and torch.isfinite(out).all()

    # 6. Workspace-cap (>160K token-heads)
    k_big, v_big, ksf_big, vsf_big, ks_b, vs_b = _make_nvfp4_cache(
        100, 2112, 2, "NHD_INTERLEAVED", 8009
    )
    bt_big = torch.arange(90, dtype=torch.int32, device="cuda").view(1, 90)
    t2r_big = torch.zeros(rows, dtype=torch.int32, device="cuda")
    out = qsa_sparse_paged_attention(
        q,
        k_big,
        v_big,
        indices,
        bt_big,
        t2r_big,
        True,
        None,
        ks_b,
        vs_b,
        output_gate=gate,
        k_sf=ksf_big,
        v_sf=vsf_big,
        backend="default",
    )
    assert torch.isfinite(out).all()

    # 7. Opt-out environment variable
    monkeypatch.setenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", "1")
    out = qsa_sparse_paged_attention(
        q,
        k_c,
        v_c,
        indices,
        table,
        t2r,
        True,
        None,
        ks,
        vs,
        output_gate=gate,
        k_sf=k_sf,
        v_sf=v_sf,
        backend="default",
    )
    assert torch.isfinite(out).all()
