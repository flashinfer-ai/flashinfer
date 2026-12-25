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

import importlib.util
import math
import shutil
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from packaging.version import Version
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
    sm_scale=None,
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
        sm_scale=sm_scale,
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
        sm_scale=sm_scale,
        backend="default",
    )
    monkeypatch.delenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", raising=False)
    return got, ref


def _sm90_kernel_names(fn) -> list[str]:
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    return [
        e.key
        for e in prof.events()
        if getattr(e, "device_type", None) == torch.profiler.DeviceType.CUDA
        and "qsa_sparse_paged_sm90" in e.key
    ]


def _used_sm90_fast_path(fn) -> bool:
    return bool(_sm90_kernel_names(fn))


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
    from flashinfer.jit import env as jit_env

    include_dir = str(jit_env.FLASHINFER_INCLUDE_DIR)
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


def test_paired_prefix_false_positive_guard(monkeypatch):
    """Verify paired-prefix dispatch actually runs and rejects a single-index
    mutation inside a causal prefix on-device via identity_prefixes."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    nh = 4
    ps = 2112
    width = 2051
    rows = max(128, ((2 * sms + nh - 1) // nh) * 8)
    assert rows <= ps and rows % 8 == 0
    nb = 4
    k_c, v_c, k_sf, v_sf, ks, vs = _make_nvfp4_cache(
        nb, ps, nh, "NHD_INTERLEAVED", 5001
    )
    g = torch.Generator(device="cuda").manual_seed(5002)
    q = torch.randn(
        rows, 8 * nh, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
    )
    gate = torch.randn_like(q)
    # 1 page of 2112 tokens <= 2 * width (4102) with tiles >= 2 * sms selects
    # attend<2, 4, Packing::Plain, true, true> (the paired-prefix kernel).
    table = torch.tensor([[2]], dtype=torch.int32, device="cuda")
    t2r = torch.zeros(rows, dtype=torch.int32, device="cuda")

    clean_indices = torch.full((rows, width + 1), -1, dtype=torch.int32, device="cuda")
    cols = torch.arange(width, dtype=torch.int32, device="cuda")[None, :]
    counts = torch.arange(1, rows + 1, dtype=torch.int32, device="cuda")
    clean_indices[:, :width] = torch.where(cols < counts[:, None], cols, -1)
    clean_indices[:, -1] = counts

    mutated_indices = clean_indices.clone()
    mutated_indices[127, 63] = (
        200  # corrupt one entry inside CTA tile 15 (rows 120..127)
    )
    # Bias row 127's query toward token 200 so a missed prefix check visibly fails.
    q[127] = torch.full_like(q[127], 0.5)

    monkeypatch.delenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", raising=False)
    knames = _sm90_kernel_names(
        lambda: qsa_sparse_paged_attention(
            q,
            k_c,
            v_c,
            mutated_indices,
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
    assert any("attend<2, 4," in k and "true, true>" in k for k in knames), (
        f"Expected paired-prefix attend<2, 4, ..., true, true>, got: {knames}"
    )

    got_mut, ref_mut = _run_pair(
        monkeypatch, q, k_c, v_c, k_sf, v_sf, mutated_indices, table, t2r, gate, ks, vs
    )
    got_clean, ref_clean = _run_pair(
        monkeypatch, q, k_c, v_c, k_sf, v_sf, clean_indices, table, t2r, gate, ks, vs
    )
    _assert_close_to_generic(got_mut, ref_mut)
    _assert_close_to_generic(got_clean, ref_clean)
    # Ensure the single-index mutation genuinely affects row 127's output.
    assert (ref_mut[127] - ref_clean[127]).abs().max().item() > 1e-2
    torch.testing.assert_close(got_mut[127], ref_mut[127], rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("expected_packing", ["K", "KV"])
def test_packed_k_q_rebias_guard(monkeypatch, expected_packing):
    """Verify packed-K dispatch (Packing::K and Packing::KV) actually runs and
    triggers the Q-rebias guard for |q| >= 2^16 and subnormal BF16 values."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    nh = 2
    min_rows = max(512, (((3 * sms // 4) + nh - 1) // nh) * 8)
    if expected_packing == "KV":
        # pages=40 > 32, entries=40 <= 8*width -> Packing::KV (enum value 3)
        rows, ps, width, reqs, pages, nb = min_rows, 64, 512, 1, 40, 44
        packing_enum = "(flashinfer::qsa_sparse_paged_sm90::Packing)3"
    else:
        # pages=40 > 32, entries=2400 > 8*width (2048) -> Packing::K (enum value 1)
        rows, ps, width, reqs, pages, nb = max(min_rows, 640), 16, 256, 60, 40, 2404
        packing_enum = "(flashinfer::qsa_sparse_paged_sm90::Packing)1"

    k_c, v_c, k_sf, v_sf, _, vs = _make_nvfp4_cache(
        nb, ps, nh, "NHD_INTERLEAVED", 5101 if expected_packing == "KV" else 5102
    )
    # Use a small k_scale so |q| ~ 1e5 produces finite softmax scores on the generic path,
    # while an unguarded q * 2^112 in BF16 would overflow to inf/NaN.
    ks = 1e-6
    g = torch.Generator(device="cuda").manual_seed(5103)
    q = torch.randn(
        rows, 8 * nh, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
    )
    # Mix three row regimes: large |q| >= 2^16 (overflow guard), subnormal BF16
    # (subnormal guard), and ordinary |q| < 2^16 (ScaledQ=true fast path).
    n_large = rows // 3
    n_sub = rows // 6
    q[:n_large] = (q[:n_large].float() * 1e5).clamp(-1e6, 1e6).to(torch.bfloat16)
    q[n_large : n_large + n_sub] = torch.tensor(
        2.0**-130, dtype=torch.bfloat16, device="cuda"
    )
    gate = torch.randn_like(q)
    table = (
        torch.randperm(nb, device="cuda", generator=g)[: reqs * pages]
        .view(reqs, pages)
        .int()
    )
    t2r = torch.randint(0, reqs, (rows,), dtype=torch.int32, device="cuda", generator=g)
    indices = torch.randint(
        0, pages * ps, (rows, width + 1), dtype=torch.int32, device="cuda", generator=g
    )
    indices[:, -1] = width

    monkeypatch.delenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", raising=False)
    knames = _sm90_kernel_names(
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
    assert any("expand<1, true," in k for k in knames), (
        f"Expected packed-K expand<1, true, ...>, got: {knames}"
    )
    assert any("attend<1, 8," in k and packing_enum in k for k in knames), (
        f"Expected attend<1, 8, {packing_enum}, ...>, got: {knames}"
    )

    got, ref = _run_pair(
        monkeypatch, q, k_c, v_c, k_sf, v_sf, indices, table, t2r, gate, ks, vs
    )
    assert torch.isfinite(ref).all()
    _assert_close_to_generic(got, ref)


def test_sm_scale_and_scale_bounds(monkeypatch):
    """Verify explicit sm_scale, score_scale bounds under _QSA_MAX_SCORE_SCALE,
    large v_scale, and clean fallback for k_scale=0.0 or out-of-FP32 v_scale."""
    rows, ps, width, nb, nh = 256, 64, 512, 16, 2
    k_c, v_c, k_sf, v_sf, ks, vs = _make_nvfp4_cache(
        nb, ps, nh, "NHD_INTERLEAVED", 5150
    )
    g = torch.Generator(device="cuda").manual_seed(5151)
    q = torch.randn(
        rows, 8 * nh, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
    )
    gate = torch.randn_like(q)
    table = torch.arange(8, dtype=torch.int32, device="cuda").view(2, 4)
    t2r = torch.randint(0, 2, (rows,), dtype=torch.int32, device="cuda", generator=g)
    indices = torch.randint(
        0, 4 * ps, (rows, width + 1), dtype=torch.int32, device="cuda", generator=g
    )
    indices[:, -1] = width

    # 1. Explicit sm_scale values (below, equal to, and above 1/sqrt(256)).
    monkeypatch.delenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", raising=False)
    for sm_scale in (0.03, 1.0 / math.sqrt(HEAD_DIM), 0.1):
        assert _used_sm90_fast_path(
            lambda sc=sm_scale: qsa_sparse_paged_attention(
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
                sm_scale=sc,
                backend="default",
            )
        )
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
            sm_scale=sm_scale,
        )
        _assert_close_to_generic(got, ref)

    # Explicit sm_scale = 1/sqrt(256) must match sm_scale=None bitwise on SM90.
    out_none = qsa_sparse_paged_attention(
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
        sm_scale=None,
        backend="default",
    )
    out_default = qsa_sparse_paged_attention(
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
        sm_scale=1.0 / math.sqrt(HEAD_DIM),
        backend="default",
    )
    assert torch.equal(out_none.view(torch.int16), out_default.view(torch.int16))

    # 2. Boundary score_scale values ([2^-126, 2^16]) and large v_scale (2^118).
    q_unit = torch.zeros(rows, 8 * nh, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    q_unit[:, :, 0] = 1.0
    gate_zero = torch.zeros_like(q_unit)
    buf = torch.zeros(nb, 2, ps, nh, 144, dtype=torch.uint8, device="cuda")
    k_u, v_u = buf[:, 0, ..., :128], buf[:, 1, ..., :128]
    ksf_u = buf[:, 0, ..., 128:].view(torch.float8_e4m3fn)
    vsf_u = buf[:, 1, ..., 128:].view(torch.float8_e4m3fn)
    k_u[..., 0] = 0x02  # dim 0 = 1.0, dim 1 = 0.0 -> Q.K = 1.0
    v_u[..., :] = 0x44  # all dims = 2.0
    ksf_u.fill_(1.0)
    vsf_u.fill_(1.0)
    idx_one = torch.full((rows, width + 1), -1, dtype=torch.int32, device="cuda")
    idx_one[:, 0] = 0
    idx_one[:, -1] = 1

    ks_max = math.nextafter((2.0**16) * math.sqrt(HEAD_DIM) / math.log2(math.e), 0.0)
    ks_min = math.nextafter(
        torch.finfo(torch.float32).tiny * math.sqrt(HEAD_DIM) / math.log2(math.e),
        math.inf,
    )
    for ks_edge, vs_edge in ((ks_max, 1.0), (ks_min, 1.0), (1.0, 2.0**118)):
        assert _used_sm90_fast_path(
            lambda kse=ks_edge, vse=vs_edge: qsa_sparse_paged_attention(
                q_unit,
                k_u,
                v_u,
                idx_one,
                table,
                t2r,
                True,
                None,
                kse,
                vse,
                output_gate=gate_zero,
                k_sf=ksf_u,
                v_sf=vsf_u,
                backend="default",
            )
        )
        got_e, ref_e = _run_pair(
            monkeypatch,
            q_unit,
            k_u,
            v_u,
            ksf_u,
            vsf_u,
            idx_one,
            table,
            t2r,
            gate_zero,
            ks_edge,
            vs_edge,
        )
        assert torch.isfinite(got_e).all() and torch.isfinite(ref_e).all()
        torch.testing.assert_close(got_e, ref_e, rtol=2e-2, atol=2e-2)

    # 3. k_scale=0.0 and out-of-FP32 v_scale=1e39 decline cleanly to generic.
    for ks_fb, vs_fb in ((0.0, 1.0), (1.0, 1e39)):
        assert not _used_sm90_fast_path(
            lambda ksf=ks_fb, vsf=vs_fb: qsa_sparse_paged_attention(
                q_unit,
                k_u,
                v_u,
                idx_one,
                table,
                t2r,
                True,
                None,
                ksf,
                vsf,
                output_gate=gate_zero,
                k_sf=ksf_u,
                v_sf=vsf_u,
                backend="default",
            )
        )
        got_fb, ref_fb = _run_pair(
            monkeypatch,
            q_unit,
            k_u,
            v_u,
            ksf_u,
            vsf_u,
            idx_one,
            table,
            t2r,
            gate_zero,
            ks_fb,
            vs_fb,
        )
        torch.testing.assert_close(got_fb, ref_fb, rtol=0, atol=0)


def test_low_logits_below_neg_1e20_and_all_masked_tiles(monkeypatch):
    """Verify -inf sentinel keeps exact softmax when all valid scaled logits are
    far below -1e20, and avoids NaN on leading all-masked tiles or all-masked rows
    across both attend_row and paired-prefix paths."""
    # (a) attend_row path: all valid logits << -1e20, leading masked tiles, and all-masked rows.
    rows, ps, width, nb, nh = 256, 64, 512, 16, 2
    q = torch.full(
        (rows, 8 * nh, HEAD_DIM), -(2.0**60), dtype=torch.bfloat16, device="cuda"
    )
    gate = torch.zeros_like(q)
    buf = torch.zeros(nb, 2, ps, nh, 144, dtype=torch.uint8, device="cuda")
    k_c, v_c = buf[:, 0, ..., :128], buf[:, 1, ..., :128]
    k_sf = buf[:, 0, ..., 128:].view(torch.float8_e4m3fn)
    v_sf = buf[:, 1, ..., 128:].view(torch.float8_e4m3fn)
    k_c.fill_(0x22)  # +1.0 everywhere -> Q.K = -256 * 2^60 = -2^68
    v_c.fill_(0x44)  # +2.0 everywhere
    k_sf.fill_(1.0)
    v_sf.fill_(1.0)
    table = torch.arange(8, dtype=torch.int32, device="cuda").view(2, 4)
    t2r = torch.zeros(rows, dtype=torch.int32, device="cuda")

    indices = torch.full((rows, width + 1), -1, dtype=torch.int32, device="cuda")
    # Row 0: count > 0, but every entry is -1 (all-masked row -> exact 0, no NaN).
    indices[0, -1] = 64
    # Row 1: first two 16-token tiles are completely masked (-1), valid low-logit tokens in tile 2.
    indices[1, 32:48] = torch.arange(16, dtype=torch.int32, device="cuda")
    indices[1, -1] = 48
    # Remaining rows: valid low-logit tokens from tile 0.
    indices[2:, :32] = torch.arange(32, dtype=torch.int32, device="cuda")
    indices[2:, -1] = 32

    # score_scale = 2^8 * log2(e) * 2^4 -> scaled logits ~= -1.6e24 << -1e20.
    ks_low, sm_low = 2.0**8, 2.0**4
    monkeypatch.delenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", raising=False)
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
            ks_low,
            1.0,
            output_gate=gate,
            k_sf=k_sf,
            v_sf=v_sf,
            sm_scale=sm_low,
            backend="default",
        )
    )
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
        ks_low,
        1.0,
        sm_scale=sm_low,
    )
    assert torch.isfinite(got).all()
    assert not got[0].any()
    # V=2.0, sigmoid(0)=0.5 -> valid rows must equal 1.0 (not 0.0 from a -1e20 sentinel).
    torch.testing.assert_close(got[1:], torch.ones_like(got[1:]), rtol=1e-2, atol=1e-2)
    _assert_close_to_generic(got, ref)

    # (b) Paired-prefix path (prefix_pair): all valid logits << -1e20.
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    nh_p = 4
    ps_p = 2112
    width_p = 2051
    rows_p = max(128, ((2 * sms + nh_p - 1) // nh_p) * 8)
    buf_p = torch.zeros(2, 2, ps_p, nh_p, 144, dtype=torch.uint8, device="cuda")
    kp, vp = buf_p[:, 0, ..., :128], buf_p[:, 1, ..., :128]
    ksfp = buf_p[:, 0, ..., 128:].view(torch.float8_e4m3fn)
    vsfp = buf_p[:, 1, ..., 128:].view(torch.float8_e4m3fn)
    kp.fill_(0x22)
    vp.fill_(0x44)
    ksfp.fill_(1.0)
    vsfp.fill_(1.0)
    qp = torch.full(
        (rows_p, 8 * nh_p, HEAD_DIM), -(2.0**60), dtype=torch.bfloat16, device="cuda"
    )
    gp = torch.zeros_like(qp)
    table_p = torch.tensor([[0]], dtype=torch.int32, device="cuda")
    t2r_p = torch.zeros(rows_p, dtype=torch.int32, device="cuda")
    idx_p = torch.full((rows_p, width_p + 1), -1, dtype=torch.int32, device="cuda")
    cols_p = torch.arange(width_p, dtype=torch.int32, device="cuda")[None, :]
    counts_p = torch.arange(1, rows_p + 1, dtype=torch.int32, device="cuda")
    idx_p[:, :width_p] = torch.where(cols_p < counts_p[:, None], cols_p, -1)
    idx_p[:, -1] = counts_p

    knames = _sm90_kernel_names(
        lambda: qsa_sparse_paged_attention(
            qp,
            kp,
            vp,
            idx_p,
            table_p,
            t2r_p,
            True,
            None,
            ks_low,
            1.0,
            output_gate=gp,
            k_sf=ksfp,
            v_sf=vsfp,
            sm_scale=sm_low,
            backend="default",
        )
    )
    assert any("attend<2, 4," in k and "true, true>" in k for k in knames), (
        f"Expected paired-prefix attend<2, 4, ..., true, true>, got: {knames}"
    )
    got_p, ref_p = _run_pair(
        monkeypatch,
        qp,
        kp,
        vp,
        ksfp,
        vsfp,
        idx_p,
        table_p,
        t2r_p,
        gp,
        ks_low,
        1.0,
        sm_scale=sm_low,
    )
    assert torch.isfinite(got_p).all()
    torch.testing.assert_close(got_p, torch.ones_like(got_p), rtol=1e-2, atol=1e-2)
    _assert_close_to_generic(got_p, ref_p)


def test_aot_registration_and_no_jit_fallback(monkeypatch, tmp_path):
    """Verify: (a) AOT registers gen_qsa_sparse_paged_sm90_nvfp4_module iff sm90;
    (b) FLASHINFER_DISABLE_JIT=1 with only the generic AOT artifact falls back to
    generic cleanly; (c) post-launch try_run errors are not silently caught."""
    import flashinfer.sparse as fi_sparse
    from flashinfer import aot
    from flashinfer.jit import comm as jit_comm
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.qsa_sparse_paged import gen_qsa_sparse_paged_module

    # (a) AOT registration check across SM targets (stubbed generators, fast).
    with monkeypatch.context() as mp:
        for mod in (aot, jit_comm):
            for attr in dir(mod):
                if (
                    attr.startswith("gen_")
                    and "_module" in attr
                    and attr != "gen_all_modules"
                ):
                    spec = SimpleNamespace(name=attr)
                    result = [spec] if attr.endswith("_modules") else spec
                    mp.setattr(
                        mod, attr, lambda *args, _result=result, **kwargs: _result
                    )
        mp.setattr(aot, "_gen_blackwell_bf16_bmm_aot_specs", lambda caps: [])
        mp.setattr(aot, "get_cuda_version", lambda: Version("13.0"))

        def _registered(caps):
            return {
                s.name
                for s in aot.gen_all_modules(
                    [],
                    [],
                    [],
                    [],
                    [False],
                    [],
                    caps,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                )
            }

        assert "gen_qsa_sparse_paged_sm90_nvfp4_module" in _registered({"sm90": True})
        for other in ("sm80", "sm100", "sm110", "sm120"):
            assert "gen_qsa_sparse_paged_sm90_nvfp4_module" not in _registered(
                {other: True}
            )

    # (b) No-JIT fallback with ONLY generic AOT artifact present.
    spec_generic = gen_qsa_sparse_paged_module()
    spec_generic.build_and_load()
    generic_lib = spec_generic.get_library_path()
    assert generic_lib.exists()
    aot_dir = tmp_path / "aot"
    generic_dir = aot_dir / spec_generic.name
    generic_dir.mkdir(parents=True)
    shutil.copy2(generic_lib, generic_dir / generic_lib.name)

    rows, ps, width, nb, nh = 256, 64, 512, 16, 2
    k_c, v_c, k_sf, v_sf, ks, vs = _make_nvfp4_cache(
        nb, ps, nh, "NHD_INTERLEAVED", 5201
    )
    g = torch.Generator(device="cuda").manual_seed(5202)
    q = torch.randn(
        rows, 8 * nh, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
    )
    gate = torch.randn_like(q)
    table = torch.arange(8, dtype=torch.int32, device="cuda").view(2, 4)
    t2r = torch.randint(0, 2, (rows,), dtype=torch.int32, device="cuda", generator=g)
    indices = torch.randint(
        0, 4 * ps, (rows, width + 1), dtype=torch.int32, device="cuda", generator=g
    )
    indices[:, -1] = width

    _, ref_generic = _run_pair(
        monkeypatch, q, k_c, v_c, k_sf, v_sf, indices, table, t2r, gate, ks, vs
    )

    try:
        fi_sparse.get_qsa_sparse_paged_module.cache_clear()
        fi_sparse.get_qsa_sparse_paged_sm90_nvfp4_module.cache_clear()
        with monkeypatch.context() as mp:
            mp.setattr(jit_env, "FLASHINFER_AOT_DIR", aot_dir)
            mp.setattr(jit_env, "FLASHINFER_AOT_PROVIDERS", ())
            mp.setenv("FLASHINFER_DISABLE_JIT", "1")
            mp.delenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", raising=False)
            out_no_jit = qsa_sparse_paged_attention(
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
            torch.testing.assert_close(out_no_jit, ref_generic, rtol=0, atol=0)
    finally:
        fi_sparse.get_qsa_sparse_paged_module.cache_clear()
        fi_sparse.get_qsa_sparse_paged_sm90_nvfp4_module.cache_clear()

    # (c) Post-launch try_run error must NOT be silently caught as a fallback.
    class _FailingSm90Module:
        def try_run(self, *args, **kwargs):
            raise RuntimeError("simulated post-launch CUDA error")

    with monkeypatch.context() as mp:
        mp.setattr(
            fi_sparse,
            "get_qsa_sparse_paged_sm90_nvfp4_module",
            lambda: _FailingSm90Module(),
        )
        mp.delenv("FLASHINFER_DISABLE_QSA_SM90_NVFP4_PREFILL", raising=False)
        with pytest.raises(RuntimeError, match="simulated post-launch CUDA error"):
            qsa_sparse_paged_attention(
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


def test_benchmark_cupti_fallback_reporting(monkeypatch):
    """Verify the benchmark does not label fallback CUDA-event timings as CUPTI."""
    bench_path = (
        Path(__file__).resolve().parents[2]
        / "benchmarks"
        / "bench_qsa_sparse_paged_attention.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_bench_qsa_sparse_paged_attention", bench_path
    )
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    tiny_cfg = {
        "id": "tiny_test",
        "rows": 256,
        "qo": 16,
        "kv": 2,
        "ps": 64,
        "seq": 256,
        "reqs": 2,
        "pattern": "random",
        "overlap": 0.0,
        "pool_blocks": None,
        "layout": "NHD_INTERLEAVED",
        "prefill": True,
    }

    # Case 1: CUPTI unavailable -> cupti_gpu_ms is None, cupti_samples == 0,
    # and run_benchmark reports use_cupti=False.
    with monkeypatch.context() as mp:
        mp.setattr(bench, "_cupti_available", lambda: False)
        mp.setattr(bench, "DEFAULT_CASES", [tiny_cfg])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            summary = bench.run_benchmark(
                warmup_ms=1, measure_ms=5, disable_fast_path=False, use_cupti=True
            )
        assert summary["use_cupti"] is False
        rec = summary["cases"][0]
        assert rec["cupti_gpu_ms"] is None
        assert rec["cupti_samples"] == 0
        assert rec["event_samples"] > 0

    # Case 2: bench_gpu_time falls back with warning -> still None and 0.
    def _fake_bench_gpu_time(fn, *, enable_cupti=False, **kwargs):
        if enable_cupti:
            warnings.warn(
                "CUPTI is not installed. Falling back to CUDA events for benchmarking.",
                category=UserWarning,
                stacklevel=2,
            )
        return [0.123]

    with monkeypatch.context() as mp:
        mp.setattr(bench, "_cupti_available", lambda: True)
        mp.setattr(bench, "bench_gpu_time", _fake_bench_gpu_time)
        mp.setattr(bench, "DEFAULT_CASES", [tiny_cfg])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            summary = bench.run_benchmark(
                warmup_ms=1, measure_ms=5, disable_fast_path=False, use_cupti=True
            )
        assert summary["use_cupti"] is False
        rec = summary["cases"][0]
        assert rec["cupti_gpu_ms"] is None
        assert rec["cupti_samples"] == 0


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

    # 7. Zero k_scale (score_scale == 0.0)
    out = qsa_sparse_paged_attention(
        q,
        k_c,
        v_c,
        indices,
        table,
        t2r,
        True,
        None,
        0.0,
        vs,
        output_gate=gate,
        k_sf=k_sf,
        v_sf=v_sf,
        backend="default",
    )
    assert torch.isfinite(out).all()

    # 8. Opt-out environment variable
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
