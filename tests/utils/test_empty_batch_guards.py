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

import pytest
import torch

import flashinfer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cascade_empty_batch_noop(dtype):
    v_a = torch.empty(0, 4, 64, device="cuda", dtype=dtype)
    s_a = torch.empty(0, 4, device="cuda", dtype=torch.float32)
    v_b = torch.empty(0, 4, 64, device="cuda", dtype=dtype)
    s_b = torch.empty(0, 4, device="cuda", dtype=torch.float32)

    v_merged, s_merged = flashinfer.cascade.merge_state(v_a, s_a, v_b, s_b)
    assert v_merged.shape == (0, 4, 64) and v_merged.dtype == dtype
    assert s_merged.shape == (0, 4) and s_merged.dtype == torch.float32

    flashinfer.cascade.merge_state_in_place(v_a, s_a, v_b, s_b)

    v_multi = torch.empty(0, 3, 4, 64, device="cuda", dtype=dtype)
    s_multi = torch.empty(0, 3, 4, device="cuda", dtype=torch.float32)
    v_m, s_m = flashinfer.cascade.merge_states(v_multi, s_multi)
    assert v_m.shape == (0, 4, 64) and v_m.dtype == dtype
    assert s_m.shape == (0, 4) and s_m.dtype == torch.float32
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cascade_empty_batch_still_validates():
    v_a = torch.empty(0, 4, 64, device="cuda", dtype=torch.bfloat16)
    s_a = torch.empty(0, 4, device="cuda", dtype=torch.float32)
    v_bad = torch.empty(0, 2, 64, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        flashinfer.cascade.merge_state(v_a, s_a, v_bad, s_a)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend", ["default", "cuda"])
def test_norm_empty_batch_noop(backend, monkeypatch):
    if backend == "cuda":
        monkeypatch.setattr(flashinfer.norm, "_USE_CUDA_NORM", True)

    dt = torch.bfloat16
    x = torch.empty(0, 64, device="cuda", dtype=dt)
    r = torch.empty(0, 64, device="cuda", dtype=dt)
    w = torch.ones(64, device="cuda", dtype=dt)
    gamma = torch.ones(64, device="cuda", dtype=torch.float32)
    beta = torch.zeros(64, device="cuda", dtype=torch.float32)
    scale = torch.ones(1, device="cuda", dtype=torch.float32)

    y_rms = flashinfer.norm.rmsnorm(x, w, 1e-6)
    assert y_rms.shape == (0, 64) and y_rms.dtype == dt

    x_3d = torch.empty(0, 4, 64, device="cuda", dtype=dt)
    y_qk = flashinfer.norm.rmsnorm(x_3d, w, 1e-6)
    assert y_qk.shape == (0, 4, 64) and y_qk.dtype == dt

    flashinfer.norm.fused_add_rmsnorm(x, r, w, 1e-6)

    y_gemma = flashinfer.norm.gemma_rmsnorm(x, w, 1e-6)
    assert y_gemma.shape == (0, 64) and y_gemma.dtype == dt

    flashinfer.norm.gemma_fused_add_rmsnorm(x, r, w, 1e-6)

    y_ln = flashinfer.norm.layernorm(x, gamma, beta, 1e-6)
    assert y_ln.shape == (0, 64) and y_ln.dtype == dt

    if not flashinfer.norm._use_cuda_norm(x.device):
        # CuTe-DSL layernorm also accepts bfloat16 gamma/beta.
        y_ln_bf16 = flashinfer.norm.layernorm(
            x,
            torch.ones(64, device="cuda", dtype=dt),
            torch.zeros(64, device="cuda", dtype=dt),
            1e-6,
        )
        assert y_ln_bf16.shape == (0, 64) and y_ln_bf16.dtype == dt

    out_fp8 = torch.empty(0, 64, device="cuda", dtype=torch.float8_e4m3fn)
    flashinfer.norm.rmsnorm_quant(out_fp8, x, w, scale, 1e-6)
    flashinfer.norm.fused_add_rmsnorm_quant(out_fp8, x, r, w, scale, 1e-6)
    flashinfer.norm.layernorm_quant(out_fp8, x, gamma, beta, scale, 1e-6)
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend", ["default", "cuda"])
def test_norm_empty_batch_still_validates(backend, monkeypatch):
    if backend == "cuda":
        monkeypatch.setattr(flashinfer.norm, "_USE_CUDA_NORM", True)

    dt = torch.bfloat16
    x = torch.empty(0, 64, device="cuda", dtype=dt)
    bad_w = torch.ones(32, device="cuda", dtype=dt)
    with pytest.raises((ValueError, RuntimeError)):
        flashinfer.norm.rmsnorm(x, bad_w, 1e-6)
    with pytest.raises((ValueError, RuntimeError)):
        flashinfer.norm.gemma_rmsnorm(x, bad_w, 1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rope_empty_batch_noop(dtype):
    q3 = torch.empty(0, 4, 64, device="cuda", dtype=dtype)
    k3 = torch.empty(0, 2, 64, device="cuda", dtype=dtype)
    pos_ids = torch.empty(0, device="cuda", dtype=torch.int32)
    indptr = torch.zeros(1, device="cuda", dtype=torch.int32)
    offsets = torch.empty(0, device="cuda", dtype=torch.int32)

    q_out, k_out = flashinfer.rope.apply_rope_pos_ids(q3, k3, pos_ids)
    assert q_out.shape == (0, 4, 64) and k_out.shape == (0, 2, 64)

    q_out2, k_out2 = flashinfer.rope.apply_rope(q3, k3, indptr, offsets)
    assert q_out2.shape == (0, 4, 64) and k_out2.shape == (0, 2, 64)

    q_l31, k_l31 = flashinfer.rope.apply_llama31_rope_pos_ids(q3, k3, pos_ids)
    assert q_l31.shape == (0, 4, 64) and k_l31.shape == (0, 2, 64)

    q2 = torch.empty(0, 256, device="cuda", dtype=dtype)
    k2 = torch.empty(0, 128, device="cuda", dtype=dtype)
    cos_sin_cache = torch.ones(16, 64, device="cuda", dtype=torch.float32)

    q_cs, k_cs = flashinfer.rope.apply_rope_with_cos_sin_cache(
        pos_ids, q2, k2, 64, cos_sin_cache
    )
    assert q_cs.shape == (0, 256) and k_cs.shape == (0, 128)

    flashinfer.rope.apply_rope_with_cos_sin_cache_inplace(
        pos_ids, q2, k2, 64, cos_sin_cache
    )
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rope_empty_batch_still_validates():
    pos_ids = torch.empty(0, device="cuda", dtype=torch.int32)
    q2 = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16)
    k2 = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16)
    odd_cache = torch.ones(16, 25, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="even"):
        flashinfer.rope.apply_rope_with_cos_sin_cache_inplace(
            pos_ids, q2, k2, 64, odd_cache
        )
    with pytest.raises(ValueError, match="head_size"):
        flashinfer.rope.apply_rope_with_cos_sin_cache_inplace(
            pos_ids, q2, k2, 48, torch.ones(16, 32, device="cuda", dtype=torch.float32)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("vocab_size", [128, 32000, 65536])
def test_sampling_empty_batch_noop(vocab_size):
    probs = torch.empty(0, vocab_size, device="cuda", dtype=torch.float32)
    logits = torch.empty(0, vocab_size, device="cuda", dtype=torch.float32)

    sm = flashinfer.sampling.softmax(logits)
    assert sm.shape == (0, vocab_size) and sm.dtype == torch.float32

    s1 = flashinfer.sampling.sampling_from_logits(logits)
    assert s1.shape == (0,) and s1.dtype == torch.int32

    s2 = flashinfer.sampling.sampling_from_probs(probs)
    assert s2.shape == (0,) and s2.dtype == torch.int32

    s3 = flashinfer.sampling.top_p_sampling_from_probs(probs, 0.9)
    assert s3.shape == (0,) and s3.dtype == torch.int32

    s4 = flashinfer.sampling.top_k_sampling_from_probs(probs, 10)
    assert s4.shape == (0,) and s4.dtype == torch.int32

    s5 = flashinfer.sampling.min_p_sampling_from_probs(probs, 0.1)
    assert s5.shape == (0,) and s5.dtype == torch.int32

    for order in ("top_k_first", "joint"):
        s6 = flashinfer.sampling.top_k_top_p_sampling_from_probs(
            probs, 10, 0.9, filter_apply_order=order
        )
        assert s6.shape == (0,) and s6.dtype == torch.int32

        s7 = flashinfer.sampling.top_k_top_p_sampling_from_logits(
            logits, 10, 0.9, filter_apply_order=order
        )
        assert s7.shape == (0,) and s7.dtype == torch.int32

    rp = flashinfer.sampling.top_p_renorm_probs(probs, 0.9)
    assert rp.shape == (0, vocab_size)

    rk = flashinfer.sampling.top_k_renorm_probs(probs, 10)
    assert rk.shape == (0, vocab_size)

    mk = flashinfer.sampling.top_k_mask_logits(logits, 10)
    assert mk.shape == (0, vocab_size)

    draft_probs = torch.empty(0, 3, 128, device="cuda", dtype=torch.float32)
    draft_ids = torch.empty(0, 3, device="cuda", dtype=torch.int32)
    target_probs = torch.empty(0, 4, 128, device="cuda", dtype=torch.float32)
    out_ids, accepted, emitted = flashinfer.sampling.chain_speculative_sampling(
        draft_probs, draft_ids, target_probs
    )
    assert out_ids.shape == (0, 4)
    assert accepted.shape == (0,)
    assert emitted.shape == (0,)
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bitorder", ["big", "little"])
def test_quantization_packbits_empty_batch_noop(bitorder):
    x = torch.empty(0, device="cuda", dtype=torch.bool)
    packed = flashinfer.quantization.packbits(x, bitorder=bitorder)
    assert packed.shape == (0,) and packed.dtype == torch.uint8

    indptr = torch.zeros(1, device="cuda", dtype=torch.int32)
    seg_packed, new_indptr = flashinfer.quantization.segment_packbits(
        x, indptr, bitorder=bitorder
    )
    assert seg_packed.shape == (0,) and seg_packed.dtype == torch.uint8
    assert torch.equal(new_indptr, indptr)
    torch.cuda.synchronize()
