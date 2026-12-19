"""
Copyright (c) 2024 by FlashInfer team.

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
from tests.attention.test_helpers.rope_reference import *
from tests.infra.test_helpers.parametrize import (
    parametrize_product,
    pairwise_product_cases,
)

import flashinfer
from flashinfer.utils import get_compute_capability


@parametrize_product(
    {
        "batch_size": [1, 19, 99, 989],
        "qkv_len": [1, 4, 19, 204],
        "num_qo_heads": [8, 16],
        "num_kv_heads": [8],
        "offset": [0, 15, 99],
        "head_dim": [64, 128, 256],
        "llama_version": ["llama", "llama31"],
        "partial_rotary_factor": [0.25, 0.5, 0.75, 1.0],
        "inplace": [False, True],
    },
    regular=pairwise_product_cases,
)
def test_rope(
    batch_size,
    qkv_len,
    num_qo_heads,
    num_kv_heads,
    offset,
    head_dim,
    llama_version,
    partial_rotary_factor,
    inplace,
):
    rotary_dim = int(head_dim * partial_rotary_factor)
    nnz = batch_size * qkv_len
    qkv_packed = torch.randn(
        nnz,
        (num_qo_heads + 2 * num_kv_heads) * head_dim,
        dtype=torch.float16,
        device="cuda:0",
    )
    q = qkv_packed[:, : num_qo_heads * head_dim].reshape(nnz, num_qo_heads, head_dim)
    k = qkv_packed[
        :, num_qo_heads * head_dim : (num_qo_heads + num_kv_heads) * head_dim
    ].reshape(nnz, num_kv_heads, head_dim)
    indptr = torch.tensor(
        [i * qkv_len for i in range(batch_size + 1)], dtype=torch.int32, device="cuda:0"
    )
    offsets = torch.full((batch_size,), offset, dtype=torch.int32, device="cuda:0")

    # reference implementation
    if llama_version == "llama":
        freqs_cis = precompute_freqs_cis(
            rotary_dim, qkv_len + offset, 10000.0, use_scaled=False, device="cuda:0"
        ).to("cuda:0")
    else:
        freqs_cis = precompute_freqs_cis(
            rotary_dim, qkv_len + offset, 5e5, use_scaled=True, device="cuda:0"
        ).to("cuda:0")
    q_rot_ref, k_rot_ref = apply_rotary_emb(
        q.reshape(batch_size, qkv_len, num_qo_heads, head_dim)[..., :rotary_dim],
        k.reshape(batch_size, qkv_len, num_kv_heads, head_dim)[..., :rotary_dim],
        freqs_cis[offset : offset + qkv_len],
    )
    q_pass_ref = q.reshape(batch_size, qkv_len, num_qo_heads, head_dim)[
        ..., rotary_dim:
    ]
    k_pass_ref = k.reshape(batch_size, qkv_len, num_kv_heads, head_dim)[
        ..., rotary_dim:
    ]
    q_rope_ref = torch.cat([q_rot_ref, q_pass_ref], dim=-1).reshape(
        nnz, num_qo_heads, head_dim
    )
    k_rope_ref = torch.cat([k_rot_ref, k_pass_ref], dim=-1).reshape(
        nnz, num_kv_heads, head_dim
    )

    # flashinfer implementation
    if llama_version == "llama":
        if inplace:
            flashinfer.apply_rope_inplace(
                q,
                k,
                indptr,
                offsets,
                rotary_dim=rotary_dim,
                interleave=True,
                rope_theta=1e4,
            )
            q_rope, k_rope = q, k
        else:
            q_rope, k_rope = flashinfer.apply_rope(
                q,
                k,
                indptr,
                offsets,
                rotary_dim=rotary_dim,
                interleave=True,
                rope_theta=1e4,
            )
    else:
        if inplace:
            flashinfer.apply_llama31_rope_inplace(
                q,
                k,
                indptr,
                offsets,
                rotary_dim=rotary_dim,
                interleave=True,
                rope_theta=5e5,
            )
            q_rope, k_rope = q, k
        else:
            q_rope, k_rope = flashinfer.apply_llama31_rope(
                q,
                k,
                indptr,
                offsets,
                rotary_dim=rotary_dim,
                interleave=True,
                rope_theta=5e5,
            )

    # compare
    torch.testing.assert_close(q_rope_ref, q_rope, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(k_rope_ref, k_rope, rtol=1e-3, atol=1e-3)


@parametrize_product(
    {
        "batch_size": [1, 19, 99, 989],
        "qkv_len": [1, 4, 19, 204],
        "num_qo_heads": [8, 16],
        "num_kv_heads": [8],
        "offset": [0, 15, 99],
        "head_dim": [64, 128, 256],
        "llama_version": ["llama", "llama31"],
        "partial_rotary_factor": [0.25, 0.5, 0.75, 1.0],
        "inplace": [False, True],
        "interleave": [True, False],
        "idtype": [torch.int32, torch.int64],
    },
    regular=pairwise_product_cases,
)
def test_rope_pos_ids(
    batch_size,
    qkv_len,
    num_qo_heads,
    num_kv_heads,
    offset,
    head_dim,
    llama_version,
    partial_rotary_factor,
    inplace,
    interleave,
    idtype,
):
    rotary_dim = int(head_dim * partial_rotary_factor)
    nnz = batch_size * qkv_len
    qkv_packed = torch.randn(
        nnz,
        (num_qo_heads + 2 * num_kv_heads) * head_dim,
        dtype=torch.float16,
        device="cuda:0",
    )
    q = qkv_packed[:, : num_qo_heads * head_dim].reshape(nnz, num_qo_heads, head_dim)
    k = qkv_packed[
        :, num_qo_heads * head_dim : (num_qo_heads + num_kv_heads) * head_dim
    ].reshape(nnz, num_kv_heads, head_dim)
    indptr = torch.tensor(
        [i * qkv_len for i in range(batch_size + 1)], dtype=idtype, device="cuda:0"
    )
    offsets = torch.full((batch_size,), offset, dtype=idtype, device="cuda:0")

    pos_ids = torch.cat(
        [
            torch.arange(offset, qkv_len + offset, dtype=idtype)
            for _ in range(batch_size)
        ]
    ).to("cuda:0")

    if llama_version == "llama":
        if inplace:
            q_clone, k_clone = q.clone(), k.clone()
            flashinfer.apply_rope_inplace(
                q,
                k,
                indptr,
                offsets,
                rotary_dim=rotary_dim,
                interleave=interleave,
                rope_theta=1e4,
            )
            q_rope, k_rope = q, k
            flashinfer.apply_rope_pos_ids_inplace(
                q_clone,
                k_clone,
                pos_ids,
                rotary_dim=rotary_dim,
                interleave=interleave,
                rope_theta=1e4,
            )
            q_rope_pos_ids, k_rope_pos_ids = q_clone, k_clone
        else:
            q_rope, k_rope = flashinfer.apply_rope(
                q,
                k,
                indptr,
                offsets,
                rotary_dim=rotary_dim,
                interleave=interleave,
                rope_theta=1e4,
            )

            q_rope_pos_ids, k_rope_pos_ids = flashinfer.apply_rope_pos_ids(
                q,
                k,
                pos_ids,
                rotary_dim=rotary_dim,
                interleave=interleave,
                rope_theta=1e4,
            )
    else:
        if inplace:
            q_clone, k_clone = q.clone(), k.clone()
            flashinfer.apply_llama31_rope_inplace(
                q,
                k,
                indptr,
                offsets,
                rotary_dim=rotary_dim,
                interleave=interleave,
                rope_theta=5e5,
            )
            q_rope, k_rope = q, k
            flashinfer.apply_llama31_rope_pos_ids_inplace(
                q_clone,
                k_clone,
                pos_ids,
                rotary_dim=rotary_dim,
                interleave=interleave,
                rope_theta=5e5,
            )
            q_rope_pos_ids, k_rope_pos_ids = q_clone, k_clone
        else:
            q_rope, k_rope = flashinfer.apply_llama31_rope(
                q,
                k,
                indptr,
                offsets,
                rotary_dim=rotary_dim,
                interleave=interleave,
                rope_theta=5e5,
            )

            q_rope_pos_ids, k_rope_pos_ids = flashinfer.apply_llama31_rope_pos_ids(
                q,
                k,
                pos_ids,
                rotary_dim=rotary_dim,
                interleave=interleave,
                rope_theta=5e5,
            )

    # compare
    torch.testing.assert_close(q_rope_pos_ids, q_rope, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(k_rope_pos_ids, k_rope, rtol=1e-3, atol=1e-3)


class FlashInferRotaryEmbedding(RotaryEmbedding):
    def forward_cuda(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        flashinfer.apply_rope_with_cos_sin_cache_inplace(
            positions=positions,
            query=query,
            key=key,
            head_size=self.head_size,
            cos_sin_cache=self.cos_sin_cache,
            is_neox=self.is_neox_style,
        )
        return query, key


@pytest.mark.parametrize(
    "head_size, rotary_dim, max_position_embeddings, base, is_neox_style, dtype, device, batch_size, seq_len, num_q_heads, num_kv_heads",
    [
        (64, 64, 32, 8000, True, torch.bfloat16, "cuda", 32, 32, 1, 1),
        (256, 128, 4096, 10000, True, torch.bfloat16, "cuda", 2, 512, 4, 2),
        (64, 32, 2048, 8432, True, torch.bfloat16, "cuda", 2, 199, 4, 1),
        (64, 64, 32, 8000, False, torch.bfloat16, "cuda", 32, 32, 1, 1),
        (64, 64, 32, 8000, False, torch.bfloat16, "cuda", 32, 32, 1, 1),
        (256, 128, 4096, 9231, False, torch.bfloat16, "cuda", 3, 231, 4, 2),
        (192, 128, 4096, 9231, True, torch.bfloat16, "cuda", 3, 231, 3, 2),
        (80, 64, 1024, 10000, False, torch.bfloat16, "cuda", 4, 64, 2, 2),
        (112, 64, 2048, 12000, True, torch.bfloat16, "cuda", 5, 77, 2, 1),
        (160, 96, 8192, 10000, False, torch.bfloat16, "cuda", 2, 128, 6, 3),
    ],
)
def test_rope_cos_sin_cache(
    head_size: int,
    rotary_dim: int,
    max_position_embeddings: int,
    base: int,
    is_neox_style: bool,
    dtype: torch.dtype,
    device: str,
    batch_size: int,
    seq_len: int,
    num_q_heads: int,
    num_kv_heads: int,
):
    rope_ref = RotaryEmbedding(
        head_size,
        rotary_dim,
        max_position_embeddings,
        base,
        is_neox_style,
        dtype,
        device,
    )
    rope_flashinfer = FlashInferRotaryEmbedding(
        head_size,
        rotary_dim,
        max_position_embeddings,
        base,
        is_neox_style,
        dtype,
        device,
    )

    pos_ids = torch.arange(seq_len, device=device).repeat(batch_size)
    query = torch.randn(
        batch_size * seq_len, num_q_heads * head_size, dtype=dtype, device=device
    )
    key = torch.randn(
        batch_size * seq_len, num_kv_heads * head_size, dtype=dtype, device=device
    )

    query_ref, key_ref = query.clone(), key.clone()
    query_flashinfer, key_flashinfer = query.clone(), key.clone()

    query_ref_out, key_ref_out = rope_ref.forward_native(pos_ids, query_ref, key_ref)
    query_flashinfer_out, key_flashinfer_out = rope_flashinfer.forward_cuda(
        pos_ids, query_flashinfer, key_flashinfer
    )

    torch.testing.assert_close(
        query_ref_out, query_flashinfer_out, atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(key_ref_out, key_flashinfer_out, atol=1e-2, rtol=1e-2)


# Rotary dims the vector path cannot take. 16, 48, 80, 40 and 24: half of rotary_dim is not a
# multiple of the 16-lane vector. 96, 192 and 768: a token's threads span two warps, which matters
# in place. (64, 20), (128, 24), (128, 40) and (512, 48): the same limit on the dedicated head sizes.
_ROPE_DIMS_OFF_THE_VECTOR_PATH = [
    (16, 16),
    (48, 48),
    (80, 80),
    (40, 40),
    (24, 24),
    (100, 40),
    (100, 32),
    (80, 20),
    (80, 32),
    (96, 96),
    (192, 192),
    (768, 768),
    (64, 20),
    (128, 24),
    (128, 40),
    (512, 48),
]


@pytest.mark.parametrize("head_size, rotary_dim", _ROPE_DIMS_OFF_THE_VECTOR_PATH)
@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("inplace", [True, False])
def test_rope_cos_sin_cache_any_rotary_dim(
    head_size, rotary_dim, is_neox_style, dtype, inplace
):
    device = "cuda"
    torch.manual_seed(0)
    # Enough tokens that some of them straddle a warp boundary.
    num_tokens, num_q_heads, num_kv_heads = 64, 4, 2
    rope_ref = RotaryEmbedding(
        head_size, rotary_dim, num_tokens, 10000, is_neox_style, torch.float32, device
    )
    pos_ids = torch.arange(num_tokens, device=device)
    # One row more than the kernel gets, to catch a write past the last head.
    query_buffer = torch.randn(
        num_tokens + 1, num_q_heads * head_size, dtype=dtype, device=device
    )
    key_buffer = torch.randn(
        num_tokens + 1, num_kv_heads * head_size, dtype=dtype, device=device
    )
    query, key = query_buffer[:num_tokens], key_buffer[:num_tokens]
    query_ref, key_ref = rope_ref.forward_native(pos_ids, query, key)
    query_guard, key_guard = query_buffer[-1].clone(), key_buffer[-1].clone()

    if inplace:
        flashinfer.apply_rope_with_cos_sin_cache_inplace(
            pos_ids, query, key, head_size, rope_ref.cos_sin_cache, is_neox_style
        )
        query_out, key_out = query, key
    else:
        query_in, key_in = query.clone(), key.clone()
        query_out, key_out = flashinfer.apply_rope_with_cos_sin_cache(
            pos_ids, query, key, head_size, rope_ref.cos_sin_cache, is_neox_style
        )
        assert torch.equal(query, query_in) and torch.equal(key, key_in)

    atol = 8 * torch.finfo(dtype).eps
    torch.testing.assert_close(query_out.float(), query_ref, atol=atol, rtol=0)
    torch.testing.assert_close(key_out.float(), key_ref, atol=atol, rtol=0)
    assert torch.equal(query_buffer[-1], query_guard)
    assert torch.equal(key_buffer[-1], key_guard)


@pytest.mark.parametrize("head_size", [96, 768, 1024])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rope_cos_sin_cache_inplace_token_across_warps(head_size, dtype):
    device = "cuda"
    torch.manual_seed(0)
    num_tokens, num_q_heads, num_kv_heads = 64, 4, 2
    rope_ref = RotaryEmbedding(
        head_size, head_size, num_tokens, 10000, True, torch.float32, device
    )
    pos_ids = torch.arange(num_tokens, device=device)
    query = torch.randn(num_tokens, num_q_heads * head_size, dtype=dtype, device=device)
    key = torch.randn(num_tokens, num_kv_heads * head_size, dtype=dtype, device=device)
    query_ref, key_ref = rope_ref.forward_native(pos_ids, query, key)
    atol = 8 * torch.finfo(dtype).eps
    # A thread can read its partner after another warp stores over it, so only some calls go wrong.
    for _ in range(31):
        query_out, key_out = query.clone(), key.clone()
        flashinfer.apply_rope_with_cos_sin_cache_inplace(
            pos_ids, query_out, key_out, head_size, rope_ref.cos_sin_cache, True
        )
        torch.testing.assert_close(query_out.float(), query_ref, atol=atol, rtol=0)
        torch.testing.assert_close(key_out.float(), key_ref, atol=atol, rtol=0)


@pytest.mark.parametrize("head_size", [64, 96])
@pytest.mark.parametrize("is_neox_style", [True, False])
def test_rope_cos_sin_cache_tensor_not_16b_aligned(head_size, is_neox_style):
    device = "cuda"
    torch.manual_seed(0)
    num_tokens, num_q_heads, num_kv_heads = 21, 4, 2
    rope_ref = RotaryEmbedding(
        head_size, head_size, num_tokens, 10000, is_neox_style, torch.float32, device
    )
    pos_ids = torch.arange(num_tokens, device=device)
    # Dropping the first element keeps the tensors contiguous but moves them off 16 bytes.
    query = torch.randn(
        num_tokens * num_q_heads * head_size + 1, dtype=torch.bfloat16, device=device
    )[1:].view(num_tokens, -1)
    key = torch.randn(
        num_tokens * num_kv_heads * head_size + 1, dtype=torch.bfloat16, device=device
    )[1:].view(num_tokens, -1)
    query_ref, key_ref = rope_ref.forward_native(pos_ids, query, key)
    flashinfer.apply_rope_with_cos_sin_cache_inplace(
        pos_ids, query, key, head_size, rope_ref.cos_sin_cache, is_neox_style
    )
    atol = 8 * torch.finfo(torch.bfloat16).eps
    torch.testing.assert_close(query.float(), query_ref, atol=atol, rtol=0)
    torch.testing.assert_close(key.float(), key_ref, atol=atol, rtol=0)


@pytest.mark.parametrize("head_size", [64, 96])
@pytest.mark.parametrize("is_neox_style", [True, False])
def test_rope_cos_sin_cache_cache_not_16b_aligned(head_size, is_neox_style):
    device = "cuda"
    torch.manual_seed(0)
    num_tokens, num_q_heads, num_kv_heads = 21, 4, 2
    rope_ref = RotaryEmbedding(
        head_size, head_size, num_tokens, 10000, is_neox_style, torch.float32, device
    )
    cache = rope_ref.cos_sin_cache
    # One float off the 16-byte boundary, with the same contents.
    shifted_cache = torch.empty(cache.numel() + 1, dtype=torch.float32, device=device)[
        1:
    ].view(cache.shape)
    shifted_cache.copy_(cache)
    pos_ids = torch.arange(num_tokens, device=device)
    query = torch.randn(
        num_tokens, num_q_heads * head_size, dtype=torch.bfloat16, device=device
    )
    key = torch.randn(
        num_tokens, num_kv_heads * head_size, dtype=torch.bfloat16, device=device
    )
    query_ref, key_ref = rope_ref.forward_native(pos_ids, query, key)
    flashinfer.apply_rope_with_cos_sin_cache_inplace(
        pos_ids, query, key, head_size, shifted_cache, is_neox_style
    )
    atol = 8 * torch.finfo(torch.bfloat16).eps
    torch.testing.assert_close(query.float(), query_ref, atol=atol, rtol=0)
    torch.testing.assert_close(key.float(), key_ref, atol=atol, rtol=0)


@pytest.mark.parametrize("head_size, rotary_dim", [(64, 25), (96, 25), (96, 0)])
def test_rope_cos_sin_cache_rejects_bad_rotary_dim(head_size, rotary_dim):
    device = "cuda"
    num_tokens = 4
    pos_ids = torch.arange(num_tokens, device=device)
    query = torch.zeros(num_tokens, head_size, dtype=torch.bfloat16, device=device)
    key = torch.zeros(num_tokens, head_size, dtype=torch.bfloat16, device=device)
    cache = torch.zeros(num_tokens, rotary_dim, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="even"):
        flashinfer.apply_rope_with_cos_sin_cache_inplace(
            pos_ids, query, key, head_size, cache, True
        )


@pytest.mark.parametrize(
    "rope_dim, no_rope_dim",
    [(16, 48), (48, 16), (80, 16), (40, 24), (24, 72), (96, 32), (64, 64)],
)
@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("attention_type", ["mla", "gqa"])
def test_rope_quantize_fp8_any_rope_dim(
    rope_dim, no_rope_dim, is_neox_style, attention_type
):
    device = "cuda"
    torch.manual_seed(0)
    num_tokens, num_qo_heads, num_kv_heads, page_size = 37, 4, 2, 16
    quant_dtype = torch.float8_e4m3fn
    head_dim = rope_dim + no_rope_dim
    rope_ref = RotaryEmbedding(
        head_dim, rope_dim, num_tokens, 10000, is_neox_style, torch.float32, device
    )
    pos_ids = torch.arange(num_tokens, device=device)
    q_in = torch.randn(
        num_tokens, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    k_shape = (num_tokens, head_dim)
    if attention_type == "gqa":
        k_shape = (num_tokens, num_kv_heads, head_dim)
    k_in = torch.randn(*k_shape, dtype=torch.bfloat16, device=device)
    q_ref, k_ref = rope_ref.forward_native(pos_ids, q_in, k_in)
    # Distinct scales, so a kernel that applies the wrong one fails.
    quant_scale_q, quant_scale_kv = 2.0, 0.5
    q_ref = (q_ref * quant_scale_q).to(quant_dtype).float()
    k_ref = (k_ref * quant_scale_kv).to(quant_dtype).float()

    # rope_quantize_fp8 stores to caller-owned output tensors, with a row to spare.
    q_out = torch.zeros(num_tokens + 1, num_qo_heads, head_dim, dtype=quant_dtype)
    k_out = torch.zeros(num_tokens + 1, *k_shape[1:], dtype=quant_dtype)
    q_out, k_out = q_out.to(device), k_out.to(device)
    flashinfer.rope.rope_quantize_fp8(
        q_in[..., :rope_dim],
        k_in[..., :rope_dim],
        q_in[..., rope_dim:],
        k_in[..., rope_dim:],
        rope_ref.cos_sin_cache,
        pos_ids,
        is_neox=is_neox_style,
        q_rope_out=q_out[:num_tokens, ..., :rope_dim],
        k_rope_out=k_out[:num_tokens, ..., :rope_dim],
        q_nope_out=q_out[:num_tokens, ..., rope_dim:],
        k_nope_out=k_out[:num_tokens, ..., rope_dim:],
        quant_scale_q=quant_scale_q,
        quant_scale_kv=quant_scale_kv,
    )
    torch.testing.assert_close(q_out[:num_tokens].float(), q_ref, atol=0.5, rtol=0.25)
    torch.testing.assert_close(k_out[:num_tokens].float(), k_ref, atol=0.5, rtol=0.25)
    assert not q_out[num_tokens].float().any() and not k_out[num_tokens].float().any()

    # The fused append path stores K into the paged cache. It rejects other sizes up front.
    if rope_dim % 16 != 0 or no_rope_dim % 16 != 0:
        return
    num_pages = (num_tokens + page_size - 1) // page_size
    page_indices = torch.arange(num_pages, dtype=torch.int32, device=device)
    page_indptr = torch.tensor([0, num_pages], dtype=torch.int32, device=device)
    batch_indices = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    positions = torch.arange(num_tokens, dtype=torch.int32, device=device)
    page_iter = positions // page_size
    entry_idx = positions % page_size
    # One float off the 16-byte boundary, with the same contents.
    shifted_cache = torch.empty(
        rope_ref.cos_sin_cache.numel() + 1, dtype=torch.float32, device=device
    )[1:].view(rope_ref.cos_sin_cache.shape)
    shifted_cache.copy_(rope_ref.cos_sin_cache)
    for cos_sin_cache in (rope_ref.cos_sin_cache, shifted_cache):
        if attention_type == "mla":
            kpe_cache = torch.zeros(num_pages, page_size, rope_dim, dtype=quant_dtype)
            ckv_cache = torch.zeros(
                num_pages, page_size, no_rope_dim, dtype=quant_dtype
            )
            cache = (ckv_cache.to(device), kpe_cache.to(device))
            v_in = None
        else:
            k_cache = torch.zeros(
                num_pages, page_size, num_kv_heads, head_dim, dtype=quant_dtype
            )
            cache = (k_cache.to(device), k_cache.to(device).clone())
            v_in = torch.randn(*k_shape, dtype=torch.bfloat16, device=device)
        q_rope_out, q_nope_out = (
            flashinfer.rope.rope_quantize_fp8_append_paged_kv_cache(
                q_in[..., :rope_dim],
                k_in[..., :rope_dim],
                q_in[..., rope_dim:],
                k_in[..., rope_dim:],
                v_in,
                cos_sin_cache,
                pos_ids,
                cache,
                page_indices,
                page_indptr,
                batch_indices,
                positions,
                page_size=page_size,
                quantize_dtype=quant_dtype,
                quant_scale_q=quant_scale_q,
                quant_scale_kv=quant_scale_kv,
                is_neox=is_neox_style,
            )
        )
        torch.testing.assert_close(
            torch.cat([q_rope_out, q_nope_out], dim=-1).float(),
            q_ref,
            atol=0.5,
            rtol=0.25,
        )
        k_cached = (
            torch.cat(
                [
                    cache[1][page_iter, entry_idx],
                    cache[0][page_iter, entry_idx],
                ],
                dim=-1,
            )
            if attention_type == "mla"
            else cache[0][page_iter, entry_idx]
        )
        torch.testing.assert_close(k_cached.float(), k_ref, atol=0.5, rtol=0.25)
        if attention_type == "gqa":
            v_ref = (v_in * quant_scale_kv).to(quant_dtype).float()
            torch.testing.assert_close(
                cache[1][page_iter, entry_idx].float(), v_ref, atol=0.5, rtol=0.25
            )


def _rope_quantize_by_lane_args(call):
    """The by_lane template argument of each RopeQuantizeKernel that ``call`` launches."""
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    try:
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            call()
            torch.cuda.synchronize()
    except Exception as ex:  # noqa: BLE001 - profiler unavailable on this host
        pytest.skip(f"torch.profiler unavailable: {ex}")
    names = [
        e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    if not names:
        pytest.skip("torch.profiler captured no device events")
    # RopeQuantizeKernel<interleave, by_lane, vec_size, bdx, DType, IdType, QuantType>
    by_lane = [
        name.split("RopeQuantizeKernel<", 1)[1].split(",")[1].strip()
        for name in names
        if "RopeQuantizeKernel<" in name
    ]
    # the same kernel where the profiler reports the mangled name (Windows): the two
    # bool template arguments follow the kernel name as Lb0E (false) or Lb1E (true)
    mangled = "18RopeQuantizeKernelI"
    by_lane += [
        {"Lb0E": "false", "Lb1E": "true"}[name.split(mangled, 1)[1][4:8]]
        for name in names
        if mangled in name
    ]
    return by_lane


@pytest.mark.parametrize("num_tokens", [1, 32])
@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("attention_type", ["mla", "gqa"])
def test_rope_quantize_fp8_none_nope_takes_vector_path(
    num_tokens, is_neox_style, attention_type
):
    device = "cuda"
    torch.manual_seed(0)
    num_qo_heads, rope_dim = 32, 128
    quant_dtype = torch.float8_e4m3fn
    rope_ref = RotaryEmbedding(
        rope_dim, rope_dim, num_tokens, 10000, is_neox_style, torch.float32, device
    )
    pos_ids = torch.arange(num_tokens, device=device)
    q_rope = torch.randn(
        num_tokens, num_qo_heads, rope_dim, dtype=torch.bfloat16, device=device
    )
    k_shape = (num_tokens, rope_dim)
    if attention_type == "gqa":
        k_shape = (num_tokens, 8, rope_dim)
    k_rope = torch.randn(*k_shape, dtype=torch.bfloat16, device=device)
    q_ref, k_ref = rope_ref.forward_native(pos_ids, q_rope, k_rope)
    quant_scale_q, quant_scale_kv = 2.0, 0.5
    q_ref = (q_ref * quant_scale_q).to(quant_dtype).float()
    k_ref = (k_ref * quant_scale_kv).to(quant_dtype).float()
    if num_tokens == 1:
        # A token stride off 16 bytes, which the kernel never uses with one token.
        q_rope = q_rope.as_strided(q_rope.shape, (1, rope_dim, 1))

    def run(q):
        return flashinfer.rope.rope_quantize_fp8(
            q,
            k_rope,
            None,
            None,
            rope_ref.cos_sin_cache,
            pos_ids,
            is_neox=is_neox_style,
            quant_scale_q=quant_scale_q,
            quant_scale_kv=quant_scale_kv,
        )

    q_rope_out, k_rope_out, q_nope_out, k_nope_out = run(q_rope)
    assert q_nope_out.shape[-1] == 0 and k_nope_out.shape[-1] == 0
    torch.testing.assert_close(q_rope_out.float(), q_ref, atol=0.5, rtol=0.25)
    torch.testing.assert_close(k_rope_out.float(), k_ref, atol=0.5, rtol=0.25)
    # Control: Q one element off 16 bytes takes the element-wise kernel.
    q_shifted = torch.empty(q_rope.numel() + 1, dtype=q_rope.dtype, device=device)
    q_shifted = q_shifted[1:].view(q_rope.shape)
    q_shifted.copy_(q_rope)
    q_rope_out, k_rope_out, _, _ = run(q_shifted)
    torch.testing.assert_close(q_rope_out.float(), q_ref, atol=0.5, rtol=0.25)
    torch.testing.assert_close(k_rope_out.float(), k_ref, atol=0.5, rtol=0.25)

    # None nope tensors become zero-width ones, which no block touches: keep the vector path.
    assert _rope_quantize_by_lane_args(lambda: run(q_rope)) == ["false"]
    assert _rope_quantize_by_lane_args(lambda: run(q_shifted)) == ["true"]


def _run_rope_variant(kernel, q, k, pos_ids, indptr, offsets, cos_sin_cache, inplace):
    q, k = q.clone(), k.clone()
    head_dim = q.shape[-1]
    if kernel == "cos_sin_cache":
        args = (pos_ids, q.view(q.shape[0], -1), k.view(k.shape[0], -1), head_dim)
        if inplace:
            flashinfer.apply_rope_with_cos_sin_cache_inplace(
                *args, cos_sin_cache, is_neox=True
            )
            return q, k
        q_out, k_out = flashinfer.apply_rope_with_cos_sin_cache(
            *args, cos_sin_cache, is_neox=True
        )
        return q_out.view_as(q), k_out.view_as(k)
    rotary_dim = head_dim // 2
    if kernel == "pos_ids":
        fn = (
            flashinfer.apply_rope_pos_ids_inplace
            if inplace
            else flashinfer.apply_rope_pos_ids
        )
        out = fn(q, k, pos_ids, rotary_dim=rotary_dim, interleave=False)
    elif kernel == "llama31_pos_ids":
        fn = (
            flashinfer.apply_llama31_rope_pos_ids_inplace
            if inplace
            else flashinfer.apply_llama31_rope_pos_ids
        )
        out = fn(q, k, pos_ids, rotary_dim=rotary_dim, interleave=True)
    else:
        fn = flashinfer.apply_rope_inplace if inplace else flashinfer.apply_rope
        out = fn(q, k, indptr, offsets, rotary_dim=rotary_dim, interleave=False)
    return (q, k) if inplace else out


# The two-heads kernel is picked automatically only on SM107, and the head split only for
# some shapes, so force each schedule and require the automatic schedule's exact output.
@pytest.mark.parametrize(
    "kernel", ["pos_ids", "llama31_pos_ids", "cos_sin_cache", "indptr"]
)
@pytest.mark.parametrize("two_heads", [False, True])
@pytest.mark.parametrize("split", [1, 2, 3, 64])
@pytest.mark.parametrize("num_qo_heads, num_kv_heads", [(7, 2), (8, 1), (32, 8)])
@pytest.mark.parametrize("inplace", [False, True])
def test_rope_forced_launch_schedule(
    kernel, two_heads, split, num_qo_heads, num_kv_heads, inplace
):
    head_dim, batch_size, qkv_len = 128, 3, 37
    nnz = batch_size * qkv_len
    q = torch.randn(nnz, num_qo_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(nnz, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    offsets = torch.tensor([0, 5, 99], dtype=torch.int32, device="cuda")
    indptr = torch.arange(
        0, nnz + 1, qkv_len, dtype=torch.int32, device="cuda"
    )  # 3 requests of qkv_len tokens
    pos_ids = torch.cat(
        [torch.arange(o, o + qkv_len, device="cuda") for o in offsets.tolist()]
    ).to(torch.int32)
    inv_freq = 1.0 / (
        1e4
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device="cuda") / head_dim)
    )
    freqs = torch.outer(torch.arange(256, device="cuda", dtype=torch.float32), inv_freq)
    cos_sin_cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1)
    args = (kernel, q, k, pos_ids, indptr, offsets, cos_sin_cache, inplace)

    q_ref, k_ref = _run_rope_variant(*args)
    try:
        flashinfer.rope._set_rope_launch_override(two_heads=two_heads, split=split)
        q_out, k_out = _run_rope_variant(*args)
        torch.cuda.synchronize()
    finally:
        flashinfer.rope._set_rope_launch_override()

    torch.testing.assert_close(q_out, q_ref, rtol=0, atol=0)
    torch.testing.assert_close(k_out, k_ref, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["cuda", "cutile"])
@parametrize_product(
    {
        "attention_type,num_qo_heads,num_kv_heads,rope_dim,no_rope_dim": [
            # MLA: Multiple Q heads, single shared K/V head
            ("mla", 128, 1, 64, 512),
            ("mla", 64, 1, 128, 256),
            ("mla", 128, 1, 64, 128),  # Explicit DeepSeek R1 MLA config case
            ("mla", 32, 1, 32, 96),
            # GQA: Multiple Q heads, fewer K/V heads (grouped)
            ("gqa", 32, 8, 64, 64),
            ("gqa", 64, 16, 128, 128),
            ("gqa", 24, 6, 32, 96),
            ("gqa", 32, 8, 128, 0),  # Llama3 8B standard config
            ("gqa", 64, 8, 128, 0),  # Llama3 70B standard config
            ("gqa", 64, 8, 64, 0),  # (plausible) GPT-OSS config
            # MHA: Equal Q and K/V heads
            ("mha", 32, 32, 64, 64),
            ("mha", 16, 16, 128, 128),
            ("mha", 8, 8, 32, 96),
        ],
        "num_tokens": [1, 19, 128, 199, 899, 2047],
        "input_dtype": [torch.float16, torch.bfloat16],
        "quant_dtype": [torch.float8_e4m3fn, torch.float8_e5m2],
        "enable_pdl": [True, False],
    },
    regular=pairwise_product_cases,
)
def test_generalized_rope_quantize(
    attention_type,
    num_qo_heads,
    num_kv_heads,
    rope_dim,
    no_rope_dim,
    num_tokens,
    input_dtype,
    quant_dtype,
    enable_pdl,
    backend,
):
    """Test generalized rope + quantization for MLA, GQA, and MHA architectures."""
    if backend == "cutile":
        from flashinfer.cutile.cutile_common import is_cuda_tile_available

        if not is_cuda_tile_available():
            pytest.skip("cuda.tile not available")
        capability = get_compute_capability(torch.device("cuda:0"))
        if capability < (9, 0):
            pytest.skip(
                "cuTile rope_quantize FP8 requires SM90 or newer; "
                f"got SM{capability[0]}{capability[1]}"
            )
        # The cuTile fused rope+quant kernel is MLA-scoped: it addresses the key
        # tensor as 2D [tokens, rope_dim] (single shared latent K head), matching
        # the DeepSeek/MLA use case it targets. GQA/MHA pass a 3D
        # [tokens, kv_heads, rope_dim] key, which the kernel cannot index.
        if attention_type != "mla":
            pytest.skip(
                "cuTile rope_quantize supports MLA-style 2D key tensors only "
                "(single shared K head); GQA/MHA multi-head K is not supported."
            )
        # cuTile backend currently validates only e4m3fn output and ignores PDL;
        # gate to its supported subset to avoid redundant / unsupported cases.
        if quant_dtype != torch.float8_e4m3fn:
            pytest.skip("cuTile rope_quantize backend supports float8_e4m3fn only.")
        if enable_pdl:
            pytest.skip(
                "cuTile rope_quantize backend ignores PDL; covered with enable_pdl=False."
            )
    device = "cuda:0"
    # Fixed seed for reproducibility across tests
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    total_dim = rope_dim + no_rope_dim

    # Create input tensors based on attention type
    q_in = torch.randn(
        num_tokens, num_qo_heads, total_dim, dtype=input_dtype, device=device
    )

    if attention_type == "mla":
        # MLA: K tensor is 2D (shared across all Q heads)
        k_in = torch.randn(num_tokens, total_dim, dtype=input_dtype, device=device)
    else:
        # GQA/MHA: K tensor is 3D (multiple K heads)
        k_in = torch.randn(
            num_tokens, num_kv_heads, total_dim, dtype=input_dtype, device=device
        )

    pos_ids = torch.arange(num_tokens, device=device)

    # Create reference implementation using FlashInferRotaryEmbedding
    rope_flashinfer = FlashInferRotaryEmbedding(
        total_dim,
        rope_dim,
        4096,  # max_position_embeddings
        10000,  # base
        False,  # is_neox_style
        input_dtype,
        device,
    )

    # Compute reference output
    q_out_f16_ref, k_out_f16_ref = rope_flashinfer.forward_native(pos_ids, q_in, k_in)
    q_out_f8_ref, k_out_f8_ref = map(
        lambda x: x.to(quant_dtype),
        (q_out_f16_ref, k_out_f16_ref),
    )

    # Prepare output tensors
    q_out = torch.empty_like(q_in, dtype=quant_dtype)
    k_out = torch.empty_like(k_in, dtype=quant_dtype)

    # Split input tensors into rope and nope parts
    q_rope_in = q_in[..., :rope_dim]
    q_nope_in = q_in[..., rope_dim:]
    k_rope_in = k_in[..., :rope_dim]
    k_nope_in = k_in[..., rope_dim:]

    # Prepare output tensor slices
    q_rope_out = q_out[..., :rope_dim]
    q_nope_out = q_out[..., rope_dim:]
    k_rope_out = k_out[..., :rope_dim]
    k_nope_out = k_out[..., rope_dim:]

    # Call the generalized function
    flashinfer.rope.rope_quantize_fp8(
        q_rope_in,
        k_rope_in,
        q_nope_in,
        k_nope_in,
        rope_flashinfer.cos_sin_cache,
        pos_ids,
        is_neox=False,
        q_rope_out=q_rope_out,
        k_rope_out=k_rope_out,
        q_nope_out=q_nope_out,
        k_nope_out=k_nope_out,
        quant_scale_q=1.0,
        quant_scale_kv=1.0,
        enable_pdl=enable_pdl,
        backend=backend,
    )

    # Verify results
    torch.testing.assert_close(
        q_out_f8_ref.float(),
        q_out.float(),
        atol=1e-2,
        rtol=2e-1,
        msg=f"Q output mismatch for {attention_type} with {num_qo_heads}/{num_kv_heads} heads, {rope_dim}/{no_rope_dim} dims",
    )
    torch.testing.assert_close(
        k_out_f8_ref.float(),
        k_out.float(),
        atol=1e-2,
        rtol=2e-1,
        msg=f"K output mismatch for {attention_type} with {num_qo_heads}/{num_kv_heads} heads, {rope_dim}/{no_rope_dim} dims",
    )


@parametrize_product(
    {
        "attention_type,num_qo_heads,num_kv_heads,rope_dim,no_rope_dim": [
            # MLA: Multiple Q heads, single shared K/V head
            ("mla", 128, 1, 64, 512),
            ("mla", 64, 1, 128, 256),
            ("mla", 128, 1, 64, 128),
            ("mla", 32, 1, 32, 96),
            # GQA: Multiple Q heads, fewer K/V heads (grouped)
            ("gqa", 32, 8, 64, 64),
            ("gqa", 64, 16, 128, 128),
            ("gqa", 24, 6, 32, 96),
            ("gqa", 32, 8, 128, 0),
            ("gqa", 64, 8, 128, 0),
            ("gqa", 64, 8, 64, 0),
            # MHA: Equal Q and K/V heads
            ("mha", 32, 32, 64, 64),
            ("mha", 16, 16, 128, 128),
            ("mha", 8, 8, 32, 96),
        ],
        "num_tokens": [1, 19, 128, 199, 899, 2047],
        "input_dtype": [torch.float16, torch.bfloat16],
        "quant_dtype": [torch.float8_e4m3fn, torch.float8_e5m2],
        "enable_pdl": [True, False],
        "kv_layout": ["NHD", "HND"],
        "page_size": [16, 32],
        "rope_idtype": [torch.int32, torch.int64],
    },
    regular=pairwise_product_cases,
)
def test_generalized_rope_quantize_append_kv_cache(
    attention_type,
    num_qo_heads,
    num_kv_heads,
    rope_dim,
    no_rope_dim,
    num_tokens,
    input_dtype,
    quant_dtype,
    enable_pdl,
    kv_layout,
    page_size,
    rope_idtype,
):
    device = "cuda:0"
    # Fixed seed for reproducibility
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    head_dim = rope_dim + no_rope_dim
    batch_size = 4

    # Build inputs following the same pattern used elsewhere
    if attention_type == "mla":
        # Q: (N, Hq, *), K: 2D (N, *)
        q_rope = torch.randn(
            num_tokens, num_qo_heads, rope_dim, dtype=input_dtype, device=device
        )
        q_nope = (
            None
            if no_rope_dim == 0
            else torch.randn(
                num_tokens, num_qo_heads, no_rope_dim, dtype=input_dtype, device=device
            )
        )
        k_rope = torch.randn(num_tokens, rope_dim, dtype=input_dtype, device=device)
        k_nope = (
            None
            if no_rope_dim == 0
            else torch.randn(num_tokens, no_rope_dim, dtype=input_dtype, device=device)
        )
        v = None
    else:
        # GQA/MHA: K/V are 3D
        q_rope = torch.randn(
            num_tokens, num_qo_heads, rope_dim, dtype=input_dtype, device=device
        )
        q_nope = (
            None
            if no_rope_dim == 0
            else torch.randn(
                num_tokens, num_qo_heads, no_rope_dim, dtype=input_dtype, device=device
            )
        )
        k_rope = torch.randn(
            num_tokens, num_kv_heads, rope_dim, dtype=input_dtype, device=device
        )
        k_nope = (
            None
            if no_rope_dim == 0
            else torch.randn(
                num_tokens, num_kv_heads, no_rope_dim, dtype=input_dtype, device=device
            )
        )
        v = torch.randn(
            num_tokens, num_kv_heads, head_dim, dtype=input_dtype, device=device
        )

    # Cos/sin and positions
    max_seq_len = 4096
    rope_ref = FlashInferRotaryEmbedding(
        head_dim, rope_dim, max_seq_len, 10000, False, input_dtype, device
    )
    pos_ids = torch.arange(num_tokens, device=device, dtype=rope_idtype)

    # Build paged metadata
    kv_append_length = torch.tensor(
        [num_tokens] + [0] * (batch_size - 1), dtype=torch.int32, device=device
    )
    kv_append_indptr = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.cumsum(kv_append_length, dim=0),
        ]
    )
    num_pages_per_req = torch.tensor(
        [(num_tokens + page_size - 1) // page_size] + [0] * (batch_size - 1),
        dtype=torch.int32,
        device=device,
    )
    kv_page_indptr = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.cumsum(num_pages_per_req, dim=0),
        ]
    )
    kv_page_indices = torch.arange(
        kv_page_indptr[-1].item(), dtype=torch.int32, device=device
    )
    kv_last_page_len = torch.tensor(
        [num_tokens % page_size if num_tokens % page_size != 0 else page_size]
        + [0] * (batch_size - 1),
        dtype=torch.int32,
        device=device,
    )
    # Allocate caches sized by required pages
    max_pages = kv_page_indptr[-1].item()

    # Get batch_indices and positions
    seq_lens = flashinfer.get_seq_lens(kv_page_indptr, kv_last_page_len, page_size)
    batch_indices, positions = flashinfer.get_batch_indices_positions(
        kv_append_indptr, seq_lens, num_tokens
    )

    # Fused call + cache allocation
    if attention_type == "mla":
        ckv_cache = torch.zeros(
            max_pages, page_size, no_rope_dim, dtype=quant_dtype, device=device
        )
        kpe_cache = torch.zeros(
            max_pages, page_size, rope_dim, dtype=quant_dtype, device=device
        )
        q_rope_out_fused, q_nope_out_fused = (
            flashinfer.rope.rope_quantize_fp8_append_paged_kv_cache(
                q_rope,
                k_rope,
                q_nope,
                k_nope,
                None,
                rope_ref.cos_sin_cache,
                pos_ids,
                (ckv_cache, kpe_cache),
                kv_page_indices,
                kv_page_indptr,
                batch_indices,
                positions,
                page_size=page_size,
                quantize_dtype=quant_dtype,
                quant_scale_q=1.0,
                quant_scale_kv=1.0,
                is_neox=False,
                enable_pdl=enable_pdl,
            )
        )
    else:
        # Allocate cache based on layout
        if kv_layout == "NHD":
            k_cache = torch.zeros(
                max_pages,
                page_size,
                num_kv_heads,
                head_dim,
                dtype=quant_dtype,
                device=device,
            )
            v_cache = torch.zeros(
                max_pages,
                page_size,
                num_kv_heads,
                head_dim,
                dtype=quant_dtype,
                device=device,
            )
        else:  # HND
            k_cache = torch.zeros(
                max_pages,
                num_kv_heads,
                page_size,
                head_dim,
                dtype=quant_dtype,
                device=device,
            )
            v_cache = torch.zeros(
                max_pages,
                num_kv_heads,
                page_size,
                head_dim,
                dtype=quant_dtype,
                device=device,
            )
        q_rope_out_fused, q_nope_out_fused = (
            flashinfer.rope.rope_quantize_fp8_append_paged_kv_cache(
                q_rope,
                k_rope,
                q_nope,
                k_nope,
                v,
                rope_ref.cos_sin_cache,
                pos_ids,
                (k_cache, v_cache),
                kv_page_indices,
                kv_page_indptr,
                batch_indices,
                positions,
                page_size=page_size,
                kv_layout=kv_layout,
                quantize_dtype=quant_dtype,
                quant_scale_q=1.0,
                quant_scale_kv=1.0,
                is_neox=False,
                enable_pdl=enable_pdl,
            )
        )
    # Compute reference output (handle None for no_rope_dim == 0)
    q_in = q_rope if q_nope is None else torch.cat([q_rope, q_nope], dim=-1)
    k_in = k_rope if k_nope is None else torch.cat([k_rope, k_nope], dim=-1)
    q_out_f16_ref, k_out_f16_ref = rope_ref.forward_native(pos_ids, q_in, k_in)
    q_out_f8_ref, k_out_f8_ref = map(
        lambda x: x.to(quant_dtype),
        (q_out_f16_ref, k_out_f16_ref),
    )

    # Fused vs Pytorch reference Q checks
    torch.testing.assert_close(
        q_out_f8_ref[..., :rope_dim].float(),
        q_rope_out_fused.float(),
        rtol=2e-1,
        atol=1e-2,
    )
    torch.testing.assert_close(
        q_out_f8_ref[..., rope_dim:].float(),
        q_nope_out_fused.float(),
        rtol=2e-1,
        atol=1e-2,
    )

    # expect 1-ULP differences between FP8 device rounding and PyTorch .to(fp8)
    if quant_dtype == torch.float8_e4m3fn:
        rtol_val, atol_val = 0.25, 0.5
    else:  # quant_dtype == torch.float8_e5m2:
        rtol_val, atol_val = 0.25, 1.0

    # if MLA: check ckv_cache, kpe_cache
    if attention_type == "mla":
        # Split K reference
        k_rope_ref = k_out_f8_ref[..., :rope_dim]
        k_nope_ref = k_out_f8_ref[..., rope_dim:]

        ckv_ref = torch.zeros_like(ckv_cache)
        kpe_ref = torch.zeros_like(kpe_cache)

        for i in range(num_tokens):
            b = batch_indices[i].item()
            pos = positions[i].item()
            page_iter = (kv_page_indptr[b].item() * page_size + pos) // page_size
            entry_idx = (kv_page_indptr[b].item() * page_size + pos) % page_size
            page_idx = kv_page_indices[page_iter].item()
            ckv_ref[page_idx, entry_idx, :] = k_nope_ref[i]
            kpe_ref[page_idx, entry_idx, :] = k_rope_ref[i]

        torch.testing.assert_close(
            ckv_cache.float(), ckv_ref.float(), rtol=rtol_val, atol=atol_val
        )
        torch.testing.assert_close(
            kpe_cache.float(), kpe_ref.float(), rtol=rtol_val, atol=atol_val
        )

    # if GQA/MHA: check k_cache, v_cache
    if attention_type == "gqa" or attention_type == "mha":
        # K reference
        k_ref = torch.zeros_like(k_cache)
        for i in range(num_tokens):
            b = batch_indices[i].item()
            pos = positions[i].item()
            page_iter = (kv_page_indptr[b].item() * page_size + pos) // page_size
            entry_idx = (kv_page_indptr[b].item() * page_size + pos) % page_size
            page_idx = kv_page_indices[page_iter].item()
            if kv_layout == "NHD":
                k_ref[page_idx, entry_idx, :, :] = k_out_f8_ref[i]  # [Hkv, head_dim]
            else:  # HND
                k_ref[page_idx, :, entry_idx, :] = k_out_f8_ref[i]  # [Hkv, head_dim]

        torch.testing.assert_close(
            k_cache.float(), k_ref.float(), rtol=rtol_val, atol=atol_val
        )

        # V reference (no RoPE on V; same quant scale as KV)
        quant_scale_kv = 1.0  # match fused call
        v_ref_tokens = (v * quant_scale_kv).to(quant_dtype)
        v_ref = torch.zeros_like(v_cache)
        for i in range(num_tokens):
            b = batch_indices[i].item()
            pos = positions[i].item()
            page_iter = (kv_page_indptr[b].item() * page_size + pos) // page_size
            entry_idx = (kv_page_indptr[b].item() * page_size + pos) % page_size
            page_idx = kv_page_indices[page_iter].item()
            if kv_layout == "NHD":
                v_ref[page_idx, entry_idx, :, :] = v_ref_tokens[i]
            else:  # HND
                v_ref[page_idx, :, entry_idx, :] = v_ref_tokens[i]

        torch.testing.assert_close(
            v_cache.float(), v_ref.float(), rtol=rtol_val, atol=atol_val
        )


@parametrize_product(
    {
        "attention_type,num_qo_heads,num_kv_heads,rope_dim,no_rope_dim": [
            # MLA: Multiple Q heads, single shared K/V head
            ("mla", 128, 1, 64, 512),
            ("mla", 32, 1, 32, 96),
            # GQA: Multiple Q heads, fewer K/V heads (grouped)
            ("gqa", 32, 8, 64, 64),
            ("gqa", 32, 8, 128, 0),  # Llama3 8B standard config
            # MHA: Equal Q and K/V heads
            ("mha", 32, 32, 64, 64),
            ("mha", 16, 16, 128, 128),
        ],
        "num_existing_tokens": [10, 50],
        "num_new_tokens": [1, 8],
        "input_dtype": [torch.float16, torch.bfloat16],
        "quant_dtype": [torch.float8_e4m3fn, torch.float8_e5m2],
        "enable_pdl": [True, False],
        "kv_layout": ["NHD", "HND"],
        "page_size": [16, 32],
        "rope_idtype": [torch.int32, torch.int64],
    },
    regular=pairwise_product_cases,
)
def test_rope_quantize_fp8_append_paged_kv_cache_decode(
    attention_type,
    num_qo_heads,
    num_kv_heads,
    rope_dim,
    no_rope_dim,
    num_existing_tokens,
    num_new_tokens,
    input_dtype,
    quant_dtype,
    enable_pdl,
    kv_layout,
    page_size,
    rope_idtype,
):
    """Test append to non-empty cache (decode/continuation scenario)."""
    device = "cuda:0"
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    head_dim = rope_dim + no_rope_dim
    batch_size = 2

    # Step 1: Pre-populate cache with existing tokens
    if attention_type == "mla":
        q_rope_existing = torch.randn(
            num_existing_tokens,
            num_qo_heads,
            rope_dim,
            dtype=input_dtype,
            device=device,
        )
        q_nope_existing = (
            None
            if no_rope_dim == 0
            else torch.randn(
                num_existing_tokens,
                num_qo_heads,
                no_rope_dim,
                dtype=input_dtype,
                device=device,
            )
        )
        k_rope_existing = torch.randn(
            num_existing_tokens, rope_dim, dtype=input_dtype, device=device
        )
        k_nope_existing = (
            None
            if no_rope_dim == 0
            else torch.randn(
                num_existing_tokens, no_rope_dim, dtype=input_dtype, device=device
            )
        )
        v_existing = None
    else:
        q_rope_existing = torch.randn(
            num_existing_tokens,
            num_qo_heads,
            rope_dim,
            dtype=input_dtype,
            device=device,
        )
        q_nope_existing = (
            None
            if no_rope_dim == 0
            else torch.randn(
                num_existing_tokens,
                num_qo_heads,
                no_rope_dim,
                dtype=input_dtype,
                device=device,
            )
        )
        k_rope_existing = torch.randn(
            num_existing_tokens,
            num_kv_heads,
            rope_dim,
            dtype=input_dtype,
            device=device,
        )
        k_nope_existing = (
            None
            if no_rope_dim == 0
            else torch.randn(
                num_existing_tokens,
                num_kv_heads,
                no_rope_dim,
                dtype=input_dtype,
                device=device,
            )
        )
        v_existing = torch.randn(
            num_existing_tokens,
            num_kv_heads,
            head_dim,
            dtype=input_dtype,
            device=device,
        )

    # Create RoPE reference
    max_seq_len = 4096
    rope_ref = FlashInferRotaryEmbedding(
        head_dim, rope_dim, max_seq_len, 10000, False, input_dtype, device
    )
    pos_ids_existing = torch.arange(
        num_existing_tokens, device=device, dtype=rope_idtype
    )

    # Build metadata for existing tokens (single request for simplicity)
    kv_append_length_existing = torch.tensor(
        [num_existing_tokens] + [0] * (batch_size - 1), dtype=torch.int32, device=device
    )
    kv_append_indptr_existing = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.cumsum(kv_append_length_existing, dim=0),
        ]
    )
    num_pages_existing = (num_existing_tokens + page_size - 1) // page_size
    kv_page_indptr_existing = torch.tensor(
        [0, num_pages_existing] + [num_pages_existing] * (batch_size - 1),
        dtype=torch.int32,
        device=device,
    )
    kv_page_indices_existing = torch.arange(
        num_pages_existing, dtype=torch.int32, device=device
    )
    kv_last_page_len_existing = torch.tensor(
        [
            num_existing_tokens % page_size
            if num_existing_tokens % page_size != 0
            else page_size
        ]
        + [0] * (batch_size - 1),
        dtype=torch.int32,
        device=device,
    )
    seq_lens_existing = flashinfer.get_seq_lens(
        kv_page_indptr_existing, kv_last_page_len_existing, page_size
    )
    batch_indices_existing, positions_existing = flashinfer.get_batch_indices_positions(
        kv_append_indptr_existing, seq_lens_existing, num_existing_tokens
    )

    # Allocate cache sized for existing + new tokens
    total_tokens = num_existing_tokens + num_new_tokens
    max_pages = (total_tokens + page_size - 1) // page_size

    if attention_type == "mla":
        ckv_cache = torch.zeros(
            max_pages, page_size, no_rope_dim, dtype=quant_dtype, device=device
        )
        kpe_cache = torch.zeros(
            max_pages, page_size, rope_dim, dtype=quant_dtype, device=device
        )
        # Pre-populate with existing tokens
        _, _ = flashinfer.rope.rope_quantize_fp8_append_paged_kv_cache(
            q_rope_existing,
            k_rope_existing,
            q_nope_existing,
            k_nope_existing,
            None,
            rope_ref.cos_sin_cache,
            pos_ids_existing,
            (ckv_cache, kpe_cache),
            kv_page_indices_existing,
            kv_page_indptr_existing,
            batch_indices_existing,
            positions_existing,
            page_size=page_size,
            quantize_dtype=quant_dtype,
            quant_scale_q=1.0,
            quant_scale_kv=1.0,
            is_neox=False,
            enable_pdl=enable_pdl,
        )
    else:
        if kv_layout == "NHD":
            k_cache = torch.zeros(
                max_pages,
                page_size,
                num_kv_heads,
                head_dim,
                dtype=quant_dtype,
                device=device,
            )
            v_cache = torch.zeros(
                max_pages,
                page_size,
                num_kv_heads,
                head_dim,
                dtype=quant_dtype,
                device=device,
            )
        else:  # HND
            k_cache = torch.zeros(
                max_pages,
                num_kv_heads,
                page_size,
                head_dim,
                dtype=quant_dtype,
                device=device,
            )
            v_cache = torch.zeros(
                max_pages,
                num_kv_heads,
                page_size,
                head_dim,
                dtype=quant_dtype,
                device=device,
            )
        # Pre-populate with existing tokens
        _, _ = flashinfer.rope.rope_quantize_fp8_append_paged_kv_cache(
            q_rope_existing,
            k_rope_existing,
            q_nope_existing,
            k_nope_existing,
            v_existing,
            rope_ref.cos_sin_cache,
            pos_ids_existing,
            (k_cache, v_cache),
            kv_page_indices_existing,
            kv_page_indptr_existing,
            batch_indices_existing,
            positions_existing,
            page_size=page_size,
            kv_layout=kv_layout,
            quantize_dtype=quant_dtype,
            quant_scale_q=1.0,
            quant_scale_kv=1.0,
            is_neox=False,
            enable_pdl=enable_pdl,
        )

    # Step 2: Append new tokens to the pre-populated cache
    if attention_type == "mla":
        q_rope_new = torch.randn(
            num_new_tokens, num_qo_heads, rope_dim, dtype=input_dtype, device=device
        )
        q_nope_new = (
            None
            if no_rope_dim == 0
            else torch.randn(
                num_new_tokens,
                num_qo_heads,
                no_rope_dim,
                dtype=input_dtype,
                device=device,
            )
        )
        k_rope_new = torch.randn(
            num_new_tokens, rope_dim, dtype=input_dtype, device=device
        )
        k_nope_new = (
            None
            if no_rope_dim == 0
            else torch.randn(
                num_new_tokens, no_rope_dim, dtype=input_dtype, device=device
            )
        )
        v_new = None
    else:
        q_rope_new = torch.randn(
            num_new_tokens, num_qo_heads, rope_dim, dtype=input_dtype, device=device
        )
        q_nope_new = (
            None
            if no_rope_dim == 0
            else torch.randn(
                num_new_tokens,
                num_qo_heads,
                no_rope_dim,
                dtype=input_dtype,
                device=device,
            )
        )
        k_rope_new = torch.randn(
            num_new_tokens, num_kv_heads, rope_dim, dtype=input_dtype, device=device
        )
        k_nope_new = (
            None
            if no_rope_dim == 0
            else torch.randn(
                num_new_tokens,
                num_kv_heads,
                no_rope_dim,
                dtype=input_dtype,
                device=device,
            )
        )
        v_new = torch.randn(
            num_new_tokens, num_kv_heads, head_dim, dtype=input_dtype, device=device
        )

    pos_ids_new = torch.arange(
        num_existing_tokens,
        num_existing_tokens + num_new_tokens,
        device=device,
        dtype=rope_idtype,
    )

    # Build metadata for new tokens (continue appending to first request)
    num_pages_new_needed = (total_tokens + page_size - 1) // page_size
    kv_page_indptr_new = torch.tensor(
        [0, num_pages_new_needed] + [num_pages_new_needed] * (batch_size - 1),
        dtype=torch.int32,
        device=device,
    )
    kv_page_indices_new = torch.arange(
        num_pages_new_needed, dtype=torch.int32, device=device
    )
    # For continuation, positions start at num_existing_tokens
    batch_indices_new = torch.zeros(num_new_tokens, device=device, dtype=torch.int32)
    positions_new = torch.arange(
        num_existing_tokens,
        num_existing_tokens + num_new_tokens,
        device=device,
        dtype=torch.int32,
    )

    # Snapshot existing cache for later comparison
    if attention_type == "mla":
        ckv_cache_before = ckv_cache.clone()
        kpe_cache_before = kpe_cache.clone()
    else:
        k_cache_before = k_cache.clone()
        v_cache_before = v_cache.clone()

    # Append new tokens
    if attention_type == "mla":
        q_rope_out_new, q_nope_out_new = (
            flashinfer.rope.rope_quantize_fp8_append_paged_kv_cache(
                q_rope_new,
                k_rope_new,
                q_nope_new,
                k_nope_new,
                None,
                rope_ref.cos_sin_cache,
                pos_ids_new,
                (ckv_cache, kpe_cache),
                kv_page_indices_new,
                kv_page_indptr_new,
                batch_indices_new,
                positions_new,
                page_size=page_size,
                quantize_dtype=quant_dtype,
                quant_scale_q=1.0,
                quant_scale_kv=1.0,
                is_neox=False,
                enable_pdl=enable_pdl,
            )
        )
    else:
        q_rope_out_new, q_nope_out_new = (
            flashinfer.rope.rope_quantize_fp8_append_paged_kv_cache(
                q_rope_new,
                k_rope_new,
                q_nope_new,
                k_nope_new,
                v_new,
                rope_ref.cos_sin_cache,
                pos_ids_new,
                (k_cache, v_cache),
                kv_page_indices_new,
                kv_page_indptr_new,
                batch_indices_new,
                positions_new,
                page_size=page_size,
                kv_layout=kv_layout,
                quantize_dtype=quant_dtype,
                quant_scale_q=1.0,
                quant_scale_kv=1.0,
                is_neox=False,
                enable_pdl=enable_pdl,
            )
        )

    # Verify Q outputs for new tokens (handle None for no_rope_dim == 0)
    q_in_new = (
        q_rope_new
        if q_nope_new is None
        else torch.cat([q_rope_new, q_nope_new], dim=-1)
    )
    k_in_new = (
        k_rope_new
        if k_nope_new is None
        else torch.cat([k_rope_new, k_nope_new], dim=-1)
    )
    q_out_f16_ref_new, k_out_f16_ref_new = rope_ref.forward_native(
        pos_ids_new, q_in_new, k_in_new
    )
    q_out_f8_ref_new = q_out_f16_ref_new.to(quant_dtype)
    k_out_f8_ref_new = k_out_f16_ref_new.to(quant_dtype)

    torch.testing.assert_close(
        q_out_f8_ref_new[..., :rope_dim].float(),
        q_rope_out_new.float(),
        rtol=2e-1,
        atol=1e-2,
    )
    torch.testing.assert_close(
        q_out_f8_ref_new[..., rope_dim:].float(),
        q_nope_out_new.float(),
        rtol=2e-1,
        atol=1e-2,
    )

    # FP8 tolerances
    if quant_dtype == torch.float8_e4m3fn:
        rtol_val, atol_val = 0.25, 0.5
    else:
        rtol_val, atol_val = 0.25, 1.0

    # Verify existing cache entries remain unchanged
    if attention_type == "mla":
        # Check that entries before num_existing_tokens are unchanged
        for i in range(num_existing_tokens):
            b = batch_indices_existing[i].item()
            pos = positions_existing[i].item()
            page_iter = (
                kv_page_indptr_existing[b].item() * page_size + pos
            ) // page_size
            entry_idx = (
                kv_page_indptr_existing[b].item() * page_size + pos
            ) % page_size
            page_idx = kv_page_indices_existing[page_iter].item()
            torch.testing.assert_close(
                ckv_cache[page_idx, entry_idx, :].float(),
                ckv_cache_before[page_idx, entry_idx, :].float(),
                rtol=0,
                atol=0,
                msg=f"Existing CKV cache entry {i} was modified",
            )
            torch.testing.assert_close(
                kpe_cache[page_idx, entry_idx, :].float(),
                kpe_cache_before[page_idx, entry_idx, :].float(),
                rtol=0,
                atol=0,
                msg=f"Existing KPE cache entry {i} was modified",
            )
    else:
        for i in range(num_existing_tokens):
            b = batch_indices_existing[i].item()
            pos = positions_existing[i].item()
            page_iter = (
                kv_page_indptr_existing[b].item() * page_size + pos
            ) // page_size
            entry_idx = (
                kv_page_indptr_existing[b].item() * page_size + pos
            ) % page_size
            page_idx = kv_page_indices_existing[page_iter].item()
            if kv_layout == "NHD":
                torch.testing.assert_close(
                    k_cache[page_idx, entry_idx, :, :].float(),
                    k_cache_before[page_idx, entry_idx, :, :].float(),
                    rtol=0,
                    atol=0,
                    msg=f"Existing K cache entry {i} was modified",
                )
                torch.testing.assert_close(
                    v_cache[page_idx, entry_idx, :, :].float(),
                    v_cache_before[page_idx, entry_idx, :, :].float(),
                    rtol=0,
                    atol=0,
                    msg=f"Existing V cache entry {i} was modified",
                )
            else:  # HND
                torch.testing.assert_close(
                    k_cache[page_idx, :, entry_idx, :].float(),
                    k_cache_before[page_idx, :, entry_idx, :].float(),
                    rtol=0,
                    atol=0,
                    msg=f"Existing K cache entry {i} was modified",
                )
                torch.testing.assert_close(
                    v_cache[page_idx, :, entry_idx, :].float(),
                    v_cache_before[page_idx, :, entry_idx, :].float(),
                    rtol=0,
                    atol=0,
                    msg=f"Existing V cache entry {i} was modified",
                )

    # Verify new cache entries are correct
    if attention_type == "mla":
        k_rope_ref_new = k_out_f8_ref_new[..., :rope_dim]
        k_nope_ref_new = k_out_f8_ref_new[..., rope_dim:]

        for i in range(num_new_tokens):
            b = batch_indices_new[i].item()
            pos = positions_new[i].item()
            page_iter = (kv_page_indptr_new[b].item() * page_size + pos) // page_size
            entry_idx = (kv_page_indptr_new[b].item() * page_size + pos) % page_size
            page_idx = kv_page_indices_new[page_iter].item()
            torch.testing.assert_close(
                ckv_cache[page_idx, entry_idx, :].float(),
                k_nope_ref_new[i].float(),
                rtol=rtol_val,
                atol=atol_val,
            )
            torch.testing.assert_close(
                kpe_cache[page_idx, entry_idx, :].float(),
                k_rope_ref_new[i].float(),
                rtol=rtol_val,
                atol=atol_val,
            )
    else:
        quant_scale_kv = 1.0
        v_ref_tokens_new = (v_new * quant_scale_kv).to(quant_dtype)

        for i in range(num_new_tokens):
            b = batch_indices_new[i].item()
            pos = positions_new[i].item()
            page_iter = (kv_page_indptr_new[b].item() * page_size + pos) // page_size
            entry_idx = (kv_page_indptr_new[b].item() * page_size + pos) % page_size
            page_idx = kv_page_indices_new[page_iter].item()
            if kv_layout == "NHD":
                torch.testing.assert_close(
                    k_cache[page_idx, entry_idx, :, :].float(),
                    k_out_f8_ref_new[i].float(),
                    rtol=rtol_val,
                    atol=atol_val,
                )
                torch.testing.assert_close(
                    v_cache[page_idx, entry_idx, :, :].float(),
                    v_ref_tokens_new[i].float(),
                    rtol=rtol_val,
                    atol=atol_val,
                )
            else:  # HND
                torch.testing.assert_close(
                    k_cache[page_idx, :, entry_idx, :].float(),
                    k_out_f8_ref_new[i].float(),
                    rtol=rtol_val,
                    atol=atol_val,
                )
                torch.testing.assert_close(
                    v_cache[page_idx, :, entry_idx, :].float(),
                    v_ref_tokens_new[i].float(),
                    rtol=rtol_val,
                    atol=atol_val,
                )


@pytest.mark.parametrize(
    "attention_type,num_qo_heads,num_kv_heads,rope_dim,no_rope_dim",
    [
        ("gqa", 64, 8, 128, 0),
        ("mla", 128, 1, 64, 512),
    ],
)
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("page_size", [16])
def test_rope_quantize_fp8_append_paged_kv_cache_padding(
    attention_type,
    num_qo_heads,
    num_kv_heads,
    rope_dim,
    no_rope_dim,
    kv_layout,
    page_size,
):
    """Test that CUDA graph padding tokens (batch_indices=-1) do not corrupt
    the KV cache.

    Simulates a decode batch with 3 real requests padded to 5 (as happens
    with FULL CUDA graphs). get_batch_indices_positions fills padding entries
    with batch_indices=-1. The fused kernel must skip those entries so that
    previously-written KV cache data is preserved.
    """
    device = "cuda:0"
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    head_dim = rope_dim + no_rope_dim
    input_dtype = torch.bfloat16
    quant_dtype = torch.float8_e4m3fn

    num_real_reqs = 3
    num_padded_reqs = 5
    num_real_tokens = num_real_reqs  # 1 decode token per request
    num_padded_tokens = num_padded_reqs
    real_seq_lens = [30, 50, 70]

    max_seq_len = 256
    rope_ref = FlashInferRotaryEmbedding(
        head_dim, rope_dim, max_seq_len, 10000, False, input_dtype, device
    )

    # --- Build paged KV metadata ---
    pages_per_req = [(s + page_size - 1) // page_size for s in real_seq_lens]
    total_real_pages = sum(pages_per_req)
    max_pages = total_real_pages + 10

    kv_indptr_list = [0]
    for p in pages_per_req:
        kv_indptr_list.append(kv_indptr_list[-1] + p)
    for _ in range(num_padded_reqs - num_real_reqs):
        kv_indptr_list.append(kv_indptr_list[-1])

    kv_indptr = torch.tensor(kv_indptr_list, dtype=torch.int32, device=device)
    kv_indices = torch.arange(max_pages, dtype=torch.int32, device=device)

    seq_lens = torch.zeros(num_padded_reqs, dtype=torch.int32, device=device)
    for i, s in enumerate(real_seq_lens):
        seq_lens[i] = s

    # qo_indptr: [0,1,2,3,3,3] — 3 real tokens, 2 padded (0 tokens each)
    qo_indptr = torch.zeros(num_padded_reqs + 1, dtype=torch.int32, device=device)
    for i in range(num_real_reqs):
        qo_indptr[i + 1] = qo_indptr[i] + 1
    for i in range(num_real_reqs, num_padded_reqs):
        qo_indptr[i + 1] = qo_indptr[i]

    # --- Allocate KV cache and pre-fill with "prior prefill" data ---
    if attention_type == "mla":
        ckv_cache = torch.randn(
            max_pages,
            page_size,
            no_rope_dim,
            dtype=input_dtype,
            device=device,
        ).to(quant_dtype)
        kpe_cache = torch.randn(
            max_pages,
            page_size,
            rope_dim,
            dtype=input_dtype,
            device=device,
        ).to(quant_dtype)
        ckv_cache_snapshot = ckv_cache.clone()
        kpe_cache_snapshot = kpe_cache.clone()
        paged_kv_cache = (ckv_cache, kpe_cache)
    else:
        if kv_layout == "NHD":
            cache_shape = (max_pages, page_size, num_kv_heads, head_dim)
        else:
            cache_shape = (max_pages, num_kv_heads, page_size, head_dim)
        k_cache = torch.randn(*cache_shape, dtype=input_dtype, device=device).to(
            quant_dtype
        )
        v_cache = torch.randn(*cache_shape, dtype=input_dtype, device=device).to(
            quant_dtype
        )
        k_cache_snapshot = k_cache.clone()
        v_cache_snapshot = v_cache.clone()
        paged_kv_cache = (k_cache, v_cache)

    # --- Build model tensors (padded size) ---
    if attention_type == "mla":
        q_rope = torch.randn(
            num_padded_tokens,
            num_qo_heads,
            rope_dim,
            dtype=input_dtype,
            device=device,
        )
        q_nope = (
            torch.randn(
                num_padded_tokens,
                num_qo_heads,
                no_rope_dim,
                dtype=input_dtype,
                device=device,
            )
            if no_rope_dim > 0
            else None
        )
        k_rope = torch.randn(
            num_padded_tokens, rope_dim, dtype=input_dtype, device=device
        )
        k_nope = (
            torch.randn(
                num_padded_tokens, no_rope_dim, dtype=input_dtype, device=device
            )
            if no_rope_dim > 0
            else None
        )
        v_in = None
    else:
        q_rope = torch.randn(
            num_padded_tokens,
            num_qo_heads,
            rope_dim,
            dtype=input_dtype,
            device=device,
        )
        q_nope = None
        k_rope = torch.randn(
            num_padded_tokens,
            num_kv_heads,
            rope_dim,
            dtype=input_dtype,
            device=device,
        )
        k_nope = None
        v_in = torch.randn(
            num_padded_tokens,
            num_kv_heads,
            head_dim,
            dtype=input_dtype,
            device=device,
        )

    pos_ids = torch.zeros(num_padded_tokens, dtype=torch.int32, device=device)
    for i in range(num_real_reqs):
        pos_ids[i] = real_seq_lens[i] - 1

    # --- Run get_batch_indices_positions (should fill padding with -1) ---
    batch_indices = torch.empty(num_padded_tokens, dtype=torch.int32, device=device)
    paged_positions = torch.empty(num_padded_tokens, dtype=torch.int32, device=device)
    # Pre-fill with stale data to simulate persistent CUDA graph buffers
    batch_indices.fill_(0)
    paged_positions.fill_(0)

    flashinfer.get_batch_indices_positions(
        qo_indptr,
        seq_lens,
        num_padded_tokens,
        batch_indices,
        paged_positions,
    )

    # Verify padding entries are filled with -1
    assert batch_indices[num_real_tokens:].eq(-1).all(), (
        f"Expected batch_indices[{num_real_tokens}:] == -1, "
        f"got {batch_indices[num_real_tokens:]}"
    )

    # --- Run the fused kernel ---
    flashinfer.rope.rope_quantize_fp8_append_paged_kv_cache(
        q_rope=q_rope,
        k_rope=k_rope,
        q_nope=q_nope,
        k_nope=k_nope,
        v=v_in,
        cos_sin_cache=rope_ref.cos_sin_cache,
        pos_ids=pos_ids,
        paged_kv_cache=paged_kv_cache,
        kv_indices=kv_indices,
        kv_indptr=kv_indptr,
        batch_indices=batch_indices,
        positions=paged_positions,
        page_size=page_size,
        kv_layout=kv_layout,
        quantize_dtype=quant_dtype,
        quant_scale_q=1.0,
        quant_scale_kv=1.0,
        is_neox=False,
    )

    # --- Verify: prefill data at non-decode positions is preserved ---
    # The decode writes to position seq_lens[i]-1 for each real request.
    # All other prefill positions must remain unchanged.
    for req_idx in range(num_real_reqs):
        sl = real_seq_lens[req_idx]
        for pos in [0, sl // 2]:  # check position 0 and a mid-position
            page_offset = pos // page_size
            entry_offset = pos % page_size
            page_iter = kv_indptr[req_idx].item() + page_offset
            page_idx = kv_indices[page_iter].item()

            if attention_type == "mla":
                torch.testing.assert_close(
                    ckv_cache[page_idx, entry_offset].float(),
                    ckv_cache_snapshot[page_idx, entry_offset].float(),
                    rtol=0,
                    atol=0,
                    msg=f"Req {req_idx} pos {pos}: CKV cache corrupted by padding",
                )
                torch.testing.assert_close(
                    kpe_cache[page_idx, entry_offset].float(),
                    kpe_cache_snapshot[page_idx, entry_offset].float(),
                    rtol=0,
                    atol=0,
                    msg=f"Req {req_idx} pos {pos}: KPE cache corrupted by padding",
                )
            else:
                if kv_layout == "NHD":
                    k_entry = k_cache[page_idx, entry_offset]
                    k_snap = k_cache_snapshot[page_idx, entry_offset]
                    v_entry = v_cache[page_idx, entry_offset]
                    v_snap = v_cache_snapshot[page_idx, entry_offset]
                else:
                    k_entry = k_cache[page_idx, :, entry_offset]
                    k_snap = k_cache_snapshot[page_idx, :, entry_offset]
                    v_entry = v_cache[page_idx, :, entry_offset]
                    v_snap = v_cache_snapshot[page_idx, :, entry_offset]
                torch.testing.assert_close(
                    k_entry.float(),
                    k_snap.float(),
                    rtol=0,
                    atol=0,
                    msg=f"Req {req_idx} pos {pos}: K cache corrupted by padding",
                )
                torch.testing.assert_close(
                    v_entry.float(),
                    v_snap.float(),
                    rtol=0,
                    atol=0,
                    msg=f"Req {req_idx} pos {pos}: V cache corrupted by padding",
                )


@pytest.mark.parametrize("num_tokens", [1, 19, 128, 199, 899, 2047])
@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("quant_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("enable_pdl", [True, False])
def test_mla_rope_quantize(
    num_tokens,
    input_dtype,
    quant_dtype,
    enable_pdl,
):
    device = "cuda:0"
    # Fixed seed for reproducibility across tests
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    num_qo_heads = 128
    q_in = torch.randn(num_tokens, num_qo_heads, 576, dtype=input_dtype, device=device)
    k_in = torch.randn(num_tokens, 576, dtype=input_dtype, device=device)
    pos_ids = torch.arange(num_tokens, device=device)

    # baseline
    rope_flashinfer = FlashInferRotaryEmbedding(
        576,
        64,
        4096,
        10000,
        False,  # is_neox_style
        input_dtype,
        device,
    )

    q_out_f16_ref, k_out_f16_ref = rope_flashinfer.forward_native(pos_ids, q_in, k_in)
    q_out_f8_ref, k_out_f8_ref = map(
        lambda x: x.to(quant_dtype),
        (q_out_f16_ref, k_out_f16_ref),
    )

    q_out = torch.empty_like(q_in, dtype=quant_dtype)
    k_out = torch.empty_like(k_in, dtype=quant_dtype)
    flashinfer.rope.mla_rope_quantize_fp8(
        q_in[..., :64],
        k_in[..., :64],
        q_in[..., 64:],
        k_in[..., 64:],
        rope_flashinfer.cos_sin_cache,
        pos_ids,
        is_neox=False,
        q_rope_out=q_out[..., :64],
        k_rope_out=k_out[..., :64],
        q_nope_out=q_out[..., 64:],
        k_nope_out=k_out[..., 64:],
        quant_scale_q=1.0,
        quant_scale_kv=1.0,
        enable_pdl=enable_pdl,
    )

    torch.testing.assert_close(
        q_out_f8_ref.float(), q_out.float(), atol=1e-2, rtol=2e-1
    )
    torch.testing.assert_close(
        k_out_f8_ref.float(), k_out.float(), atol=1e-2, rtol=2e-1
    )


@pytest.mark.parametrize("capability", [(8, 6), (8, 9)])
def test_rope_quantize_fp8_cutile_rejects_pre_sm90(monkeypatch, capability):
    """Reject unsupported FP8 architectures before importing or tuning cuTile."""
    monkeypatch.setattr(flashinfer.rope, "get_compute_capability", lambda _: capability)

    q_rope = torch.empty(1, 1, 2)
    k_rope = torch.empty(1, 2)
    q_nope = torch.empty(1, 1, 0)
    k_nope = torch.empty(1, 0)
    cos_sin_cache = torch.empty(1, 2, dtype=torch.float32)
    pos_ids = torch.zeros(1, dtype=torch.int32)

    expected = rf"requires SM90 or newer.*got SM{capability[0]}{capability[1]}"
    with pytest.raises(NotImplementedError, match=expected):
        flashinfer.rope.rope_quantize_fp8(
            q_rope,
            k_rope,
            q_nope,
            k_nope,
            cos_sin_cache,
            pos_ids,
            is_neox=False,
            quantize_dtype=torch.float8_e4m3fn,
            backend="cutile",
        )


@pytest.mark.parametrize("unsupported", ["neox", "multi_head_key", "bad_backend"])
def test_rope_quantize_fp8_cutile_rejects_unsupported(unsupported):
    """The cuTile dispatch guards must raise, not fall through to CUDA or the kernel.

    The parametrized test above only *skips* NeoX / GQA / MHA for the cuTile
    backend, so without this the documented contract is never exercised.
    """
    from flashinfer.cutile.cutile_common import is_cuda_tile_available

    if not is_cuda_tile_available():
        pytest.skip("cuda.tile not available")

    device, dt = "cuda:0", torch.bfloat16
    num_tokens, rope_dim, no_rope_dim, num_qo_heads = 4, 64, 512, 8
    kv_heads = 2

    q_rope = torch.randn(num_tokens, num_qo_heads, rope_dim, dtype=dt, device=device)
    q_nope = torch.randn(num_tokens, num_qo_heads, no_rope_dim, dtype=dt, device=device)
    # 2D key = the supported MLA layout; 3D key = the rejected GQA/MHA layout.
    k_rope_2d = torch.randn(num_tokens, rope_dim, dtype=dt, device=device)
    k_nope_2d = torch.randn(num_tokens, no_rope_dim, dtype=dt, device=device)
    k_rope_3d = torch.randn(num_tokens, kv_heads, rope_dim, dtype=dt, device=device)
    k_nope_3d = torch.randn(num_tokens, kv_heads, no_rope_dim, dtype=dt, device=device)
    cos_sin_cache = torch.randn(
        num_tokens, rope_dim, dtype=torch.float32, device=device
    )
    pos_ids = torch.arange(num_tokens, dtype=torch.int32, device=device)

    k_rope = k_rope_3d if unsupported == "multi_head_key" else k_rope_2d
    k_nope = k_nope_3d if unsupported == "multi_head_key" else k_nope_2d

    kwargs = dict(
        q_rope=q_rope,
        k_rope=k_rope,
        q_nope=q_nope,
        k_nope=k_nope,
        cos_sin_cache=cos_sin_cache,
        pos_ids=pos_ids,
        quant_scale_q=1.0,
        quant_scale_kv=1.0,
        is_neox=(unsupported == "neox"),
        backend="cuitle" if unsupported == "bad_backend" else "cutile",
    )
    # A misspelled backend must be rejected outright rather than silently
    # running the CUDA path.
    expected = ValueError if unsupported == "bad_backend" else NotImplementedError
    with pytest.raises(expected):
        flashinfer.rope.rope_quantize_fp8(**kwargs)


ROPE_BOUND_HEAD_DIM = 64

# Every public RoPE entry point, in-place and out-of-place. ``uses_pos_ids`` picks
# the ``pos_ids`` signature over the ``indptr``/``offsets`` one.
ROPE_ENTRY_POINTS = [
    (flashinfer.apply_rope_inplace, False),
    (flashinfer.apply_rope_pos_ids_inplace, True),
    (flashinfer.apply_llama31_rope_inplace, False),
    (flashinfer.apply_llama31_rope_pos_ids_inplace, True),
    (flashinfer.apply_rope, False),
    (flashinfer.apply_rope_pos_ids, True),
    (flashinfer.apply_llama31_rope, False),
    (flashinfer.apply_llama31_rope_pos_ids, True),
]
ROPE_ENTRY_POINT_IDS = [
    "apply_rope_inplace",
    "apply_rope_pos_ids_inplace",
    "apply_llama31_rope_inplace",
    "apply_llama31_rope_pos_ids_inplace",
    "apply_rope",
    "apply_rope_pos_ids",
    "apply_llama31_rope",
    "apply_llama31_rope_pos_ids",
]


def _rope_bound_inputs(
    device, q_head_dim=ROPE_BOUND_HEAD_DIM, k_head_dim=None, dtype=torch.float16
):
    """A single-sequence ragged batch: ``indptr`` has ``batch_size + 1`` entries and
    ``offsets`` has ``batch_size`` entries."""
    if k_head_dim is None:
        k_head_dim = q_head_dim
    nnz, nheads = 2, 2
    q = torch.zeros((nnz, nheads, q_head_dim), dtype=dtype, device=device)
    k = torch.zeros((nnz, nheads, k_head_dim), dtype=dtype, device=device)
    indptr = torch.tensor([0, nnz], dtype=torch.int32, device=device)
    offsets = torch.zeros((1,), dtype=torch.int32, device=device)
    pos_ids = torch.arange(nnz, dtype=torch.int32, device=device)
    return q, k, indptr, offsets, pos_ids


def _call_rope_entry_point(function, uses_pos_ids, rotary_dim, device, **head_dims):
    q, k, indptr, offsets, pos_ids = _rope_bound_inputs(device, **head_dims)
    if uses_pos_ids:
        return function(q, k, pos_ids, rotary_dim=rotary_dim)
    return function(q, k, indptr, offsets, rotary_dim=rotary_dim)


@pytest.mark.parametrize(
    "function,uses_pos_ids", ROPE_ENTRY_POINTS, ids=ROPE_ENTRY_POINT_IDS
)
@pytest.mark.parametrize(
    "rotary_dim", [2 * ROPE_BOUND_HEAD_DIM, 3 * ROPE_BOUND_HEAD_DIM]
)
def test_rope_rotary_dim_exceeds_head_dim_raises(function, uses_pos_ids, rotary_dim):
    # rotary_dim > head_dim would make the kernel read into the next head, so every
    # wrapper rejects it before any JIT/kernel work and this runs without a GPU.
    with pytest.raises(
        ValueError, match=r"head_dim \(q=\d+, k=\d+\) must be >= rotary_dim \(\d+\)"
    ):
        _call_rope_entry_point(function, uses_pos_ids, rotary_dim, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for the kernel")
@pytest.mark.parametrize(
    "function,uses_pos_ids", ROPE_ENTRY_POINTS, ids=ROPE_ENTRY_POINT_IDS
)
def test_rope_rotary_dim_equal_head_dim_does_not_raise(function, uses_pos_ids):
    # The out-of-place entry points drive the native launcher, whose own guard must
    # accept the valid rotary_dim == head_dim case.
    _call_rope_entry_point(function, uses_pos_ids, ROPE_BOUND_HEAD_DIM, "cuda")


@pytest.mark.parametrize(
    "function,uses_pos_ids", ROPE_ENTRY_POINTS, ids=ROPE_ENTRY_POINT_IDS
)
def test_rope_rotary_dim_exceeds_smaller_qk_head_raises(function, uses_pos_ids):
    # The native layer requires equal q/k head dimensions, but the Python bound
    # check runs first and names both dimensions in the error.
    with pytest.raises(ValueError, match=r"head_dim \(q=128, k=64\)"):
        _call_rope_entry_point(
            function,
            uses_pos_ids,
            rotary_dim=128,
            device="cpu",
            q_head_dim=128,
            k_head_dim=64,
        )


def _call_rope_with_tensors(function, uses_pos_ids, q, k, **kwargs):
    nnz = q.size(0)
    if uses_pos_ids:
        pos_ids = torch.arange(nnz, dtype=torch.int32, device=q.device)
        return function(q, k, pos_ids, **kwargs)
    indptr = torch.tensor([0, nnz], dtype=torch.int32, device=q.device)
    offsets = torch.zeros((1,), dtype=torch.int32, device=q.device)
    return function(q, k, indptr, offsets, **kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for the kernel")
@pytest.mark.parametrize(
    "function,uses_pos_ids", ROPE_ENTRY_POINTS, ids=ROPE_ENTRY_POINT_IDS
)
@pytest.mark.parametrize("bad_tensor", ["q", "k"])
def test_rope_rejects_strided_last_dim(function, uses_pos_ids, bad_tensor):
    nnz, nheads, head_dim = 4, 2, 128
    q = torch.randn((nnz, nheads, head_dim), dtype=torch.float16, device="cuda")
    k = torch.randn((nnz, nheads, head_dim), dtype=torch.float16, device="cuda")
    strided = torch.randn(
        (nnz, nheads, head_dim * 2), dtype=torch.float16, device="cuda"
    )[..., ::2]
    if bad_tensor == "q":
        q = strided
    else:
        k = strided
    with pytest.raises(RuntimeError, match=r"contiguous at last dimension"):
        _call_rope_with_tensors(function, uses_pos_ids, q, k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for the kernel")
@pytest.mark.parametrize(
    "function,uses_pos_ids", ROPE_ENTRY_POINTS, ids=ROPE_ENTRY_POINT_IDS
)
@pytest.mark.parametrize("bad_tensor", ["q", "k"])
def test_rope_rejects_unaligned_pointer(function, uses_pos_ids, bad_tensor):
    nnz, nheads, head_dim = 4, 2, 128
    q = torch.randn((nnz, nheads, head_dim), dtype=torch.float16, device="cuda")
    k = torch.randn((nnz, nheads, head_dim), dtype=torch.float16, device="cuda")
    misaligned = torch.randn(
        nnz * nheads * head_dim + 1, dtype=torch.float16, device="cuda"
    )[1:].view(nnz, nheads, head_dim)
    if bad_tensor == "q":
        q = misaligned
    else:
        k = misaligned
    with pytest.raises(ValueError, match=r"16-byte boundary"):
        _call_rope_with_tensors(function, uses_pos_ids, q, k)
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for the kernel")
@pytest.mark.parametrize(
    "function,uses_pos_ids", ROPE_ENTRY_POINTS, ids=ROPE_ENTRY_POINT_IDS
)
def test_rope_rejects_unaligned_outer_stride(function, uses_pos_ids):
    nnz, head_dim = 4, 128
    # Case 1: token stride (stride(0)) is not a multiple of 16 bytes (2 * 129 * 2 = 516B).
    q_bad_s0 = torch.randn((nnz, 2, head_dim + 1), dtype=torch.float16, device="cuda")[
        ..., :head_dim
    ]
    k_s0 = torch.randn((nnz, 2, head_dim), dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError, match=r"stride\(0\).*not a multiple of 16"):
        _call_rope_with_tensors(function, uses_pos_ids, q_bad_s0, k_s0)

    # Case 2: token stride is 16B-aligned (8 * 129 * 2 = 2064B), while head stride
    # (stride(1) = 129 * 2 = 258B) is not a multiple of 16 bytes.
    q_bad_s1 = torch.randn((nnz, 8, head_dim + 1), dtype=torch.float16, device="cuda")[
        ..., :head_dim
    ]
    assert (q_bad_s1.stride(0) * q_bad_s1.element_size()) % 16 == 0
    assert (q_bad_s1.stride(1) * q_bad_s1.element_size()) % 16 != 0
    k_s1 = torch.randn((nnz, 2, head_dim), dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError, match=r"stride\(1\).*not a multiple of 16"):
        _call_rope_with_tensors(function, uses_pos_ids, q_bad_s1, k_s1)
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for the kernel")
@pytest.mark.parametrize(
    "function,uses_pos_ids", ROPE_ENTRY_POINTS, ids=ROPE_ENTRY_POINT_IDS
)
@pytest.mark.parametrize(
    "head_dim,rotary_dim,interleave",
    [
        (128, -2, False),
        (128, 3, False),
        (128, 8, False),
        (128, 10, True),
        (512, 48, False),
    ],
)
def test_rope_rejects_incompatible_rotary_dim(
    function, uses_pos_ids, head_dim, rotary_dim, interleave
):
    q = torch.randn((2, 2, head_dim), dtype=torch.float16, device="cuda")
    k = torch.randn((2, 2, head_dim), dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError, match=r"rotary_dim"):
        _call_rope_with_tensors(
            function, uses_pos_ids, q, k, rotary_dim=rotary_dim, interleave=interleave
        )
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for the kernel")
@pytest.mark.parametrize(
    "function,uses_pos_ids", ROPE_ENTRY_POINTS, ids=ROPE_ENTRY_POINT_IDS
)
def test_rope_rotary_dim_zero_preserves_input(function, uses_pos_ids):
    q = torch.randn((2, 2, 128), dtype=torch.float16, device="cuda")
    k = torch.randn((2, 2, 128), dtype=torch.float16, device="cuda")
    q_ref, k_ref = q.clone(), k.clone()
    out = _call_rope_with_tensors(function, uses_pos_ids, q, k, rotary_dim=0)
    torch.cuda.synchronize()
    if out is None:
        assert torch.equal(q, q_ref)
        assert torch.equal(k, k_ref)
    else:
        assert torch.equal(out[0], q_ref)
        assert torch.equal(out[1], k_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for the kernel")
@pytest.mark.parametrize(
    "function,uses_pos_ids",
    ROPE_ENTRY_POINTS[4:],
    ids=ROPE_ENTRY_POINT_IDS[4:],
)
def test_rope_head_dim_512_16b_aligned_not_32b_aligned(function, uses_pos_ids):
    nnz, nheads, head_dim = 2, 2, 512
    raw = torch.randn(nnz * nheads * head_dim + 8, dtype=torch.float16, device="cuda")
    offset = 8 if (raw.data_ptr() % 32 == 0) else 0
    q = raw[offset : offset + nnz * nheads * head_dim].view(nnz, nheads, head_dim)
    assert q.data_ptr() % 32 == 16
    k = torch.randn((nnz, nheads, head_dim), dtype=torch.float16, device="cuda")
    q_out, k_out = _call_rope_with_tensors(function, uses_pos_ids, q, k)
    q_ref, k_ref = _call_rope_with_tensors(
        function, uses_pos_ids, q.contiguous().clone(), k
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(q_out, q_ref, atol=0, rtol=0)
    torch.testing.assert_close(k_out, k_ref, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for the kernel")
def test_rope_outer_stride_roles_and_singleton_exemption():
    nnz, nheads, head_dim = 4, 2, 128
    q_base = torch.randn((1, nheads, head_dim), dtype=torch.float16, device="cuda")
    k = torch.randn((nnz, nheads, head_dim), dtype=torch.float16, device="cuda")
    indptr = torch.tensor([0, nnz], dtype=torch.int32, device="cuda")
    offsets = torch.zeros((1,), dtype=torch.int32, device="cuda")

    # Read-only broadcast input (stride(0) == 0) is valid out-of-place.
    q_bcast = q_base.expand(nnz, nheads, head_dim)
    q_out, _ = flashinfer.apply_rope(q_bcast, k, indptr, offsets)
    q_ref, _ = flashinfer.apply_rope(q_bcast.contiguous(), k, indptr, offsets)
    torch.cuda.synchronize()
    torch.testing.assert_close(q_out, q_ref, atol=0, rtol=0)

    # Zero stride on an active output dim must be rejected (in-place aliases output).
    with pytest.raises(ValueError, match=r"must be positive when size\(0\) > 1"):
        flashinfer.apply_rope_inplace(q_bcast, k.clone(), indptr, offsets)

    # Singleton outer dim (size(1) == 1) with non-16B head stride (258B) is exempted
    # while token stride (8 * 129 * 2 = 2064B) stays 16B-aligned across nnz=2 tokens.
    q_single = torch.randn((2, 8, head_dim + 1), dtype=torch.float16, device="cuda")[
        :, :1, :head_dim
    ]
    assert (q_single.stride(0) * q_single.element_size()) % 16 == 0
    assert (q_single.stride(1) * q_single.element_size()) % 16 != 0
    k_single = torch.randn((2, 1, head_dim), dtype=torch.float16, device="cuda")
    indptr2 = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    q_s_out, _ = flashinfer.apply_rope(q_single, k_single, indptr2, offsets)
    q_single_contig = q_single.contiguous().clone()
    q_s_ref, _ = flashinfer.apply_rope(q_single_contig, k_single, indptr2, offsets)
    torch.cuda.synchronize()
    torch.testing.assert_close(q_s_out, q_s_ref, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for the kernel")
@pytest.mark.parametrize(
    "op_name",
    [
        "apply_rope",
        "apply_rope_pos_ids",
        "apply_rope_pos_ids_cos_sin_cache",
        "apply_llama31_rope",
        "apply_llama31_rope_pos_ids",
    ],
)
def test_rope_ffi_output_contract(op_name):
    nnz, nqo, nkv, head_dim = 4, 2, 2, 128
    q = torch.randn((nnz, nqo, head_dim), dtype=torch.float16, device="cuda")
    k = torch.randn((nnz, nkv, head_dim), dtype=torch.float16, device="cuda")
    indptr = torch.tensor([0, nnz], dtype=torch.int32, device="cuda")
    offsets = torch.zeros((1,), dtype=torch.int32, device="cuda")
    pos_ids = torch.arange(nnz, dtype=torch.int32, device="cuda")
    cos_sin_cache = torch.randn((16, head_dim), dtype=torch.float32, device="cuda")
    mod = flashinfer.rope.get_rope_module()

    def invoke(q_out, k_out):
        if op_name == "apply_rope":
            mod.apply_rope(
                q, k, q_out, k_out, indptr, offsets, head_dim, False, 1.0, 1e4
            )
        elif op_name == "apply_rope_pos_ids":
            mod.apply_rope_pos_ids(
                q, k, q_out, k_out, pos_ids, head_dim, False, 1.0, 1e4
            )
        elif op_name == "apply_rope_pos_ids_cos_sin_cache":
            mod.apply_rope_pos_ids_cos_sin_cache(
                q, k, q_out, k_out, cos_sin_cache, pos_ids, False
            )
        elif op_name == "apply_llama31_rope":
            mod.apply_llama31_rope(
                q,
                k,
                q_out,
                k_out,
                indptr,
                offsets,
                head_dim,
                False,
                8.0,
                5e5,
                1.0,
                4.0,
                8192.0,
            )
        else:
            mod.apply_llama31_rope_pos_ids(
                q, k, q_out, k_out, pos_ids, head_dim, False, 8.0, 5e5, 1.0, 4.0, 8192.0
            )

    k_ok = torch.empty_like(k)
    with pytest.raises(RuntimeError, match=r"3D tensor"):
        invoke(torch.empty((nnz, head_dim), dtype=torch.float16, device="cuda"), k_ok)
    with pytest.raises(RuntimeError, match=r"mismatch"):
        invoke(
            torch.empty((nnz - 1, nqo, head_dim), dtype=torch.float16, device="cuda"),
            k_ok,
        )
    with pytest.raises(RuntimeError, match=r"dtype must match"):
        invoke(torch.empty_like(q, dtype=torch.bfloat16), k_ok)
    with pytest.raises(RuntimeError, match=r"contiguous at last dimension"):
        q_strided_out = torch.empty(
            (nnz, nqo, head_dim * 2), dtype=torch.float16, device="cuda"
        )[..., ::2]
        invoke(q_strided_out, k_ok)
    with pytest.raises(ValueError, match=r"must be positive when size\(0\) > 1"):
        q_zero_stride_out = torch.empty(
            (1, nqo, head_dim), dtype=torch.float16, device="cuda"
        ).expand(nnz, nqo, head_dim)
        invoke(q_zero_stride_out, k_ok)

    # Output-only misaligned pointer (inputs stay 16B-aligned): vector-only ops reject,
    # while cos_sin_cache takes its scalar fallback and matches the contiguous output.
    q_mis_out = torch.empty(
        nnz * nqo * head_dim + 1, dtype=torch.float16, device="cuda"
    )[1:].view(nnz, nqo, head_dim)
    if op_name == "apply_rope_pos_ids_cos_sin_cache":
        q_ref_out = torch.empty_like(q)
        k_ref_out = torch.empty_like(k)
        invoke(q_mis_out, k_ok)
        invoke(q_ref_out, k_ref_out)
        torch.cuda.synchronize()
        torch.testing.assert_close(q_mis_out, q_ref_out, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(k_ok, k_ref_out, atol=1e-3, rtol=1e-3)
    else:
        with pytest.raises(ValueError, match=r"16-byte boundary"):
            invoke(q_mis_out, k_ok)
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for the kernel")
@pytest.mark.parametrize(
    "function",
    [flashinfer.apply_rope, flashinfer.apply_llama31_rope],
    ids=["apply_rope", "apply_llama31_rope"],
)
def test_rope_empty_ragged_strided_view_allowed(function):
    q = torch.empty((0, 2, 256), dtype=torch.float16, device="cuda")[..., ::2]
    k = torch.empty((0, 2, 256), dtype=torch.float16, device="cuda")[..., ::2]
    indptr = torch.zeros((2,), dtype=torch.int32, device="cuda")
    offsets = torch.zeros((1,), dtype=torch.int32, device="cuda")
    q_out, k_out = function(q, k, indptr, offsets)
    torch.cuda.synchronize()
    assert q_out.shape == (0, 2, 128)
    assert k_out.shape == (0, 2, 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for the kernel")
def test_rope_quantize_fp8_compact_24b_row():
    # Regression guard: non-16B-aligned FP8 output rows (24B) must keep working.
    device = "cuda"
    torch.manual_seed(0)
    num_tokens, num_heads, rope_dim = 2, 2, 24
    pos_ids = torch.arange(num_tokens, dtype=torch.int32, device=device)
    rope_ref = RotaryEmbedding(
        rope_dim, rope_dim, num_tokens, 10000, True, torch.float32, device
    )
    q_in = torch.randn(
        (num_tokens, num_heads, rope_dim), dtype=torch.float16, device=device
    )
    k_in = torch.randn(
        (num_tokens, num_heads, rope_dim), dtype=torch.float16, device=device
    )
    q_nope = torch.empty((num_tokens, num_heads, 0), dtype=torch.float16, device=device)
    k_nope = torch.empty((num_tokens, num_heads, 0), dtype=torch.float16, device=device)
    q_ref, k_ref = rope_ref.forward_native(pos_ids, q_in, k_in)
    q_out, k_out, _, _ = flashinfer.rope.rope_quantize_fp8(
        q_in, k_in, q_nope, k_nope, rope_ref.cos_sin_cache, pos_ids, is_neox=True
    )
    torch.cuda.synchronize()
    assert q_out.shape == (num_tokens, num_heads, rope_dim)
    assert k_out.shape == (num_tokens, num_heads, rope_dim)
    torch.testing.assert_close(
        q_out.float(), q_ref.to(torch.float8_e4m3fn).float(), atol=0.125, rtol=0.125
    )
    torch.testing.assert_close(
        k_out.float(), k_ref.to(torch.float8_e4m3fn).float(), atol=0.125, rtol=0.125
    )


if __name__ == "__main__":
    # test_rope(2, 1, 8, 8, 1, 128, "llama", 1.0, False)
    # test_rope_pos_ids(2, 1, 8, 8, 1, 128, "llama31", 1.0, False)
    # test_rope_cos_sin_cache(
    #     64, 64, 32, 8000, True, torch.bfloat16, "cuda", 32, 32, 1, 1
    # )
    test_mla_rope_quantize(1, torch.float16, torch.float8_e4m3fn)
