"""The FA2 decode / prefill kernels read and write q, k, v and o with 16-byte vector accesses.

They walk each tensor with its strides, so the leading dimensions may be strided (for example q, k
and v sliced out of one packed QKV buffer), but every row must be contiguous and must start on a
16-byte boundary. An input that breaks this used to give wrong values or an asynchronous
misaligned-address fault (#10176); the bindings now reject it with a ValueError.
"""

import pytest
import torch
from tests.jit.test_helpers.jit_utils import (
    gen_decode_attention_modules,
    gen_prefill_attention_modules,
)

import flashinfer
from flashinfer.utils import has_flashinfer_jit_cache

NUM_QO_HEADS, NUM_KV_HEADS, HEAD_DIM = 8, 2, 128
SEQ_LEN, PAGE_SIZE = 32, 16


@pytest.fixture(
    autouse=not has_flashinfer_jit_cache(),
    scope="module",
)
def warmup_jit():
    flashinfer.jit.build_jit_specs(
        gen_decode_attention_modules(
            [torch.float16],  # q_dtypes
            [torch.float16],  # kv_dtypes
            [HEAD_DIM],  # head_dims
            [0],  # pos_encoding_modes
            [False],  # use_sliding_windows
            [False],  # use_logits_soft_caps
        )
        + gen_prefill_attention_modules(
            [torch.float16],  # q_dtypes
            [torch.float16],  # kv_dtypes
            [HEAD_DIM],  # head_dims
            [0],  # pos_encoding_modes
            [False],  # use_sliding_windows
            [False],  # use_logits_soft_caps
            [False],  # use_fp16_qk_reductions
        ),
        verbose=False,
    )
    yield


def _strided_last_dim(shape):
    """Same shape and values as a contiguous tensor, but stride 2 in the last dimension."""
    *leading, last = shape
    wide = torch.randn(*leading, last * 2, dtype=torch.float16, device="cuda")
    return wide[..., ::2]


def _misaligned(shape):
    """A contiguous tensor whose data pointer is 2 bytes past a 16-byte boundary."""
    numel = torch.Size(shape).numel()
    flat = torch.randn(numel + 1, dtype=torch.float16, device="cuda")[1:]
    return flat.view(shape)


def _padded_rows(shape, padding=8):
    """Leading-dimension rows padded to a stride that is still a multiple of 16 bytes."""
    *leading, last = shape
    rows = 1
    for size in leading:
        rows *= size
    wide = torch.randn(rows, last + padding, dtype=torch.float16, device="cuda")
    return wide[:, :last].view(*shape)


# (how the input is built, what the error must say)
UNREADABLE = [
    pytest.param(_strided_last_dim, "contiguous last dimension", id="strided-last-dim"),
    pytest.param(_misaligned, "16-byte aligned", id="misaligned"),
]


def _workspace_buffer():
    return torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")


def _paged_kv_cache():
    """(k_cache, v_cache), each [num_pages, PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM], for one request."""
    num_pages = SEQ_LEN // PAGE_SIZE
    k_cache = torch.randn(
        num_pages, PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda"
    )
    v_cache = torch.randn_like(k_cache)
    indptr = torch.tensor([0, num_pages], dtype=torch.int32, device="cuda")
    indices = torch.arange(num_pages, dtype=torch.int32, device="cuda")
    last_page_len = torch.tensor([PAGE_SIZE], dtype=torch.int32, device="cuda")
    return (k_cache, v_cache), indptr, indices, last_page_len


def _qo_indptr(qo_len):
    return torch.tensor([0, qo_len], dtype=torch.int32, device="cuda")


@pytest.mark.parametrize("make_bad, message", UNREADABLE)
def test_batch_paged_decode_rejects_q_without_aligned_rows(make_bad, message):
    paged_kv_cache, indptr, indices, last_page_len = _paged_kv_cache()
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace_buffer(), "NHD", backend="fa2"
    )
    wrapper.plan(
        indptr=indptr,
        indices=indices,
        last_page_len=last_page_len,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=PAGE_SIZE,
    )
    q = make_bad((1, NUM_QO_HEADS, HEAD_DIM))
    with pytest.raises(ValueError, match=f"q .*{message}"):
        wrapper.run(q, paged_kv_cache)


@pytest.mark.parametrize("make_bad, message", UNREADABLE)
def test_batch_paged_decode_rejects_kv_cache_without_aligned_rows(make_bad, message):
    _, indptr, indices, last_page_len = _paged_kv_cache()
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace_buffer(), "NHD", backend="fa2"
    )
    wrapper.plan(
        indptr=indptr,
        indices=indices,
        last_page_len=last_page_len,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=PAGE_SIZE,
    )
    q = torch.randn(1, NUM_QO_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    shape = (SEQ_LEN // PAGE_SIZE, PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM)
    with pytest.raises(ValueError, match=f"paged_k_cache .*{message}"):
        wrapper.run(q, (make_bad(shape), make_bad(shape)))


@pytest.mark.parametrize("make_bad, message", UNREADABLE)
def test_batch_paged_prefill_rejects_q_without_aligned_rows(make_bad, message):
    paged_kv_cache, indptr, indices, last_page_len = _paged_kv_cache()
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _workspace_buffer(), "NHD", backend="fa2"
    )
    wrapper.plan(
        qo_indptr=_qo_indptr(SEQ_LEN),
        paged_kv_indptr=indptr,
        paged_kv_indices=indices,
        paged_kv_last_page_len=last_page_len,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim_qk=HEAD_DIM,
        page_size=PAGE_SIZE,
        causal=False,
    )
    q = make_bad((SEQ_LEN, NUM_QO_HEADS, HEAD_DIM))
    with pytest.raises(ValueError, match=f"q .*{message}"):
        wrapper.run(q, paged_kv_cache)


@pytest.mark.parametrize("argument", ["q", "k", "v"])
@pytest.mark.parametrize("make_bad, message", UNREADABLE)
def test_batch_ragged_prefill_rejects_unreadable_input(argument, make_bad, message):
    def tensor(num_heads):
        return torch.randn(
            SEQ_LEN, num_heads, HEAD_DIM, dtype=torch.float16, device="cuda"
        )

    inputs = {
        "q": tensor(NUM_QO_HEADS),
        "k": tensor(NUM_KV_HEADS),
        "v": tensor(NUM_KV_HEADS),
    }
    inputs[argument] = make_bad(inputs[argument].shape)
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        _workspace_buffer(), "NHD", backend="fa2"
    )
    wrapper.plan(
        _qo_indptr(SEQ_LEN),
        _qo_indptr(SEQ_LEN),
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        causal=False,
    )
    with pytest.raises(ValueError, match=f"{argument} .*{message}"):
        wrapper.run(inputs["q"], inputs["k"], inputs["v"])


@pytest.mark.parametrize("argument", ["q", "k", "v"])
def test_single_decode_rejects_misaligned_input(argument):
    def kv(num_heads):
        return torch.randn(
            num_heads, SEQ_LEN, HEAD_DIM, dtype=torch.float16, device="cuda"
        )

    # q is [num_qo_heads, HEAD_DIM]; k and v are [num_kv_heads, SEQ_LEN, HEAD_DIM]
    inputs = {
        "q": torch.randn(NUM_QO_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda"),
        "k": kv(NUM_KV_HEADS),
        "v": kv(NUM_KV_HEADS),
    }
    inputs[argument] = _misaligned(inputs[argument].shape)
    # A strided q, k or v is already rejected by the contiguous check of this binding.
    with pytest.raises(ValueError, match=f"{argument} .*16-byte aligned"):
        flashinfer.single_decode_with_kv_cache(inputs["q"], inputs["k"], inputs["v"])


@pytest.mark.parametrize("argument", ["q", "k", "v"])
@pytest.mark.parametrize("make_bad, message", UNREADABLE)
def test_single_prefill_rejects_unreadable_input(argument, make_bad, message):
    def tensor(num_heads):
        return torch.randn(
            SEQ_LEN, num_heads, HEAD_DIM, dtype=torch.float16, device="cuda"
        )

    inputs = {
        "q": tensor(NUM_QO_HEADS),
        "k": tensor(NUM_KV_HEADS),
        "v": tensor(NUM_KV_HEADS),
    }
    inputs[argument] = make_bad(inputs[argument].shape)
    with pytest.raises(ValueError, match=f"{argument} .*{message}"):
        flashinfer.single_prefill_with_kv_cache(
            inputs["q"], inputs["k"], inputs["v"], causal=False
        )


def test_batch_paged_decode_accepts_padded_rows():
    paged_kv_cache, indptr, indices, last_page_len = _paged_kv_cache()
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace_buffer(), "NHD", backend="fa2"
    )
    wrapper.plan(
        indptr=indptr,
        indices=indices,
        last_page_len=last_page_len,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=PAGE_SIZE,
    )
    q = _padded_rows((1, NUM_QO_HEADS, HEAD_DIM))
    assert q.stride(1) == HEAD_DIM + 8
    torch.testing.assert_close(
        wrapper.run(q, paged_kv_cache),
        wrapper.run(q.contiguous(), paged_kv_cache),
        rtol=1e-3,
        atol=1e-3,
    )


def test_batch_ragged_prefill_accepts_padded_rows():
    def tensor(num_heads):
        return _padded_rows((SEQ_LEN, num_heads, HEAD_DIM))

    q, k, v = tensor(NUM_QO_HEADS), tensor(NUM_KV_HEADS), tensor(NUM_KV_HEADS)
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        _workspace_buffer(), "NHD", backend="fa2"
    )
    wrapper.plan(
        _qo_indptr(SEQ_LEN),
        _qo_indptr(SEQ_LEN),
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        causal=False,
    )
    torch.testing.assert_close(
        wrapper.run(q, k, v),
        wrapper.run(q.contiguous(), k.contiguous(), v.contiguous()),
        rtol=1e-3,
        atol=1e-3,
    )
