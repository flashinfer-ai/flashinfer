"""CPU-only dtype validation tests for trtllm_batch_decode_with_kv_cache_mla."""

import pytest

torch = pytest.importorskip("torch")

from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla
from flashinfer.mla import _core as mla_core


def _make_inputs(
    *,
    seq_lens_dtype: torch.dtype = torch.int32,
    block_tables_dtype: torch.dtype = torch.int32,
):
    batch_size = 2
    num_heads = 16
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    head_dim = kv_lora_rank + qk_rope_head_dim
    page_size = 32
    num_pages = 4

    return {
        "query": torch.zeros(
            (batch_size, 1, num_heads, head_dim), dtype=torch.bfloat16
        ),
        "kv_cache": torch.zeros(
            (num_pages, 1, page_size, head_dim), dtype=torch.bfloat16
        ),
        "workspace_buffer": torch.zeros(1024, dtype=torch.uint8),
        "qk_nope_head_dim": 128,
        "kv_lora_rank": kv_lora_rank,
        "qk_rope_head_dim": qk_rope_head_dim,
        "block_tables": torch.zeros((batch_size, 1), dtype=block_tables_dtype),
        "seq_lens": torch.tensor([16, 16], dtype=seq_lens_dtype),
        "max_seq_len": 32,
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["trtllm-gen", "cute-dsl", "auto"])
@pytest.mark.parametrize("bad_dtype", [torch.int64, torch.uint32, torch.float32])
def test_mla_rejects_non_int32_seq_lens(monkeypatch, backend, bad_dtype):
    if backend == "auto":
        monkeypatch.setattr(mla_core, "get_compute_capability", lambda _dev: (10, 0))
    inputs = _make_inputs(seq_lens_dtype=bad_dtype)
    with pytest.raises(
        ValueError, match=rf"seq_lens must have dtype torch\.int32, got {bad_dtype}"
    ):
        trtllm_batch_decode_with_kv_cache_mla(**inputs, backend=backend)


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["trtllm-gen", "cute-dsl", "auto"])
@pytest.mark.parametrize("bad_dtype", [torch.int64, torch.uint32, torch.float32])
def test_mla_rejects_non_int32_block_tables(monkeypatch, backend, bad_dtype):
    if backend == "auto":
        monkeypatch.setattr(mla_core, "get_compute_capability", lambda _dev: (10, 0))
    inputs = _make_inputs(block_tables_dtype=bad_dtype)
    with pytest.raises(
        ValueError,
        match=rf"block_tables must have dtype torch\.int32, got {bad_dtype}",
    ):
        trtllm_batch_decode_with_kv_cache_mla(**inputs, backend=backend)
