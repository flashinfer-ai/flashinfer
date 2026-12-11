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

# The prepared runner must launch exactly what the public functional API
# launches with backend="trtllm-gen", so outputs are compared bitwise.

import pytest
import torch

from flashinfer.mla import (
    prepare_trtllm_batch_decode_with_kv_cache_mla,
    trtllm_batch_decode_with_kv_cache_mla,
)
from flashinfer.utils import get_compute_capability

_WORKSPACE_BYTES = 128 * 1024 * 1024


def _skip_unsupported():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("TRTLLM-GEN MLA requires SM100/SM103/SM107")


def _make_inputs(batch_size, q_len, num_heads, dims, page_size, dtype, max_kv):
    kv_lora_rank, qk_rope_head_dim = dims
    head_dim = kv_lora_rank + qk_rope_head_dim
    device = "cuda"
    seq_lens = torch.randint(1, max_kv + 1, (batch_size,), dtype=torch.int32)
    seq_lens[-1] = max_kv
    pages_per_seq = (max_kv + page_size - 1) // page_size
    num_pages = batch_size * pages_per_seq + 3
    block_tables = (
        torch.randperm(num_pages, dtype=torch.int32)[: batch_size * pages_per_seq]
        .view(batch_size, pages_per_seq)
        .to(device)
    )
    query = torch.randn(batch_size, q_len, num_heads, head_dim, device=device)
    kv_cache = torch.randn(num_pages, page_size, head_dim, device=device)
    return (
        query.to(dtype),
        kv_cache.to(dtype),
        block_tables,
        seq_lens.to(device),
        int(seq_lens.max()),
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "dims,num_heads", [((512, 64), 16), ((512, 64), 128), ((256, 64), 32)]
)
@pytest.mark.parametrize("page_size", [32, 64])
@pytest.mark.parametrize("q_len", [1, 2])
def test_prepared_matches_functional(dtype, dims, num_heads, page_size, q_len):
    _skip_unsupported()
    torch.manual_seed(0)
    kv_lora_rank, qk_rope_head_dim = dims
    bmm1_scale = 0.5 / (kv_lora_rank + qk_rope_head_dim) ** 0.5
    bmm2_scale = 0.75 if dtype == torch.float8_e4m3fn else 1.0
    workspace = torch.zeros(_WORKSPACE_BYTES, dtype=torch.int8, device="cuda")
    runner = prepare_trtllm_batch_decode_with_kv_cache_mla(
        workspace,
        num_heads=num_heads,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        page_size=page_size,
        max_batch_size=64,
        dtype=dtype,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
    )
    # One runner serves varying batch sizes, KV lengths and caches.
    for batch_size, max_kv in ((1, 37), (7, 1500), (64, 4096)):
        query, kv_cache, block_tables, seq_lens, max_seq_len = _make_inputs(
            batch_size, q_len, num_heads, dims, page_size, dtype, max_kv
        )
        ref = trtllm_batch_decode_with_kv_cache_mla(
            query=query,
            kv_cache=kv_cache.unsqueeze(1),
            workspace_buffer=workspace,
            qk_nope_head_dim=128,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_seq_len=max_seq_len,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            backend="trtllm-gen",
        )
        out = runner(query, kv_cache, block_tables, seq_lens, max_seq_len)
        assert torch.equal(out, ref)
        out4 = torch.empty_like(ref)
        assert (
            runner(
                query, kv_cache.unsqueeze(1), block_tables, seq_lens, max_seq_len, out4
            )
            is out4
        )
        assert torch.equal(out4, ref)


def test_prepared_cuda_graph_replay():
    _skip_unsupported()
    torch.manual_seed(0)
    num_heads, dims, page_size, dtype = 128, (512, 64), 64, torch.bfloat16
    workspace = torch.zeros(_WORKSPACE_BYTES, dtype=torch.int8, device="cuda")
    runner = prepare_trtllm_batch_decode_with_kv_cache_mla(
        workspace,
        num_heads=num_heads,
        kv_lora_rank=dims[0],
        qk_rope_head_dim=dims[1],
        page_size=page_size,
        max_batch_size=8,
        bmm1_scale=576**-0.5,
    )
    query, kv_cache, block_tables, seq_lens, _ = _make_inputs(
        8, 1, num_heads, dims, page_size, dtype, 2048
    )
    out = torch.empty(query.shape[:-1] + (dims[0],), dtype=dtype, device="cuda")

    def launch():
        runner(query, kv_cache, block_tables, seq_lens, 2048, out)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()

    # Replay with new values written into the captured inputs.
    for _ in range(2):
        new = _make_inputs(8, 1, num_heads, dims, page_size, dtype, 2048)
        for dst, src in zip(
            (query, kv_cache, block_tables, seq_lens), new[:4], strict=True
        ):
            dst.copy_(src)
        graph.replay()
        expected = torch.empty_like(out)
        launch_out = runner(query, kv_cache, block_tables, seq_lens, 2048, expected)
        torch.cuda.synchronize()
        assert torch.equal(out, launch_out)


def test_prepared_rejects_mismatched_inputs():
    _skip_unsupported()
    workspace = torch.zeros(_WORKSPACE_BYTES, dtype=torch.int8, device="cuda")
    with pytest.raises(ValueError, match="block_size"):
        prepare_trtllm_batch_decode_with_kv_cache_mla(
            workspace,
            num_heads=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            page_size=16,
            max_batch_size=4,
        )
    runner = prepare_trtllm_batch_decode_with_kv_cache_mla(
        workspace,
        num_heads=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        page_size=64,
        max_batch_size=4,
    )
    query, kv_cache, block_tables, seq_lens, max_seq_len = _make_inputs(
        5, 1, 128, (512, 64), 64, torch.bfloat16, 128
    )
    with pytest.raises(ValueError, match="max_batch_size"):
        runner(query, kv_cache, block_tables, seq_lens, max_seq_len)
    with pytest.raises(ValueError, match="query"):
        runner(query[:4, :, :64], kv_cache, block_tables, seq_lens, max_seq_len)
    with pytest.raises(ValueError, match="kv_cache"):
        runner(query[:4], kv_cache[:, :32], block_tables, seq_lens, max_seq_len)
    with pytest.raises(ValueError, match="int32"):
        runner(query[:4], kv_cache, block_tables.long(), seq_lens, max_seq_len)
    query, block_tables, seq_lens = query[:4], block_tables[:4], seq_lens[:4]
    with pytest.raises(ValueError, match="batch size"):
        runner(query, kv_cache, block_tables[:3], seq_lens, max_seq_len)
    with pytest.raises(ValueError, match="block_tables"):
        runner(query, kv_cache, block_tables[:, 0], seq_lens, max_seq_len)
    with pytest.raises(ValueError, match="seq_lens"):
        runner(query, kv_cache, block_tables, seq_lens[:3], max_seq_len)
    with pytest.raises(ValueError, match="contiguous"):
        runner(
            query.view(2, 2, 128, 576).transpose(0, 1),
            kv_cache,
            block_tables[:2],
            seq_lens[:2],
            max_seq_len,
        )
    with pytest.raises(ValueError, match="contiguous"):
        runner(
            query,
            kv_cache,
            block_tables,
            seq_lens.repeat_interleave(2)[::2],
            max_seq_len,
        )
    with pytest.raises(ValueError, match="contiguous"):
        runner(query, kv_cache, block_tables.repeat(1, 2)[:, ::2], seq_lens, 128)
    with pytest.raises(ValueError, match="unit stride"):
        runner(
            query,
            kv_cache.repeat_interleave(2, dim=-1)[..., ::2],
            block_tables,
            seq_lens,
            max_seq_len,
        )
    with pytest.raises(ValueError, match="kv_cache"):
        runner(query, kv_cache.unsqueeze(1)[:, :0], block_tables, seq_lens, max_seq_len)
    with pytest.raises(ValueError, match="must be positive"):
        runner(query, kv_cache, block_tables, seq_lens, 0)
    with pytest.raises(ValueError, match="must be positive"):
        runner(query[:, :0], kv_cache, block_tables, seq_lens, max_seq_len)
    with pytest.raises(ValueError, match="must be positive"):
        runner(query[:0], kv_cache, block_tables[:0], seq_lens[:0], max_seq_len)
    with pytest.raises(ValueError, match="inputs must be on"):
        runner(query, kv_cache, block_tables, seq_lens.cpu(), max_seq_len)
    out = torch.empty(4, 1, 128, 512, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="out must be"):
        runner(query, kv_cache, block_tables, seq_lens, max_seq_len, out)
