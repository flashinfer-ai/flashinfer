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

# Prepare a TRTLLM-GEN dense MLA decode runner once (SM100/SM103), launch it
# for several batches, check each against the functional API, and compare the
# host time per call of the two entry points.

import time

import torch

import flashinfer

NUM_HEADS, KV_LORA_RANK, QK_ROPE_HEAD_DIM, PAGE_SIZE = 16, 512, 64, 64
HEAD_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM
MAX_BATCH_SIZE, MAX_KV = 256, 2048
SM_SCALE = 192**-0.5  # qk_nope_head_dim + qk_rope_head_dim of DeepSeek-V2


def make_batch(batch_size: int, kv_cache: torch.Tensor):
    pages_per_seq = MAX_KV // PAGE_SIZE
    query = torch.randn(batch_size, 1, NUM_HEADS, HEAD_DIM, device="cuda")
    block_tables = torch.randperm(kv_cache.shape[0], device="cuda")[
        : batch_size * pages_per_seq
    ].view(batch_size, pages_per_seq)
    seq_lens = torch.randint(1, MAX_KV + 1, (batch_size,), device="cuda")
    return query.bfloat16(), block_tables.int(), seq_lens.int()


def host_us_per_call(fn, iters: int = 500) -> float:
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    elapsed = time.perf_counter() - start
    torch.cuda.synchronize()
    return elapsed / iters * 1e6


def main() -> None:
    workspace = torch.zeros(128 << 20, dtype=torch.int8, device="cuda")
    num_pages = MAX_BATCH_SIZE * MAX_KV // PAGE_SIZE
    kv_cache = torch.randn(num_pages, PAGE_SIZE, HEAD_DIM, device="cuda").bfloat16()

    # Static configuration is validated once; each launch only checks shapes.
    runner = flashinfer.mla.prepare_trtllm_batch_decode_with_kv_cache_mla(
        workspace,
        num_heads=NUM_HEADS,
        kv_lora_rank=KV_LORA_RANK,
        qk_rope_head_dim=QK_ROPE_HEAD_DIM,
        page_size=PAGE_SIZE,
        max_batch_size=MAX_BATCH_SIZE,
        bmm1_scale=SM_SCALE,
    )

    for batch_size in (1, 64, 256):
        query, block_tables, seq_lens = make_batch(batch_size, kv_cache)

        def prepared():
            return runner(query, kv_cache, block_tables, seq_lens, MAX_KV)

        def functional():
            return flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(
                query=query,
                kv_cache=kv_cache.unsqueeze(1),
                workspace_buffer=workspace,
                qk_nope_head_dim=128,
                kv_lora_rank=KV_LORA_RANK,
                qk_rope_head_dim=QK_ROPE_HEAD_DIM,
                block_tables=block_tables,
                seq_lens=seq_lens,
                max_seq_len=MAX_KV,
                bmm1_scale=SM_SCALE,
                backend="trtllm-gen",
            )

        assert torch.equal(prepared(), functional())
        print(
            f"batch {batch_size:3d}: outputs identical; host time per call: "
            f"functional {host_us_per_call(functional):.1f} us, "
            f"prepared {host_us_per_call(prepared):.1f} us"
        )


if __name__ == "__main__":
    main()
