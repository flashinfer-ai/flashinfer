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

"""Runnable example: experimental SM90 NVFP4 paged decode (H100 / H200).

Writes the KV of two requests into 64-token NVFP4 pages with the reference packer of the layout contract
(``layout.quantize`` + ``layout.pack_pages``, pure torch), then runs one decode step and compares with BF16 attention
over the unquantized K/V.

    python examples/sm90_nvfp4_decode.py
"""

import math

import torch

from flashinfer.decode import sm90_nvfp4_batch_decode_with_kv_cache
from flashinfer.experimental.sm90_nvfp4_decode import layout


def main():
    dev = "cuda"
    num_qo_heads, num_kv_heads, head_dim, page = 32, 8, 128, 64
    lens = [1000, 3000]
    pages_per_req = [(n + page - 1) // page for n in lens]
    num_pages = sum(pages_per_req)
    # codes and E4M3 scale bytes per (page, kv head, offset), packed into the page layout at the end
    codes = [
        torch.zeros(
            num_pages, num_kv_heads, page, head_dim, dtype=torch.uint8, device=dev
        )
        for _ in range(2)
    ]
    sfs = [
        torch.zeros(
            num_pages, num_kv_heads, page, head_dim // 16, dtype=torch.uint8, device=dev
        )
        for _ in range(2)
    ]
    # global decode scales: amax / (448 * 6), fixed per layer in a real deployment
    k_scale = v_scale = 5.0 / 2688
    block_tables = torch.zeros(
        len(lens), max(pages_per_req), dtype=torch.int32, device=dev
    )

    keys, values, first = [], [], 0
    for b, n in enumerate(lens):
        ids = torch.arange(first, first + pages_per_req[b], device=dev)
        first += pages_per_req[b]
        block_tables[b, : len(ids)] = ids.to(torch.int32)
        k = torch.randn(n, num_kv_heads, head_dim, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        pos = torch.arange(n, device=dev)
        p, o = ids[pos // page], pos % page
        for i, (x, scale) in enumerate(((k, k_scale), (v, v_scale))):
            codes[i][p, :, o], sfs[i][p, :, o] = layout.quantize(x, scale)
        keys.append(k)
        values.append(v)

    # uint8 [num_pages, num_kv_heads, 9216]
    kv_cache = layout.pack_pages(codes[0], sfs[0], codes[1], sfs[1])

    q = torch.randn(len(lens), num_qo_heads, head_dim, device=dev, dtype=torch.bfloat16)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    out = sm90_nvfp4_batch_decode_with_kv_cache(
        q, kv_cache, None, block_tables, seq_lens, k_scale, v_scale
    )

    g = num_qo_heads // num_kv_heads
    for b in range(len(lens)):
        k = keys[b].float().repeat_interleave(g, 1)  # [n, HQ, D]
        v = values[b].float().repeat_interleave(g, 1)
        s = torch.einsum("hd,nhd->hn", q[b].float(), k) / math.sqrt(head_dim)
        ref = torch.einsum("hn,nhd->hd", torch.softmax(s, -1), v)
        cos = torch.nn.functional.cosine_similarity(
            out[b].float().flatten(), ref.flatten(), dim=0
        )
        print(
            f"request {b}: {lens[b]} tokens, cosine similarity to BF16 attention {cos.item():.4f}"
        )


if __name__ == "__main__":
    main()
