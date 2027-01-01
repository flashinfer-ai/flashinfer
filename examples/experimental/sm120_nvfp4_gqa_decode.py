# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

# Run one speculative-decoding step through the experimental SM120 NVFP4 decode backend.
#   python examples/experimental/sm120_nvfp4_gqa_decode.py --batch 8 --tokens 6 --length 20000

import argparse

import torch

from flashinfer.decode import trtllm_batch_decode_with_kv_cache
from flashinfer.experimental.sm120_nvfp4_gqa_decode import (
    PAGE_BYTES,
    page_pool_views,
    workspace_size,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=6, help="query tokens a request")
    parser.add_argument("--length", type=int, default=20000, help="keys a request")
    args = parser.parse_args()
    if args.length < args.tokens:
        parser.error(
            "--length counts the query tokens, so it must be at least --tokens"
        )
    device = torch.device("cuda")

    # The server's page pool: 64 tokens a page, K data, K scales, V data, V scales in each page.
    pages = (args.length + 63) // 64
    pool = torch.randint(
        0, 256, (args.batch * pages, PAGE_BYTES), dtype=torch.uint8, device=device
    )
    kv_cache, kv_cache_sf = page_pool_views(pool)
    for scale in kv_cache_sf:  # E4M3 scales between 1/16 and 15/16
        scale.view(torch.uint8).random_(0x18, 0x38)

    query = torch.randn(args.batch * args.tokens, 32, 128, device=device)
    # Any physical order works: the block tables map a request's logical pages to the pool.
    order = torch.randperm(args.batch * pages, device=device, dtype=torch.int32)
    workspace = torch.empty(
        workspace_size(args.tokens, device), dtype=torch.uint8, device=device
    )
    out = trtllm_batch_decode_with_kv_cache(
        query=query.to(torch.bfloat16),
        kv_cache=kv_cache,
        kv_cache_sf=kv_cache_sf,
        workspace_buffer=workspace,
        block_tables=order.view(args.batch, pages),
        # Each length counts the step's own tokens, whose keys are already in the cache.
        seq_lens=torch.full((args.batch,), args.length, dtype=torch.uint32).to(device),
        max_seq_len=pages * 64,
        bmm1_scale=128**-0.5,
        bmm2_scale=1.0,
        kv_layout="NHD",
        q_len_per_req=args.tokens,
        backend="sm120_cute",
    )
    torch.cuda.synchronize()
    print(f"output shape={tuple(out.shape)}, dtype={out.dtype}, device={out.device}")


if __name__ == "__main__":
    main()
