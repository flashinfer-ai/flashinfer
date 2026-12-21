"""Minimal runnable example for the experimental SM8x DSA indexer logits backend."""

import torch
from flashinfer.dsa_indexer import dsa_indexer_logits


def main() -> None:
    t, tkv, heads, dim, max_row_keys = 8, 128, 8, 128, 128
    q = torch.randn((t, heads, dim), device="cuda").to(torch.float8_e4m3fn)
    k = torch.randn((tkv, dim), device="cuda").to(torch.float8_e4m3fn)
    k_scale = torch.ones((tkv,), dtype=torch.float32, device="cuda")
    w = torch.ones((t, heads), dtype=torch.float32, device="cuda")
    row_starts = torch.zeros((t,), dtype=torch.int32, device="cuda")
    row_ends = torch.full((t,), tkv, dtype=torch.int32, device="cuda")
    logits, _ = dsa_indexer_logits(
        q,
        k,
        w,
        row_starts,
        row_ends,
        max_row_keys=max_row_keys,
        k_scale=k_scale,
        backend="sm80",
    )
    print(
        "logits:",
        tuple(logits.shape),
        logits.dtype,
        "finite:",
        bool(logits.isfinite().all()),
    )


if __name__ == "__main__":
    main()
