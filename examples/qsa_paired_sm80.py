"""Compare experimental paired QSA with the default backend on an A100/A800."""

import torch

from flashinfer.sparse import qsa_sparse_paged_attention


def main():
    with torch.device("cuda"):
        q = torch.randn(128, 16, 256, dtype=torch.bfloat16)
        k, v = torch.randn(2, 256, 16, 2, 256, dtype=q.dtype)
        pages = torch.randperm(256, dtype=torch.int32).unsqueeze(0)
        requests = torch.zeros(128, dtype=torch.int32)
        indices = torch.full((128, 2052), -1, dtype=torch.int32)
        indices[:, :2048] = torch.arange(2048, dtype=torch.int32)
        indices[:, -1] = 2048
        gate = torch.randn_like(q)
        args = (q, k, v, indices, pages, requests, True)
        out = qsa_sparse_paged_attention(*args, output_gate=gate, backend="paired_sm80")
        ref = qsa_sparse_paged_attention(*args, output_gate=gate, backend="default")
        torch.testing.assert_close(out, ref, rtol=0.02, atol=0.003)
        print("Paired prefill matches the default backend.")


if __name__ == "__main__":
    main()
