"""Experimental SM120 BF16 prefill backend of qsa_sparse_paged_attention.

Naming the backend is the opt-in (it warns once as an experimental backend). Needs an
SM120 GPU with about 1 GiB of free memory.
"""

import torch

from flashinfer.sparse import qsa_sparse_paged_attention

rows, context, page_size, width = 4096, 32640, 1088, 2051
device = torch.device("cuda")
torch.manual_seed(0)


def randn(*shape):
    return torch.randn(shape, device=device, dtype=torch.bfloat16)


# One cache row per token: [K of head 0 | V of head 0 | K of head 1 | V of head 1].
num_blocks = context // page_size
kv = randn(num_blocks, page_size, 2, 2, 256)
q, output_gate = randn(rows, 16, 256), randn(rows, 16, 256)

# One request. Every row selects the same 256 blocks of 4 tokens and 256 of its own.
order = torch.rand(rows, context // 4, device=device)
order[:, :256] = 2
blocks = order.topk(512, dim=1).indices
logical_indices = torch.full((rows, width + 1), -1, dtype=torch.int32, device=device)
logical_indices[:, :2048] = (
    blocks[:, :, None] * 4 + torch.arange(4, device=device)
).flatten(1)
logical_indices[:, width] = 2048  # the number of valid entries
block_table = torch.arange(num_blocks, dtype=torch.int32, device=device)[None]
token_to_req = torch.zeros(rows, dtype=torch.int32, device=device)


def run(backend):
    return qsa_sparse_paged_attention(
        q,
        kv[:, :, :, 0],
        kv[:, :, :, 1],
        logical_indices,
        block_table,
        token_to_req,
        True,
        output_gate=output_gate,
        backend=backend,
    )


out, default = run("sm120_bf16_prefill"), run("default")
error = (out.float() - default.float()).norm() / default.float().norm()
print(
    out.shape, out.dtype, f"relative difference from the default backend: {error:.4f}"
)
