"""Selective vocabulary head on SM100: ordered top-k scores without scoring every token."""

import torch
from flashinfer.gemm import dense_topk_head, selective_topk_head
from flashinfer.sampling import top_p_sampling_from_probs

vocab, hidden_size, rows, k = 65536, 1024, 16, 20
torch.manual_seed(0)
weight = (torch.randn(vocab, hidden_size, device="cuda") * 0.02).to(torch.bfloat16)
# Hidden states close to one weight row each, so every row has a few clear top tokens.
targets = torch.randint(0, vocab, (rows,), device="cuda")
noise = torch.randn(rows, hidden_size, device="cuda")
hidden = (weight[targets].float() * 40 + noise).to(torch.bfloat16)

# Quantizes the weight to INT8 and compiles the kernels; do this once at model load.
head = selective_topk_head(weight, k, rows)
# The head to rerun on when the selective result is not valid (see the README).
dense = dense_topk_head(weight, k, rows)

result = head.run(hidden)
if bool(result.fell_back):
    result = dense.run(hidden)
values, ids = result.values, result.ids  # FP32 [rows, k] descending, int64 [rows, k]
print(head.stats())

# Sample one token per row from the k scores with temperature and top-p.
probs = torch.softmax(values / 0.8, dim=-1)
slot = top_p_sampling_from_probs(probs, 0.95)
tokens = ids.gather(1, slot.long()[:, None]).squeeze(1)
print(tokens.tolist())
assert bool((ids[:, 0] == targets).all())
