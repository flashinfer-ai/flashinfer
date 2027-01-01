"""Four-head FP8 DSA indexer top-k on SM120 with the CuTe DSL backend (ragged prefill).

Needs nvidia-cutlass-dsl: pip install "flashinfer-python[cu13]"
"""

import torch
from flashinfer.dsa_indexer import dsa_indexer_det_topk

dev, H, D, top_k = "cuda", 4, 128, 2048

# Two segments; each query sees the keys of its segment up to its causal position.
seg_q, seg_k = [256, 512], [6000, 90000]
q = torch.randn(sum(seg_q), H, D, device=dev).to(torch.float8_e4m3fn)
k = torch.randn(sum(seg_k), D, device=dev).to(torch.float8_e4m3fn)
k_scale = torch.rand(sum(seg_k), device=dev) + 0.5
w = torch.rand(sum(seg_q), H, device=dev) * D**-0.5
cu_q, cu_k = (torch.tensor([0, *s], device=dev).cumsum(0).int() for s in (seg_q, seg_k))
idx, _ = dsa_indexer_det_topk(
    q,
    k,
    w,
    cu_q,
    cu_k,
    top_k=top_k,
    backend="sm120_cute",
    k_scale=k_scale,
    return_scores=False,  # this backend returns indices only
)

# Reference for the last query of segment 0: it sees all of that segment's keys.
t = seg_q[0] - 1
ref = (q[t].float() @ k[: seg_k[0]].float().T).relu()
ref = (w[t, :, None] * ref).sum(0) * k_scale[: seg_k[0]]
print("k-th score:", ref[idx[t].long()].min().item())
print("reference: ", ref.topk(top_k).values[-1].item())
print("ids ascending:", bool((idx[t, 1:] > idx[t, :-1]).all()))
