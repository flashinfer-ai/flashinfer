# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Run prefill with the explicit qla_cute backend."""

import torch
from flashinfer.gdn_prefill import chunk_gated_delta_rule

t = 2048
q = torch.randn(t, 2, 128, device="cuda", dtype=torch.float16)
k = torch.nn.functional.normalize(torch.randn_like(q).float(), dim=-1).to(q.dtype)
v = torch.randn(t, 8, 128, device="cuda", dtype=q.dtype)
g = torch.rand(t, 8, device="cuda").clamp_min(1e-20)
beta = torch.rand_like(g).sigmoid()
state = torch.zeros(1, 8, 128, 128, device="cuda")
cu = torch.tensor([0, t], device="cuda", dtype=torch.int64)
out, final = chunk_gated_delta_rule(
    q,
    k,
    v,
    g,
    beta,
    initial_state=state,
    output_final_state=True,
    cu_seqlens=cu,
    max_seqlen=t,
    backend="qla_cute",
)
print(out.shape, final.shape)
