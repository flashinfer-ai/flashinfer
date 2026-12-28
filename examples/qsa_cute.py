# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Run bitmap QSA with the explicit qsa_cute backend."""

import torch
import flashinfer

t = 16
q = torch.randn(t, 12, 256, device="cuda", dtype=torch.bfloat16)
k = torch.randn(t, 1, 256, device="cuda", dtype=q.dtype)
v = torch.randn_like(k)
lo = torch.zeros(t, device="cuda", dtype=torch.int32)
hi = torch.arange(t, device="cuda", dtype=torch.int32)
first = torch.arange(0, t, 4, device="cuda", dtype=torch.int32)
out, out_fp32, lse = flashinfer.qsa_forward(
    q,
    k,
    v,
    torch.ones(t, t // 4, device="cuda", dtype=torch.uint8),
    lo,
    hi,
    lo,
    lo,
    first,
    first + 3,
    backend="qsa_cute",
)
assert out_fp32 is not None
print(out.shape, out_fp32.shape, lse.shape)
