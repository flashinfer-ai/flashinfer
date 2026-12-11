# Copyright (c) 2026 by FlashInfer team. Licensed under Apache-2.0.
import json

import pytest
import torch

from flashinfer import paged_fp8_k_nvfp4_v_fmha
from flashinfer.trace.templates.mixed_kv import paged_mixed_kv_trace


@pytest.mark.parametrize("dim", [128, 256])
def test_mixed_trace_and_reference(dim, tmp_path):
    fp8 = torch.float8_e4m3fn
    q = torch.zeros(3, 4, dim)
    q[..., 0] = 1
    keys = torch.zeros(8, 2, dim)
    keys[..., 0] = torch.arange(-4, 4)[:, None] * torch.tensor([[1, -1]])
    k = keys.reshape(2, 4, 2, dim).transpose(1, 2).to(fp8)
    v = torch.full((2, 2, 4, dim // 2), 0xB2, dtype=torch.uint8)
    logical = (1 + torch.arange(8 * 2 * (dim // 16)) % 3).reshape(2, 2, 4, -1)
    swizzled = logical.reshape(2, 2, 1, 4, 4, dim // 64).permute(0, 1, 2, 4, 5, 3)
    args = dict(
        q=q.to(fp8),
        k=k,
        v=v,
        v_block_scales=swizzled.reshape_as(logical).to(fp8),
        block_table=torch.tensor([[1, 0], [0, -1]], dtype=torch.int32),
        seq_lens=torch.tensor([5, 1], dtype=torch.int32),
        qo_indptr=torch.tensor([0, 2, 3], dtype=torch.int32),
        max_q_len=2,
        out=torch.empty_like(q, dtype=torch.bfloat16),
        qk_scale=0.25,
        v_scale=2.0,
    )
    definition = paged_fp8_k_nvfp4_v_fmha.fi_trace(**args, save_dir=tmp_path)
    assert definition["name"] == f"paged_fp8_k_nvfp4_v_fmha_h4_kv2_d{dim}_p4"
    assert (
        json.loads((tmp_path / (definition["name"] + ".json")).read_text())
        == definition
    )
    assert definition["inputs"]["v"]["dtype"] == "uint8"
    assert definition["outputs"]["out"]["dtype"] == "bfloat16"
    actual = paged_mixed_kv_trace.reference(**args)
    expected = torch.empty_like(args["out"])
    lanes = torch.tensor([1.0, -1.5]).repeat(dim // 2)
    for t, slots in enumerate(([4, 5, 6, 7], [4, 5, 6, 7, 0], [0])):
        for h in range(q.shape[1]):
            kv = h // 2
            weights = (keys[slots, kv, 0] * 0.25).softmax(0)
            vals = torch.stack([logical[i // 4, kv, i % 4] for i in slots])
            expected[t, h] = (weights @ vals.float()).repeat_interleave(16) * lanes * 2
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
