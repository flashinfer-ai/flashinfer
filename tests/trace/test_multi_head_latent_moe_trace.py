# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch

from flashinfer.fused_moe.multi_head_latent_moe import (
    MultiHeadLatentMoEWeights,
    multi_head_latent_moe,
)
from flashinfer.trace import template


@pytest.mark.parametrize("backend", ["sm90", "sm100", "sm120"])
@pytest.mark.parametrize("return_routing", [False, True])
def test_multi_head_latent_moe_trace(backend, return_routing, tmp_path, monkeypatch):
    heads, experts, dim, inter, top_k = 8, 32, 256, 128, 4
    groups = heads * experts
    dtype = torch.bfloat16
    if backend == "sm120":
        packed = (torch.empty(groups, inter // 16, 12288, dtype=dtype, device="meta"),)
    else:
        packed = (
            torch.empty(groups, 2 * inter, dim, dtype=dtype, device="meta"),
            torch.empty(groups, dim, inter, dtype=dtype, device="meta"),
        )
    weights = MultiHeadLatentMoEWeights(
        backend,
        torch.empty(3, heads, experts, dim, dtype=dtype, device="meta"),
        packed,
        inter,
    )
    arguments = dict(
        x=torch.empty(128, heads, dim, dtype=dtype, device="meta"),
        weights=weights,
        expert_bias=torch.empty(heads, experts, dtype=torch.float32, device="meta"),
        top_k=top_k,
        return_routing=return_routing,
    )
    definition = multi_head_latent_moe.fi_trace(**arguments, save_dir=tmp_path)
    expected_outputs = {"out", "idx", "probs"} if return_routing else {"out"}
    assert set(definition["outputs"]) == expected_outputs
    assert definition["axes"]["num_tokens"]["type"] == "var"
    assert definition["axes"]["top_k"]["value"] == top_k
    assert definition["inputs"]["router3"]["shape"] == [
        "router_parts",
        "num_heads",
        "num_experts",
        "head_dim",
    ]
    if backend == "sm120":
        assert definition["axes"]["expert_chunks"]["value"] == inter // 16
        assert "w13" not in definition["inputs"]
    else:
        assert definition["axes"]["intermediate_size"]["value"] == inter
        assert "packed_experts" not in definition["inputs"]
    name = definition["name"] + ".json"
    assert json.loads((tmp_path / name).read_text()) == definition
    golden = Path(__file__).parent / "fi_trace_out" / name
    assert json.loads(golden.read_text()) == definition

    auto_dir = tmp_path / "auto"
    monkeypatch.setenv("FLASHINFER_TRACE_DUMP", "1")
    monkeypatch.setenv("FLASHINFER_TRACE_DUMP_DIR", str(auto_dir))
    monkeypatch.setattr(template, "_DUMPED_NAMES", set())
    with pytest.raises(ValueError, match="x must be a bf16 CUDA tensor"):
        multi_head_latent_moe(**arguments)
    assert json.loads((auto_dir / name).read_text()) == definition
