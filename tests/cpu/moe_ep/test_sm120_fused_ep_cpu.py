# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU-only unit tests for the SM120 unified Fused-EP MegaMoE backend."""

from __future__ import annotations

import pytest
import torch

from flashinfer.moe_ep import (
    Sm120_Mxfp4_FusedEp_MegaMoeConfig,
    preprocess_sm120_mxfp4_fused_ep_mega_weights,
)
from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_fused_ep import (
    EpWeights,
    KERNEL_NAME,
    ReturnCodec,
    Sm120Mxfp4FusedEpMegaKernelBackend,
    UnifiedFusedEpLayer,
    gate_up_interleave_index,
    interleave_gate_up_inplace,
    interleave_gate_up_rows,
    pack_scales_cake_layout1,
    pack_scales_layout0,
    resolve_collective_topology,
    validate_transformed_mega_weights,
)
from flashinfer.moe_ep.core.kernel.registry import (
    create_mega_kernel,
    is_mega_kernel_config,
)
from flashinfer.moe_ep.core.validation.common import MoEEpConfigError
from flashinfer.moe_ep.weights import MoEWeightPack

pytestmark = pytest.mark.cpu_only


def test_registry_and_config_validation() -> None:
    cfg = Sm120_Mxfp4_FusedEp_MegaMoeConfig(
        intermediate_size=2304,
        top_k=6,
        activation="mxfp8",
        transport="auto",
        return_codec="auto",
        swiglu_limit=10.0,
    )
    assert cfg.kernel_name == KERNEL_NAME
    assert cfg.scale_layout == 1
    assert is_mega_kernel_config(cfg)
    backend = create_mega_kernel(cfg)
    assert isinstance(backend, Sm120Mxfp4FusedEpMegaKernelBackend)
    assert backend.kernel_name() == KERNEL_NAME

    with pytest.raises(ValueError, match="intermediate_size"):
        Sm120_Mxfp4_FusedEp_MegaMoeConfig(intermediate_size=100)
    with pytest.raises(ValueError, match="top_k"):
        Sm120_Mxfp4_FusedEp_MegaMoeConfig(top_k=9)
    with pytest.raises(ValueError, match="Unknown transport"):
        UnifiedFusedEpLayer(
            group=None,
            num_experts=8,
            hidden=512,
            intermediate=512,
            top_k=2,
            transport="bogus_transport",
        )
    with pytest.raises(ValueError, match="activation"):
        Sm120_Mxfp4_FusedEp_MegaMoeConfig(activation="fp6")
    with pytest.raises(ValueError, match="transport"):
        Sm120_Mxfp4_FusedEp_MegaMoeConfig(transport="invalid")
    with pytest.raises(ValueError, match="return_codec"):
        Sm120_Mxfp4_FusedEp_MegaMoeConfig(return_codec="fp6")


def test_gate_up_interleave_and_scale_layout_byte_parity() -> None:
    el, inter, hidden = 4, 256, 512
    w13 = torch.randint(0, 256, (el, 2 * inter, hidden // 2), dtype=torch.uint8)
    w2 = torch.randint(0, 256, (el, hidden, inter // 2), dtype=torch.uint8)
    s13 = torch.randint(120, 135, (el, 2 * inter, hidden // 32), dtype=torch.uint8)
    s2 = torch.randint(120, 135, (el, hidden, inter // 32), dtype=torch.uint8)

    pack = MoEWeightPack(w13, w2, s13, s2)
    for scale_layout in (0, 1):
        tw = preprocess_sm120_mxfp4_fused_ep_mega_weights(
            pack,
            hidden_size=hidden,
            intermediate_size=inter,
            scale_layout=scale_layout,
        )
        assert isinstance(tw, EpWeights)
        assert tw.scale_layout == scale_layout
        validate_transformed_mega_weights(
            tw, hidden_size=hidden, intermediate_size=inter, local_experts=el
        )
        cloned = w13.clone()
        interleave_gate_up_inplace(cloned, chunk_experts=2)
        assert torch.equal(cloned, tw.w1_fp4)
        assert torch.equal(interleave_gate_up_rows(w13, axis=1), tw.w1_fp4)

    # Verify exact byte mapping of layout 0 and layout 1 (XOR-swizzled K-block-major)
    idx = gate_up_interleave_index(inter)
    assert idx[:8].tolist() == list(range(8))
    assert idx[8:16].tolist() == list(range(inter, inter + 8))

    s_probe = (
        torch.arange(1 * 128 * 4, dtype=torch.int64)
        .remainder(251)
        .to(torch.uint8)
        .reshape(1, 128, 4)
    )
    l0 = pack_scales_layout0(s_probe)
    l1 = pack_scales_cake_layout1(s_probe)
    assert l0.shape == (1, 128) and l0.dtype == torch.int32
    assert l1.shape == (1, 128) and l1.dtype == torch.int32
    # Check XOR swizzle at (tile_n=0, group=g_l, subtile=s): nt = s ^ ((g_l >> 1) * 4)
    raw_words = s_probe.view(torch.int32).reshape(128)
    for g_l in range(8):
        for subtile in range(16):
            nt = subtile ^ ((g_l >> 1) * 4)
            row = nt * 8 + g_l
            assert int(l1[0, g_l * 16 + subtile].item()) == int(raw_words[row].item())

    # Negative validation checks (P0-7)
    bad_w = EpWeights(
        w1_fp4=torch.zeros((el, 2 * inter, hidden // 4), dtype=torch.uint8),
        w2_fp4=w2.contiguous(),
        w1_sfb=pack_scales_cake_layout1(interleave_gate_up_rows(s13, axis=1)),
        w2_sfb=pack_scales_cake_layout1(s2),
        scale_layout=1,
    )
    with pytest.raises(MoEEpConfigError, match="w1_fp4 shape"):
        validate_transformed_mega_weights(
            bad_w, hidden_size=hidden, intermediate_size=inter, local_experts=el
        )


def test_collective_topology_tiers() -> None:
    tier1 = [
        {
            "world": 8,
            "rank": r,
            "lsa_mask": 0xFF,
            "lsa_domain_size": 8,
            "has_gin": False,
            "n_gin_ctx": 0,
            "cross_socket_bar1_gbps": 33.5,
            "fast_8g_bar1": True,
        }
        for r in range(8)
    ]
    res1 = resolve_collective_topology(tier1, rank=0)
    assert res1["selected_transport"] == "all_lsa_bar1"
    assert res1["default_gin_mask"] == 0

    tier2a = [
        {
            "world": 8,
            "rank": r,
            "lsa_mask": 0x0F if r < 4 else 0xF0,
            "lsa_domain_size": 4,
            "has_gin": True,
            "n_gin_ctx": 4,
            "cross_socket_bar1_gbps": 3.2,
            "fast_8g_bar1": False,
        }
        for r in range(8)
    ]
    res2a = resolve_collective_topology(tier2a, rank=0)
    assert res2a["selected_transport"] == "hybrid_lsa_gin"
    assert res2a["default_gin_mask"] == 0xF0

    tier2b = [
        {
            "world": 8,
            "rank": r,
            "lsa_mask": 1 << r,
            "lsa_domain_size": 1,
            "has_gin": True,
            "n_gin_ctx": 4,
            "cross_socket_bar1_gbps": 0.0,
            "fast_8g_bar1": False,
        }
        for r in range(8)
    ]
    res2b = resolve_collective_topology(tier2b, rank=0)
    assert res2b["selected_transport"] == "all_gin"
    assert res2b["default_gin_mask"] == 0xFE

    tier3 = [
        {
            "world": 8,
            "rank": r,
            "lsa_mask": 0x0F if r < 4 else 0xF0,
            "lsa_domain_size": 4,
            "has_gin": False,
            "n_gin_ctx": 0,
            "cross_socket_bar1_gbps": 2.5,
            "fast_8g_bar1": False,
        }
        for r in range(8)
    ]
    res3 = resolve_collective_topology(tier3, rank=0)
    assert res3["selected_transport"] == "unsupported"


def test_return_codec_defaults() -> None:
    assert int(ReturnCodec.LOSSLESS_AUTO) == -1
    assert int(ReturnCodec.LOSSLESS_BF16) == 0
    assert int(ReturnCodec.LOSSLESS_INT8) == 1
    assert int(ReturnCodec.LOSSY_FP6_E2M3) == 2
