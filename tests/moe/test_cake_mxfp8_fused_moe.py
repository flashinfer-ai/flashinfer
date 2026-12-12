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
"""CPU contract tests and GPU end-to-end tests for the SM-capped Cake MXFP8
routed MoE route of ``trtllm_fp8_block_scale_moe(..., num_sms=...)``."""

from __future__ import annotations

import hashlib
import json

import pytest
import torch

from flashinfer.fused_moe import cake_mxfp8 as cake
from flashinfer.fused_moe.core import (
    ActivationType,
    Fp8QuantizationType,
    WeightLayout,
    trtllm_fp8_block_scale_moe,
)
from flashinfer.jit import cake_fused_moe_mxfp8 as loader
from flashinfer.tllm_enums import RoutingMethodType


def _device_ok() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) in (
        (10, 0),
        (10, 3),
    )


gpu_blackwell = pytest.mark.skipif(
    not _device_ok(),
    reason="requires an exact SM100a or SM103a CUDA device",
)


# ---------------------------------------------------------------------------
# CPU-only contract tests (no CUDA required)
# ---------------------------------------------------------------------------


class TestCakeMxfp8HostContract:
    def test_loader_programs_and_sources_contract(self):
        assert cake.cake_mxfp8_available()
        assert tuple(p.name for p in loader.PROGRAMS)
        assert len(loader.PROGRAMS) == len(cake.PROGRAM_IDENTIFIERS) == 8
        for ident, prog in zip(cake.PROGRAM_IDENTIFIERS, loader.PROGRAMS, strict=True):
            assert getattr(loader, ident) is prog
            assert prog.targets == ("sm_100a", "sm_103a")
            assert prog.kernel == f"kernel_{prog.name}"
            assert tuple(prog.args[-3:]) == cake.GRID_ARGS
            assert prog.use_pdl is True and prog.cooperative is False

            src_paths = prog.source_paths()
            assert len(src_paths) == 2
            kernel_path, binding_path = src_paths
            kernel_text = kernel_path.read_text()
            binding_text = binding_path.read_text()

            assert 'extern "C"' in kernel_text
            assert f"{prog.kernel}(" in kernel_text
            assert f'extern "C" __global__ void {prog.kernel}(' in binding_text
            assert f"namespace cake_binding_{prog.kernel} {{" in binding_text
            assert "TVM_FFI_DLL_EXPORT_TYPED_FUNC(run," in binding_text
            assert '#include "cake_ffi_checks.h"' in binding_text
            assert "CAKE_KERNEL_SYMBOL" not in binding_text

            digests = {}
            for target in prog.targets:
                opts = list(dict(prog.compile_options)[target])
                h = hashlib.sha256()
                h.update(kernel_path.read_bytes())
                h.update(binding_path.read_bytes())
                h.update(
                    json.dumps(
                        {"options": opts, "target": target},
                        separators=(",", ":"),
                        sort_keys=True,
                    ).encode()
                )
                expected_digest = h.hexdigest()[:20]
                assert prog.digest(target) == expected_digest
                digests[target] = expected_digest

                spec = prog.spec(target)
                assert "--fmad=false" in spec.extra_cuda_cflags
                assert "-use_fast_math" not in spec.extra_cuda_cflags
                assert "--use_fast_math" not in spec.extra_cuda_cflags
                assert expected_digest in spec.name
            assert digests["sm_100a"] != digests["sm_103a"]

        assert len(loader.aot_specs("sm_100a")) == 8
        assert len(loader.aot_specs("sm_103a")) == 8

    def test_select_tile_n_and_workspace_size(self):
        assert cake.cake_mxfp8_select_tile_n(128, 8, 256, 4096) == 8
        assert cake.cake_mxfp8_select_tile_n(128, 8, 256, 3840) == 16
        assert cake.cake_mxfp8_select_tile_n(512, 8, 256, 4096) == 16
        assert cake.cake_mxfp8_select_tile_n(1024, 8, 256, 4096) == 32

        sizes = [
            cake.cake_mxfp8_workspace_size(t, 4096, 2048, 256, 8)
            for t in (1, 16, 128, 512)
        ]
        assert sizes == sorted(sizes)
        with pytest.raises(ValueError):
            cake.cake_mxfp8_workspace_size(8, 300, 2048, 32, 8)
        with pytest.raises(ValueError):
            cake.cake_mxfp8_workspace_size(8, 4096, 128, 32, 8)

    def test_loud_refusals(self):
        dummy = torch.empty((4, 512), dtype=torch.float8_e4m3fn)
        scale = torch.empty((4, 16), dtype=torch.uint8)
        logits = torch.empty((4, 8), dtype=torch.bfloat16)
        w1 = torch.empty((8, 512, 512), dtype=torch.float8_e4m3fn)
        w1s = torch.empty((8, 512, 16), dtype=torch.uint8)
        w2 = torch.empty((8, 512, 256), dtype=torch.float8_e4m3fn)
        w2s = torch.empty((8, 512, 8), dtype=torch.uint8)

        with pytest.raises(ValueError, match="num_sms must be a positive integer"):
            cake.cake_mxfp8_fused_moe(
                logits,
                None,
                dummy,
                scale,
                w1,
                w1s,
                w2,
                w2s,
                8,
                4,
                None,
                None,
                256,
                0,
                8,
                1.0,
                num_sms=0,
            )
        with pytest.raises(NotImplementedError, match="MxFp8"):
            cake.cake_mxfp8_fused_moe(
                logits,
                None,
                dummy,
                scale,
                w1,
                w1s,
                w2,
                w2s,
                8,
                4,
                None,
                None,
                256,
                0,
                8,
                1.0,
                fp8_quantization_type=Fp8QuantizationType.DeepSeekFp8,
                num_sms=64,
            )
        with pytest.raises(ValueError, match="use_shuffled_weight"):
            cake.cake_mxfp8_fused_moe(
                logits,
                None,
                dummy,
                scale,
                w1,
                w1s,
                w2,
                w2s,
                8,
                4,
                None,
                None,
                256,
                0,
                8,
                1.0,
                use_shuffled_weight=False,
                num_sms=64,
            )


# ---------------------------------------------------------------------------
# GPU end-to-end tests (SM100a / SM103a)
# ---------------------------------------------------------------------------


def _make_mxfp8_fixture(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    local_expert_offset: int = 0,
    local_num_experts: int | None = None,
    seed: int = 2026,
):
    from flashinfer import (
        mxfp8_quantize,
        reorder_rows_for_gated_act_gemm,
        shuffle_matrix_a,
        shuffle_matrix_sf_a,
    )

    if local_num_experts is None:
        local_num_experts = num_experts
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x_bf16 = (
        torch.randn(
            num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        * 0.5
    )
    x_fp8, x_sf = mxfp8_quantize(x_bf16, is_sf_swizzled_layout=False)
    x_sf = x_sf.view(torch.uint8).reshape(num_tokens, hidden_size // 32)

    w1_list, w1s_list, w2_list, w2s_list = [], [], [], []
    for _ in range(local_num_experts):
        w1_raw = (
            torch.randn(
                2 * intermediate_size,
                hidden_size,
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.5
        )
        w1_q, w1_s = mxfp8_quantize(w1_raw, is_sf_swizzled_layout=False)
        w1_s = w1_s.view(torch.uint8).reshape(2 * intermediate_size, hidden_size // 32)
        w1_q = reorder_rows_for_gated_act_gemm(w1_q)
        w1_s = reorder_rows_for_gated_act_gemm(w1_s)
        w1_list.append(shuffle_matrix_a(w1_q.view(torch.uint8), 128))
        w1s_list.append(shuffle_matrix_sf_a(w1_s, 128))

        w2_raw = (
            torch.randn(
                hidden_size,
                intermediate_size,
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.5
        )
        w2_q, w2_s = mxfp8_quantize(w2_raw, is_sf_swizzled_layout=False)
        w2_s = w2_s.view(torch.uint8).reshape(hidden_size, intermediate_size // 32)
        w2_list.append(shuffle_matrix_a(w2_q.view(torch.uint8), 128))
        w2s_list.append(shuffle_matrix_sf_a(w2_s, 128))

    w1 = torch.stack(w1_list).view(torch.float8_e4m3fn)
    w1s = torch.stack(w1s_list).reshape(
        local_num_experts, 2 * intermediate_size, hidden_size // 32
    )
    w2 = torch.stack(w2_list).view(torch.float8_e4m3fn)
    w2s = torch.stack(w2s_list).reshape(
        local_num_experts, hidden_size, intermediate_size // 32
    )
    logits = torch.randn(
        num_tokens, num_experts, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    return logits, x_fp8, x_sf, w1, w1s, w2, w2s


@gpu_blackwell
@pytest.mark.parametrize("num_sms", [1, 16, 64, 96, 132, 152])
def test_trtllm_fp8_block_scale_moe_mxfp8_sm_caps(num_sms: int):
    """Compare SM-capped Cake MXFP8 path across num_sms against uncapped trtllm-gen."""
    num_tokens, hidden_size, intermediate_size, num_experts, top_k = (
        128,
        4096,
        2048,
        32,
        8,
    )
    logits, x_fp8, x_sf, w1, w1s, w2, w2s = _make_mxfp8_fixture(
        num_tokens, hidden_size, intermediate_size, num_experts, top_k
    )
    common = dict(
        routing_logits=logits,
        routing_bias=None,
        hidden_states=x_fp8,
        hidden_states_scale=x_sf,
        gemm1_weights=w1,
        gemm1_weights_scale=w1s,
        gemm2_weights=w2,
        gemm2_weights_scale=w2s,
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=1.0,
        routing_method_type=int(RoutingMethodType.Renormalize),
        use_shuffled_weight=True,
        weight_layout=int(WeightLayout.MajorK),
        do_finalize=True,
        fp8_quantization_type=Fp8QuantizationType.MxFp8,
        activation_type=int(ActivationType.Swiglu),
    )
    ref = trtllm_fp8_block_scale_moe(**common)
    got = trtllm_fp8_block_scale_moe(**common, num_sms=num_sms)
    torch.testing.assert_close(got.float(), ref.float(), atol=0.15, rtol=0.1)


@gpu_blackwell
@pytest.mark.parametrize("tile_n", [8, 16, 32])
@pytest.mark.parametrize("clamped", [False, True])
def test_cake_mxfp8_tile_n_and_clamped_swiglu(tile_n: int, clamped: bool):
    """Verify all three exported tile_n programs (8, 16, 32) with plain & clamped SwiGLU."""
    num_tokens, hidden_size, intermediate_size, num_experts, top_k = (
        64,
        1024,
        512,
        16,
        8,
    )
    logits, x_fp8, x_sf, w1, w1s, w2, w2s = _make_mxfp8_fixture(
        num_tokens, hidden_size, intermediate_size, num_experts, top_k, seed=77 + tile_n
    )
    alpha = (
        torch.full((num_experts,), 1.702, device="cuda", dtype=torch.float32)
        if clamped
        else None
    )
    beta = (
        torch.ones((num_experts,), device="cuda", dtype=torch.float32)
        if clamped
        else None
    )
    limit = (
        torch.full((num_experts,), 7.0, device="cuda", dtype=torch.float32)
        if clamped
        else None
    )

    ref = trtllm_fp8_block_scale_moe(
        logits,
        None,
        x_fp8,
        x_sf,
        w1,
        w1s,
        w2,
        w2s,
        num_experts,
        top_k,
        None,
        None,
        intermediate_size,
        0,
        num_experts,
        1.0,
        routing_method_type=int(RoutingMethodType.Renormalize),
        use_shuffled_weight=True,
        weight_layout=int(WeightLayout.MajorK),
        fp8_quantization_type=Fp8QuantizationType.MxFp8,
        gemm1_alpha=alpha,
        gemm1_beta=beta,
        gemm1_clamp_limit=limit,
    )
    ws_bytes = cake.cake_mxfp8_workspace_size(
        num_tokens, hidden_size, intermediate_size, num_experts, top_k, tile_n=tile_n
    )
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device="cuda")
    out = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    got = cake.cake_mxfp8_fused_moe(
        logits,
        None,
        x_fp8,
        x_sf,
        w1,
        w1s,
        w2,
        w2s,
        num_experts,
        top_k,
        None,
        None,
        intermediate_size,
        0,
        num_experts,
        1.0,
        routing_method_type=int(RoutingMethodType.Renormalize),
        use_shuffled_weight=True,
        weight_layout=int(WeightLayout.MajorK),
        fp8_quantization_type=Fp8QuantizationType.MxFp8,
        gemm1_alpha=alpha,
        gemm1_beta=beta,
        gemm1_clamp_limit=limit,
        output=out,
        workspace_buffer=ws,
        num_sms=64,
        tile_n=tile_n,
    )
    assert got is out
    torch.testing.assert_close(got.float(), ref.float(), atol=0.15, rtol=0.1)


@gpu_blackwell
def test_cake_mxfp8_cuda_graph_and_ep_shard():
    """Verify CUDA Graph capture/replay (zero allocations) and EP shard offset > 0."""
    num_tokens, hidden_size, intermediate_size = 64, 1024, 512
    num_experts, local_offset, local_experts, top_k = 32, 8, 8, 8
    logits, x_fp8, x_sf, w1, w1s, w2, w2s = _make_mxfp8_fixture(
        num_tokens,
        hidden_size,
        intermediate_size,
        num_experts,
        top_k,
        local_expert_offset=local_offset,
        local_num_experts=local_experts,
        seed=99,
    )
    ws_bytes = cake.cake_mxfp8_workspace_size(
        num_tokens, hidden_size, intermediate_size, num_experts, top_k
    )
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device="cuda")
    out_eager = torch.empty(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda"
    )
    out_graph = torch.empty(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda"
    )

    common = dict(
        routing_logits=logits,
        routing_bias=None,
        hidden_states=x_fp8,
        hidden_states_scale=x_sf,
        gemm1_weights=w1,
        gemm1_weights_scale=w1s,
        gemm2_weights=w2,
        gemm2_weights_scale=w2s,
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=local_offset,
        local_num_experts=local_experts,
        routed_scaling_factor=1.0,
        routing_method_type=int(RoutingMethodType.Renormalize),
        use_shuffled_weight=True,
        weight_layout=int(WeightLayout.MajorK),
        fp8_quantization_type=Fp8QuantizationType.MxFp8,
    )
    ref = trtllm_fp8_block_scale_moe(**common)
    trtllm_fp8_block_scale_moe(
        **common, output=out_eager, workspace_buffer=ws, num_sms=64
    )
    torch.testing.assert_close(out_eager.float(), ref.float(), atol=0.15, rtol=0.1)

    # Warmup and capture CUDA graph, then replay twice to verify self-resetting counter.
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        trtllm_fp8_block_scale_moe(
            **common, output=out_graph, workspace_buffer=ws, num_sms=64
        )
    for _ in range(2):
        out_graph.zero_()
        g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_graph.float(), out_eager.float(), atol=0.0, rtol=0.0)
