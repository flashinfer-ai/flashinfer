"""ModelOpt NVFP4 GELU-tanh MoE on one source-native allocation (modes nvfp4 + w4a16), I % 128 == 64.

The W4A16 path must match a GELU-tanh reference built from the decoded weights (also at the Gemma 4
hidden size, 1 to 16 tokens, eager and CUDA-graph replay), and the W4A4 path of the same allocation
(two tokens) must match a W4A4-only preparation of the same weights. FC2 (K = 704) runs K128 tiles with
a half last tile on the source-native rows.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="requires an SM12x GPU",
)

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _dequant(packed, scales):
    lut = torch.tensor(_E2M1 + tuple(-v for v in _E2M1), device=packed.device)
    values = torch.stack(
        (lut[(packed & 0xF).long()], lut[(packed >> 4).long()]), -1
    ).flatten(-2)
    return values * scales.float().repeat_interleave(16, -1)


def _swizzle(scales):
    from b12x._lib.intrinsics import swizzle_block_scale

    return torch.stack([swizzle_block_scale(s) for s in scales]).contiguous()


def _run(fm, prepared, mode, x, ids, w, topk, graph=False):
    plan = fm.plan(
        fm.Caps(
            max_tokens=x.shape[0],
            num_topk=topk,
            device=x.device,
            weight_plan=prepared.plan,
            core_token_counts=(x.shape[0],),
            route_num_experts=0,
            quant_mode=mode,
            apply_router_weight_on_input=False,
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            frozen=True,
        )
    )
    spec = plan.scratch_specs()[0]
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=x.device)
    out = torch.empty_like(x)
    binding = fm.bind(
        plan,
        scratch=scratch,
        a=x,
        experts=prepared,
        topk_weights=w,
        topk_ids=ids,
        output=out,
        input_scales_static=True,
        unit_scale_contract=mode == "w4a16",
    )
    if graph:
        # Warm up and capture on other activations, then replay on the real ones,
        # so stale scratch from the warm-up cannot reproduce the expected output.
        x_ref = x.clone()
        x.copy_(torch.randn_like(x, dtype=torch.float32).mul_(0.25).to(x.dtype))
        fm.run(binding=binding)
        torch.cuda.synchronize()
        cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cuda_graph):
            fm.run(binding=binding)
        x.copy_(x_ref)
        out.zero_()
        cuda_graph.replay()
    else:
        fm.run(binding=binding)
    torch.cuda.synchronize()
    return out


def test_modelopt_nvfp4_k704_selects_k128_tiles():
    from b12x.moe._shared.kernels.w4a16.kernel import (
        _modelopt_k_half_tail,
        _select_tile_config,
    )

    assert _modelopt_k_half_tail("modelopt", "e4m3_k16", 704, 128)
    assert not _modelopt_k_half_tail("modelopt", "e4m3_k16", 768, 128)
    assert not _modelopt_k_half_tail("packed", "e4m3_k16", 704, 128)
    assert not _modelopt_k_half_tail("modelopt", "e8m0_k32", 704, 128)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    smem = int(getattr(props, "shared_memory_per_block_optin", 99 * 1024))
    for m in (1, 8, 16):
        fc2 = _select_tile_config(
            problem_m=m * 8,
            problem_n=2816,
            problem_k=704,
            top_k=1,
            moe_block_size=8,
            sms=props.multi_processor_count,
            max_shared_mem=smem,
            weight_layout="modelopt",
        )
        assert fc2[0] == 128, fc2


@pytest.mark.parametrize(
    "h,tokens,stages",
    [
        (512, (1,), None),
        (2816, (1, 8, 16), None),
        # Three stages keep 8 A rows per M8 stage; 256 threads write 16 rows per pass
        # (the K-tail zero fill must stay inside the stage).
        (2816, (1, 8), 3),
    ],
)
def test_modelopt_gelu_tanh_hybrid_i704_matches_references(
    h, tokens, stages, monkeypatch
):
    from b12x.moe import fused_moe as fm
    from b12x.moe._shared.kernels.w4a16 import kernel as w4a16_kernel

    compiled = []
    if stages is not None:
        real_compile = w4a16_kernel.compile_w4a16_fused_moe

        def compile_with_stages(**kwargs):
            if kwargs.get("weight_layout") == "modelopt":
                kwargs["pipeline_stages"] = stages
            result = real_compile(**kwargs)
            compiled.append(result)
            return result

        monkeypatch.setattr(
            w4a16_kernel, "compile_w4a16_fused_moe", compile_with_stages
        )

    torch.manual_seed(704)
    device = torch.device("cuda", torch.cuda.current_device())
    e, i, topk = 8, 704, 2
    gate_up = torch.randint(
        0, 256, (e, 2 * i, h // 2), dtype=torch.uint8, device=device
    )
    gate_up_sf = (torch.rand(e, 2 * i, h // 16, device=device) * 1.5 + 0.25).to(
        torch.float8_e4m3fn
    )
    w2 = torch.randint(0, 256, (e, h, i // 2), dtype=torch.uint8, device=device)
    w2_sf = (torch.rand(e, h, i // 16, device=device) * 1.5 + 0.25).to(
        torch.float8_e4m3fn
    )
    # "w13" layout: up rows first, then gate rows; scales swizzled per expert.
    w13 = torch.cat((gate_up[:, i:], gate_up[:, :i]), 1).contiguous()
    w13_sf = _swizzle(torch.cat((gate_up_sf[:, i:], gate_up_sf[:, :i]), 1).contiguous())
    w2_sw = _swizzle(w2_sf)
    ones = torch.ones(e, dtype=torch.float32, device=device)

    def prepare(modes, layout=None):
        plan = fm.plan_weights(
            quant_modes=modes,
            source_format="modelopt_nvfp4",
            activation="gelu_tanh",
            params_dtype=torch.bfloat16,
            num_experts=e,
            hidden_size=h,
            intermediate_size=i,
            w13_layout="w13",
            **({"w4a16_layout": layout} if layout else {}),
        )
        return fm.prepare_weights(
            plan=plan,
            w1_fp4=w13.clone(),
            w1_blockscale=w13_sf.clone(),
            w1_global_scale=ones,
            a1_gscale=ones,
            w2_fp4=w2.clone(),
            w2_blockscale=w2_sw.clone(),
            w2_global_scale=ones,
            a2_gscale=ones,
            params_dtype=torch.bfloat16,
        )

    hybrid = prepare(("nvfp4", "w4a16"), "source_native")
    a4_only = prepare("nvfp4")

    for n in tokens:
        x1 = (torch.randn(n, h, device=device) * 0.25).bfloat16()
        ids1 = torch.stack(
            [torch.randperm(e, device=device)[:topk] for _ in range(n)]
        ).to(torch.int32)
        w1 = torch.softmax(torch.randn(n, topk, device=device), -1)
        out = _run(fm, hybrid, "w4a16", x1, ids1, w1, topk).float()
        ref = torch.zeros(n, h, device=device)
        for row in range(n):
            for slot, ex in enumerate(ids1[row].tolist()):
                hid = (
                    (
                        x1[row : row + 1].float()
                        @ _dequant(gate_up[ex], gate_up_sf[ex]).T
                    )
                    .bfloat16()
                    .float()
                )
                act = (
                    torch.nn.functional.gelu(hid[:, :i], approximate="tanh")
                    * hid[:, i:]
                )
                ref[row] += (
                    (act.bfloat16().float() @ _dequant(w2[ex], w2_sf[ex]).T)
                    * w1[row, slot]
                )[0]
        assert ((out - ref).norm() / ref.norm()).item() < 1e-2, n
        graph_out = _run(fm, hybrid, "w4a16", x1, ids1, w1, topk, graph=True).float()
        assert torch.equal(graph_out, out), n
        if stages is not None:
            launches = [c for c in compiled if c.weight_layout == "modelopt"]
            assert launches and all(
                c.fc2_pipeline_stages == stages
                and (c.fc2_tile_k, c.fc2_tile_n) == (128, 128)
                for c in launches
            ), [(c.fc2_pipeline_stages, c.fc2_tile_k, c.fc2_tile_n) for c in launches]

    x2 = (torch.randn(2, h, device=device) * 0.25).bfloat16()
    ids2 = torch.stack([torch.randperm(e, device=device)[:topk] for _ in range(2)]).to(
        torch.int32
    )
    w2_route = torch.softmax(torch.randn(2, topk, device=device), -1)
    hybrid_a4 = _run(fm, hybrid, "nvfp4", x2, ids2, w2_route, topk).float()
    single_a4 = _run(fm, a4_only, "nvfp4", x2, ids2, w2_route, topk).float()
    assert ((hybrid_a4 - single_a4).norm() / single_a4.norm()).item() < 5e-3
