"""Multi-rank SM90 Humming MXFP4 MegaMoE with a non-gated ReLU^2 FC1.

Covers the routed-and-reduced output and the unfinalized per-route rows
(``finalize_mode=FinalizeMode.NONE``): every route comes back to its token's
rank, remote experts included, unweighted. Run one process per GPU::

    torchrun --nproc_per_node=2 -m pytest -v -m arch_hopper \
        tests/moe_ep/test_moe_ep_sm90_pull_mxfp4_relu2_multirank.py
    torchrun --nproc_per_node=4 -m pytest -v -m arch_hopper \
        tests/moe_ep/test_moe_ep_sm90_pull_mxfp4_relu2_multirank.py

The oracle reuses the independent Humming operands and routes of
``test_moe_ep_sm90_pull_mxfp4_mega_multirank.py``.
"""

from __future__ import annotations

import pytest

pytest.importorskip("flashinfer.moe_ep.shims.sm90.cutedsl_megamoe")

from . import test_moe_ep_sm90_pull_mxfp4_mega_multirank as base  # noqa: E402

FC2_SCALE_K = 128


def _make_raw_relu2_weights(rank: int):
    """This rank's packed MXFP4/E8M0 pack with ``intermediate`` FC1 rows."""
    import torch

    from flashinfer.moe_ep import PrequantizedMoEWeights

    generator = torch.Generator(device="cpu").manual_seed(4049 + rank)

    def payload(rows: int, logical_k: int):
        codes = torch.randint(
            0,
            16,
            (base.LOCAL_EXPERTS, rows, logical_k),
            dtype=torch.uint8,
            generator=generator,
        )
        codes[codes == 8] = 0
        return base._pack_e2m1_codes(codes).cuda()

    begin = rank * base.LOCAL_EXPERTS
    return PrequantizedMoEWeights(
        w13=payload(base.INTERMEDIATE, base.HIDDEN),
        w2=payload(base.HIDDEN, base.INTERMEDIATE),
        w13_scale=base._make_scale_plane(
            global_expert_begin=begin,
            rows=base.INTERMEDIATE,
            k32_groups=base.HIDDEN // 32,
        ).cuda(),
        w2_scale=base._make_scale_plane(
            global_expert_begin=begin,
            rows=base.HIDDEN,
            k32_groups=base.INTERMEDIATE // 32,
        ).cuda(),
    )


def _relu2_route_terms(hidden, topk_ids, topk_weights, raw_global, *, weighted):
    """All ranks' per-route FC2 rows ``[ranks, tokens, topk, hidden]``."""
    import torch
    from tests.moe_ep._sm90_fp8_wgmma_reference import fma_add

    ranks, local_experts = raw_global.w13.shape[:2]

    def flatten(tensor):
        return tensor.reshape(ranks * local_experts, *tensor.shape[2:])

    fc1, fc1_common = base._humming_fp8_operand(
        flatten(raw_global.w13), flatten(raw_global.w13_scale), gate_up=False
    )
    fc2, fc2_common = base._humming_fp8_operand(
        flatten(raw_global.w2), flatten(raw_global.w2_scale), gate_up=False
    )
    input_fp8, input_scale = base._quantize_input_per_token(hidden)
    world_size, num_tokens, topk = topk_ids.shape
    terms = torch.zeros(
        (world_size, num_tokens, topk, base.HIDDEN),
        dtype=torch.bfloat16,
        device=hidden.device,
    )
    for expert in range(ranks * local_experts):
        routed = (topk_ids == expert).nonzero(as_tuple=False)
        assert routed.numel() > 0, f"global expert {expert} was not exercised"
        source_rank, source_token, source_slot = routed.unbind(dim=1)
        fc1_output = (
            base._fast_fp8_mm(
                input_fp8[source_rank, source_token], fc1[expert].transpose(0, 1)
            )
            * input_scale[source_rank, source_token]
            * fc1_common[expert]
        )
        act = torch.relu(fc1_output).square()
        if weighted:
            act.mul_(topk_weights[source_rank, source_token, source_slot].unsqueeze(1))
        grouped = act.reshape(-1, base.INTERMEDIATE // FC2_SCALE_K, FC2_SCALE_K)
        fc2_scale = (grouped.abs().amax(dim=2, keepdim=True) / base.E4M3_MAX).clamp_min(
            1.0e-30
        )
        fc2_input = (grouped * torch.reciprocal(fc2_scale)).to(torch.float8_e4m3fn)
        accum = torch.zeros(
            (routed.shape[0], base.HIDDEN), dtype=torch.float32, device=hidden.device
        )
        for group in range(base.INTERMEDIATE // FC2_SCALE_K):
            begin = group * FC2_SCALE_K
            partial = base._fast_fp8_mm(
                fc2_input[:, group].contiguous(),
                fc2[expert, :, begin : begin + FC2_SCALE_K].transpose(0, 1),
            )
            accum = fma_add(accum, partial, fc2_scale[:, group])
        terms[source_rank, source_token, source_slot] = (accum * fc2_common[expert]).to(
            torch.bfloat16
        )
    return terms


def _check(actual, expected, label):
    import torch

    actual = actual.to(torch.float32)
    expected = expected.to(torch.float32)
    assert torch.isfinite(actual).all()
    rel_l2 = (actual - expected).norm() / expected.norm().clamp_min(1.0e-6)
    print(
        f"[sm90 mxfp4 relu2 multirank {label}] rel_l2={rel_l2.item():.4g} "
        f"max|d|={(actual - expected).abs().max().item():.4g} "
        f"amax(ref)={expected.abs().max().item():.4g}"
    )
    scale = expected.abs().max().clamp_min(1.0e-6)
    torch.testing.assert_close(
        actual / scale, expected / scale, atol=2.0e-2, rtol=3.0e-2
    )
    assert rel_l2.item() < 0.035


def _run(*, unfinalized, tactic):
    import torch
    import torch.distributed as dist

    from flashinfer.moe_ep import (
        BootstrapConfig,
        FinalizeMode,
        FleetParams,
        MegaConfig,
        MoEEpMegaLayer,
        MoEEpTensors,
        Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig,
        bootstrap_moe_ep_runtime,
        ensure_moe_ep_cuda_device,
        finalize_moe_ep_runtime,
    )
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

    rank, world_size, local_rank = base._launcher_ranks()
    if world_size not in (2, 4, 8):
        pytest.skip("launch with torchrun --nproc_per_node=2, 4, or 8")
    bootstrap = BootstrapConfig(world_size=world_size, rank=rank, device=local_rank)
    ensure_moe_ep_cuda_device(bootstrap)
    selectors = {} if tactic is None else {"knobs": tactic}
    if unfinalized:
        selectors.update(
            apply_routing_weights_before_fc2=False,
            finalize_mode=FinalizeMode.NONE,
        )
    config = Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig(
        intermediate_size=base.INTERMEDIATE,
        top_k=world_size,
        activation="relu2",
        **selectors,
    )
    runtime = bootstrap_moe_ep_runtime(
        bootstrap, create_mega_kernel(config).runtime_requirements(bootstrap)
    )
    layer = None
    try:
        raw = _make_raw_relu2_weights(rank)
        raw_global = base._gather_raw_weights(raw)
        launches = [
            base._make_tokens_and_routes(rank, world_size, launch=launch)
            for launch in range(2)
        ]
        layer = MoEEpMegaLayer(
            BootstrapConfig(
                world_size=world_size,
                rank=rank,
                auto_bootstrap=False,
                device=local_rank,
            ),
            FleetParams(
                num_experts=world_size * base.LOCAL_EXPERTS,
                max_tokens_per_rank=base.TOKENS_PER_RANK,
                token_hidden_size=base.HIDDEN,
            ),
            raw,
            MegaConfig(megakernel=config, quantize_input=True, preprocess_weights=True),
        )
        for launch, (hidden, ids, weights) in enumerate(launches):
            tensors = MoEEpTensors(
                hidden_states=hidden, topk_ids=ids, topk_weights=weights
            )
            if unfinalized:
                rows, row_weights, route_map = layer.forward_unfinalized(tensors)
                n = hidden.shape[0]
                assert rows.shape == (n * world_size, base.HIDDEN)
                assert torch.equal(
                    route_map.long(),
                    torch.arange(n * world_size, device=rows.device).view(n, -1),
                )
                torch.testing.assert_close(row_weights, weights, atol=0.0, rtol=0.0)
                actual = rows.view(n, world_size, base.HIDDEN).clone()
            else:
                actual = layer.forward(tensors).clone()
            torch.cuda.synchronize()
            hidden_global = base._all_gather_stack(hidden)
            ids_global = base._all_gather_stack(ids)
            weights_global = base._all_gather_stack(weights)
            base._assert_cross_rank_coverage(ids_global, world_size)
            terms = _relu2_route_terms(
                hidden_global,
                ids_global,
                weights_global,
                raw_global,
                weighted=not unfinalized,
            )
            actual_global = base._all_gather_stack(actual)
            if unfinalized:
                _check(actual_global, terms, f"rows launch={launch}")
            else:
                _check(actual_global, terms.to(torch.float32).sum(dim=2), f"y {launch}")
        dist.barrier()
    finally:
        if layer is not None:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)


_SHAPE = dict(HIDDEN=1024, INTERMEDIATE=512, TOKENS_PER_RANK=129)


def _tactic(mma_tiler_mnk):
    if mma_tiler_mnk == (128, 32, 128):
        return base._fused_tactic()
    return dict(
        base._fused_tactic(),
        mma_tiler_mnk=mma_tiler_mnk,
        group_hint=330,
        num_sched_stages=1,
        load_balance_mode="atomic_counter",
        fc1_store_offload=False,
        fc1_early_done_publish=True,
    )


@pytest.mark.gpu_2
@pytest.mark.arch_hopper
@pytest.mark.parametrize("unfinalized", (False, True), ids=("reduced", "unfinalized"))
@pytest.mark.parametrize(
    "mma_tiler_mnk",
    (None, (256, 64, 256), (128, 32, 128)),
    ids=("heuristic", "m256", "m128"),
)
def test_sm90_mxfp4_relu2_multirank(monkeypatch, unfinalized, mma_tiler_mnk):
    for name, value in _SHAPE.items():
        monkeypatch.setattr(base, name, value)
    _run(
        unfinalized=unfinalized,
        tactic=None if mma_tiler_mnk is None else _tactic(mma_tiler_mnk),
    )
