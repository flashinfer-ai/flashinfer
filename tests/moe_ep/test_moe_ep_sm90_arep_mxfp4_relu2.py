# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""All-reduce expert parallelism (AR-EP) on SM90 MXFP4 ReLU^2.

Run with one process per GPU::

    torchrun --standalone --nproc_per_node=8 -m pytest \\
        tests/moe_ep/test_moe_ep_sm90_arep_mxfp4_relu2.py -v -m arch_hopper

(2 or 4 ranks work too). Every rank holds the same tokens. The EP MegaMoE
layer (``finalize_mode=FinalizeMode.NONE``) returns every route's FC2 row on
every rank; it is the reference here, and its own multirank test checks it
against an independent oracle. Each rank's :class:`MoEEpLocalExperts`, which
shares the layer's kernel-ready weights, must return the same rows for the
routes to its experts and mask the others, and the all-reduce of the ranks'
weighted partial sums must equal the EP layer's weighted sum. Batches of
1..256 tokens cover no, some and all local routes, padding rows and workspace
reuse across batch sizes.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("flashinfer.moe_ep.shims.sm90.cutedsl_megamoe")

HIDDEN = 1024
INTERMEDIATE = 512
LOCAL_EXPERTS = 8
TOP_K = 8
TOKENS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
CAPACITIES = (16, 64, 256)
PATTERNS = ("random", "one_owner", "padded")


def _launcher_ranks() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    return rank, world_size, local_rank


def _raw_weights(rank: int):
    """This rank's packed MXFP4 payloads and E8M0 scale planes (ReLU^2)."""
    import torch

    from flashinfer.moe_ep import PrequantizedMoEWeights

    generator = torch.Generator(device="cpu").manual_seed(1701 + rank)

    def payload(rows: int, logical_k: int):
        codes = torch.randint(
            0,
            16,
            (LOCAL_EXPERTS, rows, logical_k),
            dtype=torch.uint8,
            generator=generator,
        )
        codes[codes == 8] = 0  # no negative zero
        return (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous().cuda()

    def scales(rows: int, logical_k: int):
        return torch.randint(
            120,
            124,
            (LOCAL_EXPERTS, rows, logical_k // 32),
            dtype=torch.uint8,
            generator=generator,
        ).cuda()

    return PrequantizedMoEWeights(
        w13=payload(INTERMEDIATE, HIDDEN),
        w2=payload(HIDDEN, INTERMEDIATE),
        w13_scale=scales(INTERMEDIATE, HIDDEN),
        w2_scale=scales(HIDDEN, INTERMEDIATE),
    )


def _batch(tokens: int, num_experts: int, pattern: str, seed: int):
    """The same tokens and routes on every rank."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(4049 + 131 * seed + tokens)
    hidden = (0.5 * torch.randn(tokens, HIDDEN, generator=generator)).to(torch.bfloat16)
    ids = torch.rand(tokens, num_experts, generator=generator).argsort(dim=1)
    ids = ids[:, :TOP_K].contiguous()
    if pattern == "one_owner":
        # Every route goes to one rank's experts: that rank computes all of
        # them, every other rank none.
        owner = seed % (num_experts // LOCAL_EXPERTS)
        ids = (
            owner * LOCAL_EXPERTS
            + torch.rand(tokens, LOCAL_EXPERTS, generator=generator).argsort(dim=1)[
                :, :TOP_K
            ]
        )
    elif pattern == "padded":
        # Trailing padding rows and a sprinkle of single masked routes.
        ids[tokens - tokens // 3 :] = -1
        ids[torch.rand(tokens, TOP_K, generator=generator) < 0.1] = -1
    weights = torch.rand(tokens, TOP_K, generator=generator) + 0.05
    weights = weights / weights.sum(dim=1, keepdim=True)
    return hidden.cuda(), ids.cuda(), weights.cuda()


def _vote(ok: bool, message: str) -> None:
    """Assert on every rank only after all ranks agree, so no rank hangs."""
    import torch
    import torch.distributed as dist

    flag = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    assert flag.item() == 1, message


def _close(actual, expected, *, tol: float) -> tuple[bool, float]:
    """Max abs difference relative to the reference amax."""
    import torch

    scale = expected.abs().max().clamp_min(1e-6)
    err = ((actual.float() - expected.float()).abs().max() / scale).item()
    return bool(torch.isfinite(actual).all()) and err <= tol, err


class _Setup:
    def __init__(self, local_knobs=None):
        import torch

        from flashinfer.moe_ep import (
            BootstrapConfig,
            FinalizeMode,
            FleetParams,
            MegaConfig,
            MoEEpLocalExperts,
            MoEEpMegaLayer,
            Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig,
            bootstrap_moe_ep_runtime,
            ensure_moe_ep_cuda_device,
        )
        from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

        rank, world_size, local_rank = _launcher_ranks()
        assert world_size in (1, 2, 4, 8), f"WORLD_SIZE={world_size}"
        self.rank, self.world_size = rank, world_size
        self.num_experts = world_size * LOCAL_EXPERTS
        self.begin = rank * LOCAL_EXPERTS
        self.end = self.begin + LOCAL_EXPERTS
        bootstrap = BootstrapConfig(world_size=world_size, rank=rank, device=local_rank)
        ensure_moe_ep_cuda_device(bootstrap)
        self.config = Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig(
            intermediate_size=INTERMEDIATE,
            top_k=TOP_K,
            activation="relu2",
            apply_routing_weights_before_fc2=False,
            finalize_mode=FinalizeMode.NONE,
        )
        self.runtime = bootstrap_moe_ep_runtime(
            bootstrap, create_mega_kernel(self.config).runtime_requirements(bootstrap)
        )
        self.layer = MoEEpMegaLayer(
            BootstrapConfig(
                world_size=world_size,
                rank=rank,
                auto_bootstrap=False,
                device=local_rank,
            ),
            FleetParams(
                num_experts=self.num_experts,
                max_tokens_per_rank=max(TOKENS),
                token_hidden_size=HIDDEN,
            ),
            _raw_weights(rank),
            MegaConfig(megakernel=self.config, quantize_input=True),
        )
        self.layer.warmup()
        self.local_fleet = FleetParams(
            num_experts=LOCAL_EXPERTS,
            max_tokens_per_rank=max(CAPACITIES),
            token_hidden_size=HIDDEN,
        )
        self.local = MoEEpLocalExperts(
            self.local_fleet,
            None,
            MegaConfig(
                megakernel=self.config,
                preprocess_weights=False,
                transformed_weights=self.layer.get_transformed_weights(),
            ),
            expert_range=(self.begin, self.end),
        )
        self.workspaces = [
            (capacity, self.local.create_workspace(capacity, knobs=local_knobs))
            for capacity in CAPACITIES
        ]
        for _, workspace in self.workspaces:
            self.local.warmup(workspace=workspace)
        torch.cuda.synchronize()

    def workspace(self, tokens: int):
        return next(ws for capacity, ws in self.workspaces if tokens <= capacity)

    def tensors(self, batch):
        from flashinfer.moe_ep import MoEEpTensors

        hidden, ids, weights = batch
        return MoEEpTensors(hidden_states=hidden, topk_ids=ids, topk_weights=weights)

    def destroy(self):
        from flashinfer.moe_ep import finalize_moe_ep_runtime

        self.local.destroy()
        self.layer.destroy()
        finalize_moe_ep_runtime(self.runtime)


def _check_batch(setup: _Setup, batch, label: str) -> None:
    import torch
    import torch.distributed as dist

    hidden, ids, weights = batch
    tokens = hidden.shape[0]
    rows_ep, _, _ = setup.layer.forward_unfinalized(setup.tensors(batch))
    rows_ep = rows_ep.view(tokens, TOP_K, HIDDEN).clone()

    workspace = setup.workspace(tokens)
    rows, row_weights, route_map = setup.local.forward_unfinalized(
        setup.tensors(batch), workspace=workspace
    )
    rows = rows.view(tokens, TOP_K, HIDDEN).clone()
    row_weights, route_map = row_weights.clone(), route_map.clone()
    local = (ids >= setup.begin) & (ids < setup.end)

    identity = torch.arange(tokens * TOP_K, dtype=torch.int32, device=rows.device).view(
        tokens, TOP_K
    )
    ok_layout = (
        torch.equal(route_map, identity)
        and torch.equal(row_weights, weights.masked_fill(~local, 0))
        and not rows[~local].any()
    )
    ok_rows, err_rows = (
        _close(rows[local], rows_ep[local], tol=2e-2) if local.any() else (True, 0.0)
    )

    # The same launch without masking kernels: identical local rows.
    fast, _, _ = setup.local.forward_unfinalized(
        setup.tensors(batch), workspace=workspace, zero_masked_routes=False
    )
    ok_fast = torch.equal(fast.view(tokens, TOP_K, HIDDEN)[local], rows[local])

    # AR-EP: weighted local partial sums, all-reduced, against the EP sum.
    partial = (row_weights.unsqueeze(-1) * rows.float()).sum(dim=1)
    dist.all_reduce(partial)
    reference = (weights.masked_fill(ids < 0, 0).unsqueeze(-1) * rows_ep.float()).sum(
        dim=1
    )
    ok_sum, err_sum = _close(partial, reference, tol=2e-2) if tokens else (True, 0.0)
    if setup.rank == 0 or not (ok_layout and ok_rows and ok_fast and ok_sum):
        print(
            f"[arep rank {setup.rank} {label}] local_routes={int(local.sum())} "
            f"rows_err={err_rows:.3g} sum_err={err_sum:.3g} "
            f"layout={ok_layout} fast={ok_fast}"
        )
    _vote(ok_layout, f"{label}: local route map, weights or masked rows differ")
    _vote(ok_rows, f"{label}: local rows differ from the EP layer ({err_rows:.3g})")
    _vote(ok_fast, f"{label}: zero_masked_routes=False changed local rows")
    _vote(ok_sum, f"{label}: AR-EP all-reduce differs from the EP sum ({err_sum:.3g})")


def _require_world():
    import torch

    _, world_size, _ = _launcher_ranks()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper")
    if world_size < 2:
        pytest.skip("AR-EP needs at least two ranks (torchrun)")


@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
@pytest.mark.arch_hopper
@pytest.mark.parametrize("local_knobs", (None, "m128"), ids=("heuristic", "m128"))
def test_arep_local_experts_match_ep_layer(local_knobs):
    """Every batch size, routing pattern and workspace, twice per workspace."""
    _require_world()
    knobs = None
    if local_knobs == "m128":
        knobs = {
            "active_dispatch_warps": 1,
            "cluster_shape_mnk": (1, 1, 1),
            "combine_format": "bf16",
            "dedup_dispatch": False,
            "fc1_early_done_publish": False,
            "fc1_store_offload": True,
            "fold_producer_warps": True,
            "fp8_accum_mode": "1xacc",
            "group_hint": 132,
            "grouped_token_back": False,
            "in_kernel_fc2_reduce": False,
            "load_balance_mode": "static",
            "mma_tiler_mnk": (128, 32, 128),
            "num_sched_stages": 2,
            "pingpong": False,
            "swap_ab": True,
            "token_back_mode": "epi_warps",
        }
    setup = _Setup(local_knobs=knobs)
    try:
        for seed in range(2):
            for pattern in PATTERNS:
                for tokens in TOKENS:
                    batch = _batch(tokens, setup.num_experts, pattern, seed)
                    _check_batch(setup, batch, f"{pattern} T={tokens} seed={seed}")
    finally:
        setup.destroy()


@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
@pytest.mark.arch_hopper
def test_arep_local_experts_cuda_graph():
    """A captured local launch replays new inputs like an eager launch."""
    import torch
    import torch.distributed as dist

    _require_world()
    setup = _Setup()
    graph = None
    try:
        tokens = 8
        workspace = setup.workspace(tokens)
        static = [t.clone() for t in _batch(tokens, setup.num_experts, "random", 0)]
        setup.local.forward_unfinalized(setup.tensors(static), workspace=workspace)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rows, row_weights, _ = setup.local.forward_unfinalized(
                setup.tensors(static), workspace=workspace
            )
            partial = (
                row_weights.unsqueeze(-1) * rows.view(tokens, TOP_K, HIDDEN).float()
            ).sum(dim=1)
        for seed in range(1, 4):
            for pattern in PATTERNS:
                batch = _batch(tokens, setup.num_experts, pattern, seed)
                for dst, src in zip(static, batch, strict=True):
                    dst.copy_(src)
                graph.replay()
                replayed = partial.clone()
                rows_e, w_e, _ = setup.local.forward_unfinalized(
                    setup.tensors(batch), workspace=workspace
                )
                eager = (
                    w_e.unsqueeze(-1) * rows_e.view(tokens, TOP_K, HIDDEN).float()
                ).sum(dim=1)
                _vote(
                    torch.equal(replayed, eager),
                    f"graph replay differs from eager ({pattern} seed={seed})",
                )
        dist.barrier()
    finally:
        graph = None
        torch.cuda.synchronize()
        setup.destroy()


@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
@pytest.mark.arch_hopper
def test_arep_local_experts_own_weights_match_shared():
    """A session that preprocesses its own experts equals the shared one."""
    import torch

    from flashinfer.moe_ep import MegaConfig, MoEEpLocalExperts

    _require_world()
    setup = _Setup()
    own = None
    try:
        own = MoEEpLocalExperts(
            setup.local_fleet,
            _raw_weights(setup.rank),
            MegaConfig(megakernel=setup.config, quantize_input=True),
            expert_range=(setup.begin, setup.end),
        )
        batch = _batch(32, setup.num_experts, "random", 7)
        shared, _, _ = setup.local.forward_unfinalized(setup.tensors(batch))
        shared = shared.clone()
        mine, _, _ = own.forward_unfinalized(setup.tensors(batch))
        _vote(torch.equal(mine, shared), "own-weights session differs from shared")
    finally:
        if own is not None:
            own.destroy()
        setup.destroy()
