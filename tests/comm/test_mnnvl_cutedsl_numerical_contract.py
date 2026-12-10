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

"""Protocol-specific numerical contracts for the MNNVL CuTe DSL backend."""

import os

import pytest
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from flashinfer.comm import (
    AllReduceFusionPattern,
    allreduce_fusion,
)
from flashinfer.comm.mnnvl_cutedsl import (
    BT_ONLY_CONFIG,
    HT_ONLY_CONFIG,
    LL_ONLY_CONFIG,
    KernelTarget,
    MNNVLCuteDSLConfig,
    MRangeDispatch,
    ProtocolKind,
    StaticProfile,
)
from flashinfer.comm.mnnvl_cutedsl.kernel_ll import (
    LL_ALL_REDUCE_GB300_TP4_H8192_TWO_SHOT_M_25_TO_64,
    LL_ALL_REDUCE_GB300_TP4_H8192_TWO_SHOT_M_65_TO_192,
    LL_ALL_REDUCE_RUBIN_TP4_H8192_BULK,
    LL_ALL_REDUCE_RUBIN_TP4_H8192_TWO_SHOT,
    LLAllReduceTuning,
    LLCollectiveTuning,
    LLFinalizeTuning,
)
from flashinfer.comm.mnnvl_cutedsl_ar import (
    MNNVLCuteDSLAllReduceFusionWorkspace,
)


RMS_EPS = 1e-6
WEIGHT_BIAS = 1.0
PROTOCOL_CONFIGS = {
    "ll": LL_ONLY_CONFIG,
    "bt": BT_ONLY_CONFIG,
    "ht": HT_ONLY_CONFIG,
}
pytestmark = [
    pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4),
]


@pytest.fixture(scope="module")
def distributed_group():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size not in (4, 8, 16):
        pytest.skip("Run this test with four, eight, or sixteen distributed ranks")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Data-center Blackwell or Rubin is required")
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group("nccl", device_id=device)
    try:
        yield dist.group.WORLD
    finally:
        if owns_group:
            dist.destroy_process_group()


def _ordered_bf16(bits: torch.Tensor) -> torch.Tensor:
    unsigned = bits.to(torch.int32) & 0xFFFF
    negative = (unsigned & 0x8000) != 0
    return torch.where(negative, 0x8000 - (unsigned & 0x7FFF), 0x8000 + unsigned)


def _max_bf16_ulp(actual: torch.Tensor, reference: torch.Tensor) -> int:
    actual_bits = actual.view(torch.int16)
    reference_bits = reference.to(torch.bfloat16).view(torch.int16)
    ulp = (_ordered_bf16(actual_bits) - _ordered_bf16(reference_bits)).abs()
    both_zero = (actual == 0) & (reference == 0)
    return int(torch.where(both_zero, 0, ulp).max().item())


def _sanitize_negative_zero(value: torch.Tensor) -> torch.Tensor:
    value = value.clone()
    bits = value.view(torch.int16)
    bits.masked_fill_(bits == -32768, 0)
    return value


def _rms_norm(prenorm: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    prenorm_f32 = prenorm.float()
    inv_rms = torch.rsqrt(prenorm_f32.square().mean(dim=-1, keepdim=True) + RMS_EPS)
    return (prenorm_f32 * inv_rms * (gamma.float() + WEIGHT_BIAS)).to(torch.bfloat16)


def _ordered_reduce(local: torch.Tensor, group) -> torch.Tensor:
    peers = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
    dist.all_gather(peers, local, group=group)
    reduced = torch.zeros_like(local, dtype=torch.float32)
    for peer in peers:
        reduced.add_(peer.float())
    return reduced


def _make_symmetric_reference(shape: tuple[int, int], group):
    input_tensor = symm_mem.empty(shape, dtype=torch.bfloat16, device="cuda")
    output_tensor = symm_mem.empty(shape, dtype=torch.bfloat16, device="cuda")
    input_handle = symm_mem.rendezvous(input_tensor, group)
    output_handle = symm_mem.rendezvous(output_tensor, group)
    if not input_handle.multicast_ptr or not output_handle.multicast_ptr:
        pytest.skip("Symmetric NVLS mappings are required")
    return input_tensor, output_tensor, input_handle, output_handle


def _symmetric_reduce(local: torch.Tensor, reference, group) -> torch.Tensor:
    input_tensor, output_tensor, _, _ = reference
    input_tensor.copy_(local)
    torch.ops.symm_mem.multimem_one_shot_all_reduce_out(
        input_tensor,
        "sum",
        group.group_name,
        output_tensor,
    )
    return output_tensor.clone()


def _protocol_prenorm(
    protocol: str,
    local: torch.Tensor,
    residual: torch.Tensor,
    group,
    symmetric_reference,
) -> torch.Tensor:
    if protocol == "ht":
        reduced = _symmetric_reduce(local, symmetric_reference, group).float()
    else:
        reduced = _ordered_reduce(local, group)
    return _sanitize_negative_zero((reduced + residual.float()).to(torch.bfloat16))


def _assert_prenorm_contract(
    protocol: str, actual: torch.Tensor, reference: torch.Tensor
) -> None:
    if protocol in ("ll", "ht"):
        assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))
    else:
        assert _max_bf16_ulp(actual, reference) <= 1


def _assert_norm_contract(
    protocol: str,
    actual: torch.Tensor,
    actual_prenorm: torch.Tensor,
    reference_prenorm: torch.Tensor,
    gamma: torch.Tensor,
) -> None:
    assert _max_bf16_ulp(actual, _rms_norm(actual_prenorm, gamma)) <= 1
    end_to_end_limit = 1 if protocol == "ht" else 2
    assert (
        _max_bf16_ulp(actual, _rms_norm(reference_prenorm, gamma)) <= end_to_end_limit
    )


def _local_finalize(
    routed: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    shared: torch.Tensor,
) -> torch.Tensor:
    m = weights.shape[0]
    local = torch.zeros((m, routed.shape[1]), dtype=torch.float32, device="cuda")
    for route in range(weights.shape[1]):
        rows = indices[:, route].to(torch.int64)
        torch.addcmul(
            local,
            routed.index_select(0, rows).float(),
            weights[:, route, None].float(),
            out=local,
        )
    local.add_(shared.float())
    return _sanitize_negative_zero(local.to(torch.bfloat16))


def _order_sensitive_local(
    m: int, rank: int, world_size: int, hidden_size: int
) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(3100 + rank)
    local = torch.randn(
        m,
        hidden_size,
        generator=generator,
        dtype=torch.bfloat16,
        device="cuda",
    )
    for column in range(world_size):
        local[:, column] = 0
        if rank == column:
            local[:, column] = 2**24
        elif rank == (column + 1) % world_size:
            local[:, column] = 1
        elif rank == (column + 2) % world_size:
            local[:, column] = -(2**24)
    return local


def _workspace(protocol: str, capacity_m: int, group, hidden_size: int, top_k: int):
    workspace = MNNVLCuteDSLAllReduceFusionWorkspace(
        tp_size=dist.get_world_size(group),
        tp_rank=dist.get_rank(group),
        max_token_num=capacity_m,
        hidden_dim=hidden_size,
        dtype=torch.bfloat16,
        group=group,
        top_k=top_k,
        rms_eps=RMS_EPS,
        weight_bias=WEIGHT_BIAS,
        config=PROTOCOL_CONFIGS[protocol],
    )
    torch.cuda.synchronize()
    dist.barrier(group)
    return workspace


@pytest.mark.parametrize(
    "protocol,large_bt,hidden_size,top_k",
    [
        ("ll", False, 8192, 10),
        ("bt", False, 8192, 10),
        ("bt", True, 8192, 10),
        ("ht", False, 8192, 10),
        pytest.param("ht", False, 3584, 16, id="ht-k3"),
    ],
)
@torch.inference_mode()
@pytest.mark.arch_blackwell
def test_protocol_numerical_contract(
    distributed_group, protocol, large_bt, hidden_size, top_k
):
    group = distributed_group
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    if hidden_size == 8192 and world_size == 4:
        pytest.skip("The H8192 presets require TP8 or TP16")
    m = {8: 257, 16: 513}[world_size] if large_bt else world_size
    workspace = _workspace(protocol, m, group, hidden_size, top_k)
    symmetric_reference = (
        _make_symmetric_reference((m, hidden_size), group) if protocol == "ht" else None
    )

    common_generator = torch.Generator(device="cuda").manual_seed(3200)
    residual = torch.randn(
        m,
        hidden_size,
        generator=common_generator,
        dtype=torch.bfloat16,
        device="cuda",
    )
    gamma = torch.randn(
        hidden_size,
        generator=common_generator,
        dtype=torch.bfloat16,
        device="cuda",
    )

    try:
        local = _order_sensitive_local(m, rank, world_size, hidden_size)
        residual_out = torch.empty_like(local)
        norm_out = torch.empty_like(local)
        allreduce_fusion(
            input=local,
            workspace=workspace,
            pattern=AllReduceFusionPattern.kARResidualRMSNorm,
            launch_with_pdl=True,
            residual_in=residual,
            residual_out=residual_out,
            norm_out=norm_out,
            rms_gamma=gamma,
            rms_eps=RMS_EPS,
            weight_bias=WEIGHT_BIAS,
        )
        reference_prenorm = _protocol_prenorm(
            protocol, local, residual, group, symmetric_reference
        )
        _assert_prenorm_contract(protocol, residual_out, reference_prenorm)
        _assert_norm_contract(
            protocol, norm_out, residual_out, reference_prenorm, gamma
        )

        routed = torch.zeros(
            m * top_k,
            hidden_size,
            dtype=torch.bfloat16,
            device="cuda",
        )
        weights = torch.zeros(m, top_k, dtype=torch.bfloat16, device="cuda")
        shared = torch.zeros(m, hidden_size, dtype=torch.bfloat16, device="cuda")
        rank_generator = torch.Generator(device="cuda").manual_seed(3300 + rank)
        routed[rank * top_k : (rank + 1) * top_k].normal_(generator=rank_generator)
        weights[rank].normal_(generator=rank_generator)
        shared[rank].normal_(generator=rank_generator)
        indices = torch.arange(m * top_k, dtype=torch.int32, device="cuda").reshape(
            m, top_k
        )
        zero_residual = torch.zeros_like(residual)
        residual_out.zero_()
        norm_out.zero_()
        allreduce_fusion(
            input=routed,
            workspace=workspace,
            pattern=AllReduceFusionPattern.kMoEFinalizeARResidualRMSNorm,
            launch_with_pdl=True,
            residual_in=zero_residual,
            residual_out=residual_out,
            norm_out=norm_out,
            rms_gamma=gamma,
            rms_eps=RMS_EPS,
            expanded_idx_to_permuted_idx=indices,
            expert_scale_factor=weights,
            shared_expert_output=shared,
            weight_bias=WEIGHT_BIAS,
        )
        local_finalize = _local_finalize(routed, weights, indices, shared)
        reference_prenorm = _protocol_prenorm(
            protocol,
            local_finalize,
            zero_residual,
            group,
            symmetric_reference,
        )
        assert torch.equal(
            residual_out.view(torch.int16), reference_prenorm.view(torch.int16)
        )
        _assert_norm_contract(
            protocol, norm_out, residual_out, reference_prenorm, gamma
        )
    finally:
        workspace.destroy()


@pytest.mark.parametrize(
    "cluster_size,threads,enable_pdl",
    [(8, 128, False), (16, 64, True), (16, 128, False), (16, 128, True)],
)
@torch.inference_mode()
def test_ll_cluster_shared_memory_graph_replay(
    distributed_group, cluster_size, threads, enable_pdl
):
    """Peer shared-memory stores require a rendezvous, even before the first sum."""
    group = distributed_group
    m = 256
    hidden_size = 8192
    top_k = 10
    collective = LLCollectiveTuning(
        cluster_size=cluster_size, threads=threads, rank_lanes=1, enable_pdl=enable_pdl
    )
    profile = StaticProfile(
        tp_size=dist.get_world_size(group),
        hidden_size=hidden_size,
        top_k=top_k,
        dtype=torch.bfloat16,
        finalize_routes=MRangeDispatch(
            upper_bounds=(None,),
            targets=(
                KernelTarget(ProtocolKind.LL, LLFinalizeTuning(collective=collective)),
            ),
        ),
        all_reduce_routes=MRangeDispatch(
            upper_bounds=(None,),
            targets=(
                KernelTarget(ProtocolKind.LL, LLAllReduceTuning(collective=collective)),
            ),
        ),
    )
    workspace = MNNVLCuteDSLAllReduceFusionWorkspace(
        tp_size=dist.get_world_size(group),
        tp_rank=dist.get_rank(group),
        max_token_num=m,
        hidden_dim=hidden_size,
        dtype=torch.bfloat16,
        group=group,
        top_k=top_k,
        rms_eps=RMS_EPS,
        weight_bias=WEIGHT_BIAS,
        config=MNNVLCuteDSLConfig(profiles=(profile,)),
    )
    local = torch.empty((m, hidden_size), dtype=torch.bfloat16, device="cuda")
    residual = torch.ones_like(local)
    gamma = torch.ones(hidden_size, dtype=local.dtype, device=local.device)
    prenorm = torch.empty_like(local)
    norm = torch.empty_like(local)

    try:
        local.fill_(dist.get_rank(group) + 1)
        torch.cuda.synchronize()
        dist.barrier(group)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(32):
                allreduce_fusion(
                    input=local,
                    workspace=workspace,
                    pattern=AllReduceFusionPattern.kARResidualRMSNorm,
                    launch_with_pdl=enable_pdl,
                    residual_in=residual,
                    residual_out=prenorm,
                    norm_out=norm,
                    rms_gamma=gamma,
                    rms_eps=RMS_EPS,
                    weight_bias=WEIGHT_BIAS,
                )
        for seed in range(4):
            generator = torch.Generator(device="cuda").manual_seed(
                3400 + seed * dist.get_world_size(group) + dist.get_rank(group)
            )
            local.normal_(generator=generator)
            graph.replay()
            torch.cuda.synchronize()
            reference = _protocol_prenorm("ll", local, residual, group, None)
            _assert_prenorm_contract("ll", prenorm, reference)
            _assert_norm_contract("ll", norm, prenorm, reference, gamma)
    finally:
        workspace.destroy()


_LL_LAMPORT_VARIANTS = {
    "peer-store-publish": LLAllReduceTuning(peer_stores=True),
    "split-publish": LLAllReduceTuning(
        peer_stores=True, publish_multicast_fragments=256, publish_threads=256
    ),
    "split-bulk-publish": LL_ALL_REDUCE_RUBIN_TP4_H8192_BULK,
    "bulk-publish-partial-cta": LLAllReduceTuning(
        peer_stores=True,
        publish_multicast_fragments=192,
        publish_threads=192,
        publish_bulk_peer_stores=True,
    ),
    "two-shot": LL_ALL_REDUCE_RUBIN_TP4_H8192_TWO_SHOT,
    "two-shot-cluster-16": LL_ALL_REDUCE_GB300_TP4_H8192_TWO_SHOT_M_25_TO_64,
    "two-shot-128-threads": LL_ALL_REDUCE_GB300_TP4_H8192_TWO_SHOT_M_65_TO_192,
    "two-shot-two-trips": LLAllReduceTuning(
        two_shot=True, collective=LLCollectiveTuning(cluster_size=4, threads=128)
    ),
}


@pytest.mark.parametrize("apply_rms_norm", (True, False), ids=("norm", "no-norm"))
@pytest.mark.parametrize("variant", tuple(_LL_LAMPORT_VARIANTS))
@torch.inference_mode()
def test_ll_lamport_variant_graph_replay(distributed_group, variant, apply_rms_norm):
    """Each LL all-reduce variant matches the rank-ordered reduction bit for bit.

    The two-shot variants advance a Lamport generation per CTA, so the
    captured sequence alternates token counts: a CTA that sits out a short call
    must still agree with its peers on the next generation.
    """
    group = distributed_group
    rank = dist.get_rank(group)
    hidden_size = 8192
    top_k = 10
    token_counts = (64, 3, 33, 1)
    capacity_m = max(token_counts)
    tuning = _LL_LAMPORT_VARIANTS[variant]
    route = MRangeDispatch(
        upper_bounds=(None,), targets=(KernelTarget(ProtocolKind.LL, tuning),)
    )
    profile = StaticProfile(
        tp_size=dist.get_world_size(group),
        hidden_size=hidden_size,
        top_k=top_k,
        dtype=torch.bfloat16,
        finalize_routes=MRangeDispatch(
            upper_bounds=(None,),
            targets=(KernelTarget(ProtocolKind.LL, LLFinalizeTuning()),),
        ),
        all_reduce_routes=route,
    )
    workspace = MNNVLCuteDSLAllReduceFusionWorkspace(
        tp_size=dist.get_world_size(group),
        tp_rank=rank,
        max_token_num=capacity_m,
        hidden_dim=hidden_size,
        dtype=torch.bfloat16,
        group=group,
        top_k=top_k,
        rms_eps=RMS_EPS,
        weight_bias=WEIGHT_BIAS,
        add_residual=apply_rms_norm,
        apply_rms_norm=apply_rms_norm,
        config=MNNVLCuteDSLConfig(profiles=(profile,), applies_rms_norm=apply_rms_norm),
    )
    local = torch.empty((capacity_m, hidden_size), dtype=torch.bfloat16, device="cuda")
    residual = torch.randn(
        capacity_m,
        hidden_size,
        generator=torch.Generator(device="cuda").manual_seed(3500),
        dtype=torch.bfloat16,
        device="cuda",
    )
    gamma = torch.randn(
        hidden_size,
        generator=torch.Generator(device="cuda").manual_seed(3501),
        dtype=torch.bfloat16,
        device="cuda",
    )
    prenorm = {
        m: torch.empty((m, hidden_size), dtype=local.dtype, device="cuda")
        for m in token_counts
    }
    norm = {m: torch.empty_like(prenorm[m]) for m in token_counts}

    def call(m):
        if apply_rms_norm:
            allreduce_fusion(
                input=local[:m],
                workspace=workspace,
                pattern=AllReduceFusionPattern.kARResidualRMSNorm,
                launch_with_pdl=True,
                residual_in=residual[:m],
                residual_out=prenorm[m],
                norm_out=norm[m],
                rms_gamma=gamma,
                rms_eps=RMS_EPS,
                weight_bias=WEIGHT_BIAS,
            )
        else:
            allreduce_fusion(
                input=local[:m],
                workspace=workspace,
                pattern=AllReduceFusionPattern.kARResidualRMSNorm,
                launch_with_pdl=True,
                residual_out=prenorm[m],
                rms_eps=RMS_EPS,
                weight_bias=WEIGHT_BIAS,
            )

    try:
        local.copy_(
            _order_sensitive_local(
                capacity_m, rank, dist.get_world_size(group), hidden_size
            )
        )
        for m in token_counts:
            call(m)
        torch.cuda.synchronize()
        dist.barrier(group)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for step in range(32):
                call(token_counts[step % len(token_counts)])
        for seed in range(3):
            generator = torch.Generator(device="cuda").manual_seed(
                3600 + seed * dist.get_world_size(group) + rank
            )
            local.normal_(generator=generator)
            local.copy_(_sanitize_negative_zero(local))
            graph.replay()
            torch.cuda.synchronize()
            for m in token_counts:
                reference = _protocol_prenorm(
                    "ll",
                    local[:m],
                    residual[:m] if apply_rms_norm else torch.zeros_like(local[:m]),
                    group,
                    None,
                )
                _assert_prenorm_contract("ll", prenorm[m], reference)
                if apply_rms_norm:
                    _assert_norm_contract("ll", norm[m], prenorm[m], reference, gamma)
    finally:
        workspace.destroy()


@torch.inference_mode()
def test_ll_two_shot_mailboxes_cover_their_routes(distributed_group):
    """Each two-shot collective sizes its mailboxes to the token counts routed
    to it, and the routes still match the rank-ordered reduction bit for bit."""
    group = distributed_group
    rank = dist.get_rank(group)
    tp_size = dist.get_world_size(group)
    hidden_size = 8192
    capacity_m = 64
    small = LLAllReduceTuning(
        two_shot=True, collective=LLCollectiveTuning(cluster_size=4, threads=128)
    )
    large = LL_ALL_REDUCE_RUBIN_TP4_H8192_TWO_SHOT
    assert small.collective != large.collective
    profile = StaticProfile(
        tp_size=tp_size,
        hidden_size=hidden_size,
        top_k=10,
        dtype=torch.bfloat16,
        finalize_routes=MRangeDispatch(
            upper_bounds=(None,),
            targets=(KernelTarget(ProtocolKind.LL, LLFinalizeTuning()),),
        ),
        all_reduce_routes=MRangeDispatch(
            upper_bounds=(8, None),
            targets=(
                KernelTarget(ProtocolKind.LL, small),
                KernelTarget(ProtocolKind.LL, large),
            ),
        ),
    )
    workspace = MNNVLCuteDSLAllReduceFusionWorkspace(
        tp_size=tp_size,
        tp_rank=rank,
        max_token_num=capacity_m,
        hidden_dim=hidden_size,
        dtype=torch.bfloat16,
        group=group,
        add_residual=False,
        apply_rms_norm=False,
        config=MNNVLCuteDSLConfig(profiles=(profile,), applies_rms_norm=False),
    )
    try:
        kernels = workspace._protocols[ProtocolKind.LL].all_reduce_kernels
        for tuning, route_capacity in ((small, 8), (large, capacity_m)):
            state = kernels[tuning]._state
            assert state.scatter_mailbox.tensor.shape[2] == route_capacity
            assert state.gather_mailbox.tensor.shape[1] == route_capacity
        local = _order_sensitive_local(capacity_m, rank, tp_size, hidden_size)
        expected = _protocol_prenorm("ll", local, torch.zeros_like(local), group, None)
        for m in (8, 64, 3, 9, 1, 64, 8):
            out = torch.empty((m, hidden_size), dtype=torch.bfloat16, device="cuda")
            allreduce_fusion(
                input=local[:m],
                workspace=workspace,
                pattern=AllReduceFusionPattern.kARResidualRMSNorm,
                launch_with_pdl=True,
                residual_out=out,
                rms_eps=workspace.rms_eps,
            )
            _assert_prenorm_contract("ll", out, expected[:m])
    finally:
        workspace.destroy()
