# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Experimental Kimi-K3 MoE TP tail communication/computation overlap on SM120."""

from typing import Any, Optional

import torch

from .api_logging import flashinfer_experimental_api

_FEATURE = "SM120 Kimi-K3 MoE TP tail"


def _backend(backend: str, group=None):
    import torch.distributed as dist

    error = (
        None
        if backend == "sm12x"
        else "the Kimi-K3 MoE TP tail supports backend='sm12x'"
    )
    if dist.is_initialized() and group is not None:
        from .comm.cuda_ipc import joint_check

        joint_check(
            group,
            dist.get_world_size(group),
            {"error": error},
            "validating backend",
            collective_name="Kimi-K3 MoE TP tail",
        )
    elif error:
        raise ValueError(error)
    from .experimental import kimi_k3_moe_tp_tail

    return kimi_k3_moe_tp_tail


@flashinfer_experimental_api(feature=_FEATURE)
def create_kimi_k3_moe_tp_tail_workspace(
    group: Any,
    tokens: int,
    latent_size: int,
    hidden_size: int,
    *,
    enable_chunking: bool = False,
    chunk_tokens: Optional[int] = None,
    device: Optional[torch.device] = None,
    backend: str = "sm12x",
) -> Any:
    """Collectively create reusable TP2/TP4/TP8 PCIe tail resources on SM120.

    All ranks in ``group`` construct, prepare, invoke and destroy resources in
    the same order. Inputs and outputs are contiguous BF16. Latent width is a
    multiple of 64 and hidden width a multiple of 128. CUDA 13+ is required.

    T < 1024 uses two FI SM AllReduces: Routed AR, FI RMSNorm, complete BF16
    projection overlapping Shared AR, then Add. Inputs remain read-only.
    T >= 1024 uses token-sharded Routed/Shared push, AddNorm, projection and
    AllGather. TP2 uses fused UpAdd (128x128x64, two AB stages, CuTe DSL); TP4/8
    use cuBLASLt FP32 projection followed by a separate Shared Add. These
    compute choices are fixed by T/TP and are not tuning dimensions.

    With ``enable_chunking=False`` the prefill batch runs as one chunk.
    With chunking enabled, a positive ``chunk_tokens`` fixes its maximum size;
    None lets preparation look up or tune that size through FI AutoTuner.
    Prepare for the first time inside ``flashinfer.autotune(True)`` to search.
    Candidates include the complete batch and legal sizes derived from two,
    three and four chunks. Every trial is reduced across the group by maximum
    latency; whole-tail P90 selects the result. No tuning runs during forward
    or CUDA Graph replay. Selection is immutable; create a new workspace to
    retune. Both in-process and active FI cache persistence are reused.

    Single chunks use the whole-batch path. TP8 uses ring communication for
    both whole and chunked execution; TP4 retains ring for whole batches and
    direct peer communication for explicit multiple chunks. TP2 uses direct
    peer communication. A non-token-shardable prefill batch or chunk uses the
    original two-AllReduce/channel-sharded projection fallback. That fallback
    consumes local Shared output channels in place; decode does not.

    Token-shardable TP2 UpAdd chunks are bounded by Shared-ready capacity.
    Oversized explicit requests report the supported maximum chunk size;
    automatic chunk selection chooses a legal split instead.

    Create outside capture. Stop replay and release every captured Graph that
    references this workspace before calling ``destroy()`` collectively; destroy
    the process group last. Workspace destruction does not retire Graph objects.
    A workspace owns ordered mutable communication state. Serialize its uses;
    do not overlap host threads or Graph replays on one workspace. Chunk tuning
    supports warm per-call CUDA-event Graph timing or eager host timing;
    cold-L2, CUPTI, amortized-window and token-bucket overrides are rejected.
    """
    return _backend(backend, group).KimiK3MoETPTailWorkspace(
        group,
        tokens,
        latent_size,
        hidden_size,
        enable_chunking=enable_chunking,
        chunk_tokens=chunk_tokens,
        device=device,
    )


@flashinfer_experimental_api(feature=_FEATURE)
def prepare_kimi_k3_moe_tp_tail(
    routed_partial: torch.Tensor,
    shared_partial: torch.Tensor,
    norm_weight: torch.Tensor,
    up_weight: torch.Tensor,
    out: torch.Tensor,
    *,
    workspace: Any,
    eps: float = 1e-5,
    routed_input_ready: Optional[torch.cuda.Event] = None,
    backend: str = "sm12x",
) -> Any:
    """Collectively prepare a graph-safe runner with fixed tensor bindings.

    ``routed_partial[T,L]``, ``shared_partial[T,H]``, ``norm_weight[L]``,
    ``up_weight[H,L]`` and ``out[T,H]`` are contiguous CUDA BF16 tensors on the
    workspace device, aligned to 16 bytes. Output must not alias inputs.
    ``eps`` must round to a finite positive normal FP32 value, at least
    ``torch.finfo(torch.float32).tiny``; subnormal values are unsupported.

    Preparation selects permitted chunk resources and compiles outside Graph
    capture. The returned runner launches on the current stream and returns
    ``out``. Changed input values at the original addresses are supported;
    rebinding requires a new runner. Several runners may share one prepared
    workspace serially. Build does not consume caller inputs.
    The first eager forward binds the workspace to its current CUDA stream;
    later eager calls on a different stream are rejected even after synchronization.
    Graph capture/replay follows the separate ordered-workspace lifetime contract.

    Decode runs complete BF16 projection on every rank using the existing
    cuBLASLt interface and FP32 accumulation, without changing Torch's global
    reduction settings. Routed and Shared AllReduces use FI SM configurations.
    Token-sharded prefill performs projection once across token owners; Shared
    data is consumed at Add, independently of the Routed/Norm branch.

    Inputs remain read-only except on the non-token-shardable prefill fallback,
    where BF16 ``addmm_`` consumes local Shared channels. Regenerate that Shared
    input before each call/replay, ordered after its preceding consumption.
    ``routed_input_ready`` optionally delays Routed communication until the
    event; ordinary producer/consumer stream ordering applies to all inputs.
    """
    runner = _backend(backend, getattr(workspace, "group", None)).KimiK3MoETPTailRunner(
        routed_partial,
        shared_partial,
        norm_weight,
        up_weight,
        out,
        workspace=workspace,
        eps=eps,
        routed_input_ready=routed_input_ready,
    )
    runner.build()
    return runner


@flashinfer_experimental_api(feature=_FEATURE)
def kimi_k3_moe_tp_tail(
    routed_partial: torch.Tensor,
    shared_partial: torch.Tensor,
    norm_weight: torch.Tensor,
    up_weight: torch.Tensor,
    out: torch.Tensor,
    *,
    workspace: Any,
    eps: float = 1e-5,
    routed_input_ready: Optional[torch.cuda.Event] = None,
    backend: str = "sm12x",
) -> torch.Tensor:
    """Build and run an eager tail call; prepare a runner before Graph capture."""
    return _backend(backend, getattr(workspace, "group", None)).kimi_k3_moe_tp_tail(
        routed_partial,
        shared_partial,
        norm_weight,
        up_weight,
        out,
        workspace=workspace,
        eps=eps,
        routed_input_ready=routed_input_ready,
    )


__all__ = [
    "create_kimi_k3_moe_tp_tail_workspace",
    "prepare_kimi_k3_moe_tp_tail",
    "kimi_k3_moe_tp_tail",
]
