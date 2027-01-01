"""SM90 (Hopper) FP4 MegaMoE: NVFP4 fused/split and MXFP4 fused.

The fused paths perform cross-rank token dispatch, two W4A8 GEMMs, clamped
SwiGLU and top-k reduction in one persistent kernel. NVFP4 split uses separate
L1 and L2 launches. All paths use FP8 activations and NVLink symmetric memory.
NVFP4 supports four or eight ranks; MXFP4 supports power-of-two rank counts up to 32.

Usage::

    # Once, at load time. Inputs are already in the format described in
    # flashinfer.megamoe.weights: Marlin byte order, scales within the decoder
    # range, and the excess moved into per-expert FP32 global scales g1 / g2.
    w1, w2 = transform_nvfp4_weights_for_mega_moe((w13, w13_sf), (w2_raw, w2_sf))
    buf = MegaMoESymmBuffer(group, num_experts=256, num_max_tokens_per_rank=8448,
                            num_topk=6, hidden=4096, intermediate_hidden=2048)
    # Every step: stage FP8 activations and routing, then run.
    buf.stage(x_fp8, x_sf, topk_idx, topk_weights)
    nvfp4_mega_moe(y, w1, w2, buf, l1_global_scales=g1, l2_global_scales=g2)

MXFP4 with redundant expert slots (``MegaMoEExpertSlots``): the buffer is sized
for the physical slots, the weights live in the slots' symmetric arena, the
logical routing is remapped onto the slots before the kernel runs, and the
kernel copies the slots whose expert changed from their resident ranks::

    buf = MegaMoESymmBuffer(group, num_experts=256 + 8 * 4, ...)
    slots = MegaMoEExpertSlots(buf, num_experts=256, num_redundant_slots=4)
    slots.set_resident_weights(w1, w2, g1, g2)
    slots.set_replica_plan(slot_expert, copies, expert_base)
    buf.stage(x_fp8, x_sf, topk_idx, topk_weights)
    slots.remap(num_tokens)
    mxfp4_mega_moe(y, slots.l1_weights, slots.l2_weights, buf,
                   l1_global_scales=slots.l1_global_scales,
                   l2_global_scales=slots.l2_global_scales,
                   expert_slots=slots)
"""

import dataclasses
import functools
from typing import Any, Callable, Dict, Optional, Tuple, Union

import torch

from ..jit.megamoe import (
    gen_megamoe_sm90_layout_module,
    gen_megamoe_sm90_mxfp4_module,
    gen_megamoe_sm90_nvfp4_module,
    gen_megamoe_sm90_nvfp4_split_module,
    gen_megamoe_sm90_nvfp4_split_plan_module,
)
from ._jit import _get_jit_module
from .transport import MegaMoENcclTransport
from .eplb import MegaMoEExpertSlots
from .heuristics import (
    CANDIDATE_BLOCK_M,
    FusedPlan,
    get_num_max_pool_tokens,
    get_num_padded_sf_pool_tokens,
    select_fused_plan,
    select_mxfp4_fused_plan,
)
from .weights import (
    FP8_BLOCK_TILE_BYTES,
    MXFP4_TILE_BYTES,
    transform_fp8_block_weights_for_mega_moe,
    transform_fp8_block_weights_for_mega_moe_native,
    transform_mxfp4_weights_for_mega_moe,
    transform_nvfp4_weights_for_mega_moe,
)

__all__ = [
    "MegaMoESymmBuffer",
    "MegaMoENcclTransport",
    "MegaMoEExpertSlots",
    "nvfp4_mega_moe",
    "mxfp4_mega_moe",
    "prewarm_fp8_hpc",
    "transform_nvfp4_weights_for_mega_moe",
    "transform_mxfp4_weights_for_mega_moe",
    "transform_fp8_block_weights_for_mega_moe",
    "transform_fp8_block_weights_for_mega_moe_native",
    "FP8_BLOCK_TILE_BYTES",
    "select_fused_plan",
    "select_mxfp4_fused_plan",
    "FusedPlan",
    "SplitPlan",
    "select_split_plan",
    "FAMILY_THRESHOLD",
]


def _jit_args(factory, plan, b):
    """Positional JIT arguments for ``factory`` from ``plan`` and buffer ``b``, with the rank count where that factory expects it."""
    args = (plan, b.num_sms)
    # Keep the trailing fused rank argument compatible with existing JIT callers.
    if factory is not gen_megamoe_sm90_nvfp4_module:
        args += (b.group.size(),)
    args += (
        b.num_max_tokens_per_rank,
        b.num_experts,
        b.num_topk,
        b.hidden,
        b.intermediate_hidden,
        b.activation_clamp,
        b.fast_math,
    )
    if factory is gen_megamoe_sm90_nvfp4_module:
        args += (b.group.size(),)
    return args


def _run_kernel(
    factory,
    entry,
    plan,
    y,
    w1,
    w2,
    b,
    m,
    stats,
    gs1,
    gs2,
    extra_jit_args=(),
    extra_kernel_args=(),
):
    """Launch ``entry`` of the module ``factory`` builds for ``plan`` and buffer ``b``."""
    module = _get_jit_module(factory, *_jit_args(factory, plan, b), *extra_jit_args)
    getattr(module, entry)(
        y,
        b.buffer,
        b.handle.buffer_ptrs,
        b.group.rank(),
        w1,
        w2,
        b._offsets,
        m,
        stats,
        gs1,
        gs2,
        *extra_kernel_args,
    )
    return y


class MegaMoESymmBuffer:
    """Allocate symmetric input, expert-token and output-combine storage.

    All ranks must use identical geometry and invoke kernels in matching order,
    with the same token count on every rank (the plan is selected from it).
    Allocation and rendezvous are collective and must precede CUDA graph capture.

    Parameters
    ----------
    group : torch.distributed.ProcessGroup
        Expert-parallel process group over NVLink-connected Hopper GPUs.
    num_experts : int
        Global expert count, divisible by the number of ranks.
    num_max_tokens_per_rank : int
        Maximum input token count on each rank.
    num_topk : int
        Number of routed expert slots per token.
    hidden : int
        Input and output width, a multiple of 256.
    intermediate_hidden : int
        Expert intermediate width, a multiple of 128.
    activation_clamp : float
        SwiGLU clamp value. Defaults to 10.0.
    fast_math : bool
        Use the family's fast-math policy. Defaults to True.
    transport : MegaMoENcclTransport, optional
        NCCL-window transport that owns the buffer memory. The default
        allocates torch symmetric memory, which reaches ranks on one node
        only; ranks on several nodes need the transport.
    num_nodes : int
        Nodes the ranks are spread over, node-major (rank ``r`` and
        ``r + ranks / num_nodes`` are mirror ranks). Defaults to 1.
    hpc_canonical_arithmetic : bool
        Match the HPC block-FP8 SiTU, quantization and optional RMSClip
        arithmetic on two-node EP16. Pair with ``hpc_tp_partials=True``
        when reproducing HPC's BF16 reduction order. Defaults to False.

    Attributes
    ----------
    x, x_sf, topk_idx, topk_weights : torch.Tensor
        This rank's staging views (E4M3 ``[capacity, hidden]``, FP32
        ``[capacity, hidden // 128]``, INT64 ``[capacity, num_topk]`` and FP32
        ``[capacity, num_topk]``). :meth:`stage` copies into them; a producer
        that writes the first ``m`` rows directly calls
        :meth:`commit_staged` instead.
    """

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        activation_clamp: float = 10.0,
        fast_math: bool = True,
        transport: Optional["MegaMoENcclTransport"] = None,
        num_nodes: int = 1,
        hpc_rms_clip_workspace: bool = False,
        hpc_logical_hidden: int = 0,
        hpc_tp_partials: bool = False,
        hpc_canonical_arithmetic: bool = False,
    ) -> None:
        """Validate the geometry, allocate the symmetric buffer and expose this rank's staging views."""
        if num_nodes < 1 or group.size() % num_nodes:
            raise ValueError("num_nodes must divide the group size")
        if num_nodes > 1 and transport is None:
            raise ValueError("ranks on several nodes need the NCCL transport")

        # Buffer geometry is format-independent; NVFP4 checks its narrower
        # deployment constraints when selecting a fused/split plan.
        select_mxfp4_fused_plan(
            132,
            group.size(),
            num_experts,
            num_topk,
            hidden,
            intermediate_hidden,
            num_max_tokens_per_rank,
            1,
        )
        if torch.cuda.get_device_capability()[0] != 9:
            raise ValueError("SM90 MegaMoE requires a Hopper GPU")

        self.group = group
        self.num_nodes = num_nodes
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.activation_clamp = activation_clamp
        self.fast_math = fast_math
        self.hpc_rms_clip_workspace = hpc_rms_clip_workspace
        if hpc_logical_hidden and (
            num_nodes != 2
            or group.size() != 16
            or not 0 < hpc_logical_hidden < hidden
            or hpc_logical_hidden % 256
        ):
            raise ValueError(
                "logical-H weights require EP16 and 256-aligned logical H below physical H"
            )
        self.hpc_logical_hidden = hpc_logical_hidden
        if hpc_tp_partials and (num_nodes != 2 or group.size() != 16):
            raise ValueError("HPC TP partials require node-major EP16/TP8")
        self.hpc_tp_partials = hpc_tp_partials
        if hpc_canonical_arithmetic and (num_nodes != 2 or group.size() != 16):
            raise ValueError("HPC canonical arithmetic requires node-major EP16")
        self.hpc_canonical_arithmetic = hpc_canonical_arithmetic
        self.num_sms = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count

        pool = get_num_max_pool_tokens(
            group.size(), num_max_tokens_per_rank, num_topk, num_experts // group.size()
        )
        sf_pool = max(
            get_num_padded_sf_pool_tokens(pool, bm) for bm in CANDIDATE_BLOCK_M
        )
        geometry = (
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            pool,
            sf_pool,
        )
        if hpc_tp_partials:
            layout_module = _get_jit_module(gen_megamoe_sm90_layout_module, True)
            layout = list(layout_module.megamoe_sm90_ep16_tp_buffer_layout(*geometry))
        else:
            layout_module = _get_jit_module(gen_megamoe_sm90_layout_module)
            layout = list(
                layout_module.megamoe_sm90_symm_buffer_layout(
                    group.size(),
                    *geometry,
                    num_nodes - 1,
                )
            )
        self._offsets = layout
        num_bytes = layout[0]
        if hpc_rms_clip_workspace:
            if not 128 <= intermediate_hidden <= 1024:
                raise ValueError(
                    "HPC RMSClip requires an intermediate width from 128 to 1024"
                )
            num_bytes = ((num_bytes + 127) & ~127) + pool * intermediate_hidden * 2
        if hpc_logical_hidden:
            # Tail after optional RMSClip scratch, accessed by the local B loader.
            num_bytes = (num_bytes + 127) & ~127
            self._offsets.append(num_bytes)
            num_bytes += FP8_BLOCK_TILE_BYTES
        self.num_max_pool_tokens = layout[9]
        self.num_padded_sf_pool_tokens = layout[10]
        self._remote_args: Tuple[Any, ...] = ()

        self.transport = transport
        if transport is None:
            import torch.distributed._symmetric_memory as symm_mem

            self.buffer = symm_mem.empty(num_bytes, dtype=torch.int8, device="cuda")
            self.handle = symm_mem.rendezvous(self.buffer, group=group)
            self.buffer.zero_()
        else:
            if transport.group is not group:
                raise ValueError(
                    "the transport must belong to the buffer's process group"
                )
            self.window = transport.alloc_window(num_bytes)
            self.buffer = transport.window_tensor(self.window, torch.int8)
            self.handle = transport.peer_handle(self.window)
        self._remote_args = self._compute_remote_args(layout)
        # One record in this device's existing symmetric allocation. Its FP8
        # payload and trailer tail are zero; the two FP32 scales are one.
        if hpc_logical_hidden:
            zero_scale_offset = self._offsets[-1] + 16384
            self.buffer[zero_scale_offset : zero_scale_offset + 8].view(
                torch.float32
            ).fill_(1.0)
        group.barrier()
        torch.cuda.synchronize()

        self.x = self._view(
            layout[1], (num_max_tokens_per_rank, hidden), torch.float8_e4m3fn
        )
        self.x_sf = self._view(
            layout[2], (num_max_tokens_per_rank, hidden // 128), torch.float32
        )
        self.topk_idx = self._view(
            layout[3], (num_max_tokens_per_rank, num_topk), torch.int64
        )
        self.topk_weights = self._view(
            layout[4], (num_max_tokens_per_rank, num_topk), torch.float32
        )

    def _compute_remote_args(self, layout) -> Tuple[Any, ...]:
        """Kernel arguments that place every peer's input and combine blocks and
        describe the mirror ranks: a peer on this node is its own buffer, a peer
        on another node is reached through its mirror's inbox / outbox."""
        ranks, rank, nodes = self.group.size(), self.group.rank(), self.num_nodes
        local = ranks // nodes
        my_node = rank // local
        bases = [int(p) for p in self.handle.buffer_ptrs]
        base = bases[rank]
        input_off, combine_off = layout[1], layout[11]
        remote_base, per_node, inbox = layout[12], layout[13], layout[15]
        input_ptrs, combine_ptrs = [], []
        for r in range(ranks):
            node = r // local
            if node == my_node:
                if bases[r] == 0:
                    raise ValueError(
                        f"rank {r} on this node is not load/store reachable"
                    )
                input_ptrs.append(bases[r] + input_off)
                combine_ptrs.append(bases[r] + combine_off)
            else:
                j = node if node < my_node else node - 1
                mirror = r % local + my_node * local
                region = bases[mirror] + remote_base + j * per_node
                input_ptrs.append(region)
                combine_ptrs.append(region + 2 * inbox)
        link_ranks, link_nodes, link_lsa = [], [], []
        for j in range(nodes - 1):
            node = j if j < my_node else j + 1
            peer = rank % local + node * local
            link_ranks.append(peer)
            link_nodes.append(my_node if my_node < node else my_node - 1)
            link_lsa.append(bases[peer] - base if bases[peer] else 0)
        transport = self.transport
        needs_gin = any(offset == 0 for offset in link_lsa)
        dev_comm = (
            transport.dev_comm_pointer if (transport is not None and needs_gin) else 0
        )
        window = (
            transport.window_handle(self.window)
            if (transport is not None and needs_gin)
            else 0
        )
        if needs_gin and (dev_comm == 0 or window == 0):
            raise ValueError(
                "a mirror rank on another host needs a transport created with GIN contexts"
            )
        return (
            input_ptrs,
            combine_ptrs,
            link_ranks,
            link_nodes,
            link_lsa,
            dev_comm,
            window,
            base,
            0,
        )

    def _view(self, byte_offset: int, shape: Tuple[int, ...], dtype: torch.dtype):
        """Typed view of ``shape`` into the symmetric buffer starting at ``byte_offset``."""
        itemsize = torch.empty((), dtype=dtype).element_size()
        numel = 1
        for s in shape:
            numel *= s
        flat = self.buffer[byte_offset : byte_offset + numel * itemsize]
        return flat.view(dtype).view(*shape)

    def stage(
        self,
        x_fp8: torch.Tensor,
        x_sf: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> None:
        """Copy this rank's tokens and routing into the symmetric buffer.

        Parameters
        ----------
        x_fp8 : torch.Tensor
            E4M3 activations with shape ``[tokens, hidden]``.
        x_sf : torch.Tensor
            FP32 activation scales with shape ``[tokens, hidden // 128]``.
        topk_idx : torch.Tensor
            INT64 global expert indices with shape ``[tokens, num_topk]``.
            Use distinct expert IDs in ``[0, num_experts)`` per token;
            -1 masks a route.
        topk_weights : torch.Tensor
            FP32 routing weights with shape ``[tokens, num_topk]``.

        All tensors must be on the buffer's CUDA device. The token count must
        be positive and fit the allocated capacity. Every rank must stage the
        same token count; pad short ranks with rows routed to -1.
        """
        m = x_fp8.shape[0]
        for tensor, shape, dtype in (
            (x_fp8, (m, self.hidden), torch.float8_e4m3fn),
            (x_sf, (m, self.hidden // 128), torch.float32),
            (topk_idx, (m, self.num_topk), torch.int64),
            (topk_weights, (m, self.num_topk), torch.float32),
        ):
            if (
                tuple(tensor.shape) != shape
                or tensor.dtype != dtype
                or tensor.device != self.buffer.device
            ):
                raise ValueError(
                    f"staged input must have shape {shape}, dtype {dtype}, device {self.buffer.device}"
                )
        if not 0 < m <= self.num_max_tokens_per_rank:
            raise ValueError("staged token count exceeds buffer capacity")
        self.x[:m].copy_(x_fp8)
        self.x_sf[:m].copy_(x_sf)
        self.topk_idx[:m].copy_(topk_idx)
        self.topk_weights[:m].copy_(topk_weights)
        self.num_staged_tokens = m

    def commit_staged(self, num_tokens: int) -> None:
        """Mark rows written directly into the staging views as this call's input.

        Use instead of :meth:`stage` when a producer (for example a fused
        quantize-and-route kernel) already wrote the first ``num_tokens`` rows of
        ``x``, ``x_sf``, ``topk_idx`` and ``topk_weights`` on the current stream.

        Parameters
        ----------
        num_tokens : int
            Number of staged rows; positive, at most the buffer capacity, and
            equal on every rank (pad short ranks with rows routed to -1).
        """
        if self.buffer is None:
            raise ValueError("symmetric buffer has been destroyed")
        if not 0 < num_tokens <= self.num_max_tokens_per_rank:
            raise ValueError("staged token count exceeds buffer capacity")
        self.num_staged_tokens = int(num_tokens)

    def prewarm(
        self, kernel_family: str = "auto", family_threshold: Optional[int] = None
    ) -> int:
        """Build every NVFP4 module :func:`nvfp4_mega_moe` can select up to capacity.

        Collective over the buffer's group, before CUDA graph capture: ranks
        compile disjoint shards (the JIT cache is file-locked), synchronize, then
        load every module, so the first call at any token count does not compile.

        Parameters
        ----------
        kernel_family : str
            ``"auto"``, ``"fused"`` or ``"split"``, as passed to
            :func:`nvfp4_mega_moe`.
        family_threshold : int, optional
            Auto-selection threshold; defaults to ``FAMILY_THRESHOLD``.

        Returns
        -------
        int
            Number of distinct modules built.
        """
        if kernel_family not in ("auto", "fused", "split"):
            raise ValueError(
                f"kernel_family must be 'auto', 'fused' or 'split', got {kernel_family!r}"
            )
        threshold = FAMILY_THRESHOLD if family_threshold is None else family_threshold
        geometry = (
            self.num_sms,
            self.group.size(),
            self.num_experts,
            self.num_topk,
            self.hidden,
            self.intermediate_hidden,
            self.num_max_tokens_per_rank,
        )
        jobs: Dict[Tuple[Any, Tuple[Any, ...]], int] = {}
        for m in range(1, self.num_max_tokens_per_rank + 1):
            fused = kernel_family == "fused" or (
                kernel_family == "auto" and m <= threshold
            )
            factory: Callable[..., Any]
            plan: Union[FusedPlan, SplitPlan]
            if fused:
                factory = gen_megamoe_sm90_nvfp4_module
                plan = select_fused_plan(*geometry, m)
            else:
                factory = gen_megamoe_sm90_nvfp4_split_module
                plan = select_split_plan(*geometry, m)
            jobs.setdefault((factory, _jit_args(factory, plan, self)), m)
        keys = sorted(jobs, key=jobs.__getitem__)
        rank, ranks = self.group.rank(), self.group.size()
        for factory, args in keys[rank::ranks]:
            _get_jit_module(factory, *args)
        torch.distributed.barrier(group=self.group)
        for factory, args in keys:
            _get_jit_module(factory, *args)
        torch.distributed.barrier(group=self.group)
        return len(keys)

    def destroy(self) -> None:
        """Release this rank's views and symmetric-memory handle."""
        self.handle = None
        self.buffer = None
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None


def nvfp4_mega_moe(
    y: torch.Tensor,
    l1_weights: torch.Tensor,
    l2_weights: torch.Tensor,
    symm_buffer: MegaMoESymmBuffer,
    num_tokens: Optional[int] = None,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    l1_global_scales: Optional[torch.Tensor] = None,
    l2_global_scales: Optional[torch.Tensor] = None,
    force_push_dispatch: Optional[bool] = None,
    force_no_clean_barrier: Optional[bool] = None,
    kernel_family: str = "auto",
    family_threshold: int = 256,
) -> torch.Tensor:
    """Run NVFP4 MegaMoE using the fused or split family.

    Parameters
    ----------
    y : torch.Tensor
        Contiguous BF16 output with shape ``[at least num_tokens, hidden]``.
        The kernel writes the first ``num_tokens`` rows in place.
    l1_weights, l2_weights : torch.Tensor
        Packed NVFP4 weights from :func:`transform_nvfp4_weights_for_mega_moe`.
    symm_buffer : MegaMoESymmBuffer
        Buffer populated by :meth:`MegaMoESymmBuffer.stage` on every rank.
    num_tokens : int, optional
        Tokens on this rank. Defaults to ``y.shape[0]``. Must be equal on every
        rank: the kernel family, tile and dispatch mode are selected from it, and
        all ranks must launch the same kernel. Pad short ranks with rows routed
        to -1.
    cumulative_local_expert_recv_stats : torch.Tensor, optional
        INT32 vector with one entry per local expert. Receive counts are
        accumulated in place; initialize the vector before first use.
    l1_global_scales, l2_global_scales : torch.Tensor, optional
        FP32 vectors with one multiplier per local expert. Omitted scales use 1.
    force_push_dispatch, force_no_clean_barrier : bool, optional
        Override the fused counter-dispatch policy. None uses the default
        policy. Counter dispatch is limited to the validated small-M plans
        (``num_tokens <= 64`` and ``BLOCK_M <= 24``); outside them the
        overrides are ignored and the barrier path is used. These overrides
        do not apply to the split family.
    kernel_family : str
        ``"auto"``, ``"fused"`` or ``"split"``. Auto selects fused through
        ``family_threshold`` tokens per rank, then split.
    family_threshold : int
        Token threshold used by auto selection. Defaults to 256.

    Returns
    -------
    torch.Tensor
        The output tensor ``y``.

    Notes
    -----
    All tensors must be contiguous and on the buffer's CUDA device. NVFP4
    supports four or eight ranks, which must call matching families in matching order.
    """
    b = symm_buffer
    if b.num_nodes != 1:
        raise ValueError("NVFP4 MegaMoE supports a single node")
    m = int(num_tokens if num_tokens is not None else y.shape[0])
    _validate_call(
        y,
        l1_weights,
        l2_weights,
        b,
        m,
        "nvfp4",
        cumulative_local_expert_recv_stats,
        l1_global_scales,
        l2_global_scales,
    )
    if b.group.size() not in (4, 8):
        raise ValueError("NVFP4 MegaMoE requires 4 or 8 ranks")

    if kernel_family == "auto":
        kernel_family = "fused" if m <= family_threshold else "split"
    if kernel_family not in ("fused", "split"):
        raise ValueError(
            f"kernel_family must be 'auto', 'fused' or 'split', got {kernel_family!r}"
        )
    if kernel_family == "split":
        return _run_split(
            y,
            l1_weights,
            l2_weights,
            b,
            m,
            cumulative_local_expert_recv_stats,
            l1_global_scales,
            l2_global_scales,
        )

    plan = select_fused_plan(
        b.num_sms,
        b.group.size(),
        b.num_experts,
        b.num_topk,
        b.hidden,
        b.intermediate_hidden,
        b.num_max_tokens_per_rank,
        m,
        force_push_dispatch=force_push_dispatch,
        force_no_clean_barrier=force_no_clean_barrier,
    )
    return _run_kernel(
        gen_megamoe_sm90_nvfp4_module,
        "megamoe_sm90_nvfp4_fused",
        plan,
        y,
        l1_weights,
        l2_weights,
        b,
        m,
        cumulative_local_expert_recv_stats,
        l1_global_scales,
        l2_global_scales,
    )


def _mxfp4_weight_tile_bytes(w1, w2):
    """Identify matching canonical MXFP4, compact MXFP4, predecoded FP8 or FP8-block weight records."""
    if (
        w1.ndim != 3
        or w2.ndim != 3
        or w1.shape[-1] != w2.shape[-1]
        or w1.shape[-1] not in (MXFP4_TILE_BYTES, 8448, 16384, FP8_BLOCK_TILE_BYTES)
    ):
        raise ValueError(
            "MXFP4/FP8 weights must use matching 3-D records of 8704, 8448, 16384 or 16512 bytes"
        )
    return w1.shape[-1]


def _validate_call(
    y, w1, w2, b, m, weight_format, stats, gs1, gs2, *, hpc_tp_partials=False
):
    """Check ``y``, the expert weights and the optional per-expert tensors against the buffer geometry; raise ``ValueError`` on a mismatch."""
    if b.buffer is None:
        raise ValueError("symmetric buffer has been destroyed")
    if not 0 < m <= b.num_max_tokens_per_rank or m > getattr(b, "num_staged_tokens", 0):
        raise ValueError("num_tokens must fit the staged input and buffer capacity")
    epr = b.num_experts // b.group.size()
    if weight_format == "nvfp4":
        shapes = (
            (epr, b.intermediate_hidden * 2, b.hidden // 128 * 80),
            (epr, b.hidden, b.intermediate_hidden // 128 * 80),
        )
    else:
        tile_bytes = _mxfp4_weight_tile_bytes(w1, w2)
        weight_hidden = getattr(b, "hpc_logical_hidden", 0) or b.hidden
        shapes = (
            (
                epr,
                b.intermediate_hidden * 2 // 128 * (weight_hidden // 128),
                tile_bytes,
            ),
            (epr, weight_hidden // 128 * (b.intermediate_hidden // 128), tile_bytes),
        )
    if getattr(b, "hpc_tp_partials", False) and not hpc_tp_partials:
        raise ValueError("TP-partial workspace requires the TP-partial kernel")
    if hpc_tp_partials:
        if y.shape != (8, m, b.hidden) or y.dtype != torch.bfloat16:
            raise ValueError("TP-partial y must be BF16 [8, num_tokens, hidden]")
    elif (
        y.ndim != 2
        or y.shape[0] < m
        or y.shape[1] != b.hidden
        or y.dtype != torch.bfloat16
    ):
        raise ValueError("y must be BF16 [at least num_tokens, hidden]")
    for tensor, shape, dtype in (
        (w1, shapes[0], torch.uint8),
        (w2, shapes[1], torch.uint8),
    ):
        if tuple(tensor.shape) != shape or tensor.dtype != dtype:
            raise ValueError(
                f"{weight_format} weights must have shape {shape} and dtype {dtype}"
            )
    for tensor, dtype in (
        (stats, torch.int32),
        (gs1, torch.float32),
        (gs2, torch.float32),
    ):
        if tensor is not None and (tensor.shape != (epr,) or tensor.dtype != dtype):
            raise ValueError(
                f"optional expert tensor must have shape {(epr,)} and dtype {dtype}"
            )
    for tensor in (y, w1, w2, stats, gs1, gs2):
        if tensor is not None and (
            tensor.device != b.buffer.device or not tensor.is_contiguous()
        ):
            raise ValueError(
                "all tensors must be contiguous and on the buffer's CUDA device"
            )


def _fp8_hpc_plan(b: MegaMoESymmBuffer, n: int) -> FusedPlan:
    if b.group.size() != 16 or b.num_nodes != 2:
        raise ValueError("HPC block-FP8 MegaMoE requires two nodes and EP16")
    return select_mxfp4_fused_plan(
        b.num_sms,
        b.group.size(),
        b.num_experts,
        b.num_topk,
        b.hidden,
        b.intermediate_hidden,
        b.num_max_tokens_per_rank,
        n,
        weight_tile_bytes=FP8_BLOCK_TILE_BYTES,
        num_nodes=b.num_nodes,
        force_no_swap_ab=True,
    )


def _fp8_hpc_jit_tail(
    b: MegaMoESymmBuffer,
    situ_beta: float,
    situ_linear_beta: float,
    hpc_rms_clip: float,
) -> tuple:
    return (
        False,
        b.num_nodes,
        FP8_BLOCK_TILE_BYTES,
        float(situ_beta),
        float(situ_linear_beta),
        True,
        float(hpc_rms_clip),
        b.hpc_logical_hidden,
        b.hpc_tp_partials,
        b.hpc_canonical_arithmetic,
    )


def prewarm_fp8_hpc(
    b: MegaMoESymmBuffer,
    *,
    situ_beta: float,
    situ_linear_beta: float,
    hpc_rms_clip: float = 0.0,
) -> None:
    """Load the EP16 BM64 specialization before recording CUDA Graphs."""
    factory = gen_megamoe_sm90_mxfp4_module
    plan = _fp8_hpc_plan(b, 1)
    args = _fp8_hpc_jit_tail(b, situ_beta, situ_linear_beta, hpc_rms_clip)
    _get_jit_module(factory, *_jit_args(factory, plan, b), *args)


def mxfp4_mega_moe(
    y: torch.Tensor,
    l1_weights: torch.Tensor,
    l2_weights: torch.Tensor,
    symm_buffer: MegaMoESymmBuffer,
    num_tokens: Optional[int] = None,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    l1_global_scales: Optional[torch.Tensor] = None,
    l2_global_scales: Optional[torch.Tensor] = None,
    expert_slots: Optional[MegaMoEExpertSlots] = None,
    force_push_dispatch: Optional[bool] = None,
    force_no_clean_barrier: Optional[bool] = None,
    *,
    situ_beta: float = 0.0,
    situ_linear_beta: float = 0.0,
    hpc_blockwise: bool = False,
    hpc_rms_clip: float = 0.0,
) -> torch.Tensor:
    """Run fused MXFP4 MegaMoE with chunk-major weights and FP8 activations.

    Parameters
    ----------
    y : torch.Tensor
        Contiguous BF16 output with shape ``[at least num_tokens, hidden]``.
        The kernel writes the first ``num_tokens`` rows in place. A symmetric
        buffer created with ``hpc_tp_partials=True`` instead requires exact shape
        ``[8, num_tokens, hidden]``. Column p contains the merged DP contribution
        of expert ranks p and p+8 for this source rank's input rows.
    l1_weights, l2_weights : torch.Tensor
        Weights from :func:`transform_mxfp4_weights_for_mega_moe`. Both tensors
        must use the same canonical MXFP4, compact MXFP4 or predecoded FP8 storage.
        Nonzero groups require raw E8M0 scale bytes in [122, 133]; see
        :mod:`flashinfer.megamoe.weights` for scale preparation and storage layouts.
        All formats require hidden >= 2 * intermediate and intermediate <= 8192.
        Compact/FP8 storage additionally requires H20, EP8 or EP16, a supported
        token-count plan and sufficient shared memory. Hidden above 4096 must
        be divisible by 512. Compact storage with buffer capacity <= 2 requires
        hidden divisible by 2048.
    symm_buffer : MegaMoESymmBuffer
        Buffer populated by :meth:`MegaMoESymmBuffer.stage` on every rank.
    num_tokens : int, optional
        Tokens on this rank. Defaults to ``y.shape[0]``. Must be equal on every
        rank: the kernel family, tile and dispatch mode are selected from it, and
        all ranks must launch the same kernel. Pad short ranks with rows routed
        to -1.
    cumulative_local_expert_recv_stats : torch.Tensor, optional
        INT32 vector with one entry per local expert. Receive counts are
        accumulated in place; initialize the vector before first use.
    l1_global_scales, l2_global_scales : torch.Tensor, optional
        FP32 vectors with one multiplier per local expert. Omitted scales use 1,
        or the slots' arena scales when ``expert_slots`` is given.
    expert_slots : MegaMoEExpertSlots, optional
        Redundant expert slots of this buffer. The kernel then copies the slots
        listed in the slots' workspace (:meth:`MegaMoEExpertSlots.set_replica_plan`)
        from their resident ranks while it computes, and the weights and global
        scales must be the slots' arena views. The routing staged in the buffer
        must already be physical (:meth:`MegaMoEExpertSlots.remap`).
        Only single-node canonical MXFP4 storage supports expert slots.
    situ_beta, situ_linear_beta : float, optional
        Experimental SiTU for native block-FP8 with BF16 FC1 and activation
        rounding. Zero beta selects the original SwiGLU; zero linear beta
        leaves the up branch untransformed. In SiTU mode the SwiGLU clamp
        does not apply, and the native kernel retains pre-FC2 route weighting
        and its existing activation quantizer.
    hpc_blockwise : bool, optional
        Use the HPC block-FP8 epilogue contract. FC2 activation quantization
        uses continuous FP32 scales and reduction weights the BF16 FC2 outputs.
        With a buffer constructed using ``hpc_logical_hidden``, pack weights at
        that logical width. Inputs and outputs still use the physical width.
    hpc_rms_clip : float, optional
        Positive threshold clips the entire BF16 SiTU intermediate row before
        FC2 activation quantization. Require RMSClip workspace on the buffer.

    Returns
    -------
    torch.Tensor
        The output tensor ``y``.

    Notes
    -----
    All tensors must be contiguous and on the buffer's CUDA device. The rank
    count must be a power of two from 1 to 32. Every rank must invoke the kernel
    in matching order; MXFP4 always uses the fused family.
    """
    b = symm_buffer
    m = int(num_tokens if num_tokens is not None else y.shape[-2])
    weight_tile_bytes = _mxfp4_weight_tile_bytes(l1_weights, l2_weights)
    if not hpc_blockwise and getattr(b, "hpc_logical_hidden", 0) != 0:
        raise ValueError("logical-H weights require HPC block-FP8 mode")
    if not hpc_blockwise and getattr(b, "hpc_canonical_arithmetic", False):
        raise ValueError("HPC canonical arithmetic requires HPC block-FP8 mode")
    situ_beta, situ_linear_beta = float(situ_beta), float(situ_linear_beta)
    if hpc_blockwise and (weight_tile_bytes != FP8_BLOCK_TILE_BYTES or not situ_beta):
        raise ValueError("HPC blockwise mode requires native FP8 weights and SiTU")
    hpc_rms_clip = float(hpc_rms_clip)
    if not 0.0 <= hpc_rms_clip <= 1e6:
        raise ValueError("HPC RMSClip must be within [0, 1e6]")
    if hpc_rms_clip and (not hpc_blockwise or not b.hpc_rms_clip_workspace):
        raise ValueError(
            "positive HPC RMSClip requires HPC blockwise mode and RMSClip workspace"
        )
    if situ_beta != 0.0 or situ_linear_beta != 0.0:
        if weight_tile_bytes != FP8_BLOCK_TILE_BYTES:
            raise ValueError(
                "experimental SiTU requires native FP8 block-scale weights"
            )
        if not 1e-6 <= situ_beta <= 1e6 or not 0.0 <= situ_linear_beta <= 1e6:
            raise ValueError(
                "SiTU requires 1e-6 <= beta <= 1e6 and 0 <= linear beta <= 1e6"
            )
    if expert_slots is not None:
        if weight_tile_bytes not in (MXFP4_TILE_BYTES, FP8_BLOCK_TILE_BYTES):
            raise ValueError(
                "expert slots require canonical MXFP4 or FP8-block storage"
            )
        # The slots' arena carries the resident scales; an omitted argument
        # must not silently run the kernel without them.
        if l1_global_scales is None:
            l1_global_scales = expert_slots.l1_global_scales
        if l2_global_scales is None:
            l2_global_scales = expert_slots.l2_global_scales
    _validate_call(
        y,
        l1_weights,
        l2_weights,
        b,
        m,
        "mxfp4",
        cumulative_local_expert_recv_stats,
        l1_global_scales,
        l2_global_scales,
        hpc_tp_partials=hpc_blockwise and b.hpc_tp_partials,
    )
    if hpc_blockwise:
        if expert_slots is not None or force_push_dispatch or force_no_clean_barrier:
            raise ValueError(
                "HPC block-FP8 requires static expert placement and pull dispatch"
            )
        plan = _fp8_hpc_plan(b, m)
        extra_jit_args = _fp8_hpc_jit_tail(b, situ_beta, situ_linear_beta, hpc_rms_clip)
    else:
        plan = select_mxfp4_fused_plan(
            b.num_sms,
            b.group.size(),
            b.num_experts,
            b.num_topk,
            b.hidden,
            b.intermediate_hidden,
            b.num_max_tokens_per_rank,
            m,
            num_logical_experts=None
            if expert_slots is None
            else expert_slots.num_experts,
            weight_tile_bytes=weight_tile_bytes,
            num_nodes=b.num_nodes,
            force_push_dispatch=force_push_dispatch,
            force_no_clean_barrier=force_no_clean_barrier,
        )
        extra_jit_args = (
            expert_slots is not None,
            b.num_nodes,
            weight_tile_bytes,
        )
        if situ_beta or situ_linear_beta:
            extra_jit_args += (situ_beta, situ_linear_beta)
    entry = "megamoe_sm90_mxfp4_fused"
    # Region pointers and mirror links precede the in-kernel copy operands.
    extra_kernel_args: Tuple[Any, ...] = b._remote_args
    if expert_slots is not None:
        expert_slots._check_kernel_operands(
            b, l1_weights, l2_weights, l1_global_scales, l2_global_scales
        )
        entry = "megamoe_sm90_mxfp4_fused_in_kernel_copy"
        extra_kernel_args = extra_kernel_args + tuple(
            expert_slots._in_kernel_copy_args()
        )
    return _run_kernel(
        gen_megamoe_sm90_mxfp4_module,
        entry,
        plan,
        y,
        l1_weights,
        l2_weights,
        b,
        m,
        cumulative_local_expert_recv_stats,
        l1_global_scales,
        l2_global_scales,
        extra_jit_args=extra_jit_args,
        extra_kernel_args=extra_kernel_args,
    )


# ---------------------------------------------------------------------------
# Split (BN128) family -- selected above the fused threshold
# ---------------------------------------------------------------------------

#: Default token threshold for selecting NVFP4 split instead of fused.
FAMILY_THRESHOLD = 256


@dataclasses.dataclass(frozen=True)
class SplitPlan:
    """Compile-time configuration of the NVFP4 split kernel: L1/L2 pipeline depth and shared memory, wave width, pool sizes and dispatch policies."""

    l1_num_stages: int
    l1_smem_size: int
    l2_num_stages: int
    l2_smem_size: int
    num_experts_per_wave: int
    num_max_pool_tokens: int
    dispatch_dequant: bool
    l2_arrival_counter: bool
    num_padded_sf_pool_tokens: int


@functools.cache
def select_split_plan(
    num_sms,
    num_ranks,
    num_experts,
    num_topk,
    hidden,
    intermediate_hidden,
    num_max_tokens_per_rank,
    num_tokens,
) -> SplitPlan:
    """Ask the plan module for the L1/L2 pipeline configuration.

    The sizing arithmetic mirrors the kernel's shared-memory layout exactly, so
    it is evaluated by the same C++ code the kernel is built from rather than
    being re-derived here.
    """
    sf_pool = max(
        get_num_padded_sf_pool_tokens(
            get_num_max_pool_tokens(
                num_ranks, num_max_tokens_per_rank, num_topk, num_experts // num_ranks
            ),
            bm,
        )
        for bm in CANDIDATE_BLOCK_M
    )
    mod = _get_jit_module(
        gen_megamoe_sm90_nvfp4_split_plan_module,
        num_sms,
        num_ranks,
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        hidden,
        intermediate_hidden,
    )
    v = list(
        mod.megamoe_sm90_nvfp4_split_plan(
            num_sms,
            num_ranks,
            num_experts,
            num_max_tokens_per_rank,
            num_tokens,
            num_topk,
            hidden,
            intermediate_hidden,
            sf_pool,
        )
    )
    return SplitPlan(
        l1_num_stages=v[0],
        l1_smem_size=v[1],
        l2_num_stages=v[2],
        l2_smem_size=v[3],
        num_experts_per_wave=v[4],
        num_max_pool_tokens=v[5],
        dispatch_dequant=bool(v[6]),
        l2_arrival_counter=bool(v[7]),
        num_padded_sf_pool_tokens=sf_pool,
    )


def _run_split(y, l1_weights, l2_weights, b, m, stats, gs1, gs2):
    """Select the split plan for ``m`` tokens and launch the NVFP4 split kernel on buffer ``b``."""
    plan = select_split_plan(
        b.num_sms,
        b.group.size(),
        b.num_experts,
        b.num_topk,
        b.hidden,
        b.intermediate_hidden,
        b.num_max_tokens_per_rank,
        m,
    )
    return _run_kernel(
        gen_megamoe_sm90_nvfp4_split_module,
        "megamoe_sm90_nvfp4_split",
        plan,
        y,
        l1_weights,
        l2_weights,
        b,
        m,
        stats,
        gs1,
        gs2,
    )
