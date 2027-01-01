"""Execution resources for the split SM120 MegaMoE kernels."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch

# p2p_split: join the cross-NUMA forwarder after the K2 finalizer instead of
# before it (MEGA_SPLIT_LATE_FORWARDER_JOIN=0 restores the old order).
_LATE_FORWARDER_JOIN = True


def _check_cuda(result: tuple[Any, ...], operation: str) -> tuple[Any, ...]:
    error = result[0]
    if int(error) != 0:
        raise RuntimeError(f"{operation} failed with CUDA error {error!r}")
    return result[1:]


def query_sm_resource_info(
    device: Optional[int] = None,
) -> tuple[int, int, int]:
    """Return SM count, minimum partition, and co-schedule alignment."""

    from cuda.core import Device

    torch.cuda.init()
    if device is None:
        device = torch.cuda.current_device()
    sm_resource = Device(device).resources.sm
    return (
        int(sm_resource.sm_count),
        max(1, int(sm_resource.min_partition_size)),
        max(1, int(sm_resource.coscheduled_alignment)),
    )


def query_green_context_sm_counts(
    *,
    k1_sm_count: int,
    device: Optional[int] = None,
) -> tuple[int, int]:
    """Return the actual CUDA-aligned K1/K2 partition sizes."""
    from cuda.bindings import driver as cuda

    torch.cuda.init()
    if device is None:
        device = torch.cuda.current_device()
    _check_cuda(cuda.cuInit(0), "cuInit")
    (cuda_device,) = _check_cuda(cuda.cuDeviceGet(device), "cuDeviceGet")
    (sm_resource,) = _check_cuda(
        cuda.cuDeviceGetDevResource(
            cuda_device,
            cuda.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM,
        ),
        "cuDeviceGetDevResource",
    )
    total_sms = int(sm_resource.sm.smCount)
    min_partition = max(1, int(sm_resource.sm.minSmPartitionSize))
    if not min_partition <= k1_sm_count <= total_sms - min_partition:
        raise ValueError(
            f"invalid K1 SM count {k1_sm_count} for {total_sms} SMs"
        )
    groups, num_groups, remainder = _check_cuda(
        cuda.cuDevSmResourceSplitByCount(1, sm_resource, 0, k1_sm_count),
        "cuDevSmResourceSplitByCount",
    )
    if int(num_groups) != 1 or len(groups) != 1:
        raise RuntimeError("CUDA did not produce one K1 SM partition.")
    counts = (int(groups[0].sm.smCount), int(remainder.sm.smCount))
    if min(counts) <= 0:
        raise RuntimeError(f"CUDA produced an empty SM partition: {counts}.")
    return counts


@dataclass
class NativeGreenContextResources:
    """Four disjoint Green Contexts for K1, TX, RX, and K2.

    CUDA does not support recursively splitting an already partitioned SM
    resource.  The general resource API is therefore used once to create all
    four groups.  TX and RX use separate communication partitions: a sender
    waiting for an ACK can therefore never prevent the matching receiver CTA
    from becoming resident (and vice versa).
    """

    k1_sm_count: int
    k2_sm_count: int
    comm_sm_count: int
    comm_tx_sm_count: int
    comm_rx_sm_count: int
    comm_streams: tuple[torch.cuda.ExternalStream, ...]
    green_contexts: tuple[Any, ...]
    execution_contexts: tuple[Any, ...]
    _raw_comm_streams: tuple[Any, ...]
    _core_resources: tuple[Any, ...]
    _driver_resources: tuple[Any, ...]
    _closed: bool = False

    @classmethod
    def create(
        cls,
        *,
        k1_sm_count: int,
        k2_sm_count: int,
        comm_tx_sm_count: int,
        comm_rx_sm_count: int,
        num_comm_streams: int = 4,
        device: Optional[int] = None,
    ) -> "NativeGreenContextResources":
        from .driver_caps import driver_cuda_version, hybrid_sm_split_available

        if not hybrid_sm_split_available():
            version = driver_cuda_version()
            raise RuntimeError(
                "the GIN-ring hybrid (nvshmem_hybrid) needs four Green "
                "Contexts from the CUDA 13.1 structured SM split "
                "(cuDevSmResourceSplit); this driver reports CUDA "
                f"{version // 1000}.{version % 1000 // 10}. Use p2p_split "
                "(the cross-NUMA default without --comm_backend) or a driver "
                ">= 13.1."
            )
        from cuda.bindings import driver as cuda
        from cuda.core import Device, SMResourceOptions

        torch.cuda.init()
        if device is None:
            device = torch.cuda.current_device()
        if num_comm_streams <= 0:
            raise ValueError("num_comm_streams must be positive")

        _check_cuda(cuda.cuInit(0), "cuInit")
        (cuda_device,) = _check_cuda(
            cuda.cuDeviceGet(device), "cuDeviceGet"
        )
        sm_resource = Device(device).resources.sm
        total_sms = int(sm_resource.sm_count)
        min_partition = max(1, int(sm_resource.min_partition_size))
        alignment = max(1, int(sm_resource.coscheduled_alignment))
        requested_counts = (
            k1_sm_count,
            comm_tx_sm_count,
            comm_rx_sm_count,
            k2_sm_count,
        )
        if sum(requested_counts) != total_sms:
            raise ValueError(
                f"K1/TX/RX/K2 counts {requested_counts} must sum to "
                f"the device SM count {total_sms}."
            )
        if min(requested_counts) < min_partition:
            raise ValueError(
                f"each Green Context needs at least {min_partition} SMs; "
                f"got {requested_counts}."
            )
        if any(count % alignment for count in requested_counts[:-1]):
            raise ValueError(
                f"K1/TX/RX counts must be multiples of {alignment}; "
                f"got {requested_counts[:-1]}."
            )

        # The driver accepts the heterogeneous split in K1, TX, RX, K2 order.
        # A catch-all K2 group avoids imposing an invalid 38-SM co-schedule
        # constraint on Blackwell while still consuming the full remainder.
        options = SMResourceOptions(
            count=[k1_sm_count, comm_tx_sm_count, comm_rx_sm_count, None],
            coscheduled_sm_count=[alignment, alignment, alignment, 2],
            backfill=True,
        )
        groups, remainder = sm_resource.split(options)
        if int(remainder.sm_count) != 0 or len(groups) != 4:
            raise RuntimeError(
                "CUDA did not produce the requested K1/TX/RX/K2 split."
            )
        actual_counts = tuple(int(group.sm_count) for group in groups)
        if min(actual_counts) <= 0:
            raise RuntimeError(
                f"CUDA produced an empty SM partition: {actual_counts}."
            )
        if actual_counts != requested_counts:
            raise RuntimeError(
                f"CUDA produced {actual_counts}, requested {requested_counts}."
            )

        driver_resources = tuple(
            cuda.CUdevResource(group.handle) for group in groups
        )
        contexts = []
        execution_contexts = []
        raw_streams = []
        try:
            for label, resource in zip(
                ("K1", "COMM_TX", "COMM_RX", "K2"), driver_resources
            ):
                (descriptor,) = _check_cuda(
                    cuda.cuDevResourceGenerateDesc([resource], 1),
                    f"cuDevResourceGenerateDesc({label})",
                )
                (green_context,) = _check_cuda(
                    cuda.cuGreenCtxCreate(
                        descriptor,
                        cuda_device,
                        cuda.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM,
                    ),
                    f"cuGreenCtxCreate({label})",
                )
                contexts.append(green_context)
                (execution_context,) = _check_cuda(
                    cuda.cuCtxFromGreenCtx(green_context),
                    f"cuCtxFromGreenCtx({label})",
                )
                execution_contexts.append(execution_context)

            for index in range(num_comm_streams):
                priority = -1 if index < 2 else 0
                # Runner order is dispatch-TX, dispatch-RX, combine-TX,
                # combine-RX.  Even streams use TX; odd streams use RX.
                context_index = 1 if index % 2 == 0 else 2
                (raw_stream,) = _check_cuda(
                    cuda.cuGreenCtxStreamCreate(
                        contexts[context_index],
                        cuda.CUstream_flags.CU_STREAM_NON_BLOCKING,
                        priority,
                    ),
                    f"cuGreenCtxStreamCreate(COMM:{index})",
                )
                raw_streams.append(raw_stream)
        except Exception:
            for raw_stream in reversed(raw_streams):
                cuda.cuStreamDestroy(raw_stream)
            for context in reversed(contexts):
                cuda.cuGreenCtxDestroy(context)
            raise

        external_streams = tuple(
            torch.cuda.ExternalStream(int(raw_stream), device=device)
            for raw_stream in raw_streams
        )
        return cls(
            k1_sm_count=actual_counts[0],
            comm_sm_count=actual_counts[1] + actual_counts[2],
            comm_tx_sm_count=actual_counts[1],
            comm_rx_sm_count=actual_counts[2],
            k2_sm_count=actual_counts[3],
            comm_streams=external_streams,
            green_contexts=tuple(contexts),
            execution_contexts=tuple(execution_contexts),
            _raw_comm_streams=tuple(raw_streams),
            _core_resources=tuple(groups),
            _driver_resources=driver_resources,
        )

    def close(self) -> None:
        if self._closed:
            return
        from cuda.bindings import driver as cuda

        for stream in self.comm_streams:
            stream.synchronize()
        for index, raw_stream in reversed(
            list(enumerate(self._raw_comm_streams))
        ):
            _check_cuda(
                cuda.cuStreamDestroy(raw_stream),
                f"cuStreamDestroy(COMM:{index})",
            )
        for label, context in reversed(
            list(
                zip(
                    ("K1", "COMM_TX", "COMM_RX", "K2"),
                    self.green_contexts,
                )
            )
        ):
            _check_cuda(
                cuda.cuGreenCtxDestroy(context),
                f"cuGreenCtxDestroy({label})",
            )
        self._closed = True


def pdl_toggle(env_name: str, default: bool) -> bool:
    """Parse a boolean PDL env override (auto/empty -> default, 0/false/off -> False, 1/true/on -> True)."""
    raw = os.environ.get(env_name, "").strip().lower()
    if not raw or raw == "auto":
        return default
    if raw in ("0", "false", "off"):
        return False
    if raw in ("1", "true", "on"):
        return True
    raise ValueError(f"{env_name}={raw!r}: expected auto, 0/1, false/true, or off/on")


def has_pdl_graph_api() -> bool:
    from cuda.bindings import driver as cuda

    return (
        hasattr(cuda, "CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC")
        and hasattr(cuda.CUgraphDependencyType, "CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC")
    )


def upgrade_graph_edges_to_pdl(
    graph: Any,
    nodes: Any,
    node_funcs: dict[int, int],
    src_funcs: set[int],
    dst_funcs: Optional[set[int]],
    tag: str,
    upgraded_pairs: Optional[set[tuple[int, int]]] = None,
) -> int:
    """Upgrade direct KernelNode -> KernelNode graph edges matching src_funcs -> dst_funcs to PDL."""
    if not src_funcs or not has_pdl_graph_api():
        return 0
    from cuda.bindings import driver as cuda

    if upgraded_pairs is None:
        upgraded_pairs = set()
    edge = cuda.CUgraphEdgeData()
    edge.type = cuda.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
    edge.from_port = cuda.CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC
    edge.to_port = 0
    upgraded = 0
    for dst_node in nodes:
        df = node_funcs.get(int(dst_node))
        if df is None:
            continue
        if dst_funcs is not None and df not in dst_funcs:
            continue
        _, _, dn = _check_cuda(
            cuda.cuGraphNodeGetDependencies(dst_node, 0),
            f"pdl dep count ({tag})",
        )
        if dn == 0:
            continue
        parents, _, _ = _check_cuda(
            cuda.cuGraphNodeGetDependencies(dst_node, dn),
            f"pdl deps ({tag})",
        )
        for parent in parents:
            pf = node_funcs.get(int(parent))
            if pf is None or pf not in src_funcs:
                continue
            pair = (int(parent), int(dst_node))
            if pair in upgraded_pairs:
                continue
            _check_cuda(
                cuda.cuGraphRemoveDependencies(graph, [parent], [dst_node], None, 1),
                f"pdl remove ({tag})",
            )
            _check_cuda(
                cuda.cuGraphAddDependencies(graph, [parent], [dst_node], [edge], 1),
                f"pdl add ({tag})",
            )
            upgraded_pairs.add(pair)
            upgraded += 1
    return upgraded


@dataclass
class NativeGreenContextGraph:
    """A native CUDA Graph with K1/K2 nodes bound to disjoint contexts."""

    root_stream: torch.cuda.Stream
    k1_sm_count: int
    k2_sm_count: int
    _graph: Any
    _graph_exec: Any
    _green_contexts: tuple[Any, Any]
    _owns_green_contexts: bool
    _launch_ready: torch.cuda.Event
    _launch_done: torch.cuda.Event
    _compiled_kernels: tuple[Any, ...]
    _post_graph_k3: Optional[Callable[[], None]]
    _binding_receipts: tuple[dict, ...] = ()
    _closed: bool = False
    # p2p_split cross-NUMA transport (transport.xnuma.XnumaTransport) or None.
    _xnuma: Optional[Any] = None
    _xnuma_t0_pf: Optional[tuple[int, int]] = None
    _xnuma_fused_k3_out_addr: int = 0
    _overlap_sender: bool = False

    @staticmethod
    def _library_kernels(compiled_kernels: tuple[Any, ...]) -> dict[int, Any]:
        """Map captured CUfunctions to context-independent CUkernels.

        Keep the compiled owners on the graph: a CUkernel is valid only while
        its CUlibrary remains loaded. CUDA-dialect executors alone do not
        retain/expose all of this information through kernel_functions.
        """
        from cuda.bindings import driver as cuda

        kernels = {}
        libraries = set()
        for compiled in compiled_kernels:
            library = cuda.CUlibrary(int(compiled.library))
            if int(library) in libraries:
                continue
            libraries.add(int(library))
            (count,) = _check_cuda(
                cuda.cuLibraryGetKernelCount(library), "cuLibraryGetKernelCount"
            )
            (handles,) = _check_cuda(
                cuda.cuLibraryEnumerateKernels(count, library),
                "cuLibraryEnumerateKernels",
            )
            for kernel in handles:
                (function,) = _check_cuda(
                    cuda.cuKernelGetFunction(kernel), "cuKernelGetFunction"
                )
                kernels[int(function)] = kernel
        return kernels

    @staticmethod
    def _bind_kernel(params, function, kernel, context, device) -> None:
        from cuda.bindings import driver as cuda

        # The original function's launch attributes are not graph parameters.
        # Preserve them when selecting a CUkernel in another context.
        for name in (
            "CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES",
            "CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT",
        ):
            attribute = getattr(cuda.CUfunction_attribute, name)
            (value,) = _check_cuda(
                cuda.cuFuncGetAttribute(attribute, function), "cuFuncGetAttribute"
            )
            _check_cuda(
                cuda.cuKernelSetAttribute(attribute, value, kernel, device),
                "cuKernelSetAttribute",
            )
        # With a non-null func, CUDA ignores ctx and uses func's context.
        params.func = cuda.CUfunction(0)
        params.kern = kernel
        params.ctx = context

    @staticmethod
    def _function_handles(executor: Any) -> set[int]:
        context = getattr(executor, "exec_context", None)
        functions = getattr(context, "kernel_functions", None)
        if not functions:
            # CUDA-dialect executors load cudaKernel_t through the generated
            # host shim and do not expose driver CUfunction objects here.
            return set()
        return {int(function) for function in functions}

    @classmethod
    def capture(
        cls,
        *,
        root_stream: torch.cuda.Stream,
        k1_stream: torch.cuda.Stream,
        k2_stream: torch.cuda.Stream,
        k1_executor: Any,
        k2_executor: Any,
        k2_drain_executor: Optional[Any],
        k3_executor: Optional[Any],
        compiled_kernels: tuple[Any, ...],
        compiled_role_owners: dict,
        launch_k1: Callable[[], None],
        launch_k2: Callable[[], None],
        launch_k2_drain: Optional[Callable[[], None]],
        launch_rank_barrier: Optional[Callable[[], None]],
        launch_k2_finalizer: Optional[Callable[[], None]],
        launch_k3: Optional[Callable[[], None]],
        launch_reset: Optional[Callable[[], None]] = None,
        streaming_k3: bool,
        k1_sm_count: int,
        k1_grid_blocks: Optional[tuple[int, ...]] = None,
        k2_grid_blocks: Optional[int] = None,
        green_resources: Optional[NativeGreenContextResources] = None,
        device: Optional[int] = None,
        xnuma: Optional[Any] = None,
        early_forwarder: bool = False,
        overlap_sender: bool = False,
        pack_fwd_sm: bool = False,
        xnuma_t0_pf: Optional[tuple[int, int]] = None,
        xnuma_fused_k3_out_addr: int = 0,
        skip_green_binding: bool = False,
    ) -> "NativeGreenContextGraph":
        """Capture on ordinary streams, then rebind K1/K2 graph nodes."""
        from cuda.bindings import driver as cuda
        from cuda.bindings import runtime as cudart

        torch.cuda.init()
        if device is None:
            device = torch.cuda.current_device()

        raw_root = cudart.cudaStream_t(root_stream.cuda_stream)
        capture_ready = torch.cuda.Event()
        k1_done = torch.cuda.Event()
        k2_done = torch.cuda.Event()
        torch.cuda.synchronize()

        _check_cuda(
            cudart.cudaStreamBeginCapture(
                raw_root,
                cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal,
            ),
            "cudaStreamBeginCapture",
        )
        overlap_sender_active = bool(
            overlap_sender
            and xnuma is not None
            and not skip_green_binding
        )
        pdl_sender_k1 = bool(
            not overlap_sender_active
            and skip_green_binding
            and launch_k2 is None
            and xnuma is not None
            and getattr(xnuma, "compiled_sender", None) is not None
            and xnuma.layout.chunks > 0
            and has_pdl_graph_api()
            and pdl_toggle("MEGAMOE_PDL_SENDER_K1", default=True)
        )
        try:
            if overlap_sender_active or pdl_sender_k1:
                xnuma.launch_bump(root_stream)
            if launch_reset is not None:
                # Reset belongs to the same replay DAG as queue publication
                # and the two worker grids. Capturing it on the root stream
                # prevents a later replay from reclaiming queue ownership
                # while an earlier Green-Context consumer is still retiring.
                with torch.cuda.stream(root_stream):
                    launch_reset()
            if pdl_sender_k1:
                xnuma.launch_sender(root_stream, t0_pf=xnuma_t0_pf)
            capture_ready.record(root_stream)
            k1_stream.wait_event(capture_ready)
            k2_stream.wait_event(capture_ready)
            launch_k1()
            sender_done = None
            split_sender_active = bool(
                overlap_sender_active
                and pack_fwd_sm
                and early_forwarder
                and getattr(xnuma, "has_split_sender", False)
            )
            if overlap_sender_active:
                if split_sender_active:
                    # Stage records + chunks on k2_stream (~50-80 us), then launch K2
                    # immediately while 1-CTA sender_pace -> forwarder runs on
                    # forward_stream on the reserved forwarder SMs.
                    xnuma.launch_sender_stage(k2_stream, t0_pf=xnuma_t0_pf)
                else:
                    # Overlap chunked cross-domain sender on K2's stream concurrently
                    # with K1 (isolated GC1 in green mode, or free SMs in seq_full_gpu).
                    xnuma.launch_sender(k2_stream, t0_pf=xnuma_t0_pf)
                    if early_forwarder:
                        sender_done = torch.cuda.Event()
                        sender_done.record(k2_stream)
            forwarder_done = None
            if pack_fwd_sm and xnuma is not None and early_forwarder:
                # Launch K2 FIRST (with k2_sms - reserve_fwd_sms CTAs) so K2 claims
                # those SMs and all N*fsplit lightweight forwarder CTAs co-reside
                # on the reserved SMs (3 CTAs/SM on SM120) without starving behind K2.
                if launch_k2 is not None:
                    launch_k2()
                if split_sender_active:
                    forwarder_done = xnuma.launch_sender_pace_and_forwarder_from(
                        capture_ready
                    )
                else:
                    forwarder_done = xnuma.launch_forwarder_from(
                        sender_done if sender_done is not None else capture_ready
                    )
            else:
                if xnuma is not None and early_forwarder:
                    # Early forwarder (p2p_split with K2 tail reclaim, see
                    # heuristic.select_xnuma_early_forwarder): forked at graph
                    # start (or after overlapped sender); the caller lists it with
                    # K2's role, so it runs on K2's Green Context beside the K2
                    # workers and returns each expert while K1 still runs.
                    forwarder_done = xnuma.launch_forwarder_from(
                        sender_done if sender_done is not None else capture_ready
                    )
                elif (
                    xnuma is not None
                    and getattr(xnuma, "compiled_forwarder", None) is not None
                ):
                    # Forked once K1 retired: K1's SMs are free and K2 is fully
                    # resident, so the polling forwarder never blocks persistent
                    # residency. K1-stream completion includes it.
                    forwarder_done = xnuma.launch_forwarder_after(k1_stream)
                if launch_k2 is not None:
                    launch_k2()
            if launch_k2_drain is not None:
                # Same G1 stream: the drain worker begins only after K1 has
                # released its SM partition.
                launch_k2_drain()
            if forwarder_done is not None and not _LATE_FORWARDER_JOIN:
                k1_stream.wait_event(forwarder_done)
            if streaming_k3 and launch_k3 is not None:
                # Per-row ready flags allow K3 to consume completed source
                # tokens without a rank-global K2 tail rendezvous.
                launch_k3()
            k1_done.record(k1_stream)
            k2_done.record(k2_stream)
            root_stream.wait_event(k1_done)
            root_stream.wait_event(k2_done)
            if launch_rank_barrier is not None:
                # Capture the EP rendezvous after both Green Context worker
                # streams have retired and before finalization/K3. Keeping it
                # in this graph avoids a host-side Green/ordinary-context
                # submission boundary.
                launch_rank_barrier()
            if launch_k2_finalizer is not None:
                # The worker kernels deliberately skip the global tail.
                # This one-CTA node reuses the original rank barrier/reset
                # after both shared-queue consumers have drained.
                launch_k2_finalizer()
            if forwarder_done is not None and _LATE_FORWARDER_JOIN:
                # p2p_split: the forwarder only reads K2 progress, the K1
                # totals snapshot and the shadow rows, none of which the
                # finalizer resets, so the finalizer's same-NUMA barrier does
                # not wait for the slowest rank's last cross-NUMA return.
                root_stream.wait_event(forwarder_done)
            # Non-streaming K3 joins after the mixed-context graph.
            # Completion below includes it, preserving caller reset ordering.
            (graph,) = _check_cuda(
                cudart.cudaStreamEndCapture(raw_root),
                "cudaStreamEndCapture",
            )
        except Exception:
            # End capture to release stream capture state when the host wrapper
            # failed after begin-capture. The original error remains primary.
            cudart.cudaStreamEndCapture(raw_root)
            raise

        k1_handles = cls._function_handles(k1_executor)
        if k2_drain_executor is not None:
            k1_handles.update(cls._function_handles(k2_drain_executor))
        if streaming_k3 and k3_executor is not None:
            k1_handles.update(cls._function_handles(k3_executor))
        k2_handles = cls._function_handles(k2_executor) if k2_executor is not None else set()
        if k1_handles and k2_handles and k1_handles & k2_handles:
            _check_cuda(cuda.cuGraphDestroy(graph), "cuGraphDestroy")
            raise RuntimeError("K1 and K2 CUfunction handle sets overlap.")

        _check_cuda(cuda.cuInit(0), "cuInit")
        (cuda_device,) = _check_cuda(cuda.cuDeviceGet(device), "cuDeviceGet")
        owns_green_contexts = green_resources is None
        if skip_green_binding:
            resources = None
            k2_sm_count = 0
            green_contexts = []
            execution_contexts = []
            owns_green_contexts = False
        elif green_resources is None:
            (sm_resource,) = _check_cuda(
                cuda.cuDeviceGetDevResource(
                    cuda_device,
                    cuda.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM,
                ),
                "cuDeviceGetDevResource",
            )
            total_sms = int(sm_resource.sm.smCount)
            min_partition = max(1, int(sm_resource.sm.minSmPartitionSize))
            if not min_partition <= k1_sm_count <= total_sms - min_partition:
                raise ValueError(
                    f"invalid K1 SM count {k1_sm_count} for {total_sms} SMs"
                )
            groups, num_groups, remainder = _check_cuda(
                cuda.cuDevSmResourceSplitByCount(
                    1, sm_resource, 0, k1_sm_count
                ),
                "cuDevSmResourceSplitByCount",
            )
            if int(num_groups) != 1 or len(groups) != 1:
                _check_cuda(cuda.cuGraphDestroy(graph), "cuGraphDestroy")
                raise RuntimeError("CUDA did not produce one K1 SM partition.")
            resources = (groups[0], remainder)
            k1_sm_count = int(resources[0].sm.smCount)
            k2_sm_count = int(resources[1].sm.smCount)
            green_contexts = []
            execution_contexts = []
        else:
            resources = None
            k1_sm_count = green_resources.k1_sm_count
            k2_sm_count = green_resources.k2_sm_count
            green_contexts = [
                green_resources.green_contexts[0],
                green_resources.green_contexts[3],
            ]
            execution_contexts = [
                green_resources.execution_contexts[0],
                green_resources.execution_contexts[3],
            ]
        if k1_grid_blocks is None:
            k1_grid_blocks = (k1_sm_count,)
        if not k1_grid_blocks or min(k1_grid_blocks) <= 0:
            raise ValueError("k1_grid_blocks must contain positive grid sizes")
        if k2_grid_blocks is None:
            k2_grid_blocks = k2_sm_count
        if not skip_green_binding and launch_k2 is not None and k2_grid_blocks <= 0:
            raise ValueError("k2_grid_blocks must be positive")
        try:
            library_kernels = cls._library_kernels(compiled_kernels)
            role_functions = {}
            for role, owners in compiled_role_owners.items():
                for function in cls._library_kernels(tuple(x for x in owners if x is not None)):
                    if function in role_functions and role_functions[function] != role:
                        raise RuntimeError("Compiled K1/K2 role identities overlap")
                    role_functions[function] = role
            binding_receipts = []
            if not skip_green_binding and green_resources is None:
                for index, resource in enumerate(resources):
                    (descriptor,) = _check_cuda(
                        cuda.cuDevResourceGenerateDesc([resource], 1),
                        f"cuDevResourceGenerateDesc(K{index + 1})",
                    )
                    (green_context,) = _check_cuda(
                        cuda.cuGreenCtxCreate(
                            descriptor,
                            cuda_device,
                            cuda.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM,
                        ),
                        f"cuGreenCtxCreate(K{index + 1})",
                    )
                    green_contexts.append(green_context)
                    (execution_context,) = _check_cuda(
                        cuda.cuCtxFromGreenCtx(green_context),
                        f"cuCtxFromGreenCtx(K{index + 1})",
                    )
                    execution_contexts.append(execution_context)

            r0_owners = compiled_role_owners.get(0, ())
            k1_comp = r0_owners[0] if len(r0_owners) > 0 else None
            k2_drain_comp = r0_owners[1] if len(r0_owners) > 1 else None
            pdl_api = has_pdl_graph_api()
            pdl_k1_drain = (
                pdl_api
                and k1_comp is not None
                and k2_drain_comp is not None
                and True
            )
            _xnuma_tokens = (
                int(xnuma.layout.tokens_per_rank)
                if xnuma is not None and hasattr(xnuma, "layout")
                else 0
            )
            _pdl_k1_fwd_default = bool(
                k1_comp is not None
                and k2_drain_comp is not None
                and xnuma is not None
                and not early_forwarder
                and _xnuma_tokens >= 128
            )
            pdl_k1_fwd = (
                pdl_api
                and k1_comp is not None
                and xnuma is not None
                and not early_forwarder
                and pdl_toggle("MEGAMOE_PDL_K1_FWD", default=_pdl_k1_fwd_default)
            )
            any_pdl = pdl_k1_drain or pdl_k1_fwd or pdl_sender_k1

            nodes = ()
            num_nodes = 0
            if (not skip_green_binding) or any_pdl:
                nodes, num_nodes = _check_cuda(
                    cuda.cuGraphGetNodes(graph, 0),
                    "cuGraphGetNodes(count)",
                )
                nodes, num_nodes = _check_cuda(
                    cuda.cuGraphGetNodes(graph, num_nodes),
                    "cuGraphGetNodes",
                )
            orig_node_funcs: dict[int, int] = {}
            if any_pdl:
                for node in nodes:
                    (nt,) = _check_cuda(
                        cuda.cuGraphNodeGetType(node), "cuGraphNodeGetType"
                    )
                    if nt == cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
                        (kp,) = _check_cuda(
                            cuda.cuGraphKernelNodeGetParams(node),
                            "cuGraphKernelNodeGetParams",
                        )
                        orig_node_funcs[int(node)] = int(kp.func)
            rebound = [0, 0]
            for node in (() if skip_green_binding else nodes):
                (node_type,) = _check_cuda(
                    cuda.cuGraphNodeGetType(node),
                    "cuGraphNodeGetType",
                )
                if (
                    node_type
                    != cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
                ):
                    continue
                (params,) = _check_cuda(
                    cuda.cuGraphKernelNodeGetParams(node),
                    "cuGraphKernelNodeGetParams",
                )
                function = int(params.func)
                grid_blocks = (
                    int(params.gridDimX)
                    * int(params.gridDimY)
                    * int(params.gridDimZ)
                )
                context_index = role_functions.get(function)
                if context_index is None:
                    continue

                updated = cuda.CUgraphNodeParams()
                updated.type = (
                    cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
                )
                kernel = library_kernels.get(function)
                if kernel is None:
                    raise RuntimeError(f"Missing retained CUkernel for {function}")
                cls._bind_kernel(updated.kernel, params.func, kernel,
                                 execution_contexts[context_index], cuda_device)
                updated.kernel.gridDimX = params.gridDimX
                updated.kernel.gridDimY = params.gridDimY
                updated.kernel.gridDimZ = params.gridDimZ
                updated.kernel.blockDimX = params.blockDimX
                updated.kernel.blockDimY = params.blockDimY
                updated.kernel.blockDimZ = params.blockDimZ
                updated.kernel.sharedMemBytes = params.sharedMemBytes
                updated.kernel.kernelParams = params.kernelParams
                updated.kernel.extra = params.extra
                _check_cuda(
                    cuda.cuGraphNodeSetParams(node, updated),
                    f"cuGraphNodeSetParams(K{context_index + 1})",
                )
                # Driver readback may resolve CUkernel to a CUfunction; preserve
                # both requested and returned values rather than assume identity.
                (checked,) = _check_cuda(cuda.cuGraphKernelNodeGetParams(node), "read bound node")
                if int(checked.ctx) != int(execution_contexts[context_index]):
                    raise RuntimeError("Green context readback differs from requested context")
                binding_receipts.append(dict(role=context_index, func=int(updated.kernel.func),
                    kernel=int(updated.kernel.kern), context=int(updated.kernel.ctx),
                    returned_func=int(checked.func), returned_context=int(checked.ctx), grid=grid_blocks))
                rebound[context_index] += 1

            if not skip_green_binding and min(rebound) <= 0:
                raise RuntimeError(
                    "Failed to identify both CuTeDSL K1/K2 graph nodes: "
                    f"rebound={tuple(rebound)}."
                )

            if any_pdl:
                k1_funcs = set(cls._library_kernels((k1_comp,)).keys())
                upgraded_pairs: set[tuple[int, int]] = set()
                pdl_counts: dict[str, int] = {}
                if pdl_k1_drain:
                    drain_funcs = set(cls._library_kernels((k2_drain_comp,)).keys())
                    pdl_counts["k1->k2_drain"] = upgrade_graph_edges_to_pdl(
                        graph,
                        nodes,
                        orig_node_funcs,
                        k1_funcs,
                        drain_funcs,
                        "k1->k2_drain",
                        upgraded_pairs,
                    )
                if pdl_k1_fwd:
                    fwd_funcs = set(cls._library_kernels((xnuma._forwarder,)).keys())
                    pdl_counts["k1->fwd"] = upgrade_graph_edges_to_pdl(
                        graph,
                        nodes,
                        orig_node_funcs,
                        k1_funcs,
                        fwd_funcs,
                        "k1->fwd",
                        upgraded_pairs,
                    )
                if pdl_sender_k1:
                    sender_funcs = set(cls._library_kernels((xnuma.compiled_sender,)).keys())
                    pdl_counts["sender->k1"] = upgrade_graph_edges_to_pdl(
                        graph,
                        nodes,
                        orig_node_funcs,
                        sender_funcs,
                        k1_funcs,
                        "sender->k1",
                        upgraded_pairs,
                    )
                    if getattr(xnuma, "_forwarder", None) is not None:
                        fwd_funcs = set(cls._library_kernels((xnuma._forwarder,)).keys())
                        pdl_counts["sender->fwd"] = upgrade_graph_edges_to_pdl(
                            graph,
                            nodes,
                            orig_node_funcs,
                            sender_funcs,
                            fwd_funcs,
                            "sender->fwd",
                            upgraded_pairs,
                        )

            instantiate_params = cuda.CUDA_GRAPH_INSTANTIATE_PARAMS()
            (graph_exec,) = _check_cuda(
                cuda.cuGraphInstantiateWithParams(
                    graph, instantiate_params
                ),
                "cuGraphInstantiateWithParams",
            )
        except Exception:
            if owns_green_contexts:
                for green_context in reversed(green_contexts):
                    cuda.cuGreenCtxDestroy(green_context)
            cuda.cuGraphDestroy(graph)
            raise

        return cls(
            root_stream=root_stream,
            k1_sm_count=k1_sm_count,
            k2_sm_count=k2_sm_count,
            _graph=graph,
            _graph_exec=graph_exec,
            _green_contexts=tuple(green_contexts),
            _owns_green_contexts=owns_green_contexts,
            _launch_ready=torch.cuda.Event(),
            _launch_done=torch.cuda.Event(),
            _compiled_kernels=compiled_kernels,
            _post_graph_k3=launch_k3 if not streaming_k3 else None,
            _binding_receipts=tuple(binding_receipts),
            _xnuma=xnuma,
            _xnuma_t0_pf=xnuma_t0_pf,
            _xnuma_fused_k3_out_addr=xnuma_fused_k3_out_addr,
            _overlap_sender=(overlap_sender_active or pdl_sender_k1),
        )

    def launch(self, caller_stream: torch.cuda.Stream) -> None:
        """Replay after prior caller-stream resets and rejoin that stream."""
        from cuda.bindings import driver as cuda

        caller_cuda = cuda.CUstream(caller_stream.cuda_stream)
        if torch.cuda.is_current_stream_capturing():
            if self._xnuma is not None and not self._overlap_sender:
                # Epoch bump + sender precede the child graph in capture order;
                # the capture info below then includes them as dependencies.
                self._xnuma.before_compute(caller_stream, t0_pf=self._xnuma_t0_pf)
            (
                capture_status,
                _capture_id,
                capture_graph,
                dependencies,
                _edge_data,
                num_dependencies,
            ) = _check_cuda(
                cuda.cuStreamGetCaptureInfo(caller_cuda),
                "cuStreamGetCaptureInfo",
            )
            if (
                capture_status
                != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
            ):
                raise RuntimeError(
                    "the current torch stream reported capture without an active "
                    "CUDA capture graph"
                )
            (child_node,) = _check_cuda(
                cuda.cuGraphAddChildGraphNode(
                    capture_graph,
                    dependencies,
                    num_dependencies,
                    self._graph,
                ),
                "cuGraphAddChildGraphNode",
            )
            _check_cuda(
                cuda.cuStreamUpdateCaptureDependencies(
                    caller_cuda,
                    [child_node],
                    None,
                    1,
                    cuda.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES,
                ),
                "cuStreamUpdateCaptureDependencies",
            )
            # K3 stays on the primary context after the mixed-context child.
            # Post-graph callbacks launch on the current stream, so the outer
            # capture records them after the child node.
            with torch.cuda.stream(caller_stream):
                self._launch_post_graph(caller_stream)
            return

        self._launch_ready.record(caller_stream)
        self.root_stream.wait_event(self._launch_ready)
        if self._xnuma is not None and not self._overlap_sender:
            self._xnuma.before_compute(self.root_stream, t0_pf=self._xnuma_t0_pf)
        _check_cuda(
            cuda.cuGraphLaunch(
                self._graph_exec,
                cuda.CUstream(self.root_stream.cuda_stream),
            ),
            "cuGraphLaunch",
        )
        with torch.cuda.stream(self.root_stream):
            self._launch_post_graph(self.root_stream)
        self._launch_done.record(self.root_stream)
        caller_stream.wait_event(self._launch_done)

    def _launch_post_graph(self, stream: torch.cuda.Stream) -> None:
        if self._xnuma is not None:
            # p2p_split: copy the returned cross-NUMA rows (or run zero-copy
            # scatter_index + fused K3) before/in place of K3.
            self._xnuma.before_k3(
                stream, fused_k3_out_addr=self._xnuma_fused_k3_out_addr
            )
        if self._post_graph_k3 is not None:
            self._post_graph_k3()

    def close(self) -> None:
        if self._closed:
            return

        from cuda.bindings import driver as cuda

        self.root_stream.synchronize()
        _check_cuda(
            cuda.cuGraphExecDestroy(self._graph_exec),
            "cuGraphExecDestroy",
        )
        _check_cuda(cuda.cuGraphDestroy(self._graph), "cuGraphDestroy")
        if self._owns_green_contexts:
            for index, green_context in reversed(
                list(enumerate(self._green_contexts))
            ):
                _check_cuda(
                    cuda.cuGreenCtxDestroy(green_context),
                    f"cuGreenCtxDestroy(K{index + 1})",
                )
        self._compiled_kernels = ()
        self._post_graph_k3 = None
        self._xnuma = None
        self._closed = True
