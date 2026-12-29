"""Capture one complete MegaMoE invocation as a single CUDA graph.

The eager path issues the replay-local reset, the transport kernels (ring
backends), the Green-Context compute graph and K3 as separate host launches.
``WholeInvocationGraph`` captures all of them once and replays the whole
invocation with a single ``cuGraphLaunch``; this is also the shape a caller
needs when it captures a decode step in its own CUDA graph.

Requirements and behaviour:

* The transport epoch is device-resident (``transport/epoch.py``), so every
  replay advances it on the GPU. Host epoch counters are not advanced by
  replays and must not be used for validation in graph mode.
* The compute graph is inserted as a child node (``cuGraphLaunch`` is not
  capturable). Transport kernel nodes are re-bound to their TX/RX Green
  contexts after capture.
* Before instantiation, completion edges implied by other paths are removed
  (transitive reduction, reachability checked). A mixed primary/Green context
  DAG with such edges was observed to stall before its first Green node on
  driver 580.95 / CUDA 13.3; the reduced graph runs.
* Static routing only: per-replay host route updates are not captured.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from cuda.bindings import driver as cuda

from .green_context import (
    NativeGreenContextGraph,
    _check_cuda,
    pdl_toggle,
    upgrade_graph_edges_to_pdl,
)

_TRANSPORT_STREAMS = (
    "dispatch_send_stream",
    "dispatch_recv_stream",
    "ring_stream",
    "ring_recv_stream",
    "route_stream",
    "owner_plan_stream",
    "owner_metadata_stream",
)
_HIGH_PRIORITY = ("dispatch_send_stream", "dispatch_recv_stream", "owner_plan_stream", "route_stream")
_RUNTIME_ARG_STREAMS = {
    "dispatch_ring_sender_runtime_args": "dispatch_send_stream",
    "dispatch_ring_ack_runtime_args": "dispatch_send_stream",
    "dispatch_ring_receiver_runtime_args": "dispatch_recv_stream",
    "ring_sender_runtime_args": "ring_stream",
    "ring_ack_runtime_args": "ring_stream",
    "ring_receiver_runtime_args": "ring_recv_stream",
}
_TRANSPORT_EVENTS = (
    "dispatch_credit_done", "dispatch_recv_done", "dispatch_send_done", "ring_credit_done",
    "ring_recv_done", "ring_done", "owner_plan_route_push_done", "owner_plan_count_push_done",
    "owner_metadata_done",
)
# Green execution-context index per transport role (K1=0, TX=1, RX=2, K2=3).
_TX_KERNELS = (
    "compiled_owner_plan_count_push", "compiled_owner_plan_route_push", "compiled_dispatch_ring_sender",
    "compiled_dispatch_ring_ack_waiter", "compiled_ring_sender", "compiled_ring_ack_waiter",
)
_RX_KERNELS = ("compiled_dispatch_ring_receiver", "compiled_ring_receiver")


def _raw(stream: Optional[torch.cuda.Stream] = None):
    return cuda.CUstream((stream or torch.cuda.current_stream()).cuda_stream)


def _checked(result, what):
    return _check_cuda(result, what)


def _has_path(source, target, edges):
    seen, stack = {source}, [source]
    while stack:
        current = stack.pop()
        for start, end in edges:
            if start != current:
                continue
            if end == target:
                return True
            if end not in seen:
                seen.add(end)
                stack.append(end)
    return False


def remove_redundant_dependencies(graph) -> Dict[str, Any]:
    """Transitive reduction of ordinary completion edges (reachability-preserving)."""

    _, count = _checked(cuda.cuGraphGetNodes(graph, 0), "graph node count")
    nodes, count = _checked(cuda.cuGraphGetNodes(graph, count), "graph nodes")
    handles = {int(node): node for node in nodes}
    edges, special = [], []
    for destination in nodes:
        _, _, n = _checked(cuda.cuGraphNodeGetDependencies(destination, 0), "dependency count")
        parents, edge_data, n = _checked(cuda.cuGraphNodeGetDependencies(destination, n), "dependencies")
        for source, data in zip(parents, edge_data):
            edge = (int(source), int(destination))
            # Programmatic / ported edges carry semantics beyond completion
            # order: keep them, but count them for reachability.
            (edges if (data.type == 0 and data.from_port == 0 and data.to_port == 0) else special).append(edge)
    every = edges + special
    removed = [edge for edge in edges if _has_path(*edge, [other for other in every if other != edge])]
    # Remove one at a time so two mutually-redundant edges never both go.
    kept = list(every)
    actually_removed = []
    for edge in removed:
        trial = [other for other in kept if other != edge]
        if _has_path(*edge, trial):
            kept = trial
            actually_removed.append(edge)
    removed = actually_removed
    if any(_has_path(a, b, every) != _has_path(a, b, kept) for a in handles for b in handles):
        raise RuntimeError("graph reduction would change reachability; graph left untouched")
    for source, destination in removed:
        _checked(cuda.cuGraphRemoveDependencies(graph, [handles[source]], [handles[destination]], None, 1),
                 "remove redundant dependency")
    return dict(nodes=len(nodes), edges=len(every), special_edges=len(special), removed=len(removed))


class WholeInvocationGraph:
    """One captured invocation (reset + transport + compute + K3)."""

    def __init__(self, tester, topk_reduce_runtime_kwargs: Optional[dict], include_reset: bool = True):
        t = tester
        if t._native_green_graph is None:
            raise RuntimeError("whole-graph capture needs split_launch=green_graph")
        if getattr(t, "_external_k2_finalizer", False) or t._tp_k3_chunk_runtime_kwargs is not None:
            raise RuntimeError("whole-graph capture does not support the external K2 finalizer or chunked TP K3")
        self.tester = t
        self.ring = t.comm_backend == "gin"
        self.stream = torch.cuda.Stream()
        self.ready = torch.cuda.Event()
        self.done = torch.cuda.Event()
        self.closed = False
        transport = t._transport
        torch.cuda.synchronize()
        t._ep_barrier()

        saved_streams, saved_args, saved_events = {}, {}, {}
        if self.ring:
            capture_streams = {
                name: torch.cuda.Stream(priority=-1 if name in _HIGH_PRIORITY else 0)
                for name in _TRANSPORT_STREAMS if hasattr(transport, name)
            }
            saved_streams = {name: getattr(transport, name) for name in capture_streams}
            saved_args = {name: getattr(transport, name) for name in _RUNTIME_ARG_STREAMS}
            saved_events = {name: getattr(transport, name, None) for name in _TRANSPORT_EVENTS}
            for name, stream in capture_streams.items():
                setattr(transport, name, stream)
            for name, stream_name in _RUNTIME_ARG_STREAMS.items():
                setattr(transport, name, (*saved_args[name][:-1], _raw(capture_streams[stream_name])))
            for name in _TRANSPORT_EVENTS:
                # Waiting on events recorded outside the capture is illegal.
                setattr(transport, name, None)
            saved_host_epochs = (transport.dispatch_epoch, transport.ring_epoch)
        saved_collect = t._phase_timing_collect
        t._phase_timing_collect = False

        _checked(cuda.cuStreamBeginCapture(_raw(self.stream), cuda.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_GLOBAL),
                 "begin whole-invocation capture")
        try:
            with torch.cuda.stream(self.stream):
                if include_reset:
                    t._reset_before_launch()
                self._capture_invocation(topk_reduce_runtime_kwargs)
            (self.graph,) = _checked(cuda.cuStreamEndCapture(_raw(self.stream)), "end whole-invocation capture")
        except Exception:
            cuda.cuStreamEndCapture(_raw(self.stream))
            raise
        finally:
            if self.ring:
                for name, stream in saved_streams.items():
                    setattr(transport, name, stream)
                for name, args in saved_args.items():
                    setattr(transport, name, args)
                for name in _TRANSPORT_EVENTS:
                    setattr(transport, name, None)
                transport.dispatch_epoch, transport.ring_epoch = saved_host_epochs
            t._phase_timing_collect = saved_collect

        self.bindings = self._bind_transport_nodes() if self.ring else []
        xnuma = t._native_green_graph._xnuma
        if (
            xnuma is not None
            and xnuma.fused_k3_enabled
            and getattr(xnuma, "_scatter_index", None) is not None
        ):
            self._upgrade_scatter_k3_pdl(xnuma)
        self.reduction = remove_redundant_dependencies(self.graph)
        import os as _os

        if _os.environ.get("MEGA_SPLIT_GRAPH_DOT"):  # diagnostics: dump the captured DAG
            cuda.cuGraphDebugDotPrint(
                self.graph, f"{_os.environ['MEGA_SPLIT_GRAPH_DOT']}_rank{t.rank}.dot".encode(), 1 << 0 | 1 << 2 | 1 << 3)
        (self.executable,) = _checked(
            cuda.cuGraphInstantiateWithParams(self.graph, cuda.CUDA_GRAPH_INSTANTIATE_PARAMS()),
            "instantiate whole-invocation graph")

    # -- capture --------------------------------------------------------------
    def _add_compute_child(self) -> None:
        t = self.tester
        status, _, graph, deps, _, n = _checked(cuda.cuStreamGetCaptureInfo(_raw()), "capture info")
        if status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE:
            raise RuntimeError("compute child must be added inside the capture")
        xnuma = t._native_green_graph._xnuma
        if xnuma is not None and not getattr(t._native_green_graph, "_overlap_sender", False):
            # Epoch bump + sender fork must precede the child in the capture.
            xnuma.before_compute(torch.cuda.current_stream(), t0_pf=getattr(t._native_green_graph, "_xnuma_t0_pf", None))
            status, _, graph, deps, _, n = _checked(cuda.cuStreamGetCaptureInfo(_raw()), "capture info")
        (child,) = _checked(cuda.cuGraphAddChildGraphNode(graph, deps, n, t._native_green_graph._graph),
                            "add compute child graph")
        _checked(cuda.cuStreamUpdateCaptureDependencies(_raw(), [child], None, 1, 1), "child dependencies")
        if xnuma is not None:
            xnuma.before_k3(torch.cuda.current_stream())
        if t._native_green_graph._post_graph_k3 is not None:
            t._native_green_graph._post_graph_k3()

    def _upgrade_scatter_k3_pdl(self, xnuma) -> int:
        src_funcs = set(
            NativeGreenContextGraph._library_kernels((xnuma._scatter_index,)).keys()
        )
        dst_funcs = set(
            NativeGreenContextGraph._library_kernels((xnuma._scatter_k3,)).keys()
        )
        _, n = _checked(cuda.cuGraphGetNodes(self.graph, 0), "pdl wg node count")
        nodes, _ = _checked(cuda.cuGraphGetNodes(self.graph, n), "pdl wg nodes")
        node_funcs: dict[int, int] = {}
        for nd in nodes:
            (nt,) = _checked(cuda.cuGraphNodeGetType(nd), "pdl wg node type")
            if nt == cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
                (kp,) = _checked(cuda.cuGraphKernelNodeGetParams(nd), "pdl wg params")
                node_funcs[int(nd)] = int(kp.func)
        upgraded = upgrade_graph_edges_to_pdl(
            self.graph,
            nodes,
            node_funcs,
            src_funcs,
            dst_funcs,
            "scatter_index->scatter_k3",
        )
        import os as _os_v

        if _os_v.environ.get("MEGAMOE_PDL_VERBOSE", "0") == "1":
            import torch.distributed as _dist

            if (not _dist.is_initialized()) or _dist.get_rank() == 0:
                print(
                    f"[PDL whole_graph] scatter_index->scatter_k3 upgraded={upgraded}",
                    flush=True,
                )
        return upgraded

    def _capture_invocation(self, topk_reduce_runtime_kwargs: Optional[dict]) -> None:
        t = self.tester
        transport = t._transport
        if self.ring:
            t._ibgda_dispatch_inputs()
            t._ibgda_build_runtime_owner_route_plan()
            # Graph scheduling has no eager stream-priority head start: keep the
            # combine polling grids off TX/RX until dispatch has been issued.
            transport.ring_stream.wait_event(transport.dispatch_send_done)
            transport.ring_stream.wait_event(transport.owner_plan_route_push_done)
            transport.ring_recv_stream.wait_event(transport.dispatch_recv_done)
            t._ibgda_streaming_combine_begin()
        self._add_compute_child()
        if self.ring:
            t._ibgda_streaming_dispatch_end()
            t._ibgda_streaming_combine_end()
            if topk_reduce_runtime_kwargs is not None:
                t._compiled_topk_reduce(**dict(topk_reduce_runtime_kwargs, stream=_raw()))
            # Join every terminal credit inside the graph before slot reuse.
            t._wait_for_previous_streaming_replay()

    def _bind_transport_nodes(self):
        t = self.tester
        transport = t._transport
        maps = {
            role: NativeGreenContextGraph._library_kernels(
                tuple(getattr(transport, name) for name in names if getattr(transport, name, None) is not None))
            for role, names in ((1, _TX_KERNELS), (2, _RX_KERNELS))
        }
        device = _checked(cuda.cuDeviceGet(torch.cuda.current_device()), "device")[0]
        _, n = _checked(cuda.cuGraphGetNodes(self.graph, 0), "node count")
        nodes, n = _checked(cuda.cuGraphGetNodes(self.graph, n), "nodes")
        receipts = []
        for node in nodes:
            (kind,) = _checked(cuda.cuGraphNodeGetType(node), "node type")
            if kind != cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
                continue
            (params,) = _checked(cuda.cuGraphKernelNodeGetParams(node), "kernel params")
            function = int(params.func)
            roles = [role for role, mapping in maps.items() if function in mapping]
            if not roles:
                continue
            role = roles[0]
            context = t._native_green_resources.execution_contexts[role]
            updated = cuda.CUgraphNodeParams()
            updated.type = kind
            NativeGreenContextGraph._bind_kernel(updated.kernel, params.func, maps[role][function], context, device)
            for name in ("gridDimX", "gridDimY", "gridDimZ", "blockDimX", "blockDimY", "blockDimZ",
                         "sharedMemBytes", "kernelParams", "extra"):
                setattr(updated.kernel, name, getattr(params, name))
            _checked(cuda.cuGraphNodeSetParams(node, updated), "bind transport node")
            (readback,) = _checked(cuda.cuGraphKernelNodeGetParams(node), "binding readback")
            if int(readback.ctx) != int(context):
                raise RuntimeError("transport node not bound to its Green context")
            receipts.append(role)
        if set(receipts) != {1, 2}:
            raise RuntimeError(f"expected TX and RX transport nodes in the captured graph, got roles {sorted(set(receipts))}")
        return receipts

    # -- replay ---------------------------------------------------------------
    def launch(self, caller_stream: Optional[torch.cuda.Stream] = None) -> None:
        caller = caller_stream or torch.cuda.current_stream()
        self.ready.record(caller)
        self.stream.wait_event(self.ready)
        _checked(cuda.cuGraphLaunch(self.executable, _raw(self.stream)), "launch whole-invocation graph")
        self.done.record(self.stream)
        caller.wait_event(self.done)

    def close(self) -> None:
        if self.closed:
            return
        torch.cuda.synchronize()
        _checked(cuda.cuGraphExecDestroy(self.executable), "destroy whole-invocation exec")
        _checked(cuda.cuGraphDestroy(self.graph), "destroy whole-invocation graph")
        self.closed = True
