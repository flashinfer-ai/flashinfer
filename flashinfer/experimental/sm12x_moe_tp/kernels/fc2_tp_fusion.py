# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Collective storage, staged IPC ownership, and compiled FC2 launches."""

import ctypes

import cutlass.cute as cute
from cuda.bindings import driver as cuda
import torch
import torch.distributed as dist

from ....comm import pack_strided_memory
from ....comm.cuda_ipc import cudart
from ....comm.pcie_ipc_collectives._lifecycle import bind_stream, joint_check
from ....fused_moe.cute_dsl.blackwell_sm12x import moe_fp4_fc1_act_q1 as fc1
from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils.heuristic import tile_count
from ....fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_q0_route_triton import _overlaps
from ....utils import ceil_div
from .kernel_fc2_tp_fusion import CuteDslSm120MoeNvfp4Fc2TpFusion, make_args, make_cfg


_COMPILED: dict = {}


def _select_fc2_tactic(tokens, config, sms):
    rows, n, k, experts = (
        tokens * config.top_k,
        config.hidden_size,
        config.local_intermediate_size,
        config.num_experts,
    )
    groups = {
        bm: tile_count(total_rows=rows, n=128, num_experts=experts, bm=bm, bn=128)
        for bm in (8, 16)
    }
    bm = (
        16
        if groups[16] * 16 <= groups[8] * 8 and groups[16] * ceil_div(n, 128) >= sms
        else 8
    )
    columns = max(ceil_div(n * 128, k), ceil_div(sms, groups[bm]) * 128)
    width = next((w for w in (512, 1024, 2048) if w >= columns), 2048)
    for candidate in (512, 1024, 2048):
        if candidate >= width:
            break
        band = min(candidate, n)
        if (
            groups[bm] * ceil_div(band, 128) >= sms
            and ceil_div(tokens * band, 8 * 32) >= sms
        ):
            width = candidate
            break
    return bm, width


def _buffer_identity(tensor):
    return (
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
    )


class Nvfp4Fc2TpFusionWorkspace:
    def __init__(self, group, config, device, *, collective):
        if collective not in ("all_reduce", "reduce_scatter"):
            raise ValueError("collective must be all_reduce or reduce_scatter")
        self.collective = collective
        self.group, self.device, self.config = group, device, config
        self.rank, self.world_size = dist.get_rank(group), dist.get_world_size(group)
        self.hidden_size, self.max_num_tokens = (
            config.hidden_size,
            config.max_total_tokens,
        )
        self.capacity_packs = self.max_num_tokens * (self.hidden_size // 8)
        self._closed, self._retired, self._stream, self._prepared = (
            False,
            False,
            None,
            None,
        )
        self._export, self._opened, self._zero_shared = None, {}, None
        self._ops = {}
        props = torch.cuda.get_device_properties(device)
        self.num_sms, self.sm_version = (
            props.multi_processor_count,
            f"sm_{props.major}{props.minor}",
        )
        nbytes = 2 * self.world_size * self.capacity_packs * 16
        error, handle = None, None
        try:
            pointer = cudart.cudaMalloc(nbytes)
            self._export = pointer.value
            handle = cudart.cudaIpcGetMemHandle(pointer)
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        try:
            entries = joint_check(
                group,
                self.world_size,
                dict(error=error, handle=handle),
                "exporting IPC",
                collective_name="SM120 TP MoE",
                require_identical=False,
            )
        except Exception:
            self.destroy()
            raise
        error = None
        try:
            pointers = []
            for rank, entry in enumerate(entries):
                if rank == self.rank:
                    pointers.append(self._export)
                else:
                    pointer = cudart.cudaIpcOpenMemHandle(entry["handle"]).value
                    self._opened[rank] = pointer
                    pointers.append(pointer)
            self._local_ipc = pack_strided_memory(
                self._export, nbytes, nbytes, 1, torch.int32, device.index, owner=self
            ).view(-1)
            self._local_ipc.zero_()
            self.peer_ptrs = torch.tensor(pointers, dtype=torch.int64, device=device)
            self.routed = torch.empty(
                (self.max_num_tokens, self.hidden_size),
                dtype=torch.bfloat16,
                device=device,
            )
            self.output = torch.empty(
                (self.output_rows(self.max_num_tokens), self.hidden_size),
                dtype=torch.bfloat16,
                device=device,
            )
            self.ready = torch.zeros(
                ceil_div(self.hidden_size, 128), dtype=torch.int32, device=device
            )
            self.completed = torch.zeros_like(self.ready)
            self.epoch = torch.tensor(
                [0, self.rank, 0, 0], dtype=torch.int32, device=device
            )
            torch.cuda.synchronize(device)
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        try:
            self._phase(error, "binding IPC mappings")
        except Exception:
            self.destroy()
            raise

    def _phase(self, error, what):
        return joint_check(
            self.group,
            self.world_size,
            dict(error=error),
            what,
            collective_name="SM120 TP MoE",
        )

    def output_rows(self, tokens):
        return (
            ceil_div(tokens, self.world_size)
            if self.collective == "reduce_scatter"
            else tokens
        )

    def _check_open(self):
        if self._closed or self._retired:
            raise RuntimeError("FC2 collective workspace is closed or retired")

    def check_stream(self):
        self._check_open()
        self._stream = bind_stream(self.device, self._stream, "SM120 TP MoE forward")

    def rebind_stream(self):
        self._check_open()
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("rebind_stream must run outside CUDA Graph capture")
        self._stream, self._prepared = None, None

    def zero_shared(self, tokens):
        self._check_open()
        if self._zero_shared is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "warmup with with_shared=False before capturing shared_out=None"
                )
            self._zero_shared = torch.zeros(
                (self.max_num_tokens, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
        return self._zero_shared[:tokens]

    def _internal(self):
        return [
            getattr(self, name)
            for name in (
                "routed",
                "output",
                "ready",
                "completed",
                "epoch",
                "peer_ptrs",
                "_local_ipc",
                "_zero_shared",
            )
            if isinstance(getattr(self, name, None), torch.Tensor)
        ]

    def _aliases_ipc(self, tensor):
        start = tensor.data_ptr()
        end = start + tensor.numel() * tensor.element_size()
        nbytes = 2 * self.world_size * self.capacity_packs * 16
        return tensor.numel() and any(
            p < end and start < p + nbytes
            for p in [self._export, *self._opened.values()]
        )

    def validate_external(self, inputs, shared, out, tokens):
        self._check_open()
        sources = (*inputs, *((shared,) if shared is not None else ()))
        if any(
            _overlaps(t, target) or self._aliases_ipc(t)
            for t in sources
            for target in self._internal()
        ):
            raise ValueError("forward inputs must not alias any workspace storage")
        if out is not None:
            self._validate_out(out, tokens, sources)

    def _validate_out(self, out, tokens, sources):
        shape = (self.output_rows(tokens), self.hidden_size)
        if (
            not isinstance(out, torch.Tensor)
            or out.device != self.device
            or out.dtype is not torch.bfloat16
            or tuple(out.shape) != shape
            or not out.is_contiguous()
            or out.data_ptr() % 16
        ):
            raise ValueError(
                f"out must be 16-byte-aligned contiguous BF16{shape} on {self.device}"
            )
        targets = [t for t in self._internal() if t is not self.output]
        if any(_overlaps(out, t) for t in (*sources, *targets)) or self._aliases_ipc(
            out
        ):
            raise ValueError(
                "out must not alias an input or workspace protocol storage"
            )
        if _overlaps(out, self.output) and out.data_ptr() != self.output.data_ptr():
            raise ValueError("out may reuse only the exact workspace output prefix")

    def check_preparation_inputs(self, tokens, tensors):
        self.check_stream()
        if not 1 <= tokens <= self.max_num_tokens:
            raise ValueError("preparation token count exceeds workspace capacity")
        if any(
            t.device != self.device
            or self._aliases_ipc(t)
            or any(_overlaps(t, v) for v in self._internal())
            for t in tensors
        ):
            raise ValueError(
                "route preparation tensors must not alias workspace storage"
            )

    def _receipt(self, tokens, bm, offsets, worklist, workcount):
        stream = torch.cuda.current_stream(self.device).cuda_stream
        capture_id = None
        if torch.cuda.is_current_stream_capturing():
            error, status, capture_id = cuda.cuStreamGetCaptureInfo(
                cuda.CUstream(stream)
            )[:3]
            if (
                error != cuda.CUresult.CUDA_SUCCESS
                or status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
            ):
                raise RuntimeError("could not identify the CUDA Graph capture")
            capture_id = int(capture_id)
        return (
            tokens,
            bm,
            stream,
            capture_id,
            *(_buffer_identity(t) for t in (offsets, worklist, workcount)),
        )

    def mark_prepared(self, tokens, bm, offsets, worklist, workcount):
        self._prepared = self._receipt(tokens, bm, offsets, worklist, workcount)
        stream = torch.cuda.current_stream(self.device)
        for t in (self.routed, self.completed, self.ready, self.epoch):
            t.record_stream(stream)

    def _arguments(self, weights, bucket, plan, shared, out):
        bm, width = plan["fc2"]["bm"], plan["fc2"]["release_columns"]
        fast = (
            bucket.tokens & (bucket.tokens - 1) == 0
            and self.hidden_size & (self.hidden_size - 1) == 0
        )
        op_key = bm, width, fast
        if op_key not in self._ops:
            cfg = make_cfg(
                (bm, 128, 128), 4, width, fast, self.config.enable_pdl, self.world_size
            )
            self._ops[op_key] = CuteDslSm120MoeNvfp4Fc2TpFusion(
                cfg,
                self.num_sms,
                width,
                fast,
                self.world_size,
                collective=self.collective,
            )
        op = self._ops[op_key]
        args = make_args(
            bucket.q1,
            bucket.sf1,
            weights["w2"],
            weights["w2_scale"],
            self.routed[: bucket.tokens],
            bucket.meta.token_map,
            bucket.meta.token_weights,
            bucket.meta.offsets,
            weights["w2_global_scale"],
            weights["w2_input_global_scale"],
            op.cfg.epi,
            op.cfg.TILE,
            shared,
            out,
            self.peer_ptrs,
            self.ready,
            self.completed,
            self.epoch,
            *bucket.fc2_work,
            self.capacity_packs,
            self.rank,
        )
        key = (
            op.collective,
            bm,
            width,
            fast,
            self.config.enable_pdl,
            self.world_size,
            self.num_sms,
            self.sm_version,
        )
        return op, args, key

    def compile_fc2(self, weights, bucket, plan, shared, out):
        op, args, key = self._arguments(weights, bucket, plan, shared, out)
        function = _COMPILED.get(key)
        if function is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warmup this FC2 tactic before capture")
            function = cute.compile(op, *args)
            _COMPILED[key] = function
        return function, args

    def run_fc2_tp_fusion(self, weights, bucket, plan, shared, *, out=None):
        self.check_stream()
        wl, wc = bucket.fc2_work
        receipt = self._receipt(
            bucket.tokens, plan["fc2"]["bm"], bucket.meta.offsets, wl, wc
        )
        if self._prepared != receipt:
            raise RuntimeError(
                "prepare matching FC2 work buffers, token count, BM, stream and capture before launch"
            )
        if out is None:
            out = self.output[: self.output_rows(bucket.tokens)]
        inputs = (
            bucket.q1,
            bucket.sf1,
            *weights.values(),
            *vars(bucket.meta).values(),
            wl,
            wc,
            shared,
        )
        self._validate_out(out, bucket.tokens, inputs)
        function, args = self.compile_fc2(weights, bucket, plan, shared, out)
        self._prepared = None
        function(*args)
        stream = torch.cuda.current_stream(self.device)
        for t in (*inputs, out, *self._internal()):
            t.record_stream(stream)
        return out

    def warmup(self, layer, bucket, plan):
        cfg, weights = self.config, layer.weights
        shared = bucket.dummy[0]
        error = None
        try:
            activation = dict(layer._activation)
            op = fc1.CuteDslSm120GroupedNvfp4Fc1ActQ1Op(
                n=cfg.local_intermediate_size,
                k=cfg.hidden_size,
                tile=bucket.tile,
                out_dtype=torch.uint8,
                enable_pdl=cfg.enable_pdl,
                gather=bucket.gather,
                **activation,
            )
            sample = fc1.make_args(
                bucket.q0,
                bucket.sf0,
                weights["w1"],
                weights["w1_scale"],
                bucket.q1,
                bucket.sf1,
                bucket.meta.offsets,
                weights["w1_global_scale"],
                weights["w1_input_global_scale"],
                weights["w2_input_global_scale"],
                op.cfg.epi,
                op.cfg.TILE,
                token_map=bucket.meta.token_map if bucket.gather else None,
                worklist=bucket.fc1_work[0],
                workcount=bucket.fc1_work[1],
            )
            fc1.compiled_kernel(
                sample,
                op=op,
                grid_x=op.get_grid_size(
                    bucket.tokens * cfg.top_k, cfg.num_experts, self.num_sms
                ),
                sm_version=self.sm_version,
            )
            self.compile_fc2(
                weights,
                bucket,
                plan,
                shared,
                self.output[: self.output_rows(bucket.tokens)],
            )
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        self._phase(error, "compiling warmed kernels")
        error = None
        try:
            layer._prefix(*bucket.dummy, bucket, plan)
            torch.cuda.synchronize(self.device)
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        self._phase(error, "warming the prefix")
        self.run_fc2_tp_fusion(weights, bucket, plan, shared)
        torch.cuda.synchronize(self.device)

    def destroy(self):
        if self._closed:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("destroy must run outside CUDA Graph capture")
        self._retired = True
        with torch.cuda.device(self.device):
            error = None
            try:
                torch.cuda.synchronize(self.device)
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
            self._phase(error, "waiting for IPC users")
            errors = []
            for rank, pointer in list(self._opened.items()):
                try:
                    cudart.cudaIpcCloseMemHandle(ctypes.c_void_p(pointer))
                    del self._opened[rank]
                except Exception as exception:
                    errors.append(f"rank{rank}: {exception}")
            self._phase(
                None if not errors else "; ".join(errors), "closing IPC mappings"
            )
            error = None
            try:
                if self._export is not None:
                    cudart.cudaFree(ctypes.c_void_p(self._export))
                    self._export = None
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
            self._phase(error, "freeing IPC export")
            for name in (
                "routed",
                "output",
                "ready",
                "completed",
                "epoch",
                "peer_ptrs",
                "_local_ipc",
                "_zero_shared",
            ):
                if hasattr(self, name):
                    setattr(self, name, None)
            self._ops.clear()
            self._prepared, self._closed = None, True
