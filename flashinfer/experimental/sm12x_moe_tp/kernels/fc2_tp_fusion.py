# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Collective storage, staged IPC ownership, and compiled FC2 launches."""

import ctypes
import inspect

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda
import torch
import torch.distributed as dist

from ....comm import pack_strided_memory
from ....comm.cuda_ipc import cudart
from ....comm.pcie_ipc_collectives._lifecycle import bind_stream, joint_check
from ....comm.pcie_ipc_collectives._topology import collect_pcie_ipc_topology
from ....fused_moe.cute_dsl.blackwell_sm12x import moe_fp4_fc1_act_q1 as fc1
from ....fused_moe.cute_dsl.blackwell_sm12x import moe_fp4_q0_route_triton as route
from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils.heuristic import tile_count
from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_epilogue import EpiMethod
from ....fused_moe.cute_dsl.blackwell_sm12x.kernel_moe_fp4_fc2_finalize import (
    make_args as prod_fc2_make_args,
)
from ....fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_fc2_finalize import (
    CuteDslSm120GroupedNvfp4Fc2FinalizeOp,
    compiled_kernel as prod_fc2_compiled,
)
from ....fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_q0_route_triton import _overlaps
from ....quantization.nvfp4_quantization_utils import nvfp4_4over6_code
from ....utils import ceil_div
from ..config import is_ce_ring_plan, plan_row_bands
from .kernel_fc2_colband import (
    FC2_COLBAND_RESERVE_SMS,
    colband_early_exit_sms,
    get_compiled_band_pack_shared,
    get_compiled_colband_fc2,
    get_compiled_prepare_colband,
    make_cfg as colband_make_cfg,
    make_colband_fc2_args,
    resolve_stage as colband_resolve_stage,
)
from .kernel_fc2_tp_fusion import CuteDslSm120MoeNvfp4Fc2TpFusion, make_args, make_cfg
from .comm import (
    CE_ADD_DEFAULT_CTAS,
    CuteDslSm120PcieCeAllReduceRing,
    TpCollective,
    make_pcie_ce_tp_comm,
    make_pcie_tp_comm,
    pcie_tp_comm_regime_key,
    tp8_signal_layout,
)

_FC1_ACCEPTS_WORK_CNT = "work_cnt" in inspect.signature(fc1.make_args).parameters
_PROD_FC2_ACCEPTS_WORK_CNT = (
    "work_cnt" in inspect.signature(prod_fc2_make_args).parameters
)


_COMPILED: dict = {}


def _select_fc2_tactic(tokens, config, sms, world_size=4):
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
    if world_size == 8:
        width = next((w for w in (2048, 1024, 512) if w <= n), 512)
        return bm, width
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


def _validate_single_host_topology(topologies, world_size):
    """Validate complete single-host topology evidence and return (by_rank, uuids)."""
    if len(topologies) != world_size:
        return None
    by_rank = {t.rank: t for t in topologies}
    if set(by_rank.keys()) != set(range(world_size)):
        return None
    if (
        any(not t.hostname for t in topologies)
        or len({t.hostname for t in topologies}) != 1
    ):
        return None
    uuids = [by_rank[r].device_uuid for r in range(world_size)]
    if any(not u for u in uuids) or len(set(uuids)) != world_size:
        return None
    for r in range(world_size):
        t = by_rank[r]
        if t.probe_error is not None or t.pair_errors or t.hostbridge_level is None:
            return None
        if any(uuids[p] not in t.peer_ancestors for p in range(world_size) if p != r):
            return None
    return by_rank, uuids


def _detect_ring_slow_hops(topologies, ring_order):
    """Bit h is set when ring_order[h] -> ring_order[(h + 1) % N] crosses SYSTEM level."""
    by_rank = {t.rank: t for t in topologies}
    world = len(ring_order)
    if set(by_rank) != set(ring_order):
        return 0
    mask = 0
    for hop in range(world):
        src = by_rank[ring_order[hop]]
        dst = by_rank[ring_order[(hop + 1) % world]]
        if src.probe_error or src.system_level is None or not dst.device_uuid:
            continue
        level = src.peer_ancestors.get(dst.device_uuid)
        if level is not None and level >= src.system_level:
            mask |= 1 << hop
    return mask


def _detect_tp8_islands(topologies):
    """Detect two symmetric 4-GPU PCIe islands under a single-host 8-GPU topology."""
    validated = _validate_single_host_topology(topologies, 8)
    if validated is None:
        return None
    by_rank, uuids = validated
    hb_levels = {by_rank[r].hostbridge_level for r in range(8)}
    if len(hb_levels) != 1:
        return None
    hb_level = next(iter(hb_levels))
    all_levels = [
        by_rank[r].peer_ancestors[uuids[p]]
        for r in range(8)
        for p in range(8)
        if p != r
    ]
    sys_level = max(all_levels)
    if sys_level < hb_level or min(all_levels) >= sys_level:
        return None
    islands = {}
    for r in range(8):
        t = by_rank[r]
        same = tuple(
            sorted(
                [r]
                + [
                    p
                    for p in range(8)
                    if p != r and t.peer_ancestors[uuids[p]] < sys_level
                ]
            )
        )
        if len(same) != 4:
            return None
        islands[r] = same
    unique = sorted(set(islands.values()))
    if len(unique) != 2 or set(unique[0]) & set(unique[1]):
        return None
    return (*unique[0], *unique[1])


def _detect_tp4_switch_pairs(topologies):
    validated = _validate_single_host_topology(topologies, 4)
    if validated is None:
        return None
    by_rank, uuids = validated
    partners = {}
    for r in range(4):
        t = by_rank[r]
        hb = t.hostbridge_level
        local = [p for p in range(4) if p != r and t.peer_ancestors[uuids[p]] < hb]
        if len(local) != 1:
            return None
        partners[r] = local[0]
    if any(partners[partners[r]] != r for r in range(4)):
        return None
    pairs = sorted({(min(r, partners[r]), max(r, partners[r])) for r in range(4)})
    if len(pairs) != 2:
        return None
    return (pairs[0][0], pairs[0][1], pairs[1][0], pairs[1][1])


def _buffer_identity(tensor):
    return (
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
    )


class Nvfp4Fc2TpFusionWorkspace:
    def __init__(self, group, config, device, *, collective: TpCollective):
        if not isinstance(collective, TpCollective):
            raise ValueError("collective must be a TpCollective")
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
        self._ops: dict = {}
        self._ce_ring = None
        self._ce_routed = None
        self._ce_work_cnt = None
        self._ce_band_done = None
        self._ce_band_ready = None
        self._ce_band_tiles_total = None
        self._ce_zero_stream = None
        self._ce_ev_route_done = None
        self._ce_ev_zero_done = None
        self._ce_prepared = None
        props = torch.cuda.get_device_properties(device)
        self.num_sms, self.sm_version = (
            props.multi_processor_count,
            f"sm_{props.major}{props.minor}",
        )
        data_bytes = 2 * self.world_size * self.capacity_packs * 16
        signal_bytes = tp8_signal_layout()[2] if self.world_size == 8 else 0
        nbytes = data_bytes + signal_bytes
        self._ipc_nbytes = nbytes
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
        self.hier_order = None
        self._ring_slow_hops = 0
        if (
            self.world_size == 4 and self.collective is TpCollective.ALL_REDUCE
        ) or self.world_size == 8:
            candidate = None
            slow_hops = 0
            try:
                topo = collect_pcie_ipc_topology(group, device)
                if self.world_size == 4:
                    candidate = _detect_tp4_switch_pairs(topo)
                else:
                    candidate = _detect_tp8_islands(topo)
                    # ReduceScatter owns logical_rank * owner_rows slices, so only
                    # canonical 0..3 / 4..7 islands can use 4+4 without permuting shards.
                    if (
                        self.collective is TpCollective.REDUCE_SCATTER
                        and candidate != tuple(range(8))
                    ):
                        candidate = None
                ring_probe = (
                    candidate
                    if candidate is not None
                    else tuple(range(self.world_size))
                )
                slow_hops = _detect_ring_slow_hops(topo, ring_probe)
            except Exception:
                candidate = None
                slow_hops = 0
            agreed = [None] * self.world_size
            try:
                dist.all_gather_object(agreed, (candidate, slow_hops), group=group)
            except Exception:
                self.destroy()
                raise
            if all(v == (candidate, slow_hops) for v in agreed):
                self.hier_order = candidate
                self._ring_slow_hops = slow_hops
        error = None
        try:
            canonical = tuple(range(self.world_size))
            if self.hier_order is not None and self.hier_order != canonical:
                self._comm_peer_ptrs = torch.tensor(
                    [pointers[r] for r in self.hier_order],
                    dtype=torch.int64,
                    device=device,
                )
                self._comm_rank = self.hier_order.index(self.rank)
                torch.cuda.synchronize(device)
            else:
                self._comm_peer_ptrs = self.peer_ptrs
                self._comm_rank = self.rank
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        try:
            self._phase(error, "binding hierarchical peers")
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
            if self.collective is TpCollective.REDUCE_SCATTER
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
        self._stream, self._prepared, self._ce_prepared = None, None, None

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
        tensors = [
            getattr(self, name)
            for name in (
                "routed",
                "output",
                "ready",
                "completed",
                "epoch",
                "peer_ptrs",
                "_comm_peer_ptrs",
                "_local_ipc",
                "_zero_shared",
                "_ce_routed",
                "_ce_work_cnt",
                "_ce_band_done",
                "_ce_band_ready",
                "_ce_band_tiles_total",
            )
            if isinstance(getattr(self, name, None), torch.Tensor)
        ]
        if self._ce_ring is not None:
            tensors.extend(self._ce_ring.internal_tensors())
        return tensors

    def _aliases_ipc(self, tensor):
        start = tensor.data_ptr()
        end = start + tensor.numel() * tensor.element_size()
        nbytes = self._ipc_nbytes
        if tensor.numel() and any(
            p < end and start < p + nbytes
            for p in [self._export, *self._opened.values()]
        ):
            return True
        return self._ce_ring is not None and self._ce_ring.aliases_ipc(tensor)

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
        hier = self.hier_order is not None
        band_bytes = 2 * bucket.tokens * min(width, self.hidden_size)
        regime = pcie_tp_comm_regime_key(
            self.world_size,
            collective=self.collective,
            hierarchical=hier,
            band_bytes=band_bytes,
        )
        op_key = bm, width, regime
        if op_key not in self._ops:
            cfg = make_cfg(
                (bm, 128, 128), 4, width, self.config.enable_pdl, self.world_size
            )
            comm = make_pcie_tp_comm(
                self.num_sms,
                width,
                self.world_size,
                collective=self.collective,
                num_warps=cfg.WARPS_PER_WG,
                hierarchical=hier,
                band_bytes=band_bytes,
            )
            self._ops[op_key] = CuteDslSm120MoeNvfp4Fc2TpFusion(
                cfg,
                self.num_sms,
                width,
                comm,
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
            self._comm_peer_ptrs,
            self.ready,
            self.completed,
            self.epoch,
            *bucket.fc2_work,
            self.capacity_packs,
            self._comm_rank,
        )
        key = (
            op.comm.cache_key,
            bm,
            width,
            self.config.enable_pdl,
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

    def _ensure_ce_ring(self):
        self._check_open()
        if self._ce_ring is not None:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warmup CE ring plan before CUDA Graph capture")
        ring_order = (
            tuple(self.hier_order)
            if self.hier_order is not None
            else tuple(range(self.world_size))
        )
        max_shard_rows = ceil_div(self.max_num_tokens, self.world_size)
        max_chunk_bytes = max_shard_rows * self.hidden_size * 2
        cap_mib = 16 if self.world_size == 2 else (11 if self.world_size == 4 else 8)
        cap_slot_bytes = cap_mib * 1024 * 1024
        if self.collective is TpCollective.ALL_REDUCE and self.world_size == 2:
            full_bytes = self.max_num_tokens * self.hidden_size * 2
            slot_bytes = min(full_bytes, cap_slot_bytes)
            max_pieces = max(4, ceil_div(full_bytes, slot_bytes))
            ring_slots = 2
        elif self.collective is TpCollective.ALL_REDUCE and self.world_size > 2:
            max_payload_bytes = max_shard_rows * self.world_size * self.hidden_size * 2
            slot_bytes = ceil_div(2 * max_payload_bytes, self.world_size) + 4096
            max_pieces = 4
            ring_slots = 2 * (self.world_size - 1)
        else:
            slot_bytes = min(max_chunk_bytes, cap_slot_bytes)
            needed_pieces = ceil_div(max_chunk_bytes, slot_bytes)
            max_pieces = max(4, needed_pieces)
            ring_slots = 2 if self.world_size == 2 else 4

        max_t_pad = max(self.world_size * max_shard_rows, self.max_num_tokens + 2)
        error = None
        ce_routed = ce_work_cnt = ce_band_done = ce_band_ready = ce_band_tiles_total = (
            None
        )
        ce_zero_stream = ce_ev_route_done = ce_ev_zero_done = None
        try:
            ce_routed = torch.zeros(
                (max_t_pad, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
            ce_work_cnt = torch.zeros((1,), dtype=torch.int32, device=self.device)
            ce_band_done = torch.zeros((4,), dtype=torch.int32, device=self.device)
            ce_band_ready = torch.zeros((4,), dtype=torch.int32, device=self.device)
            ce_band_tiles_total = torch.zeros(
                (1,), dtype=torch.int32, device=self.device
            )
            ce_zero_stream = torch.cuda.Stream(device=self.device, priority=0)
            ce_ev_route_done = torch.cuda.Event()
            ce_ev_zero_done = torch.cuda.Event()
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        self._phase(error, "allocating CE ring buffers")

        ring = make_pcie_ce_tp_comm(
            self.group,
            self.device,
            slot_bytes,
            ring_order,
            collective=self.collective,
            ring_slots=ring_slots,
            ce_add_ctas=CE_ADD_DEFAULT_CTAS,
            max_pieces=max_pieces,
            slow_hops=self._ring_slow_hops,
        )
        self._ce_routed = ce_routed
        self._ce_work_cnt = ce_work_cnt
        self._ce_band_done = ce_band_done
        self._ce_band_ready = ce_band_ready
        self._ce_band_tiles_total = ce_band_tiles_total
        self._ce_zero_stream = ce_zero_stream
        self._ce_ev_route_done = ce_ev_route_done
        self._ce_ev_zero_done = ce_ev_zero_done
        self._ce_ring = ring

    def _build_ce_ring_fc2(self, weights, bucket, plan, stream):
        bm = plan["fc2"]["bm"]
        num_bands = self.hidden_size // plan["fc2"]["release_columns"]
        shard_rows = ceil_div(bucket.tokens, self.world_size)
        t_pad = self.world_size * shard_rows
        width = self.hidden_size // num_bands
        routed_4d = self._ce_routed[:t_pad].view(
            num_bands, self.world_size, shard_rows, width
        )
        routed_2d = routed_4d.view(num_bands * t_pad, width)
        tile = (bm, 128, 128)
        if num_bands == 1:
            op = CuteDslSm120GroupedNvfp4Fc2FinalizeOp(
                self.hidden_size,
                self.config.local_intermediate_size,
                tile,
                EpiMethod.WG_SCATTER,
                self.config.enable_pdl,
            )
            extra = (
                {"work_cnt": self._ce_work_cnt} if _PROD_FC2_ACCEPTS_WORK_CNT else {}
            )
            args = prod_fc2_make_args(
                bucket.q1,
                bucket.sf1,
                weights["w2"],
                weights["w2_scale"],
                self._ce_routed[: bucket.tokens],
                bucket.meta.token_map,
                bucket.meta.token_weights,
                bucket.meta.offsets,
                weights["w2_global_scale"],
                weights["w2_input_global_scale"],
                op.cfg.epi,
                op.cfg.TILE,
                **extra,
            )
            fn = prod_fc2_compiled(
                args, op=op, grid_x=self.num_sms, sm_version=self.sm_version
            )
        else:
            ab_stage = colband_resolve_stage(tile, EpiMethod.WG_SCATTER)
            cfg = colband_make_cfg(
                tile, ab_stage, EpiMethod.WG_SCATTER, enable_pdl=self.config.enable_pdl
            )
            early_exit = colband_early_exit_sms(self.world_size, self.num_sms)
            args = make_colband_fc2_args(
                bucket.q1,
                bucket.sf1,
                weights["w2"],
                weights["w2_scale"],
                routed_2d,
                bucket.meta.token_map,
                bucket.meta.token_weights,
                bucket.meta.offsets,
                weights["w2_global_scale"],
                weights["w2_input_global_scale"],
                self._ce_work_cnt,
                self._ce_band_done,
                self._ce_band_ready,
                self._ce_band_tiles_total,
                t_pad,
                cfg,
                stream,
            )
            _, fn = get_compiled_colband_fc2(
                args,
                tile=tile,
                num_bands=num_bands,
                grid_x=self.num_sms,
                enable_pdl=self.config.enable_pdl,
                sm_version=self.sm_version,
                early_exit_sms=early_exit,
            )
        return fn, args, routed_4d, num_bands

    def _compile_ce_ring(self, weights, bucket, plan):
        num_bands = self.hidden_size // plan["fc2"]["release_columns"]
        get_compiled_prepare_colband(num_bands, self.device)
        get_compiled_band_pack_shared(self.num_sms, self.device)
        self._build_ce_ring_fc2(
            weights, bucket, plan, torch.cuda.current_stream(self.device)
        )

    def prepare_ce_ring(
        self, offsets, tokens: int, bm: int, num_bands: int, shared_out, stream
    ):
        self.check_stream()
        if self._ce_ring is None:
            raise RuntimeError("warmup CE ring plan before forward")
        shard_rows = ceil_div(tokens, self.world_size)
        t_pad = self.world_size * shard_rows
        width = self.hidden_size // num_bands
        band_packs = width // 8
        routed_2d = self._ce_routed[:t_pad].view(num_bands * t_pad, width)

        self._ce_ev_route_done.record(stream)
        prep_fn = get_compiled_prepare_colband(num_bands, self.device)
        with torch.cuda.stream(self._ce_zero_stream):
            self._ce_zero_stream.wait_event(self._ce_ev_route_done)
            prep_fn(
                from_dlpack(offsets, assumed_align=4).mark_layout_dynamic(),
                from_dlpack(self._ce_work_cnt, assumed_align=4).mark_layout_dynamic(),
                from_dlpack(self._ce_band_done, assumed_align=4).mark_layout_dynamic(),
                from_dlpack(self._ce_band_ready, assumed_align=4).mark_layout_dynamic(),
                from_dlpack(
                    self._ce_band_tiles_total, assumed_align=4
                ).mark_layout_dynamic(),
                cutlass.Int32(self.config.num_experts),
                cutlass.Int32(bm),
                cutlass.Int32((self.hidden_size // 128) // num_bands),
                cuda.CUstream(self._ce_zero_stream.cuda_stream),
            )
            if shared_out is not None:
                if num_bands == 1 and t_pad == tokens:
                    routed_2d.copy_(shared_out)
                else:
                    pack_fn = get_compiled_band_pack_shared(self.num_sms, self.device)
                    pack_fn(
                        cutlass.Int64(shared_out.data_ptr()),
                        cutlass.Int64(routed_2d.data_ptr()),
                        cutlass.Int32(tokens),
                        cutlass.Int32(t_pad),
                        cutlass.Int32(num_bands),
                        cutlass.Int32(band_packs.bit_length() - 1),
                        cutlass.Int32(band_packs - 1),
                        cutlass.Int32(self.hidden_size // 8),
                        cuda.CUstream(self._ce_zero_stream.cuda_stream),
                    )
            else:
                routed_2d.zero_()
            self._ce_ev_zero_done.record(self._ce_zero_stream)
            offsets.record_stream(self._ce_zero_stream)
            if shared_out is not None:
                shared_out.record_stream(self._ce_zero_stream)
            for tensor in self._internal():
                tensor.record_stream(self._ce_zero_stream)
        self._ce_prepared = (tokens, bm, num_bands)

    def run_fc2_ce_ring(self, weights, bucket, plan, shared_out, *, out=None):
        self.check_stream()
        bm = plan["fc2"]["bm"]
        num_bands = self.hidden_size // plan["fc2"]["release_columns"]
        if self._ce_ring is None or self._ce_prepared != (
            bucket.tokens,
            bm,
            num_bands,
        ):
            raise RuntimeError("prepare CE ring state before launch")
        if out is None:
            out = self.output[: self.output_rows(bucket.tokens)]
        inputs = (
            bucket.q1,
            bucket.sf1,
            *weights.values(),
            *vars(bucket.meta).values(),
            *((shared_out,) if shared_out is not None else ()),
        )
        self._validate_out(out, bucket.tokens, inputs)
        self._ce_prepared = None
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(self._ce_ev_zero_done)
        fn, args, routed_4d, num_bands = self._build_ce_ring_fc2(
            weights, bucket, plan, stream
        )
        fn(*args)
        self._ce_ring.run(
            routed_4d,
            out,
            t_valid=bucket.tokens,
            caller_stream=stream,
            band_ready_ptr=None if num_bands == 1 else self._ce_band_ready.data_ptr(),
            fork_event=None if num_bands == 1 else self._ce_ev_zero_done,
            join_caller=True,
        )
        for t in (*inputs, out, *self._internal()):
            t.record_stream(stream)
        return out

    def _run_row_band_mb(
        self,
        layer,
        x_i,
        ids_i,
        rw_i,
        sh_i,
        bucket,
        plan,
        buf_idx: int,
        *,
        reserve_sms: int,
        stream: torch.cuda.Stream,
    ):
        cfg, weights = self.config, layer.weights
        assert (
            self._ce_routed is not None
            and self._ce_work_cnt is not None
            and self._ce_zero_stream is not None
            and self._ce_ev_route_done is not None
            and self._ce_ev_zero_done is not None
        )
        t_i = x_i.shape[0]
        meta = bucket.metas[t_i]
        buf_ofs = buf_idx * bucket.max_mb_tokens
        routed_i = self._ce_routed[buf_ofs : buf_ofs + t_i]
        fc1_bm = bucket.tile[0] if bucket.tile[0] == 8 else None
        fc1_wc = getattr(self, "fc1_work_cnt", None)
        need_fc1_wc = (
            _FC1_ACCEPTS_WORK_CNT
            and fc1_wc is not None
            and not fc1.is_swapab(bucket.tile)
            and bucket.fc1_work[0] is None
        )

        self._ce_ev_route_done.record(stream)
        with torch.cuda.stream(self._ce_zero_stream):
            self._ce_zero_stream.wait_event(self._ce_ev_route_done)
            if sh_i is not None:
                routed_i.copy_(sh_i)
                sh_i.record_stream(self._ce_zero_stream)
            else:
                routed_i.zero_()
            if need_fc1_wc:
                fc1_wc.zero_()
            if _PROD_FC2_ACCEPTS_WORK_CNT:
                self._ce_work_cnt.zero_()
            self._ce_ev_zero_done.record(self._ce_zero_stream)
            routed_i.record_stream(self._ce_zero_stream)
            self._ce_work_cnt.record_stream(self._ce_zero_stream)
            if need_fc1_wc:
                fc1_wc.record_stream(self._ce_zero_stream)

        if bucket.gather:
            route.nvfp4_route_meta_triton(
                ids_i,
                rw_i,
                cfg.num_experts,
                workspace=meta,
                tile_m=fc1_bm,
            )
            q0_i, sf0_i = bucket.q0[:t_i], bucket.sf0[:t_i]
            bucket.quantizer.fp4_quantize(
                x_i,
                weights["w1_input_global_scale"],
                q0_i,
                sf0_i,
                16,
                False,
                False,
                False,
                False,
                cfg.enable_pdl,
                nvfp4_4over6_code(None),
            )
            fc1_wl = (
                (meta.worklist, meta.workcount) if fc1_bm is not None else (None, None)
            )
        else:
            route.nvfp4_q0_route_triton(
                x_i,
                ids_i,
                rw_i,
                cfg.num_experts,
                weights["w1_input_global_scale"],
                workspace=meta,
                enable_pdl=cfg.enable_pdl,
            )
            q0_i, sf0_i = meta.q_out, meta.scale_out
            fc1_wl = bucket.fc1_work
            if fc1_bm is not None and fc1_wl[0] is not None:
                route.build_nvfp4_worklist(
                    meta.offsets,
                    fc1_wl[0],
                    fc1_wl[1],
                    fc1_bm,
                    total_rows=ids_i.numel(),
                )

        sms = max(1, self.num_sms - reserve_sms)
        stream.wait_event(self._ce_ev_zero_done)
        fc1_op = bucket.fc1_op
        fc1_extra = {"work_cnt": fc1_wc} if need_fc1_wc else {}
        fc1_args = fc1.make_args(
            q0_i,
            sf0_i,
            weights["w1"],
            weights["w1_scale"],
            bucket.q1[: t_i * cfg.top_k],
            bucket.sf1,
            meta.offsets,
            weights["w1_global_scale"],
            weights["w1_input_global_scale"],
            weights["w2_input_global_scale"],
            fc1_op.cfg.epi,
            fc1_op.cfg.TILE,
            token_map=meta.token_map if bucket.gather else None,
            worklist=fc1_wl[0],
            workcount=fc1_wl[1],
            **fc1_extra,
        )
        fc1_grid = fc1_op.get_grid_size(t_i * cfg.top_k, cfg.num_experts, sms)
        fc1_fn = fc1.compiled_kernel(
            fc1_args, op=fc1_op, grid_x=fc1_grid, sm_version=self.sm_version
        )
        fc1_fn(*fc1_args)

        fc2_op = bucket.fc2_op
        fc2_extra = (
            {"work_cnt": self._ce_work_cnt} if _PROD_FC2_ACCEPTS_WORK_CNT else {}
        )
        fc2_args = prod_fc2_make_args(
            bucket.q1[: t_i * cfg.top_k],
            bucket.sf1,
            weights["w2"],
            weights["w2_scale"],
            routed_i,
            meta.token_map,
            meta.token_weights,
            meta.offsets,
            weights["w2_global_scale"],
            weights["w2_input_global_scale"],
            fc2_op.cfg.epi,
            fc2_op.cfg.TILE,
            **fc2_extra,
        )
        fc2_fn = prod_fc2_compiled(
            fc2_args, op=fc2_op, grid_x=sms, sm_version=self.sm_version
        )
        fc2_fn(*fc2_args)
        return routed_i

    def run_row_band_ce(
        self,
        layer,
        x,
        ids,
        topk_weights,
        shared_out,
        bucket,
        plan,
        *,
        out=None,
    ):
        self.check_stream()
        if not isinstance(self._ce_ring, CuteDslSm120PcieCeAllReduceRing):
            raise RuntimeError("row_bands > 1 requires TP4/TP8 CE ring AllReduce")
        if out is None:
            out = self.output[: self.output_rows(bucket.tokens)]
        inputs = (
            x,
            ids,
            topk_weights,
            bucket.q1,
            bucket.sf1,
            *layer.weights.values(),
            *((shared_out,) if shared_out is not None else ()),
        )
        self._validate_out(out, bucket.tokens, inputs)
        stream = torch.cuda.current_stream(self.device)
        pending = None
        last_idx = len(bucket.slices) - 1
        for i, (r0, r1) in enumerate(bucket.slices):
            sh_i = shared_out[r0:r1] if shared_out is not None else None
            reserve = 0 if i == 0 else FC2_COLBAND_RESERVE_SMS
            routed_i = self._run_row_band_mb(
                layer,
                x[r0:r1],
                ids[r0:r1],
                topk_weights[r0:r1],
                sh_i,
                bucket,
                plan,
                i & 1,
                reserve_sms=reserve,
                stream=stream,
            )
            if pending is not None:
                ev_c, ev_m = pending
                stream.wait_event(ev_c)
                stream.wait_event(ev_m)
                pending = None
            pending = self._ce_ring.run_row_band_async(
                routed_i,
                out[r0:r1],
                caller_stream=stream,
                overlapped=(i < last_idx),
            )
        for t in (*inputs, out, *self._internal()):
            t.record_stream(stream)
        return out

    def warmup(self, layer, bucket, plan):
        cfg, weights = self.config, layer.weights
        ce_ring = is_ce_ring_plan(plan)
        row_bands = plan_row_bands(plan)
        shared = bucket.dummy[0]
        if row_bands > 1:
            error = None
            try:
                fc1_op = bucket.fc1_op
                fc1_wc = getattr(self, "fc1_work_cnt", None)
                need_fc1_wc = (
                    _FC1_ACCEPTS_WORK_CNT
                    and fc1_wc is not None
                    and not fc1.is_swapab(bucket.tile)
                    and bucket.fc1_work[0] is None
                )
                fc1_extra = {"work_cnt": fc1_wc} if need_fc1_wc else {}
                for t_i, meta in bucket.metas.items():
                    q0_i = bucket.q0[:t_i] if bucket.gather else meta.q_out
                    sf0_i = bucket.sf0[:t_i] if bucket.gather else meta.scale_out
                    fc1_wl = (
                        (meta.worklist, meta.workcount)
                        if bucket.gather and bucket.tile[0] == 8
                        else bucket.fc1_work
                    )
                    sample = fc1.make_args(
                        q0_i,
                        sf0_i,
                        weights["w1"],
                        weights["w1_scale"],
                        bucket.q1[: t_i * cfg.top_k],
                        bucket.sf1,
                        meta.offsets,
                        weights["w1_global_scale"],
                        weights["w1_input_global_scale"],
                        weights["w2_input_global_scale"],
                        fc1_op.cfg.epi,
                        fc1_op.cfg.TILE,
                        token_map=meta.token_map if bucket.gather else None,
                        worklist=fc1_wl[0],
                        workcount=fc1_wl[1],
                        **fc1_extra,
                    )
                    for sms in (
                        self.num_sms,
                        max(1, self.num_sms - FC2_COLBAND_RESERVE_SMS),
                    ):
                        fc1.compiled_kernel(
                            sample,
                            op=fc1_op,
                            grid_x=fc1_op.get_grid_size(
                                t_i * cfg.top_k, cfg.num_experts, sms
                            ),
                            sm_version=self.sm_version,
                        )
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
            self._phase(error, "compiling FC1")
            self._ensure_ce_ring()
            error = None
            try:
                fc2_op = bucket.fc2_op
                fc2_extra = (
                    {"work_cnt": self._ce_work_cnt}
                    if _PROD_FC2_ACCEPTS_WORK_CNT
                    else {}
                )
                for t_i, meta in bucket.metas.items():
                    fc2_args = prod_fc2_make_args(
                        bucket.q1[: t_i * cfg.top_k],
                        bucket.sf1,
                        weights["w2"],
                        weights["w2_scale"],
                        self._ce_routed[:t_i],
                        meta.token_map,
                        meta.token_weights,
                        meta.offsets,
                        weights["w2_global_scale"],
                        weights["w2_input_global_scale"],
                        fc2_op.cfg.epi,
                        fc2_op.cfg.TILE,
                        **fc2_extra,
                    )
                    for sms in (
                        self.num_sms,
                        max(1, self.num_sms - FC2_COLBAND_RESERVE_SMS),
                    ):
                        prod_fc2_compiled(
                            fc2_args,
                            op=fc2_op,
                            grid_x=sms,
                            sm_version=self.sm_version,
                        )
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
            self._phase(error, "compiling warmed kernels")
            self.run_row_band_ce(layer, *bucket.dummy, shared, bucket, plan)
            torch.cuda.synchronize(self.device)
            return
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
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        self._phase(error, "compiling FC1")
        if ce_ring:
            self._ensure_ce_ring()
        error = None
        try:
            if ce_ring:
                self._compile_ce_ring(weights, bucket, plan)
            else:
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
            if ce_ring:
                layer._prefix(*bucket.dummy, bucket, plan, shared_out=shared)
            else:
                layer._prefix(*bucket.dummy, bucket, plan)
            torch.cuda.synchronize(self.device)
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        self._phase(error, "warming the prefix")
        if ce_ring:
            self.run_fc2_ce_ring(weights, bucket, plan, shared)
        else:
            self.run_fc2_tp_fusion(weights, bucket, plan, shared)
        torch.cuda.synchronize(self.device)

    def destroy(self):
        if self._closed:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("destroy must run outside CUDA Graph capture")
        self._retired = True
        with torch.cuda.device(self.device):
            if self._ce_ring is not None:
                self._ce_ring.destroy()
                self._ce_ring = None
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
                "_comm_peer_ptrs",
                "_local_ipc",
                "_zero_shared",
                "_ce_routed",
                "_ce_work_cnt",
                "_ce_band_done",
                "_ce_band_ready",
                "_ce_band_tiles_total",
            ):
                if hasattr(self, name):
                    setattr(self, name, None)
            self._ops.clear()
            self._prepared, self._ce_prepared, self._closed = None, None, True
