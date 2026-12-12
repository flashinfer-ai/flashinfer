# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Public NVFP4 FC2 finalize, shared-add and TP all-reduce entry with IPC workspace."""

import json
import math
import socket
from statistics import median

import cutlass.cute as cute
import torch
import torch.distributed as dist
from cuda.bindings import driver as cuda
from flashinfer.comm import pack_strided_memory
from flashinfer.comm.cuda_ipc import create_shared_buffer, free_shared_buffer
from flashinfer.comm.pcie_ipc_collectives._lifecycle import (
    bind_stream,
    joint_check,
    release_workspace,
)
from flashinfer.utils import ceil_div

from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.heuristic import (
    tile_count,
)
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_epilogue import (
    EpiMethod,
)
from .kernel_moe_fp4_fc2_ar_fusion import (
    RELEASE_COLUMNS,
    CuteDslSm120MoeNvfp4Fc2ArFusion,
    make_args,
    make_cfg,
)
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_fc2_finalize import (
    _validate_inputs,
)
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_q0_route_triton import (
    _overlaps,
    prepare_nvfp4_worklist,
)


class Nvfp4Fc2ArFusionWorkspace:
    """Collective, fixed-capacity state for one ordered CUDA stream."""

    def __init__(self, group, max_num_tokens, hidden_size, *, device=None):
        """NCCL callers need a rank-local current device to report invalid device arguments."""
        if not dist.is_initialized():
            raise RuntimeError(
                "the TP process group must be initialized before creating the workspace"
            )
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        if self.rank < 0:
            raise ValueError("the caller is not a member of the TP process group")
        self._handle, self._ipc_ptrs, self._local_ipc = None, None, None
        self._stream, self._closed, self._cleanup_failed = None, False, False
        self._prepared = None
        self._tuned = {}
        self.max_num_tokens, self.hidden_size = max_num_tokens, hidden_size
        error = None
        device_valid = False
        try:
            self.device = (
                torch.device("cuda", torch.cuda.current_device())
                if device is None
                else torch.device("cuda", device)
                if isinstance(device, int)
                else torch.device(device)
            )
            if self.device.type != "cuda":
                raise ValueError("workspace device must be CUDA")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            with torch.cuda.device(self.device):
                device_valid = True
                if self.world_size not in (2, 4):
                    raise ValueError(
                        "FC2 AR fusion requires a two- or four-rank TP group"
                    )
                if type(max_num_tokens) is not int or max_num_tokens <= 0:
                    raise ValueError("max_num_tokens must be a positive integer")
                if (
                    type(hidden_size) is not int
                    or hidden_size <= 0
                    or hidden_size % 128
                ):
                    raise ValueError("hidden_size must be a positive multiple of 128")
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "create the IPC workspace before CUDA Graph capture"
                    )
                properties = torch.cuda.get_device_properties(self.device)
                if (properties.major, properties.minor) != (12, 0):
                    raise ValueError("FC2 AR fusion requires SM120")
                self.num_sms = properties.multi_processor_count
                self.sm_version = f"sm_{properties.major}{properties.minor}"
            self.capacity_packs = max_num_tokens * (hidden_size // 8)
            if self.capacity_packs >= 2147483647:
                raise ValueError(
                    "workspace capacity exceeds the protocol's 32-bit index range"
                )
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        local = dict(
            error=error,
            world_size=self.world_size,
            max_num_tokens=max_num_tokens,
            hidden_size=hidden_size,
            host=socket.gethostname(),
            num_sms=getattr(self, "num_sms", None),
        )
        if device_valid:
            with torch.cuda.device(self.device):
                joint_check(
                    group,
                    self.world_size,
                    local,
                    "validating construction",
                    collective_name="NVFP4 FC2 AR fusion",
                )
        else:
            joint_check(
                group,
                self.world_size,
                local,
                "validating construction",
                collective_name="NVFP4 FC2 AR fusion",
            )
        with torch.cuda.device(self.device):
            nbytes = 2 * self.world_size * self.capacity_packs * 16
            self._ipc_ptrs = create_shared_buffer(nbytes, group=group)
            try:
                self._local_ipc = pack_strided_memory(
                    self._ipc_ptrs[self.rank],
                    nbytes,
                    nbytes,
                    1,
                    torch.int32,
                    self.device.index,
                    owner=self,
                ).view(-1)
                self._local_ipc.zero_()
                self.peer_ptrs = torch.tensor(
                    self._ipc_ptrs, dtype=torch.int64, device=self.device
                )
                self.routed = torch.empty(
                    max_num_tokens,
                    hidden_size,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                self.output = torch.empty_like(self.routed)
                groups = ceil_div(hidden_size, 128)
                self.ready = torch.zeros(groups, dtype=torch.int32, device=self.device)
                self.completed = torch.zeros_like(self.ready)
                self.epoch = torch.tensor(
                    [0, self.rank], dtype=torch.int32, device=self.device
                )
                torch.cuda.synchronize(self.device)
                error = None
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
            try:
                joint_check(
                    group,
                    self.world_size,
                    dict(error=error),
                    "binding protocol buffers",
                    collective_name="NVFP4 FC2 AR fusion",
                )
            except Exception:
                release_workspace(self, dispose=None, free=free_shared_buffer)
                self._local_ipc, self._closed = None, True
                raise

    def _check_stream(self):
        if self._closed or self._cleanup_failed or self._ipc_ptrs is None:
            raise RuntimeError("FC2 AR fusion workspace is not available")
        self._stream = bind_stream(self.device, self._stream, "FC2 AR fusion")

    def rebind_stream(self):
        """Assert that prior uses completed before the next stream takes ownership."""
        if self._closed or self._cleanup_failed:
            raise RuntimeError("FC2 AR fusion workspace is not available")
        self._stream = None

    def _preparation_key(self, num_tokens):
        stream = torch.cuda.current_stream(self.device).cuda_stream
        capture_id = None
        if torch.cuda.is_current_stream_capturing():
            result, status, capture_id = cuda.cuStreamGetCaptureInfo(
                cuda.CUstream(stream)
            )[:3]
            if (
                result != cuda.CUresult.CUDA_SUCCESS
                or status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
            ):
                raise RuntimeError(
                    "could not identify the FC2 AR fusion CUDA Graph capture"
                )
            capture_id = int(capture_id)
        return num_tokens, capture_id, stream

    def _check_route_preparation(self, num_tokens, device, tensors):
        if device != self.device:
            raise ValueError(
                "route metadata and FC2 AR workspace must be on the same device"
            )
        if type(num_tokens) is not int or num_tokens <= 0:
            raise ValueError("route num_tokens must be a positive integer")
        if num_tokens > self.max_num_tokens:
            raise ValueError("route token count exceeds FC2 AR workspace capacity")
        self._check_stream()
        internal = (
            self.routed,
            self.output,
            self.completed,
            self.ready,
            self.epoch,
            self.peer_ptrs,
            self._local_ipc,
        )
        if any(_overlaps(value, target) for value in tensors for target in internal):
            raise ValueError("route metadata must not alias FC2 AR workspace buffers")
        _validate_ipc_aliases(tensors, self)

    def _mark_prepared(self, num_tokens, tile_m=8):
        self._prepared = (*self._preparation_key(num_tokens), tile_m)
        stream = torch.cuda.current_stream(self.device)
        for value in (self.routed, self.completed, self.ready, self.epoch):
            value.record_stream(stream)

    def _consume_preparation(self, num_tokens, tile_m=8):
        if self._prepared != (*self._preparation_key(num_tokens), tile_m):
            raise RuntimeError(
                "prepare FC2 AR in route metadata on the same stream and CUDA Graph capture with the selected tile_m before each call"
            )
        self._prepared = None

    def destroy(self):
        """Collectively retire GPU users and release the CUDA IPC mappings."""
        if self._closed:
            return
        if self._cleanup_failed:
            raise RuntimeError(
                "a previous workspace release failed; protocol state is retired"
            )
        try:
            with torch.cuda.device(self.device):
                release_workspace(self, dispose=None, free=free_shared_buffer)
        except Exception:
            self._cleanup_failed = True
            raise
        self._local_ipc = None
        self._prepared = None
        self._closed = True


TILES = ((8, 128), (16, 128))
BK = 128
DEFAULT_EPI = EpiMethod.WG_SCATTER
TACTICS = tuple(
    (bm, bn, DEFAULT_EPI, width) for bm, bn in TILES for width in RELEASE_COLUMNS
)


class CuteDslSm120GroupedNvfp4Fc2ArFusionOp:
    TILES = TILES

    def __init__(
        self,
        n: int,
        k: int,
        tile,
        epi: EpiMethod = DEFAULT_EPI,
        release_columns=1024,
        power_two_layout=True,
        enable_pdl=False,
        world_size=4,
    ):
        if type(world_size) is not int or world_size not in (2, 4):
            raise ValueError("world_size must be 2 or 4")
        self.world_size = world_size
        if not self.can_implement(
            n=n, k=k, tile=tile, epi=epi, release_columns=release_columns
        ):
            raise TypeError(
                f"{type(self).__name__}: unsupported n={n} k={k} tile={tuple(tile)} "
                f"epi={epi} release_columns={release_columns}"
            )
        self.n, self.k, self.tile = n, k, tuple(tile)
        self.epi, self.release_columns = epi, release_columns
        self.power_two_layout, self.enable_pdl = power_two_layout, enable_pdl
        self.ab_stage = 4
        self.tactic = (self.tile[0], self.tile[1], epi, release_columns)
        self.cfg = make_cfg(
            self.tile,
            self.ab_stage,
            release_columns,
            power_two_layout,
            enable_pdl,
            world_size,
        )

    @classmethod
    def can_implement(
        cls, *, n: int, k: int, tile, epi: EpiMethod = DEFAULT_EPI, release_columns=1024
    ) -> bool:
        return (
            tuple(tile)[:2] in cls.TILES
            and tuple(tile)[2] == BK
            and epi == DEFAULT_EPI
            and release_columns in RELEASE_COLUMNS
            and n > 0
            and n % 128 == 0
            and k > 0
            and k % BK == 0
        )

    def build(self, grid_x: int):
        return CuteDslSm120MoeNvfp4Fc2ArFusion(
            self.cfg,
            grid_x,
            self.release_columns,
            self.power_two_layout,
            self.world_size,
        )


def split_tactic(tactic):
    bm, bn, epi, release_columns = tactic
    return (bm, bn, BK), epi, release_columns


_COMPILED: dict = {}


def compiled_kernel(sample_args, *, op, grid_x, sm_version):
    key = (
        op.tactic,
        op.power_two_layout,
        op.enable_pdl,
        grid_x,
        sm_version,
        op.world_size,
    )
    hit = _COMPILED.get(key)
    if hit is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "warm up this FC2 AR fusion tactic before CUDA Graph capture"
            )
        hit = cute.compile(op.build(grid_x), *sample_args)
        _COMPILED[key] = hit
    return hit


def select_tactic(
    *,
    total_rows: int,
    n: int,
    k: int,
    num_experts: int,
    num_tokens: int,
    num_sms: int,
    workspace=None,
    enable_pdl=False,
):
    """Choose before generating the worklist; a coordinated tuned result takes precedence."""
    if (
        any(
            type(value) is not int or value <= 0
            for value in (total_rows, n, k, num_experts, num_tokens, num_sms)
        )
        or n % 128
        or k % BK
    ):
        raise ValueError("positive aligned shapes and SM count required")
    key = (total_rows, n, k, num_experts, num_tokens, num_sms, enable_pdl)
    if workspace is not None and key in workspace._tuned:
        return workspace._tuned[key]
    groups = {
        bm: tile_count(
            total_rows=total_rows, n=128, num_experts=num_experts, bm=bm, bn=128
        )
        for bm, _ in TILES
    }
    bn = TILES[0][1]
    tiles = {bm: groups[bm] * ceil_div(n, bn) for bm in groups}
    padded = {bm: groups[bm] * bm for bm in groups}
    waves = {bm: ceil_div(tiles[bm], num_sms) for bm in groups}
    bm = (
        16
        if padded[16] <= padded[8]
        and tiles[16] <= tiles[8]
        and waves[16] <= waves[8]
        and tiles[16] >= num_sms
        else 8
    )
    columns = max(ceil_div(n * BK, k), ceil_div(num_sms, groups[bm]) * bn)
    width = next(
        (width for width in RELEASE_COLUMNS if width >= columns), RELEASE_COLUMNS[-1]
    )
    pack_elements, warp_lanes = 8, 32
    for candidate in RELEASE_COLUMNS:
        if candidate >= width:
            break
        band_columns = min(candidate, n)
        compute_tiles = groups[bm] * ceil_div(band_columns, bn)
        push_warps = ceil_div(num_tokens * band_columns, pack_elements * warp_lanes)
        if compute_tiles >= num_sms and push_warps >= num_sms:
            width = candidate
            break
    return bm, bn, DEFAULT_EPI, width


def tune_tactic(
    a_q,
    a_scale,
    b_q,
    b_scale,
    m_indptr,
    src_token,
    pair_scales,
    weight_global_scale,
    input_global_scale,
    num_tokens,
    shared_out,
    workspace,
    *,
    enable_pdl=False,
    warmup=5,
    repeat=20,
    force=False,
    tune_group=None,
):
    """Collectively warm up and tune real inputs before route metadata and Graph capture."""
    if not isinstance(workspace, Nvfp4Fc2ArFusionWorkspace):
        raise TypeError("workspace must be Nvfp4Fc2ArFusionWorkspace")
    from flashinfer.autotuner import AutoTuner, autotune

    inputs = (
        a_q,
        a_scale,
        b_q,
        b_scale,
        m_indptr,
        src_token,
        pair_scales,
        weight_global_scale,
        input_global_scale,
        num_tokens,
        shared_out,
    )
    with torch.cuda.device(workspace.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("tune FC2 AR fusion before CUDA Graph capture")
        error, ranks = None, None
        group = workspace.group if tune_group is None else tune_group
        try:
            if type(force) is not bool:
                raise TypeError("force must be bool")
            if dist.get_backend(group) != "gloo":
                raise ValueError(
                    "pass a Gloo tune_group with the workspace's ordered TP ranks"
                )
            ranks = dist.get_process_group_ranks(group)
            if ranks != dist.get_process_group_ranks(workspace.group):
                raise ValueError(
                    "tune_group must contain the workspace's ordered TP ranks"
                )
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        joint_check(
            workspace.group,
            workspace.world_size,
            dict(
                error=error, force=force if type(force) is bool else None, ranks=ranks
            ),
            "validating tuning group",
            collective_name="NVFP4 FC2 AR tuning",
        )
        runner = _Fc2ArFusionRunner(
            inputs, workspace, enable_pdl, warmup, repeat, group
        )
        with autotune():
            return AutoTuner.get().choose_with_protocol(
                "cute_dsl_sm12x_fc2_ar_fusion_nvfp4", runner, force_tune=force
            )


def _validate_work_capacity(total_rows, num_tokens, n, release_columns):
    if total_rows * max(ceil_div(n, 128), ceil_div(release_columns, 128)) >= 2147483647:
        raise ValueError("FC2 work capacity exceeds the scheduler's 32-bit index range")
    if num_tokens * ceil_div(release_columns, 8) >= 2147483647:
        raise ValueError("column-band capacity exceeds the communication index range")


def _validate_ipc_aliases(tensors, workspace):
    nbytes = 2 * workspace.world_size * workspace.capacity_packs * 16
    for value in tensors:
        if value.numel():
            begin = value.data_ptr()
            end = begin + value.numel() * value.element_size()
            if any(
                pointer < end and begin < pointer + nbytes
                for pointer in workspace._ipc_ptrs
            ):
                raise ValueError(
                    "inputs and output must not alias workspace IPC allocations"
                )


def cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
    a_q,
    a_scale,
    b_q,
    b_scale,
    m_indptr,
    src_token,
    pair_scales,
    weight_global_scale,
    input_global_scale,
    num_tokens: int,
    shared_out,
    workspace: Nvfp4Fc2ArFusionWorkspace,
    tile=None,
    epi: EpiMethod = DEFAULT_EPI,
    release_columns=None,
    enable_pdl: bool = False,
    *,
    out=None,
    worklist=None,
    workcount=None,
):
    """Finalize and all-reduce after same-stream route metadata prepared this workspace for this call."""
    if not isinstance(workspace, Nvfp4Fc2ArFusionWorkspace):
        raise TypeError("workspace must be Nvfp4Fc2ArFusionWorkspace")
    if type(num_tokens) is not int or num_tokens <= 0:
        raise ValueError("num_tokens must be a positive integer")
    if release_columns is not None and (
        type(release_columns) is not int or release_columns not in RELEASE_COLUMNS
    ):
        raise TypeError("unsupported release_columns; expected 512, 1024 or 2048")
    if type(enable_pdl) is not bool:
        raise TypeError("enable_pdl must be bool")
    if tile is not None and (
        not isinstance(tile, (tuple, list))
        or len(tile) != 3
        or any(type(value) is not int for value in tile)
    ):
        raise TypeError("tile must contain three integers")
    if not isinstance(epi, EpiMethod) or epi != DEFAULT_EPI:
        raise TypeError("unsupported epilogue for FC2 AR fusion")
    values = (
        a_q,
        a_scale,
        b_q,
        b_scale,
        m_indptr,
        src_token,
        pair_scales,
        weight_global_scale,
        input_global_scale,
        shared_out,
    )
    names = (
        "a_q",
        "a_scale",
        "b_q",
        "b_scale",
        "m_indptr",
        "src_token",
        "pair_scales",
        "weight_global_scale",
        "input_global_scale",
        "shared_out",
    )
    for name, value in zip(names, values, strict=True):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
    if out is not None and not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    if worklist is None or workcount is None:
        raise ValueError(
            "pass the current GPU worklist and workcount for the selected tile_m from route metadata"
        )
    if not isinstance(worklist, torch.Tensor) or not isinstance(
        workcount, torch.Tensor
    ):
        raise TypeError("worklist and workcount must be torch.Tensor")
    _validate_inputs(
        a_q,
        a_scale,
        b_q,
        b_scale,
        m_indptr,
        src_token,
        pair_scales,
        weight_global_scale,
        input_global_scale,
        num_tokens,
    )
    if a_q.shape[0] == 0:
        raise ValueError("a_q must contain at least one packed routed row")
    if workspace.device != a_q.device:
        raise ValueError("workspace and FC2 inputs must be on the same device")
    if num_tokens > workspace.max_num_tokens:
        raise ValueError("num_tokens exceeds workspace capacity")
    n, k = int(b_q.shape[1]), int(b_q.shape[2]) * 2
    if int(b_q.shape[0]) <= 0:
        raise ValueError("num_experts must be positive")
    if n != workspace.hidden_size:
        raise ValueError("workspace hidden_size must match the FC2 output width")
    if (
        shared_out.device != a_q.device
        or shared_out.dtype != torch.bfloat16
        or tuple(shared_out.shape) != (num_tokens, n)
        or not shared_out.is_contiguous()
    ):
        raise ValueError(
            "shared_out must be contiguous CUDA bfloat16[num_tokens, hidden_size]"
        )
    if (
        m_indptr.dtype != torch.int32
        or src_token.dtype != torch.int32
        or pair_scales.dtype != torch.float32
    ):
        raise TypeError(
            "routing inputs must use int32 offsets/token indices and float32 weights"
        )
    if tile is None or release_columns is None:
        selected = select_tactic(
            total_rows=int(a_q.shape[0]),
            n=n,
            k=k,
            num_experts=int(b_q.shape[0]),
            num_tokens=num_tokens,
            num_sms=workspace.num_sms,
            workspace=workspace,
            enable_pdl=enable_pdl,
        )
        if tile is None:
            bm = selected[0] if workspace._prepared is None else workspace._prepared[-1]
            tile = (bm, selected[1], BK)
        if release_columns is None:
            release_columns = selected[3]
    _validate_work_capacity(int(a_q.shape[0]), num_tokens, n, release_columns)
    inputs = (
        a_q,
        a_scale,
        b_q,
        b_scale,
        m_indptr,
        src_token,
        pair_scales,
        weight_global_scale,
        input_global_scale,
        shared_out,
    )
    with torch.cuda.device(a_q.device):
        workspace._check_stream()
        routed = workspace.routed[:num_tokens]
        if out is None:
            out = workspace.output[:num_tokens]
        if (
            out.device != a_q.device
            or out.dtype != torch.bfloat16
            or tuple(out.shape) != (num_tokens, n)
            or not out.is_contiguous()
        ):
            raise ValueError(
                "out must be contiguous CUDA bfloat16[num_tokens, hidden_size]"
            )
        if any(
            value.numel() and value.data_ptr() % 16
            for value in (
                a_q,
                a_scale,
                b_q,
                b_scale,
                src_token,
                pair_scales,
                shared_out,
                out,
            )
        ):
            raise ValueError(
                "FC2 operands, routing vectors, shared_out and out require 16-byte base alignment"
            )
        internal = (
            workspace.routed,
            workspace.peer_ptrs,
            workspace.ready,
            workspace.completed,
            workspace.epoch,
            workspace._local_ipc,
        )
        if any(
            _overlaps(out, value) for value in (*inputs, worklist, workcount, *internal)
        ):
            raise ValueError("out must not alias an input or workspace protocol buffer")
        if any(_overlaps(source, value) for source in inputs for value in internal):
            raise ValueError(
                "inputs must not alias workspace scratch or protocol buffers"
            )
        worklist, workcount = prepare_nvfp4_worklist(
            m_indptr,
            int(a_q.shape[0]),
            tile[0],
            worklist=worklist,
            workcount=workcount,
            tensors=(*inputs, out, *internal),
        )
        _validate_ipc_aliases((*inputs, out, worklist, workcount), workspace)
        power_two_layout = num_tokens & (num_tokens - 1) == 0 and n & (n - 1) == 0
        op = CuteDslSm120GroupedNvfp4Fc2ArFusionOp(
            n,
            k,
            tuple(tile),
            epi,
            release_columns,
            power_two_layout,
            enable_pdl,
            workspace.world_size,
        )
        args = make_args(
            a_q,
            a_scale,
            b_q,
            b_scale,
            routed,
            src_token,
            pair_scales,
            m_indptr,
            weight_global_scale,
            input_global_scale,
            op.cfg.epi,
            op.cfg.TILE,
            shared_out,
            out,
            workspace.peer_ptrs,
            workspace.ready,
            workspace.completed,
            workspace.epoch,
            worklist,
            workcount,
            workspace.capacity_packs,
            workspace.rank,
        )
        function = compiled_kernel(
            args, op=op, grid_x=workspace.num_sms, sm_version=workspace.sm_version
        )
        workspace._consume_preparation(num_tokens, tile[0])
        function(*args)
        current = torch.cuda.current_stream(a_q.device)
        for value in (
            *inputs,
            out,
            worklist,
            workcount,
            routed,
            workspace.peer_ptrs,
            workspace.ready,
            workspace.completed,
            workspace.epoch,
        ):
            value.record_stream(current)
        return out


class _Fc2ArFusionRunner:
    """Exact-input collective tuning; serving only reads the workspace cache."""

    def __init__(self, inputs, workspace, enable_pdl, warmup, repeat, tune_group=None):
        self._out = None
        self.inputs, self.workspace = inputs, workspace
        self.enable_pdl, self.warmup, self.repeat = enable_pdl, warmup, repeat
        self.group = workspace.group if tune_group is None else tune_group
        self.work = {}

    def valid_tactics(self, inputs):
        n, k = int(inputs[2].shape[1]), int(inputs[2].shape[2]) * 2
        return tuple(
            tactic
            for tactic in TACTICS
            if CuteDslSm120GroupedNvfp4Fc2ArFusionOp.can_implement(
                n=n,
                k=k,
                tile=split_tactic(tactic)[0],
                epi=tactic[2],
                release_columns=tactic[3],
            )
        )

    def alloc_out(self, inputs):
        return self.workspace.output[: inputs[9]]

    def get_cache_key_extras(self, inputs):
        return (
            int(inputs[0].shape[0]),
            int(inputs[2].shape[1]),
            int(inputs[2].shape[2]) * 2,
            int(inputs[2].shape[0]),
            inputs[9],
            self.workspace.num_sms,
            self.enable_pdl,
        )

    def _joint(self, what, action):
        value, error = None, None
        try:
            value = action()
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        joint_check(
            self.group,
            self.workspace.world_size,
            dict(error=error),
            what,
            collective_name="NVFP4 FC2 AR tuning",
        )
        return value

    def _validate(self):
        inputs, workspace = self.inputs, self.workspace
        if type(inputs[9]) is not int or inputs[9] <= 0:
            raise ValueError("num_tokens must be a positive integer")
        _validate_inputs(*inputs[:10])
        if (
            inputs[4].dtype != torch.int32
            or inputs[5].dtype != torch.int32
            or inputs[6].dtype != torch.float32
        ):
            raise TypeError(
                "routing inputs must use int32 offsets/token indices and float32 weights"
            )
        shared, tokens = inputs[10], inputs[9]
        n = int(inputs[2].shape[1])
        if (
            type(tokens) is not int
            or tokens <= 0
            or inputs[0].shape[0] == 0
            or n != workspace.hidden_size
        ):
            raise ValueError(
                "tuning requires nonempty FC2 inputs matching the workspace"
            )
        if (
            not isinstance(shared, torch.Tensor)
            or shared.device != workspace.device
            or shared.dtype != torch.bfloat16
            or tuple(shared.shape) != (tokens, n)
            or not shared.is_contiguous()
        ):
            raise ValueError(
                "shared_out must be contiguous CUDA bfloat16[num_tokens, hidden_size]"
            )
        if type(self.enable_pdl) is not bool:
            raise TypeError("enable_pdl must be bool")
        if any(
            type(value) is not int or value <= 0 for value in (self.warmup, self.repeat)
        ):
            raise ValueError("warmup and repeat must be positive integers")
        workspace._check_route_preparation(
            tokens, inputs[0].device, (*inputs[:9], shared)
        )
        if any(
            value.numel() and value.data_ptr() % 16
            for value in (
                inputs[0],
                inputs[1],
                inputs[2],
                inputs[3],
                inputs[5],
                inputs[6],
                shared,
            )
        ):
            raise ValueError("tuning operands require 16-byte alignment")
        _validate_work_capacity(
            int(inputs[0].shape[0]), tokens, n, max(RELEASE_COLUMNS)
        )
        return self.get_cache_key_extras(inputs)

    def _allocate(self):
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_q0_route_triton import (
            make_nvfp4_worklist_workspace,
        )

        self._out = self.alloc_out(self.inputs)
        self.latency = torch.empty((), dtype=torch.float64, device="cpu")
        rows, _, _, experts, _, _, _ = self.key
        for bm in {tactic[0] for tactic in self.candidates}:
            self.work[bm] = make_nvfp4_worklist_workspace(
                rows, experts, bm, self.workspace.device
            )

    def _prepare(self, tactic):
        from .moe_fp4_route_prepare import build_nvfp4_worklist

        worklist, workcount = self.work[tactic[0]]
        build_nvfp4_worklist(
            self.inputs[4],
            worklist,
            workcount,
            tactic[0],
            total_rows=int(self.inputs[0].shape[0]),
            prepare_fc2_ar=True,
            fc2_ar_workspace=self.workspace,
            num_tokens=self.inputs[9],
        )
        return worklist, workcount

    def _compile(self, tactic):
        inputs, workspace = self.inputs, self.workspace
        tile, epi, width = split_tactic(tactic)
        worklist, workcount = self._prepare(tactic)
        power = (
            inputs[9] & (inputs[9] - 1) == 0 and self.key[1] & (self.key[1] - 1) == 0
        )
        op = CuteDslSm120GroupedNvfp4Fc2ArFusionOp(
            self.key[1],
            self.key[2],
            tile,
            epi,
            width,
            power,
            self.enable_pdl,
            workspace.world_size,
        )
        args = make_args(
            inputs[0],
            inputs[1],
            inputs[2],
            inputs[3],
            workspace.routed[: inputs[9]],
            inputs[5],
            inputs[6],
            inputs[4],
            inputs[7],
            inputs[8],
            op.cfg.epi,
            op.cfg.TILE,
            inputs[10],
            self._out,
            workspace.peer_ptrs,
            workspace.ready,
            workspace.completed,
            workspace.epoch,
            worklist,
            workcount,
            workspace.capacity_packs,
            workspace.rank,
        )
        compiled_kernel(
            args, op=op, grid_x=workspace.num_sms, sm_version=workspace.sm_version
        )

    def launch(self, inputs, out, tactic):
        worklist, workcount = self._prepare(tactic)
        tile, epi, width = split_tactic(tactic)
        cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
            *inputs,
            self.workspace,
            tile=tile,
            epi=epi,
            release_columns=width,
            enable_pdl=self.enable_pdl,
            out=out,
            worklist=worklist,
            workcount=workcount,
        )

    def _capture(self, tactic, calls):
        graph = torch.cuda.CUDAGraph()
        start, end = (
            torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)
        )
        with torch.cuda.graph(graph):
            start.record()
            for _ in range(calls):
                self.launch(self.inputs, self._out, tactic)
            end.record()
        return graph, start, end

    def _elapsed(self, graph, calls):
        graph[2].synchronize()
        elapsed = graph[1].elapsed_time(graph[2]) * 1000 / calls
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError("invalid FC2 AR tuning duration")
        return elapsed

    def _measure(self, graph, calls):
        dist.barrier(group=self.group)
        self._joint("submitting timed graph", graph[0].replay)
        local_us = self._joint(
            "reading timed graph", lambda: self._elapsed(graph, calls)
        )
        self._joint("staging timing value", lambda: self.latency.fill_(local_us))
        dist.all_reduce(self.latency, op=dist.ReduceOp.MAX, group=self.group)
        return float(self.latency.item())

    def run(self, context):
        from flashinfer.autotuner.protocol import TuningResult

        self.key = self._joint("validating inputs", self._validate)
        self.candidates = self._joint(
            "enumerating candidates", lambda: self.valid_tactics(self.inputs)
        )
        policy = context.measurement_policy
        calls = 20
        error = None
        if context.tuning_buckets is not None or context.round_up:
            error = (
                "FC2 AR tuning requires exact real routing; bucketing is not supported"
            )
        if context.cuda_graph_profile_replays is not None:
            error = "FC2 AR tuning does not support the graph replay override"
        if not self.candidates:
            error = "no legal FC2 AR fusion tactics for these inputs"
        if policy is not None and (
            policy.execution_mode not in ("auto", "cuda_graph")
            or policy.cold_l2 is True
            or policy.timer != "events"
            or policy.graph_timing not in (None, "amortized")
        ):
            error = "FC2 AR tuning supports warm CUDA Graph event timing only"
        if type(calls) is not int or calls <= 0:
            error = "graph replay count must be a positive integer"
        signature = [(bm, bn, width) for bm, bn, _, width in self.candidates]
        joint_check(
            self.group,
            self.workspace.world_size,
            dict(
                error=error,
                shape=self.key,
                candidates=signature,
                warmup=self.warmup,
                repeat=self.repeat,
                calls=calls,
                policy=repr(policy),
                skipped=context.skipped,
                enabled=context.tuning_enabled,
                force=context.force_tune,
            ),
            "agreeing on candidates and policy",
            collective_name="NVFP4 FC2 AR tuning",
        )
        fallback = select_tactic(
            total_rows=self.key[0],
            n=self.key[1],
            k=self.key[2],
            num_experts=self.key[3],
            num_tokens=self.key[4],
            num_sms=self.key[5],
        )
        if context.skipped:
            self.workspace._tuned.pop(self.key, None)
            return TuningResult(fallback)
        uuids = [None] * self.workspace.world_size
        uuid = self._joint(
            "getting device placement",
            lambda: str(torch.cuda.get_device_properties(self.workspace.device).uuid),
        )
        dist.all_gather_object(uuids, uuid, group=self.group)
        record_key = json.dumps(
            (
                1,
                self.key,
                uuids,
                self.workspace.max_num_tokens,
                calls,
                self.warmup,
                self.repeat,
                repr(policy),
            ),
            separators=(",", ":"),
        )
        cached = self._joint("loading tuned record", lambda: context.lookup(record_key))
        valid = (
            isinstance(cached, dict)
            and cached.get("version") == 1
            and cached.get("tactic") in [list(tactic) for tactic in signature]
        )
        entries = joint_check(
            self.group,
            self.workspace.world_size,
            dict(error=None, record=cached if valid else None),
            "agreeing on cached result",
            collective_name="NVFP4 FC2 AR tuning",
            require_identical=False,
        )
        hit = (
            valid
            and all(entry["record"] == cached for entry in entries)
            and not context.force_tune
        )
        if not hit and not context.tuning_enabled:
            self.workspace._tuned.pop(self.key, None)
            return TuningResult(fallback)
        self._joint("allocating tuning buffers", self._allocate)
        candidates = (
            (
                (
                    cached["tactic"][0],
                    cached["tactic"][1],
                    DEFAULT_EPI,
                    cached["tactic"][2],
                ),
            )
            if hit
            else self.candidates
        )
        for tactic in candidates:
            self._joint("compiling " + str(tactic), lambda: self._compile(tactic))
            self._joint(
                "submitting warmup " + str(tactic),
                lambda: self.launch(self.inputs, self._out, tactic),
            )
            self._joint(
                "waiting for warmup " + str(tactic),
                lambda: torch.cuda.synchronize(self.workspace.device),
            )
        if hit:
            winner = candidates[0]
        else:
            graphs = {
                tactic: self._joint(
                    "capturing " + str(tactic), lambda: self._capture(tactic, calls)
                )
                for tactic in self.candidates
            }
            for _ in range(self.warmup):
                for graph in graphs.values():
                    self._joint("submitting warmup graph", graph[0].replay)
                    self._joint("waiting for warmup graph", graph[2].synchronize)
            samples = {tactic: [] for tactic in self.candidates}
            for repeat in range(self.repeat):
                order = (
                    self.candidates[repeat % len(self.candidates) :]
                    + self.candidates[: repeat % len(self.candidates)]
                )
                for tactic in order:
                    samples[tactic].append(self._measure(graphs[tactic], calls))
            winner = min(self.candidates, key=lambda tactic: median(samples[tactic]))
            cached = dict(
                version=1,
                tactic=[winner[0], winner[1], winner[3]],
                scores=[
                    dict(
                        tactic=[tactic[0], tactic[1], tactic[3]],
                        max_rank_us=values,
                        median_us=median(values),
                    )
                    for tactic, values in samples.items()
                ],
                calls=calls,
                warmup=self.warmup,
                repeat=self.repeat,
            )
            joint_check(
                self.group,
                self.workspace.world_size,
                dict(error=None, result=cached),
                "publishing tuned result",
                collective_name="NVFP4 FC2 AR tuning",
            )
            self._joint(
                "saving tuned record", lambda: context.publish(record_key, cached)
            )
        self.workspace._tuned[self.key] = winner
        return TuningResult(
            winner,
            cache_hit=hit,
            candidates=0 if hit else len(self.candidates),
            successful_candidates=0 if hit else len(self.candidates),
        )
