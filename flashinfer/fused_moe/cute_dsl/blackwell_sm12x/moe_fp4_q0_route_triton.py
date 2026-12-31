# Copyright (c) 2025 by FlashInfer team.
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
"""FP4 Q0 quantization followed by route scatter."""

from dataclasses import dataclass
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import triton
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass.cute.runtime import from_dlpack

from ....cute_dsl.fp4_common import (
    get_ptr_as_int64,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    st_global_u32,
    st_global_u64,
)
from ....quantization.quantization_cute_dsl_utils import (
    _quantize_nvfp4_from_h2x8_bfloat,
)
from ....utils import ceil_div
from ....utils import round_up as align
from ._moe_utils.moe_epilogue import sf_word_byte_offset, shfl_bfly_u32
from ._moe_utils.sm12x_blockscaled_layout import compute_padded_offset
from ._moe_utils.moe_route_meta import (
    count_expert_kernel as _count_expert_kernel,
    count_routes_kernel as _count_routes_kernel,
    prefix_cursor_kernel as _prefix_cursor_kernel,
    route_assign_decode_kernel as _route_assign_decode_kernel,
    route_assign_kernel as _route_assign_kernel,
    worklist_kernel as _worklist_kernel,
)

GRAN_K = 16
NVFP4_SF_M_ALIGN = 128
SF_COL_ALIGN = 4
DECODE_BLOCK_N = 256
PREFILL_FUSED_PREFIX_MAX_EXPERTS = 1024
SMEM_ROUTE_NUM_BLOCKS = 32
SMEM_ROUTE_MAX_EXPERTS = 512
ALIGN_BYTES = 16


@dataclass
class Nvfp4RouteMetaWorkspace:
    counts: torch.Tensor
    offsets: torch.Tensor
    expert_cursor: torch.Tensor
    token_map: torch.Tensor
    token_weights: torch.Tensor
    dst_rows: torch.Tensor
    scale_dst_rows: torch.Tensor


@dataclass
class Nvfp4PrefillRouteMetaWorkspace(Nvfp4RouteMetaWorkspace):
    block_counts: torch.Tensor
    work_cnt: torch.Tensor


@dataclass
class Nvfp4DecodeRouteMetaWorkspace(Nvfp4RouteMetaWorkspace):
    worklist: torch.Tensor
    workcount: torch.Tensor


@dataclass
class Nvfp4Q0RouteWorkspace(Nvfp4RouteMetaWorkspace):
    q_out: torch.Tensor
    scale_out: torch.Tensor


def _align_bytes(cursor: int) -> int:
    return align(cursor, ALIGN_BYTES)


def _route_meta_layout(total_pairs, num_experts):
    cursor, slices = 0, {}
    for name, count in (
        ("counts", num_experts),
        ("offsets", num_experts + 1),
        ("expert_cursor", num_experts),
        ("token_map", total_pairs),
        ("token_weights", total_pairs),
        ("dst_rows", total_pairs),
        ("scale_dst_rows", total_pairs),
    ):
        cursor = _align_bytes(cursor)
        slices[name] = (cursor, count * 4)
        cursor += count * 4
    return slices, _align_bytes(cursor)


def _workspace_layout(num_tokens, hidden_size, top_k, num_experts):
    total_pairs = num_tokens * top_k
    padded_rows = compute_padded_offset(total_pairs, num_experts, NVFP4_SF_M_ALIGN)
    padded_cols = align(hidden_size // GRAN_K, SF_COL_ALIGN)
    slices, cursor = _route_meta_layout(total_pairs, num_experts)
    slices["scale_out"] = (cursor, padded_rows * padded_cols)
    cursor += padded_rows * padded_cols
    return slices, cursor, padded_rows, padded_cols


def nvfp4_q0_route_workspace_shapes(num_tokens, hidden_size, top_k, num_experts):
    total_pairs = num_tokens * top_k
    _, workspace2_bytes, _, _ = _workspace_layout(
        num_tokens, hidden_size, top_k, num_experts
    )
    return (
        (ceil_div(total_pairs * hidden_size // 2, 2),),
        (ceil_div(workspace2_bytes, 2),),
    )


def _byte_range(tensor):
    return tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * tensor.element_size()


def _overlaps(lhs, rhs):
    l0, l1 = _byte_range(lhs)
    r0, r1 = _byte_range(rhs)
    return l0 < r1 and r0 < l1


def _validate_external(name, tensor, required, device):
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}")
    if tensor.dtype is not torch.bfloat16:
        raise TypeError(f"{name} must be bfloat16")
    if tensor.ndim != 1 or not tensor.is_contiguous():
        raise ValueError(f"{name} must be a contiguous 1D buffer")
    if tensor.data_ptr() % ALIGN_BYTES:
        raise ValueError(f"{name} must be {ALIGN_BYTES}-byte aligned")
    if tensor.numel() < required:
        raise ValueError(f"{name} has {tensor.numel()} elements, needs {required}")


def _view(raw, spec, shape, dtype):
    start, size = spec
    return raw[start : start + size].view(dtype).view(shape)


def _route_meta_views(
    raw, slices, topk_ids, num_experts
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    total_pairs = topk_ids.numel()
    return (
        _view(raw, slices["counts"], (num_experts,), torch.int32),
        _view(raw, slices["offsets"], (num_experts + 1,), torch.int32),
        _view(raw, slices["expert_cursor"], (num_experts,), torch.int32),
        _view(raw, slices["token_map"], (total_pairs,), torch.int32),
        _view(raw, slices["token_weights"], (total_pairs,), torch.float32),
        _view(raw, slices["dst_rows"], topk_ids.shape, torch.int32),
        _view(raw, slices["scale_dst_rows"], topk_ids.shape, torch.int32),
    )


def make_nvfp4_worklist_workspace(total_rows, num_experts, bm, device):
    if total_rows < 0 or num_experts <= 0 or bm <= 0:
        raise ValueError(
            "worklist requires nonnegative rows and positive experts and tile_m"
        )
    nonempty = min(total_rows, num_experts)
    capacity = max(1, ceil_div(total_rows + (bm - 1) * max(nonempty - 1, 0), bm))
    return (
        torch.empty((3, capacity), dtype=torch.int32, device=device),
        torch.empty((1,), dtype=torch.int32, device=device),
    )


def _validate_worklist(worklist, workcount, device, total_rows, num_experts, bm):
    if total_rows < 0 or num_experts <= 0 or bm <= 0:
        raise ValueError(
            "worklist requires nonnegative rows and positive experts and tile_m"
        )
    nonempty = min(total_rows, num_experts)
    required = max(1, ceil_div(total_rows + (bm - 1) * max(nonempty - 1, 0), bm))
    if (
        worklist.device != device
        or workcount.device != device
        or worklist.dtype is not torch.int32
        or workcount.dtype is not torch.int32
        or worklist.ndim != 2
        or worklist.shape[0] != 3
        or worklist.shape[1] < required
        or tuple(workcount.shape) != (1,)
        or not worklist.is_contiguous()
        or not workcount.is_contiguous()
        or worklist.data_ptr() % 4
        or workcount.data_ptr() % 4
    ):
        raise ValueError(
            "worklist and workcount do not match the tile-worklist contract"
        )
    if _overlaps(worklist, workcount):
        raise ValueError("worklist and workcount must not alias")


def build_nvfp4_worklist(offsets, worklist, workcount, bm, *, total_rows):
    if (
        offsets.device.type != "cuda"
        or offsets.dtype is not torch.int32
        or offsets.ndim != 1
        or offsets.numel() < 2
        or not offsets.is_contiguous()
        or offsets.data_ptr() % 4
    ):
        raise ValueError(
            "offsets must be a contiguous aligned CUDA int32 expert prefix"
        )
    num_experts = offsets.numel() - 1
    _validate_worklist(worklist, workcount, offsets.device, total_rows, num_experts, bm)
    if any(_overlaps(offsets, value) for value in (worklist, workcount)):
        raise ValueError("worklist outputs must not alias offsets")
    with torch.cuda.device(offsets.device):
        _worklist_kernel[(1,)](
            offsets,
            worklist,
            workcount,
            num_experts,
            worklist.shape[1],
            bm,
            triton.next_power_of_2(num_experts),
        )
        stream = torch.cuda.current_stream(offsets.device)
        for tensor in (offsets, worklist, workcount):
            tensor.record_stream(stream)


def prepare_nvfp4_worklist(
    offsets,
    total_rows,
    bm,
    *,
    worklist=None,
    workcount=None,
    tensors=(),
    implicit=False,
):
    if (worklist is None) != (workcount is None):
        raise ValueError("worklist and workcount must be provided together")
    num_experts = offsets.numel() - 1
    if worklist is None:
        if implicit:
            return None, None
        worklist, workcount = make_nvfp4_worklist_workspace(
            total_rows, num_experts, bm, offsets.device
        )
        build_nvfp4_worklist(offsets, worklist, workcount, bm, total_rows=total_rows)
    _validate_worklist(worklist, workcount, offsets.device, total_rows, num_experts, bm)
    if any(
        _overlaps(value, source)
        for value in (worklist, workcount)
        for source in (offsets, *tensors)
        if source is not None
    ):
        raise ValueError("worklist must not alias an input or output")
    if implicit:
        return None, None
    stream = torch.cuda.current_stream(offsets.device)
    for tensor in (offsets, worklist, workcount):
        tensor.record_stream(stream)
    return worklist, workcount


def make_nvfp4_route_meta_workspace(topk_ids, num_experts, *, tile_m=None):
    total_pairs = topk_ids.numel()
    slices, size = _route_meta_layout(total_pairs, num_experts)
    use_prefill_smem = (
        tile_m is None
        and num_experts <= SMEM_ROUTE_MAX_EXPERTS
        and total_pairs > DECODE_BLOCK_N
    )
    if use_prefill_smem:
        bc_off = _align_bytes(size)
        bc_bytes = SMEM_ROUTE_NUM_BLOCKS * num_experts * 4
        wc_off = _align_bytes(bc_off + bc_bytes)
        wc_bytes = 2 * 4
        size = _align_bytes(wc_off + wc_bytes)
    raw = torch.empty((size,), dtype=torch.uint8, device=topk_ids.device)
    views = _route_meta_views(raw, slices, topk_ids, num_experts)
    if tile_m is not None:
        worklist, workcount = make_nvfp4_worklist_workspace(
            total_pairs, num_experts, tile_m, topk_ids.device
        )
        return Nvfp4DecodeRouteMetaWorkspace(*views, worklist, workcount)
    if use_prefill_smem:
        block_counts = _view(
            raw, (bc_off, bc_bytes), (SMEM_ROUTE_NUM_BLOCKS, num_experts), torch.int32
        )
        work_cnt = _view(raw, (wc_off, wc_bytes), (2,), torch.int32)
        return Nvfp4PrefillRouteMetaWorkspace(*views, block_counts, work_cnt)
    return Nvfp4RouteMetaWorkspace(*views)


def make_nvfp4_q0_route_workspace(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    workspace13: Optional[torch.Tensor] = None,
    workspace2: Optional[torch.Tensor] = None,
) -> Nvfp4Q0RouteWorkspace:
    num_tokens, hidden_size = x.shape
    top_k = topk_ids.shape[1]
    total_pairs = num_tokens * top_k
    shape13, shape2 = nvfp4_q0_route_workspace_shapes(
        num_tokens, hidden_size, top_k, num_experts
    )
    slices, workspace2_bytes, padded_rows, padded_cols = _workspace_layout(
        num_tokens, hidden_size, top_k, num_experts
    )
    for name, value, required in (
        ("workspace13", workspace13, shape13[0]),
        ("workspace2", workspace2, shape2[0]),
    ):
        if value is not None:
            _validate_external(name, value, required, x.device)
    external = [value for value in (workspace13, workspace2) if value is not None]
    if len(external) == 2 and _overlaps(external[0], external[1]):
        raise ValueError("workspace13 and workspace2 must not alias")
    if any(
        _overlaps(workspace, source)
        for workspace in external
        for source in (x, topk_ids)
    ):
        raise ValueError("workspace must not alias an input")
    q_bytes = total_pairs * hidden_size // 2
    q_out = (
        torch.empty((total_pairs, hidden_size // 2), dtype=torch.uint8, device=x.device)
        if workspace13 is None
        else workspace13[: shape13[0]]
        .view(torch.uint8)[:q_bytes]
        .view(total_pairs, hidden_size // 2)
    )
    raw = (
        torch.empty((workspace2_bytes,), dtype=torch.uint8, device=x.device)
        if workspace2 is None
        else workspace2[: shape2[0]].view(torch.uint8)[:workspace2_bytes]
    )
    return Nvfp4Q0RouteWorkspace(
        *_route_meta_views(raw, slices, topk_ids, num_experts),
        q_out,
        _view(raw, slices["scale_out"], (padded_rows, padded_cols), torch.uint8),
    )


def _validate(x, topk_ids, topk_weights, num_experts, global_scale):
    if (
        any(
            value.device != x.device for value in (topk_ids, topk_weights, global_scale)
        )
        or x.device.type != "cuda"
    ):
        raise ValueError("inputs must be CUDA tensors on one device")
    if x.dtype is not torch.bfloat16:
        raise TypeError("x must be bfloat16")
    if topk_ids.dtype is not torch.int32 or topk_weights.dtype is not torch.float32:
        raise TypeError("routing dtypes must be int32 and float32")
    if global_scale.dtype is not torch.float32 or tuple(global_scale.shape) != (1,):
        raise TypeError("global_scale must be float32[1]")
    if x.ndim != 2 or topk_ids.ndim != 2 or topk_weights.ndim != 2:
        raise ValueError("x and routing tensors must be 2D")
    if topk_ids.shape != topk_weights.shape or x.shape[0] != topk_ids.shape[0]:
        raise ValueError("routing shapes mismatch")
    if num_experts <= 0 or x.shape[0] <= 0 or x.shape[1] % GRAN_K:
        raise ValueError("unsupported dimensions")


def uses_prefill_smem_route_meta(workspace, total_pairs: int, num_experts: int) -> bool:
    """True when workspace runs the CuTeDSL SMEM histogram route_meta and zeroes work_cnt[0:2]."""
    return (
        isinstance(workspace, Nvfp4PrefillRouteMetaWorkspace)
        and num_experts <= SMEM_ROUTE_MAX_EXPERTS
        and total_pairs > DECODE_BLOCK_N
    )


def validate_nvfp4_work_cnt(
    work_cnt: torch.Tensor,
    device: torch.device,
    *,
    tensors: tuple = (),
) -> torch.Tensor:
    """Validate a caller-owned pre-zeroed (1,) int32 dynamic scheduler counter.

    Caller must ensure ``work_cnt`` is zeroed before each kernel launch
    (automatically handled by ``CuteDslSm120RouteScanBlocks`` when using
    ``Nvfp4PrefillRouteMetaWorkspace``).
    """
    if (
        work_cnt.device != device
        or work_cnt.dtype is not torch.int32
        or tuple(work_cnt.shape) != (1,)
        or not work_cnt.is_contiguous()
        or work_cnt.data_ptr() % 4
    ):
        raise ValueError("work_cnt must be a contiguous aligned (1,) CUDA int32 tensor")
    if any(_overlaps(work_cnt, source) for source in tensors if source is not None):
        raise ValueError("work_cnt must not alias an input or output tensor")
    work_cnt.record_stream(torch.cuda.current_stream(device))
    return work_cnt


def _route_meta(
    topk_ids,
    topk_weights,
    num_experts,
    workspace,
    scale_out=None,
    worklist_bm=None,
    *,
    enable_pdl: bool = False,
):
    top_k, total_pairs = topk_ids.shape[1], topk_ids.numel()
    if (
        scale_out is None
        and worklist_bm is None
        and uses_prefill_smem_route_meta(workspace, total_pairs, num_experts)
    ):
        _run_cutedsl_smem_route_meta(
            topk_ids, topk_weights, num_experts, workspace, enable_pdl=bool(enable_pdl)
        )
        return
    worklist_args = {}
    if worklist_bm is not None and num_experts <= PREFILL_FUSED_PREFIX_MAX_EXPERTS:
        worklist_args = dict(
            worklist=workspace.worklist,
            workcount=workspace.workcount,
            worklist_bm=worklist_bm,
            worklist_capacity=workspace.worklist.shape[1],
        )
    if total_pairs <= DECODE_BLOCK_N:
        total_scale = 0 if scale_out is None else scale_out.numel()
        grid = max(num_experts, total_pairs, ceil_div(total_scale, DECODE_BLOCK_N))
        _route_assign_decode_kernel[(grid,)](
            topk_ids,
            topk_weights,
            workspace.offsets,
            workspace.token_map,
            workspace.token_weights,
            workspace.dst_rows,
            workspace.scale_dst_rows,
            workspace.token_weights if scale_out is None else scale_out,
            total_pairs,
            top_k,
            num_experts,
            NVFP4_SF_M_ALIGN,
            DECODE_BLOCK_N,
            total_scale,
            1 if scale_out is None else scale_out.shape[1],
            1 if scale_out is None else scale_out.stride(0),
            1 if scale_out is None else scale_out.stride(1),
            True,
            **worklist_args,
            **(
                {"block_e": triton.next_power_of_2(num_experts)}
                if worklist_args
                else {}
            ),
        )
    else:
        block_n = 256
        if num_experts <= PREFILL_FUSED_PREFIX_MAX_EXPERTS:
            workspace.counts.zero_()
            _count_routes_kernel[(ceil_div(total_pairs, block_n),)](
                topk_ids,
                workspace.counts,
                total_pairs,
                block_n,
                True,
                num_experts=num_experts,
                num_warps=4,
            )
            _prefix_cursor_kernel[(1,)](
                workspace.counts,
                workspace.offsets,
                workspace.expert_cursor,
                num_experts,
                triton.next_power_of_2(num_experts),
                **worklist_args,
                num_warps=8,
            )
        else:
            workspace.offsets[:1].zero_()
            _count_expert_kernel[(num_experts,)](
                topk_ids, workspace.counts, total_pairs, block_n
            )
            workspace.offsets[1:] = workspace.counts.cumsum(0)
            workspace.expert_cursor.copy_(workspace.offsets[:-1])
        _route_assign_kernel[(ceil_div(total_pairs, block_n),)](
            topk_ids,
            topk_weights,
            workspace.offsets,
            workspace.expert_cursor,
            workspace.token_map,
            workspace.token_weights,
            workspace.dst_rows,
            workspace.scale_dst_rows,
            total_pairs,
            top_k,
            NVFP4_SF_M_ALIGN,
            block_n,
            True,
            num_experts=num_experts,
        )
    if worklist_bm is not None and num_experts > PREFILL_FUSED_PREFIX_MAX_EXPERTS:
        build_nvfp4_worklist(
            workspace.offsets,
            workspace.worklist,
            workspace.workcount,
            worklist_bm,
            total_rows=total_pairs,
        )


def _validate_route_meta_workspace(workspace, topk_ids, topk_weights, num_experts):
    expected = (
        ("counts", (num_experts,), torch.int32),
        ("offsets", (num_experts + 1,), torch.int32),
        ("expert_cursor", (num_experts,), torch.int32),
        ("token_map", (topk_ids.numel(),), torch.int32),
        ("token_weights", (topk_ids.numel(),), torch.float32),
        ("dst_rows", topk_ids.shape, torch.int32),
        ("scale_dst_rows", topk_ids.shape, torch.int32),
    )
    if isinstance(workspace, Nvfp4PrefillRouteMetaWorkspace):
        expected += (
            ("block_counts", (SMEM_ROUTE_NUM_BLOCKS, num_experts), torch.int32),
            ("work_cnt", (2,), torch.int32),
        )
    for name, shape, dtype in expected:
        value = getattr(workspace, name)
        if (
            value.device != topk_ids.device
            or value.dtype is not dtype
            or tuple(value.shape) != tuple(shape)
            or not value.is_contiguous()
            or value.data_ptr() % 4
        ):
            raise ValueError(
                f"workspace.{name} does not match the route metadata contract"
            )
    if any(
        _overlaps(value, source)
        for value in vars(workspace).values()
        for source in (topk_ids, topk_weights)
    ):
        raise ValueError("workspace must not alias a routing input")
    ranges = sorted(_byte_range(value) for value in vars(workspace).values())
    if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:], strict=False)):
        raise ValueError("workspace fields must not overlap")


def nvfp4_route_meta_triton(
    topk_ids,
    topk_weights,
    num_experts,
    workspace=None,
    *,
    tile_m=None,
    enable_pdl: bool = False,
):
    if (
        topk_ids.dtype is not torch.int32
        or topk_weights.dtype is not torch.float32
        or topk_ids.ndim != 2
        or topk_ids.shape != topk_weights.shape
    ):
        raise TypeError("routing requires matching 2D int32 ids and float32 weights")
    if (
        not topk_ids.is_cuda
        or topk_weights.device != topk_ids.device
        or topk_ids.numel() == 0
        or num_experts <= 0
    ):
        raise ValueError(
            "routing requires nonempty CUDA inputs on one device and positive experts"
        )
    with torch.cuda.device(topk_ids.device):
        topk_ids, topk_weights = topk_ids.contiguous(), topk_weights.contiguous()
        if workspace is None:
            workspace = make_nvfp4_route_meta_workspace(
                topk_ids, num_experts, tile_m=tile_m
            )
        if tile_m is not None:
            if not isinstance(workspace, Nvfp4DecodeRouteMetaWorkspace):
                raise TypeError("tile_m requires Nvfp4DecodeRouteMetaWorkspace")
            _validate_worklist(
                workspace.worklist,
                workspace.workcount,
                topk_ids.device,
                topk_ids.numel(),
                num_experts,
                tile_m,
            )
        _validate_route_meta_workspace(workspace, topk_ids, topk_weights, num_experts)
        _route_meta(
            topk_ids,
            topk_weights,
            num_experts,
            workspace,
            worklist_bm=tile_m,
            enable_pdl=enable_pdl,
        )
        stream = torch.cuda.current_stream(topk_ids.device)
        for tensor in vars(workspace).values():
            tensor.record_stream(stream)
    return workspace.offsets, workspace.token_map, workspace.token_weights


class CuteDslSm120RouteCountBlocks:
    """Block-local SMEM histogram over topk_ids with zero global atomics."""

    def __init__(self, num_experts: int, num_blocks: int, enable_pdl: bool = True):
        self.num_experts = int(num_experts)
        self.num_blocks = int(num_blocks)
        self.enable_pdl = bool(enable_pdl)
        self.threads = 256

    @cute.jit
    def __call__(self, topk_ids: cute.Tensor, block_counts: cute.Tensor, stream):
        E = self.num_experts

        @cute.struct
        class SharedStorage:
            scnt: cute.struct.Align[cute.struct.MemRange[Int32, E], 16]

        self.storage = SharedStorage
        self.kernel(topk_ids, block_counts).launch(
            grid=[self.num_blocks, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(self, topk_ids: cute.Tensor, block_counts: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        E = Int32(self.num_experts)
        B = Int32(self.num_blocks)
        N = Int32(cute.size(topk_ids, mode=[0]))

        smem = cutlass.utils.SmemAllocator()
        stg = smem.allocate(self.storage)
        sCnt = stg.scnt.get_tensor(cute.make_layout(self.num_experts))

        e = tidx
        while e < E:
            sCnt[e] = Int32(0)
            e = e + Int32(self.threads)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        chunk = ((N + B - Int32(1)) // B + Int32(255)) & Int32(-256)
        begin = bidx * chunk
        end = cute.min(begin + chunk, N)
        idx = begin + tidx
        while idx < end:
            exp = topk_ids[idx]
            if exp >= Int32(0) and exp < E:
                cute.arch.atomic_add(sCnt.iterator + exp, Int32(1), scope="cta")
            idx = idx + Int32(self.threads)
        cute.arch.sync_threads()

        e2 = tidx
        while e2 < E:
            block_counts[bidx, e2] = sCnt[e2]
            e2 = e2 + Int32(self.threads)
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class CuteDslSm120RouteScanBlocks:
    """Single-CTA register-buffered scan over block_counts[B, E]; folds work_cnt[0:2]=0."""

    def __init__(self, num_experts: int, num_blocks: int, enable_pdl: bool = True):
        assert 0 < num_experts <= SMEM_ROUTE_MAX_EXPERTS
        self.num_experts = int(num_experts)
        self.num_blocks = int(num_blocks)
        self.enable_pdl = bool(enable_pdl)
        self.threads = 512 if num_experts > 256 else 256
        self.warps = self.threads // 32

    @cute.jit
    def __call__(
        self,
        block_counts: cute.Tensor,
        offsets: cute.Tensor,
        work_cnt: cute.Tensor,
        stream,
    ):
        W = self.warps

        @cute.struct
        class SharedStorage:
            swarp: cute.struct.Align[cute.struct.MemRange[Int32, W], 16]

        self.storage = SharedStorage
        self.kernel(block_counts, offsets, work_cnt).launch(
            grid=[1, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        block_counts: cute.Tensor,
        offsets: cute.Tensor,
        work_cnt: cute.Tensor,
    ):
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        tidx, _, _ = cute.arch.thread_idx()
        if tidx == Int32(0):
            work_cnt[0] = Int32(0)
            work_cnt[1] = Int32(0)
        lane = cute.arch.lane_idx()
        warp = tidx >> 5
        E = Int32(self.num_experts)
        B = self.num_blocks

        smem = cutlass.utils.SmemAllocator()
        stg = smem.allocate(self.storage)
        sWarp = stg.swarp.get_tensor(cute.make_layout(self.warps))

        r_pref = cute.make_rmem_tensor(cute.make_layout(B), Int32)
        run = Int32(0)
        if tidx < E:
            for b in cutlass.range_constexpr(B):
                v = block_counts[b, tidx]
                r_pref[b] = run
                run = run + v

        incl = run
        for i in cutlass.range_constexpr(5):
            d = 1 << i
            up = cute.arch.shuffle_sync_up(incl, Int32(d), mask_and_clamp=0)
            if lane >= Int32(d):
                incl = incl + up
        if lane == Int32(31):
            sWarp[warp] = incl
        cute.arch.sync_threads()

        if warp == Int32(0):
            wv = sWarp[lane] if lane < Int32(self.warps) else Int32(0)
            for i in cutlass.range_constexpr(5):
                d = 1 << i
                up = cute.arch.shuffle_sync_up(wv, Int32(d), mask_and_clamp=0)
                if lane >= Int32(d):
                    wv = wv + up
            if lane < Int32(self.warps):
                sWarp[lane] = wv
        cute.arch.sync_threads()

        warp_off = sWarp[warp - Int32(1)] if warp > Int32(0) else Int32(0)
        global_incl = incl + warp_off
        global_excl = global_incl - run

        if tidx < E:
            offsets[tidx] = global_excl
            if tidx == E - Int32(1):
                offsets[E] = global_incl
            for b in cutlass.range_constexpr(B):
                block_counts[b, tidx] = r_pref[b] + global_excl
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class CuteDslSm120RouteAssignBlocks:
    """Block-local SMEM cursor scatter of token_map and token_weights (zero global atomics)."""

    def __init__(
        self, num_experts: int, num_blocks: int, top_k: int, enable_pdl: bool = True
    ):
        self.num_experts = int(num_experts)
        self.num_blocks = int(num_blocks)
        self.top_k = int(top_k)
        self.enable_pdl = bool(enable_pdl)
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        block_counts: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        stream,
    ):
        E = self.num_experts

        @cute.struct
        class SharedStorage:
            scur: cute.struct.Align[cute.struct.MemRange[Int32, E], 16]

        self.storage = SharedStorage
        self.kernel(
            topk_ids, topk_weights, block_counts, token_map, token_weights
        ).launch(
            grid=[self.num_blocks, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        block_counts: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
    ):
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        E = Int32(self.num_experts)
        B = Int32(self.num_blocks)
        N = Int32(cute.size(topk_ids, mode=[0]))

        smem = cutlass.utils.SmemAllocator()
        stg = smem.allocate(self.storage)
        sCur = stg.scur.get_tensor(cute.make_layout(self.num_experts))

        e = tidx
        while e < E:
            sCur[e] = block_counts[bidx, e]
            e = e + Int32(self.threads)
        cute.arch.sync_threads()

        chunk = ((N + B - Int32(1)) // B + Int32(255)) & Int32(-256)
        begin = bidx * chunk
        end = cute.min(begin + chunk, N)
        idx = begin + tidx
        while idx < end:
            exp = topk_ids[idx]
            w = topk_weights[idx]
            if exp >= Int32(0) and exp < E:
                row = cute.arch.atomic_add(sCur.iterator + exp, Int32(1), scope="cta")
                token_map[row] = idx // Int32(self.top_k)
                token_weights[row] = w
            idx = idx + Int32(self.threads)
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


_SMEM_ROUTE_META_CACHE: dict = {}


def _run_cutedsl_smem_route_meta(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    workspace: Nvfp4PrefillRouteMetaWorkspace,
    *,
    enable_pdl: bool = False,
) -> None:
    device = topk_ids.device
    top_k = topk_ids.shape[1]
    num_blocks = int(workspace.block_counts.shape[0])
    with torch.cuda.device(device):
        props = torch.cuda.get_device_properties(device)
        key = (
            int(num_experts),
            num_blocks,
            int(top_k),
            bool(enable_pdl),
            f"sm_{props.major}{props.minor}",
        )
        st = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        t_ids = from_dlpack(topk_ids.reshape(-1), assumed_align=4).mark_layout_dynamic()
        t_w = from_dlpack(
            topk_weights.reshape(-1), assumed_align=4
        ).mark_layout_dynamic()
        t_bc = from_dlpack(workspace.block_counts, assumed_align=4).mark_layout_dynamic(
            leading_dim=1
        )
        t_offs = from_dlpack(workspace.offsets, assumed_align=4).mark_layout_dynamic()
        t_tm = from_dlpack(workspace.token_map, assumed_align=4).mark_layout_dynamic()
        t_tw = from_dlpack(
            workspace.token_weights, assumed_align=4
        ).mark_layout_dynamic()
        t_wc = from_dlpack(workspace.work_cnt, assumed_align=4).mark_layout_dynamic()
        entry = _SMEM_ROUTE_META_CACHE.get(key)
        if entry is None:
            k1 = cute.compile(
                CuteDslSm120RouteCountBlocks(num_experts, num_blocks, enable_pdl),
                t_ids,
                t_bc,
                st,
            )
            k2 = cute.compile(
                CuteDslSm120RouteScanBlocks(num_experts, num_blocks, enable_pdl),
                t_bc,
                t_offs,
                t_wc,
                st,
            )
            k3 = cute.compile(
                CuteDslSm120RouteAssignBlocks(
                    num_experts, num_blocks, top_k, enable_pdl
                ),
                t_ids,
                t_w,
                t_bc,
                t_tm,
                t_tw,
                st,
            )
            entry = (k1, k2, k3)
            _SMEM_ROUTE_META_CACHE[key] = entry
        k1, k2, k3 = entry
        k1(t_ids, t_bc, st)
        k2(t_bc, t_offs, t_wc, st)
        k3(t_ids, t_w, t_bc, t_tm, t_tw, st)


class CuteDslSm120Nvfp4Q0RouteKernel:
    """Coalesced 1-token/CTA NVFP4 Q0 quantization + routed scatter for any H % 16 == 0."""

    def __init__(self, hidden_size: int, top_k: int, enable_pdl: bool):
        assert hidden_size > 0 and hidden_size % GRAN_K == 0
        self.hidden_size = hidden_size
        self.num_groups = hidden_size // GRAN_K
        self.top_k = top_k
        self.enable_pdl = enable_pdl
        self.block_threads = min(256, align(self.num_groups, 32))
        self.num_iters = ceil_div(self.num_groups, self.block_threads)

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mGs: cute.Tensor,
        mDstRows: cute.Tensor,
        mScaleDstRows: cute.Tensor,
        mQOut: cute.Tensor,
        mSfOut: cute.Tensor,
        num_tokens: Int32,
        padded_sf_cols: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            mX, mGs, mDstRows, mScaleDstRows, mQOut, mSfOut, padded_sf_cols
        ).launch(
            grid=[num_tokens, 1, 1],
            block=[self.block_threads, 1, 1],
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mGs: cute.Tensor,
        mDstRows: cute.Tensor,
        mScaleDstRows: cute.Tensor,
        mQOut: cute.Tensor,
        mSfOut: cute.Tensor,
        padded_sf_cols: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        tok, _, _ = cute.arch.block_idx()
        H = self.hidden_size
        num_groups = self.num_groups
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        g = mGs[0].to(Float32)
        tok_x_base = Int64(tok) * Int64(H)
        q_row_bytes = Int64(H // 2)
        exact_multiple = (num_groups % self.block_threads) == 0

        for it in cutlass.range_constexpr(self.num_iters):
            group_idx = Int32(it * self.block_threads) + tid
            valid_g = (
                True
                if cutlass.const_expr(exact_multiple)
                else (group_idx < Int32(num_groups))
            )
            s0 = Uint32(0)
            q_u64 = Uint64(0)
            if valid_g:
                col = Int64(group_idx) * Int64(16)
                h0, h1, h2, h3 = ld_global_nc_v4_u32(
                    get_ptr_as_int64(mX, tok_x_base + col)
                )
                h4, h5, h6, h7 = ld_global_nc_v4_u32(
                    get_ptr_as_int64(mX, tok_x_base + col + Int64(8))
                )
                scale_fp8, q_val = _quantize_nvfp4_from_h2x8_bfloat(
                    h0,
                    h1,
                    h2,
                    h3,
                    h4,
                    h5,
                    h6,
                    h7,
                    g,
                    disable_fp4_quant_fast_math=True,
                )
                s0 = Uint32(scale_fp8)
                q_u64 = Uint64(q_val)

            s1 = shfl_bfly_u32(s0, 1)
            s01 = s0 | (s1 << Uint32(8))
            s23 = shfl_bfly_u32(s01, 2)
            sf_word = s01 | (s23 << Uint32(16))

            if cutlass.const_expr(self.enable_pdl and it == 0):
                cute.arch.griddepcontrol_launch_dependents()

            q_col_off = Int64(group_idx) * Int64(8)
            cg = group_idx >> Int32(2)
            is_sf_writer = (tid & Int32(3)) == Int32(0)

            for slot in cutlass.range_constexpr(self.top_k):
                pair_idx = Int64(tok) * Int64(self.top_k) + Int64(slot)
                routed_row = Int32(
                    ld_global_nc_u32(get_ptr_as_int64(mDstRows, pair_idx))
                )
                if routed_row >= Int32(0):
                    if valid_g:
                        st_global_u64(
                            get_ptr_as_int64(
                                mQOut, Int64(routed_row) * q_row_bytes + q_col_off
                            ),
                            q_u64,
                        )
                        if is_sf_writer:
                            scale_row = Int32(
                                ld_global_nc_u32(
                                    get_ptr_as_int64(mScaleDstRows, pair_idx)
                                )
                            )
                            st_global_u32(
                                get_ptr_as_int64(
                                    mSfOut,
                                    sf_word_byte_offset(scale_row, cg, padded_sf_cols),
                                ),
                                sf_word,
                            )


_COMPILED_Q0_ROUTE: dict = {}


def _run_cutedsl_q0_route(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    workspace: Nvfp4Q0RouteWorkspace,
    top_k: int,
    enable_pdl: bool,
):
    with torch.cuda.device(x.device):
        num_tokens, hidden_size = int(x.shape[0]), int(x.shape[1])
        if hidden_size == 0 or top_k == 0:
            return
        if not x.is_contiguous() or x.data_ptr() % ALIGN_BYTES:
            x = x.contiguous()
            if x.data_ptr() % ALIGN_BYTES:
                x = x.clone()
        padded_sf_cols = int(workspace.scale_out.shape[1])
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        props = torch.cuda.get_device_properties(x.device)
        key = (hidden_size, top_k, enable_pdl, f"sm_{props.major}{props.minor}")
        args = (
            from_dlpack(x.reshape(-1), assumed_align=16).mark_layout_dynamic(),
            from_dlpack(global_scale.reshape(-1)).mark_layout_dynamic(),
            from_dlpack(
                workspace.dst_rows.reshape(-1), assumed_align=4
            ).mark_layout_dynamic(),
            from_dlpack(
                workspace.scale_dst_rows.reshape(-1), assumed_align=4
            ).mark_layout_dynamic(),
            from_dlpack(
                workspace.q_out.reshape(-1), assumed_align=16
            ).mark_layout_dynamic(),
            from_dlpack(
                workspace.scale_out.reshape(-1), assumed_align=16
            ).mark_layout_dynamic(),
            Int32(num_tokens),
            Int32(padded_sf_cols),
            stream,
        )
        compiled = _COMPILED_Q0_ROUTE.get(key)
        if compiled is None:
            op = CuteDslSm120Nvfp4Q0RouteKernel(hidden_size, top_k, enable_pdl)
            compiled = cute.compile(op, *args)
            _COMPILED_Q0_ROUTE[key] = compiled
        compiled(*args)


def nvfp4_q0_route_triton(
    x,
    topk_ids,
    topk_weights,
    num_experts,
    global_scale,
    workspace=None,
    workspace13=None,
    workspace2=None,
    enable_pdl=False,
):
    _validate(x, topk_ids, topk_weights, num_experts, global_scale)
    with torch.cuda.device(x.device):
        topk_ids, topk_weights = topk_ids.contiguous(), topk_weights.contiguous()
        num_tokens, hidden_size = x.shape
        top_k = topk_ids.shape[1]
        if workspace is None:
            workspace = make_nvfp4_q0_route_workspace(
                x, topk_ids, num_experts, workspace13, workspace2
            )
        if any(
            _overlaps(value, source)
            for value in vars(workspace).values()
            for source in (x, topk_ids, topk_weights, global_scale)
        ):
            raise ValueError("workspace must not alias an input")
        _validate_route_meta_workspace(workspace, topk_ids, topk_weights, num_experts)
        padded_rows = compute_padded_offset(
            topk_ids.numel(), num_experts, NVFP4_SF_M_ALIGN
        )
        for name, shape in (
            ("q_out", (topk_ids.numel(), hidden_size // 2)),
            ("scale_out", (padded_rows, align(hidden_size // GRAN_K, SF_COL_ALIGN))),
        ):
            value = getattr(workspace, name)
            if (
                value.device != x.device
                or value.dtype is not torch.uint8
                or tuple(value.shape) != shape
                or not value.is_contiguous()
                or value.data_ptr() % ALIGN_BYTES
            ):
                raise ValueError(
                    f"workspace.{name} does not match the Q0 route contract"
                )
        if topk_ids.numel() > DECODE_BLOCK_N:
            workspace.scale_out.zero_()
        _route_meta(topk_ids, topk_weights, num_experts, workspace, workspace.scale_out)
        _run_cutedsl_q0_route(x, global_scale, workspace, top_k, bool(enable_pdl))
        stream = torch.cuda.current_stream(x.device)
        for tensor in vars(workspace).values():
            tensor.record_stream(stream)
    return (
        workspace.offsets,
        workspace.token_map,
        workspace.token_weights,
        workspace.q_out,
        workspace.scale_out,
    )


__all__ = [
    "Nvfp4RouteMetaWorkspace",
    "Nvfp4PrefillRouteMetaWorkspace",
    "Nvfp4DecodeRouteMetaWorkspace",
    "Nvfp4Q0RouteWorkspace",
    "make_nvfp4_route_meta_workspace",
    "nvfp4_route_meta_triton",
    "make_nvfp4_worklist_workspace",
    "build_nvfp4_worklist",
    "prepare_nvfp4_worklist",
    "make_nvfp4_q0_route_workspace",
    "nvfp4_q0_route_triton",
    "nvfp4_q0_route_workspace_shapes",
    "uses_prefill_smem_route_meta",
    "validate_nvfp4_work_cnt",
]
