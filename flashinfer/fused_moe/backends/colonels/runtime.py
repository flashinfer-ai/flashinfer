from concurrent.futures import ThreadPoolExecutor
from functools import cache
import os
from threading import local

import torch

from ...cute_dsl.moe_utils import (
    _get_moe_utils_module,
    allocate_moe_sort_buffers,
    get_max_num_tiles,
    moe_output_memset_inplace,
    moe_sort,
)
from ....jit.colonels import gen_colonels_module
from ....utils import resolve_enable_pdl


@cache
def get_num_sm_ids(device_index):
    # SM identifiers may be sparse; the physical SM count is not an index bound.
    with torch.cuda.device(device_index):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm the Colonels workspace before CUDA graph capture")
        count = torch.empty((), dtype=torch.int32, device="cuda")
        _get_moe_utils_module().read_num_sm_ids(
            count.data_ptr(), torch.cuda.current_stream().cuda_stream
        )
        return count.item()


def allocate_scratch(intermediate_size, device, block_m=128):
    with torch.cuda.device(device):
        return torch.empty(
            get_num_sm_ids(torch.cuda.current_device())
            * min(block_m, 128)
            * intermediate_size,
            dtype=torch.bfloat16,
            device=device,
        )


def precompile_kernels(tactics, activation, arch):
    """Build unique module families in parallel before probing launch support."""
    if os.environ.get("FLASHINFER_DISABLE_JIT"):
        # Leave AOT loading and missing-cache errors to build_and_load().
        return
    specs = {}
    for tactic in tactics:
        spec = gen_colonels_module(
            tactic.variant, tactic.compilation_parameters(), activation, arch
        )
        if not spec.is_aot:
            specs[spec.name] = spec
    if not specs:
        return
    workers = os.environ.get(
        "FLASHINFER_JIT_PREBUILD_MAX_JOBS", os.environ.get("MAX_JOBS", "")
    )
    max_workers = int(workers) if workers.isdigit() and int(workers) > 0 else None

    def build(spec):
        # Keep the usual module-local Ninja logs so warm caches stay warm.
        spec.build(need_lock=True)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(build, specs.values()))


@cache
def _load_module(variant, parameters, activation, arch):
    # Pipeline depths and GEMV tile pairs can share one JIT or AOT module.
    return gen_colonels_module(variant, parameters, activation, arch).build_and_load()


@cache
def load_kernel(tactic, activation, arch):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm the Colonels tactic before CUDA graph capture")
    return _load_module(
        tactic.variant, tactic.compilation_parameters(), activation, arch
    )


# Concurrent captures cannot share a stream or re-record each other's events.
_thread_local = local()


def overlaps(a, b):
    # All operands have been validated as contiguous.
    return (
        a.data_ptr() < b.data_ptr() + b.nbytes
        and b.data_ptr() < a.data_ptr() + a.nbytes
    )


class _OutputClear:
    def __init__(self, device):
        self.stream = torch.cuda.Stream(device=device)
        # PyTorch creates the CUDA event handles on the first record.
        self.ready = self.stream.record_event()
        self.done = self.stream.record_event()

    def run(self, out):
        self.stream.wait_event(self.ready)
        try:
            with torch.cuda.stream(self.stream):
                moe_output_memset_inplace(out)
        finally:
            self.done.record(self.stream)
            self.done.wait()


def prepare_output_clear(out, *routing_inputs):
    if not hasattr(_thread_local, "clears"):
        _thread_local.clears = {}
    clears = _thread_local.clears
    if not torch.cuda.is_current_stream_capturing():
        # Warm the resources, but avoid switching streams in eager mode.
        if out.device not in clears:
            clears[out.device] = _OutputClear(out.device)
        return None

    # Routing can consume inputs that launch() never sees. Record the fork
    # here, but let launch() check all final operands before issuing the clear.
    clear = clears.get(out.device)
    if clear is None or any(overlaps(out, t) for t in routing_inputs):
        return None
    clear.ready.record()
    return clear


class Workspace:
    def __init__(
        self,
        num_tokens,
        hidden_size,
        intermediate_size,
        num_experts,
        top_k,
        block_sizes,
        device,
        needs_scratch,
        scratch=None,
    ):
        block_sizes = tuple(block_sizes)
        # Only the logits sorter requires a power-of-two tile up to 256.
        self._gemv_block_m = next(
            (bm for bm in block_sizes if 0 < bm <= 256 and bm.bit_count() == 1), None
        )
        self.routing = {}
        if block_sizes:
            # Each tactic consumes its routing outputs before the next sort.
            buffers = allocate_moe_sort_buffers(
                num_tokens,
                num_experts,
                top_k,
                tile_tokens_dim=block_sizes,
                device=device,
            )
            self.routing = dict.fromkeys(block_sizes, buffers)
        self.scratch = scratch
        if self.scratch is None and needs_scratch:
            self.scratch = allocate_scratch(intermediate_size, device)

    def sort(self, ids, weights, num_experts, block_m):
        with torch.cuda.device(ids.device):
            return self._sort_on_device(ids, weights, num_experts, block_m)

    def route(self, logits, weights, block_m, *, bias=None, scale=1.0, enable_pdl=None):
        # GEMV consumes the router's int16 top-k IDs, not the permutation.
        ids = None
        if block_m is None:
            block_m = self._gemv_block_m
            if block_m is None:
                raise ValueError(
                    "GEMV logits routing requires a configured power-of-two block_m in [1, 256]"
                )
            ids = torch.empty_like(weights, dtype=torch.int16)
        m, experts = logits.shape
        tiles = get_max_num_tiles(m, weights.shape[1], experts, block_m)
        buffers = self.routing[block_m]
        sorted_ids = buffers["out_permuted_idx_to_expanded_idx"][: tiles * block_m]
        tile_experts = buffers["out_tile_idx_to_expert_idx"][:tiles]
        count = buffers["out_total_num_padded_tokens"]
        # The fused path needs packed top-k scratch but no inverse permutation.
        packed = buffers["out_expanded_idx_to_permuted_idx"]
        histogram = packed.new_empty(max(512, 2 * experts))
        with torch.cuda.device(logits.device):
            _get_moe_utils_module().flashinfer_moe_sort_from_logits(
                logits,
                weights,
                packed,
                ids,
                histogram,
                sorted_ids,
                tile_experts,
                buffers["out_tile_idx_to_mn_limit"],
                count,
                buffers["out_num_non_exiting_tiles"],
                block_m,
                torch.cuda.current_stream().cuda_stream,
                bias,
                scale,
                enable_pdl,
            )
        return (ids if ids is not None else sorted_ids), tile_experts, count

    def _sort_on_device(self, ids, weights, num_experts, block_m):
        buffers = self.routing[block_m]
        result = moe_sort(
            ids,
            weights,
            num_experts,
            ids.shape[1],
            tile_tokens_dim=block_m,
            padding=ids.numel(),
            **buffers,
        )
        # Launch grids use the tensor length, not the backing allocation's capacity.
        tiles = get_max_num_tiles(ids.shape[0], ids.shape[1], num_experts, block_m)
        return result[3][: tiles * block_m], result[0][:tiles], result[4]


def launch(
    tactic,
    activation,
    x,
    w1,
    w2,
    routing,
    weights,
    out,
    *,
    scratch=None,
    x_scale=None,
    w1_scale=None,
    w2_scale=None,
    scaling_factor=1.0,
    clamp=0.5,
    experts_done=None,
    zero_output=True,
    output_clear=None,
    enable_pdl=None,
):
    """Launch on prepared tensors; retain buffers until this stream completes.

    ``routing`` is the aligned (sorted ids, expert ids, padded count) triplet;
    GEMV uses top-k ids in its first entry and accepts optional BF16 scratch
    with one intermediate row per route. Completion flags are caller-owned,
    including initialization and coordination with an overlapped consumer.
    """
    device = x.device
    tensors = (
        x,
        w1,
        w2,
        *routing,
        weights,
        out,
        scratch,
        x_scale,
        w1_scale,
        w2_scale,
        experts_done,
    )
    for tensor in tensors:
        if tensor is not None and (
            tensor.device != device or not tensor.is_contiguous()
        ):
            raise ValueError(
                "Colonels launch tensors must be contiguous and on the same device"
            )
    if device.type != "cuda":
        raise ValueError("Colonels requires CUDA")
    if x.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
        raise ValueError("Expected matrix activations and expert weight tensors")
    if out.shape != x.shape or out.dtype != torch.bfloat16:
        raise ValueError("Colonels output must be BF16 with the input shape")
    if not tactic.supports_shape(x.shape[1], w2.shape[2], activation == 0):
        return False
    gemv = tactic.variant == "bf16_gemv"
    weight_dtypes = (
        (torch.float32, torch.bfloat16)
        if gemv or tactic.variant.startswith("bf16_sm100")
        else (torch.float32,)
    )
    if (
        weights.dtype not in weight_dtypes
        or weights.ndim != 2
        or weights.shape[0] != x.shape[0]
    ):
        raise ValueError(
            "Expected [tokens, top_k] routing weights in a supported dtype"
        )
    if gemv and scratch is None:
        # Only live until DOWN completes on this stream (or graph replay).
        scratch = x.new_empty((weights.numel(), w2.shape[2]))
    reads = (x, w1, w2, *routing, weights, x_scale, w1_scale, w2_scale)
    writes = (out, scratch, experts_done)
    for index, target in enumerate(writes):
        if target is None or not target.numel():
            continue
        for tensor in reads + writes[index + 1 :]:
            if tensor is not None and tensor.numel() and overlaps(target, tensor):
                raise ValueError(
                    "Output and mutable workspace must not alias other launch buffers"
                )
    for tensor in (x, w1, w2, out, scratch):
        if tensor is not None and tensor.numel() and tensor.data_ptr() % 16:
            raise ValueError("Colonels operands must be 16-byte aligned")
    with torch.cuda.device(device):
        major, minor = torch.cuda.get_device_capability(device)
        module = load_kernel(tactic, activation, major * 10 + minor)
        if x.shape[0] == 0:
            return True
        enable_pdl = resolve_enable_pdl(enable_pdl, device)
        if gemv:
            extra_args = (
                tactic.block_n,
                tactic.up_block_k,
                tactic.block_k,
                tactic.down_block_n,
                zero_output,
                tactic.weight_eviction,
                enable_pdl,
            )
        elif tactic.variant.startswith("bf16_sm100"):
            if zero_output and output_clear is not None:
                output_clear.run(out)
                zero_output = False
            extra_args = (zero_output, enable_pdl)
        else:
            if zero_output:
                out.zero_()
            extra_args = ()
        return module.run(
            x,
            w1,
            w2,
            *routing,
            weights,
            out,
            x_scale,
            w1_scale,
            w2_scale,
            scratch,
            experts_done,
            weights.shape[1],
            tactic.stages,
            scaling_factor,
            clamp,
            tactic.cluster_fallback,
            torch.cuda.current_stream(device).cuda_stream,
            get_num_sm_ids(device.index) if "gmem" in tactic.variant else 0,
            *extra_args,
        )
