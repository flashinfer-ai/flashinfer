# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell (SM100/SM103) single-kernel fused NVFP4 and MXFP8 backends for multi-head latent MoE."""

from __future__ import annotations

import functools
import struct
from typing import Literal

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute  # noqa: PLR0402
import torch

from .. import _mxfp8, _nvfp4, _plan_cute
from ._combine import INT8_OUT_ROW_BYTES, fast_combine, fast_combine_int8_b64
from ._dispatch import (
    fast_plan_quantize_fanout_mxfp8,
    fast_plan_quantize_fanout_nvfp4,
    fast_scan,
    fast_scan_and_gain,
    fast_scan_and_gain_1wave,
)
from ._mxfp8_gather4 import (
    _QG4_X_EF_MAX_ROWS,
    _compile_grouped_mxfp8_gather4,
    encode_mxfp8_gather4_tma_bytes,
    fast_quantize_gather4_mxfp8,
)
from ._mxfp8_sm100 import GroupedMxfp8Sm100
from ._nvfp4_gather4 import (
    _COMBINE_OVERLAP_MAX_STAGES,
    GroupedNvfp4K96TanhPipeGather4,
    encode_nvfp4_gather4_tma_bytes,
    fast_quantize_gather4_nvfp4,
    resolve_bf16_combine_overlap_plan,
    run_nvfp4_gather4_bf16_combine_overlap,
)
from ._nvfp4_n256_tanh import GroupedNvfp4N256Tanh
from ._primitives import _asm, _pack_grouped, pack_grouped_n256
from ._router import fast_route_rank

BLOCK_M = 128
_EXPERTS = 256
_DIM = 512
_INTER = 2048
_TOP_K = 8


class _WriteTmaDescKernel:
    """Write a 128-byte CUtensorMap into device memory safely inside CUDA graph capture."""

    @cute.jit
    def __call__(
        self,
        mOut: cute.Tensor,
        w0: cutlass.Int64,
        w1: cutlass.Int64,
        w2: cutlass.Int64,
        w3: cutlass.Int64,
        w4: cutlass.Int64,
        w5: cutlass.Int64,
        w6: cutlass.Int64,
        w7: cutlass.Int64,
        w8: cutlass.Int64,
        w9: cutlass.Int64,
        w10: cutlass.Int64,
        w11: cutlass.Int64,
        w12: cutlass.Int64,
        w13: cutlass.Int64,
        w14: cutlass.Int64,
        w15: cutlass.Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            mOut,
            w0,
            w1,
            w2,
            w3,
            w4,
            w5,
            w6,
            w7,
            w8,
            w9,
            w10,
            w11,
            w12,
            w13,
            w14,
            w15,
        ).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mOut: cute.Tensor,
        w0: cutlass.Int64,
        w1: cutlass.Int64,
        w2: cutlass.Int64,
        w3: cutlass.Int64,
        w4: cutlass.Int64,
        w5: cutlass.Int64,
        w6: cutlass.Int64,
        w7: cutlass.Int64,
        w8: cutlass.Int64,
        w9: cutlass.Int64,
        w10: cutlass.Int64,
        w11: cutlass.Int64,
        w12: cutlass.Int64,
        w13: cutlass.Int64,
        w14: cutlass.Int64,
        w15: cutlass.Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        if tidx == 0:
            mOut[0] = w0
            mOut[1] = w1
            mOut[2] = w2
            mOut[3] = w3
            mOut[4] = w4
            mOut[5] = w5
            mOut[6] = w6
            mOut[7] = w7
            mOut[8] = w8
            mOut[9] = w9
            mOut[10] = w10
            mOut[11] = w11
            mOut[12] = w12
            mOut[13] = w13
            mOut[14] = w14
            mOut[15] = w15
            _asm("fence.proxy.tensormap::generic.release.sys;", "")


@functools.cache
def _compile_write_tma_desc(arch: tuple[int, int]):
    out_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int64, (16,), assumed_align=64
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        _WriteTmaDescKernel(),
        out_t,
        *(cutlass.Int64(0) for _ in range(16)),
        stream,
        options=f"--enable-tvm-ffi --opt-level 2 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )


def _write_tma_desc_graph_safe(
    raw: bytes, device: torch.device, arch: tuple[int, int]
) -> torch.Tensor:
    words = struct.unpack("<16q", raw)
    desc = torch.empty(16, dtype=torch.int64, device=device)
    _compile_write_tma_desc(arch)(desc, *words)
    return desc


def _unpack_reference(
    b1: torch.Tensor,
    s1: torch.Tensor,
    b2: torch.Tensor,
    s2: torch.Tensor,
    *,
    nv: bool,
):
    block, pack = (16, 2) if nv else (32, 1)
    groups = b1.shape[0] // (2 * _INTER)

    def compact(scales: torch.Tensor, n: int, k: int) -> torch.Tensor:
        return (
            scales.view(torch.uint8)
            .permute(0, 3, 2, 1, 4)
            .reshape(groups, n, k // block)
        )

    paired = b1.view(torch.uint8).view(groups, 2 * _INTER, _DIM // pack)
    scales = compact(s1, 2 * _INTER, _DIM)
    return (
        paired[:, 0::2].contiguous(),
        scales[:, 0::2].contiguous(),
        paired[:, 1::2].contiguous(),
        scales[:, 1::2].contiguous(),
        b2.view(torch.uint8).view(groups, _DIM, _INTER // pack),
        compact(s2, _DIM, _INTER),
    )


# ---------------------------------------------------------------------------
# NVFP4 compiled kernels & backend
# ---------------------------------------------------------------------------
@functools.cache
def _compile_nvfp4_sm103(
    arch: tuple[int, int],
    fc2_output_format: Literal["bf16", "int8_b64"],
    emu_tanh: bool,
    deterministic: bool,
):
    out_int8 = fc2_output_format == "int8_b64"
    desc_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int64, (16,), assumed_align=64
    )
    i32_64 = lambda: cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=16
    )
    sf_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int64(),), assumed_align=32
    )
    i32_vec = lambda: cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), assumed_align=4
    )
    gain_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (2,), assumed_align=4
    )
    out_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8 if out_int8 else cutlass.BFloat16,
        (cute.sym_int64(),),
        assumed_align=16 if out_int8 else 32,
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    kernel = GroupedNvfp4K96TanhPipeGather4(
        _DIM,
        _INTER,
        out_int8=out_int8,
        emu_tanh=emu_tanh,
    )
    return cute.compile(
        kernel,
        desc_t,
        i32_64(),
        sf_t,
        gain_t,
        i32_64(),
        i32_64(),
        i32_64(),
        i32_64(),
        i32_vec(),
        i32_vec(),
        i32_vec(),
        out_t,
        cutlass.Int32(1),
        stream,
        options="--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_103a",
    )


@functools.cache
def _compile_nvfp4_sm100(
    arch: tuple[int, int],
    fc2_output_format: Literal["bf16", "int8_b64"],
    deterministic: bool,
):
    out_int8 = fc2_output_format == "int8_b64"

    def tensor(dtype, extent, align=16):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (extent,), assumed_align=align
        )

    def bulk():
        return tensor(cutlass.Int32, cute.sym_int64(divisibility=32))

    kernel = GroupedNvfp4N256Tanh(_DIM, _INTER, int8_out=out_int8)
    out_arg = (
        tensor(cutlass.Uint8, cute.sym_int64(divisibility=16), 32)
        if out_int8
        else tensor(cutlass.BFloat16, cute.sym_int64(), 32)
    )
    args = (
        tensor(cutlass.Int32, cute.sym_int64(divisibility=4), 16),
        tensor(cutlass.Int32, cute.sym_int64(), 16),
        tensor(cutlass.Float32, 2, 4),
        bulk(),
        bulk(),
        bulk(),
        bulk(),
        tensor(cutlass.Int32, cute.sym_int(), 4),
        tensor(cutlass.Int32, 1, 4),
        out_arg,
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel,
        *args,
        cutlass.Int32(1),
        stream,
        options="--enable-tvm-ffi --opt-level 3",
    )


def _resolve_routed_scratch(
    device: torch.device,
    groups: int,
    counts: torch.Tensor | None,
    counter: torch.Tensor | None,
    prezeroed: bool,
    *,
    peak_done: torch.Tensor | None = None,
    min_counters: int = 1,
    max_counters: int | None = None,
    readonly_inputs: tuple[tuple[str, torch.Tensor], ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and resolve per-call or pre-zeroed caller-owned routed scratch buffers.

    All type, shape, device, alignment, pairwise non-aliasing (including against
    ``readonly_inputs``), and missing-buffer allocations complete before any
    caller-owned buffer is mutated.
    """
    if not isinstance(prezeroed, bool):
        raise ValueError("prezeroed must be a bool")
    if (
        isinstance(min_counters, bool)
        or not isinstance(min_counters, int)
        or min_counters < 1
    ):
        raise ValueError(f"min_counters must be a positive int, got {min_counters!r}")
    resolved_max_counters = min_counters if max_counters is None else max_counters
    if (
        isinstance(resolved_max_counters, bool)
        or not isinstance(resolved_max_counters, int)
        or resolved_max_counters < min_counters
    ):
        raise ValueError(
            f"max_counters must be an int >= {min_counters}, got {max_counters!r}"
        )
    if prezeroed and (counts is None or counter is None):
        raise ValueError("prezeroed=True requires caller-owned counts and counter")

    caller_bufs: list[tuple[str, torch.Tensor]] = []
    if counts is not None:
        if not isinstance(counts, torch.Tensor):
            raise TypeError(
                f"Expected torch.Tensor for counts, got {type(counts).__name__}"
            )
        if (
            counts.device != device
            or counts.dtype != torch.int32
            or counts.shape != (groups,)
            or not counts.is_contiguous()
            or counts.data_ptr() % 4 != 0
        ):
            raise ValueError(
                f"Expected contiguous int32[{groups}] counts on {device}, "
                f"got {counts.dtype} {tuple(counts.shape)} on {counts.device}"
            )
        caller_bufs.append(("counts", counts))
    if counter is not None:
        if not isinstance(counter, torch.Tensor):
            raise TypeError(
                f"Expected torch.Tensor for counter, got {type(counter).__name__}"
            )
        if (
            counter.device != device
            or counter.dtype != torch.int32
            or counter.ndim != 1
            or not (min_counters <= counter.numel() <= resolved_max_counters)
            or not counter.is_contiguous()
            or counter.data_ptr() % 4 != 0
        ):
            expected_shape = (
                f"[{min_counters}]"
                if min_counters == resolved_max_counters
                else f"[{min_counters}..{resolved_max_counters}]"
            )
            raise ValueError(
                f"Expected contiguous 1D int32{expected_shape} counter on {device}, "
                f"got {counter.dtype} {tuple(counter.shape)} on {counter.device}"
            )
        caller_bufs.append(("counter", counter))
    if peak_done is not None:
        if not isinstance(peak_done, torch.Tensor):
            raise TypeError(
                f"Expected torch.Tensor for peak_done, got {type(peak_done).__name__}"
            )
        if (
            peak_done.device != device
            or peak_done.dtype != torch.int32
            or peak_done.shape != (2,)
            or not peak_done.is_contiguous()
            or peak_done.data_ptr() % 8 != 0
        ):
            raise ValueError(
                f"Expected 8-byte aligned contiguous int32[2] peak_done on {device}, "
                f"got {peak_done.dtype} {tuple(peak_done.shape)} on {peak_done.device}"
            )
        caller_bufs.append(("peak_done", peak_done))

    def _span(t: torch.Tensor) -> tuple[int, int]:
        lo = t.data_ptr()
        if t.numel() == 0:
            return lo, lo
        hi_elem = sum(
            (s - 1) * st for s, st in zip(t.shape, t.stride(), strict=True) if st > 0
        )
        lo_elem = sum(
            (s - 1) * st for s, st in zip(t.shape, t.stride(), strict=True) if st < 0
        )
        es = t.element_size()
        return lo + lo_elem * es, lo + (hi_elem + 1) * es

    for i in range(len(caller_bufs)):
        n0, b0 = caller_bufs[i]
        s0, e0 = _span(b0)
        for j in range(i + 1, len(caller_bufs)):
            n1, b1 = caller_bufs[j]
            s1, e1 = _span(b1)
            if s0 < e1 and s1 < e0:
                raise ValueError(f"{n0} and {n1} buffers must not alias")
        for n_in, b_in in readonly_inputs:
            if b_in.device != device:
                continue
            s1, e1 = _span(b_in)
            if s0 < e1 and s1 < e0:
                raise ValueError(f"{n0} and {n_in} buffers must not alias")

    # Allocate any missing buffers BEFORE mutating caller-owned buffers so OOM leaves caller state untouched.
    alloc_counts = (
        torch.zeros(groups, dtype=torch.int32, device=device)
        if counts is None
        else None
    )
    alloc_counter = (
        torch.zeros(min_counters, dtype=torch.int32, device=device)
        if counter is None
        else None
    )
    if counts is None:
        assert alloc_counts is not None
        counts_buf = alloc_counts
    else:
        counts_buf = counts
        if not prezeroed:
            counts_buf.zero_()
    if counter is None:
        assert alloc_counter is not None
        counter_buf = alloc_counter
    else:
        counter_buf = counter
        if not prezeroed:
            counter_buf.zero_()
    return counts_buf, counter_buf


class _Nvfp4Backend:
    BLOCK_M = BLOCK_M

    @staticmethod
    def prepare_weights(w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor):
        b1, s1, b2, s2, bound = _nvfp4.prepare_weights(w_gate, w_up, w_down)
        wg_q, wg_sf, wu_q, wu_sf, w2_q, w2_sf = _unpack_reference(
            b1, s1, b2, s2, nv=True
        )
        pb1, ps1, pb2, ps2 = pack_grouped_n256(wg_q, wg_sf, wu_q, wu_sf, w2_q, w2_sf)
        return (
            pb1.view(torch.uint8).view(b1.shape),
            ps1.view(torch.float8_e4m3fn).view(s1.shape),
            pb2.view(torch.uint8).view(b2.shape),
            ps2.view(torch.float8_e4m3fn).view(s2.shape),
            bound,
        )

    @staticmethod
    def run_full(
        x: torch.Tensor,
        router3: torch.Tensor,
        expert_bias: torch.Tensor,
        experts: tuple[torch.Tensor, ...],
        *,
        route_scale: float,
        norm_eps: float,
        emu_tanh: bool = False,
        fc2_output_format: Literal["bf16", "int8_b64"] = "bf16",
        deterministic: bool = True,
        counts: torch.Tensor | None = None,
        counter: torch.Tensor | None = None,
        peak_done: torch.Tensor | None = None,
        prezeroed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if fc2_output_format not in ("bf16", "int8_b64"):
            raise ValueError(
                f"fc2_output_format must be 'bf16' or 'int8_b64', got {fc2_output_format!r}"
            )
        if not isinstance(emu_tanh, bool) or not isinstance(deterministic, bool):
            raise ValueError("emu_tanh and deterministic must be bools")
        out_int8 = fc2_output_format == "int8_b64"
        tokens, heads, dim = x.shape
        groups = heads * _EXPERTS
        device = x.device
        arch = torch.cuda.get_device_capability(device)
        if arch not in ((10, 0), (10, 3)):
            raise ValueError(f"Expected SM100 or SM103 device, got {arch}")
        if emu_tanh and arch != (10, 3):
            raise ValueError("emu_tanh=True is only supported on SM103")

        b1, s1, b2, s2, bound = experts
        w_i32 = tuple(
            w.view(torch.uint8).view(torch.int32).view(-1) for w in (b1, s1, b2, s2)
        )
        rows = tokens * heads * _TOP_K
        capacity = _plan_cute.max_sorted_rows(rows, groups, BLOCK_M)
        sms = torch.cuda.get_device_properties(device).multi_processor_count // 2 * 2

        can_bf16_overlap = arch == (10, 3) and (not out_int8) and (not emu_tanh)
        overlap_plan = (
            resolve_bf16_combine_overlap_plan(tokens, heads)
            if can_bf16_overlap
            else None
        )
        needed_counters = overlap_plan[0] if overlap_plan is not None else 1
        counts_buf, counter_buf = _resolve_routed_scratch(
            device,
            groups,
            counts,
            counter,
            prezeroed,
            peak_done=peak_done,
            min_counters=needed_counters,
            max_counters=_COMBINE_OVERLAP_MAX_STAGES if can_bf16_overlap else 1,
            readonly_inputs=(
                ("x", x),
                ("router3", router3),
                ("expert_bias", expert_bias),
                ("b1", b1),
                ("s1", s1),
                ("b2", b2),
                ("s2", s2),
                ("bound", bound),
            ),
        )
        ranks = torch.empty(rows, dtype=torch.int32, device=device)
        idx = torch.empty(rows, dtype=torch.int32, device=device)
        probs = torch.empty(rows, dtype=torch.float32, device=device)
        fast_route_rank(
            x,
            router3,
            expert_bias,
            counts_buf,
            ranks,
            idx,
            probs,
            route_scale=route_scale,
            norm_eps=norm_eps,
        )

        flat = x.view(-1, dim)
        offs = torch.empty(groups, dtype=torch.int32, device=device)
        ends = torch.empty(groups, dtype=torch.int32, device=device)
        gain = torch.empty(2, dtype=torch.float32, device=device)
        if peak_done is not None:
            fast_scan_and_gain_1wave(
                counts_buf, offs, ends, flat, bound, gain, peak_done
            )
        else:
            peak_buf = torch.empty(2, dtype=torch.int32, device=device)
            done_buf = torch.empty(1, dtype=torch.int32, device=device)
            fast_scan_and_gain(
                counts_buf, offs, ends, flat, bound, gain, peak_buf, done_buf
            )
            del peak_buf, done_buf

        pos = torch.empty(rows, dtype=torch.int32, device=device)

        if arch == (10, 3):
            src = torch.zeros(capacity, dtype=torch.int32, device=device)
            q_src = torch.empty(
                (tokens * heads, dim // 2), dtype=torch.uint8, device=device
            )
            q_sf = torch.empty(
                (tokens * heads, dim // 16), dtype=torch.uint8, device=device
            )
            fast_quantize_gather4_nvfp4(
                flat,
                gain,
                idx,
                ranks,
                offs,
                pos,
                src,
                q_src,
                q_sf,
                heads=heads,
                warps=8,
            )
            del ranks, offs
            if out_int8:
                y_buf = torch.empty(
                    (capacity * INT8_OUT_ROW_BYTES,), dtype=torch.uint8, device=device
                )
            else:
                y_buf = torch.empty(
                    (capacity, dim), dtype=torch.bfloat16, device=device
                )
            raw = encode_nvfp4_gather4_tma_bytes(
                q_src.data_ptr(), max(int(q_src.shape[0]), 1)
            )
            x_desc = _write_tma_desc_graph_safe(raw, device, arch)
            if overlap_plan is not None:
                out = torch.empty(
                    (tokens * heads, dim), dtype=torch.bfloat16, device=device
                )
                stages, comb_tokens = overlap_plan
                run_nvfp4_gather4_bf16_combine_overlap(
                    x_desc,
                    src,
                    q_sf,
                    gain,
                    (b1, s1, b2, s2),
                    ends,
                    counts_buf,
                    counter_buf,
                    y_buf,
                    pos,
                    probs.view(-1, _TOP_K),
                    out,
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    dim=dim,
                    hidden=_INTER,
                    prezeroed=True,
                    stages=stages,
                    comb_tokens=comb_tokens,
                    q_src=q_src,
                )
                del (
                    x_desc,
                    src,
                    q_src,
                    q_sf,
                    counts_buf,
                    ends,
                    counter_buf,
                    gain,
                    y_buf,
                    pos,
                )
                return out.view(tokens, heads, dim), idx, probs
            kernel = _compile_nvfp4_sm103(
                arch, fc2_output_format, emu_tanh, deterministic
            )
            kernel(
                x_desc,
                src,
                q_sf.view(torch.int32).view(-1),
                gain,
                *w_i32,
                ends,
                counts_buf,
                counter_buf[:1],
                y_buf.view(-1),
                sms,
            )
            del x_desc, src, q_src, q_sf, counts_buf, ends, counter_buf, gain
        else:
            del counts_buf
            q = torch.zeros((capacity, dim // 2), dtype=torch.uint8, device=device)
            sf = torch.zeros((capacity, dim // 16), dtype=torch.uint8, device=device)
            fast_plan_quantize_fanout_nvfp4(
                flat,
                gain,
                idx,
                ranks,
                offs,
                pos,
                q,
                sf,
                heads=heads,
                warps=4,
                use_lut=True,
            )
            del ranks, offs
            if out_int8:
                y_buf = torch.empty(
                    (capacity * INT8_OUT_ROW_BYTES,), dtype=torch.uint8, device=device
                )
            else:
                y_buf = torch.empty(
                    (capacity, dim), dtype=torch.bfloat16, device=device
                )
            kernel = _compile_nvfp4_sm100(arch, fc2_output_format, deterministic)
            kernel(
                q.view(torch.int32).view(-1),
                sf.view(torch.int32).view(-1),
                gain,
                *w_i32,
                ends,
                counter_buf,
                y_buf.view(-1),
                sms,
            )
            del q, sf, ends, counter_buf, gain

        out = torch.empty((tokens * heads, dim), dtype=torch.bfloat16, device=device)
        if out_int8:
            fast_combine_int8_b64(y_buf, pos, probs.view(-1, _TOP_K), out)
        else:
            fast_combine(y_buf, pos, probs.view(-1, _TOP_K), out)
        return out.view(tokens, heads, dim), idx, probs


# ---------------------------------------------------------------------------
# MXFP8 compiled kernels & backend
# ---------------------------------------------------------------------------
@functools.cache
def _compile_mxfp8_sm103(
    arch: tuple[int, int],
    fc2_output_format: Literal["bf16", "int8_b64"],
    deterministic: bool,
):
    out_int8 = fc2_output_format == "int8_b64"
    return _compile_grouped_mxfp8_gather4(
        arch,
        _DIM,
        _INTER,
        clip_up=True,
        out_int8=out_int8,
    )


@functools.cache
def _compile_mxfp8_sm100(
    arch: tuple[int, int],
    fc2_output_format: Literal["bf16", "int8_b64"],
    deterministic: bool,
):
    out_int8 = fc2_output_format == "int8_b64"

    def tensor(dtype, extent, align=16):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (extent,), assumed_align=align
        )

    def bulk():
        return tensor(cutlass.Int32, cute.sym_int64(divisibility=32))

    kernel = GroupedMxfp8Sm100(
        _DIM,
        _INTER,
        segmented=True,
        oai=True,
        direct_down=True,
        interleave_fc1=True,
        wide_tail=True,
        staged_tail=True,
        read_next=True,
        reuse_scales=True,
        split_fc1=True,
        queue_grain=True,
        edge_down=True,
        early_tail=True,
        clip_up=True,
        out_int8=out_int8,
    )
    x_align = 32 if kernel.x_tmem else 16
    out_arg = (
        tensor(cutlass.Uint8, cute.sym_int64(divisibility=16), 32)
        if out_int8
        else tensor(cutlass.BFloat16, cute.sym_int64(), 32)
    )
    args = (
        tensor(cutlass.Int32, cute.sym_int64(divisibility=4), x_align),
        tensor(cutlass.Int32, cute.sym_int64(), 16),
        cutlass.Int32(1),
        bulk(),
        bulk(),
        bulk(),
        bulk(),
        tensor(cutlass.Int32, cute.sym_int(), 4),
        tensor(cutlass.Int32, 1, 4),
        out_arg,
        cutlass.Int32(0),
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel,
        *args,
        cutlass.Int32(1),
        stream,
        options=f"--enable-tvm-ffi --opt-level {kernel.opt_level}",
    )


def _resolve_mxfp8_qg4_warps(co_resident: bool, heads: int, n_rows: int) -> int:
    """Resolve MXFP8 gather4 quantizer warp count under optional dense co-residency."""
    q_warps = 8 if co_resident else 4
    return (
        4 if (co_resident and heads == 2 and n_rows <= _QG4_X_EF_MAX_ROWS) else q_warps
    )


class _Mxfp8Backend:
    BLOCK_M = BLOCK_M

    @staticmethod
    def prepare_weights(w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor):
        b1, s1, b2, s2 = _mxfp8.prepare_weights(w_gate, w_up, w_down)
        wg_q, wg_sf, wu_q, wu_sf, w2_q, w2_sf = _unpack_reference(
            b1, s1, b2, s2, nv=False
        )
        pb1, ps1, pb2, ps2 = _pack_grouped(
            wg_q,
            wg_sf,
            wu_q,
            wu_sf,
            w2_q,
            w2_sf,
            1,
            128,
            1,
            False,
            down_step=256,
            interleave_fc1=True,
        )
        return (
            pb1.view(torch.float8_e4m3fn).view(b1.shape),
            ps1.view(torch.uint8).view(s1.shape),
            pb2.view(torch.float8_e4m3fn).view(b2.shape),
            ps2.view(torch.uint8).view(s2.shape),
        )

    @staticmethod
    def run_full(
        x: torch.Tensor,
        router3: torch.Tensor,
        expert_bias: torch.Tensor,
        experts: tuple[torch.Tensor, ...],
        *,
        route_scale: float,
        norm_eps: float,
        fc2_output_format: Literal["bf16", "int8_b64"] = "bf16",
        deterministic: bool = True,
        co_resident: bool = False,
        counts: torch.Tensor | None = None,
        counter: torch.Tensor | None = None,
        prezeroed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if fc2_output_format not in ("bf16", "int8_b64"):
            raise ValueError(
                f"fc2_output_format must be 'bf16' or 'int8_b64', got {fc2_output_format!r}"
            )
        if not isinstance(deterministic, bool):
            raise ValueError("deterministic must be a bool")
        out_int8 = fc2_output_format == "int8_b64"
        tokens, heads, dim = x.shape
        groups = heads * _EXPERTS
        device = x.device
        arch = torch.cuda.get_device_capability(device)
        if arch not in ((10, 0), (10, 3)):
            raise ValueError(f"Expected SM100 or SM103 device, got {arch}")

        w_i32 = tuple(
            w.view(torch.uint8).view(torch.int32).view(-1) for w in experts[:4]
        )
        rows = tokens * heads * _TOP_K
        capacity = _plan_cute.max_sorted_rows(rows, groups, BLOCK_M)
        sms = torch.cuda.get_device_properties(device).multi_processor_count // 2 * 2

        counts_buf, counter_buf = _resolve_routed_scratch(
            device,
            groups,
            counts,
            counter,
            prezeroed,
            readonly_inputs=(
                ("x", x),
                ("router3", router3),
                ("expert_bias", expert_bias),
                *((f"experts[{i}]", w) for i, w in enumerate(experts[:4])),
            ),
        )
        ranks = torch.empty(rows, dtype=torch.int32, device=device)
        idx = torch.empty(rows, dtype=torch.int32, device=device)
        probs = torch.empty(rows, dtype=torch.float32, device=device)
        fast_route_rank(
            x,
            router3,
            expert_bias,
            counts_buf,
            ranks,
            idx,
            probs,
            route_scale=route_scale,
            norm_eps=norm_eps,
        )

        flat = x.view(-1, dim)
        offs = torch.empty(groups, dtype=torch.int32, device=device)
        ends = torch.empty(groups, dtype=torch.int32, device=device)
        fast_scan(counts_buf, offs, ends)
        del counts_buf

        pos = torch.empty(rows, dtype=torch.int32, device=device)

        if arch == (10, 3):
            src = torch.zeros(capacity, dtype=torch.int32, device=device)
            q_src = torch.empty((tokens * heads, dim), dtype=torch.uint8, device=device)
            q_sf = torch.empty(
                (tokens * heads, dim // 32), dtype=torch.uint8, device=device
            )
            mx_q_warps = _resolve_mxfp8_qg4_warps(co_resident, heads, int(flat.size(0)))
            fast_quantize_gather4_mxfp8(
                flat,
                idx,
                ranks,
                offs,
                pos,
                src,
                q_src,
                q_sf,
                heads=heads,
                warps=mx_q_warps,
            )
            del ranks, offs
            if out_int8:
                y_buf = torch.empty(
                    (capacity * INT8_OUT_ROW_BYTES,), dtype=torch.uint8, device=device
                )
            else:
                y_buf = torch.empty(
                    (capacity, dim), dtype=torch.bfloat16, device=device
                )
            raw = encode_mxfp8_gather4_tma_bytes(
                q_src.data_ptr(), max(int(q_src.shape[0]), 1)
            )
            x_desc = _write_tma_desc_graph_safe(raw, device, arch)
            kernel = _compile_mxfp8_sm103(arch, fc2_output_format, deterministic)
            kernel(
                x_desc,
                src,
                q_sf.view(torch.int32).view(-1),
                capacity,
                *w_i32,
                ends,
                counter_buf,
                y_buf.view(-1),
                sms,
            )
            del x_desc, src, q_src, q_sf, ends, counter_buf
        else:
            q = torch.zeros((capacity, dim), dtype=torch.uint8, device=device)
            sf = torch.zeros((capacity, dim // 32), dtype=torch.uint8, device=device)
            fast_plan_quantize_fanout_mxfp8(
                flat,
                idx,
                ranks,
                offs,
                pos,
                q,
                sf,
                heads=heads,
                warps=8,
            )
            del ranks, offs
            if out_int8:
                y_buf = torch.empty(
                    (capacity * INT8_OUT_ROW_BYTES,), dtype=torch.uint8, device=device
                )
            else:
                y_buf = torch.empty(
                    (capacity, dim), dtype=torch.bfloat16, device=device
                )
            kernel = _compile_mxfp8_sm100(arch, fc2_output_format, deterministic)
            kernel(
                q.view(torch.int32).view(-1),
                sf.view(torch.int32).view(-1),
                capacity,
                *w_i32,
                ends,
                counter_buf,
                y_buf.view(-1),
                0,
                sms,
            )
            del q, sf, ends, counter_buf

        out = torch.empty((tokens * heads, dim), dtype=torch.bfloat16, device=device)
        if out_int8:
            fast_combine_int8_b64(y_buf, pos, probs.view(-1, _TOP_K), out)
        else:
            fast_combine(y_buf, pos, probs.view(-1, _TOP_K), out)
        return out.view(tokens, heads, dim), idx, probs


nvfp4_backend = _Nvfp4Backend()
mxfp8_backend = _Mxfp8Backend()
