# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Host entry of the sm_120 FP8-PV attention: the launch plan of a call, its scratch and the compile cache.

Launches of a call, on the current stream; each compiles once per process, device and presence of valid lengths:
    * The attention kernel (kernel.py) over the whole units (query tile, head, batch), then the key-range pieces of
      the split tail; its host function builds the TMA atoms of K', V, the K' scales and v_mean.
    * The merge of the pieces (epilogue.py).
A call holds at least one key tile: deco_attention.api rejects a shorter sequence.
"""

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.typing import Int32, Int64

from flashinfer.experimental.deco_bsa_q64._shared.common.dsl import barrier_cta_sync
from flashinfer.experimental.deco_bsa_q64._shared.common.mem import gptr, sptr
from flashinfer.experimental.deco_bsa_q64._shared.runtime import (
    compiled,
    current_stream,
    gmem_ptr,
)
from .epilogue import PART_N, merge_partial_kernel
from .kernel import attn_kernel
from .kernel_t800 import attn_kernel as attn_kernel_t800
from .layout import EP, IDX_LIMIT, INDEX_BYTES, K_STEPS, KT, NTHR, QT, SMEM_BYTES

MAX_SPLIT = 6  # key-range pieces per unit of the split tail, at most


def split_plan(units: int, nT: int, nsm: int) -> tuple[int, int, int]:
    """Return (whole units, split units, pieces per unit); the last units % nsm + nsm // 2 units run as pieces."""
    parts = min(MAX_SPLIT, nT // 2)
    tail = min(units, units % nsm + nsm // 2)
    if parts < 2:
        return units, 0, 1
    return units - tail, tail, parts


ORDER_BUCKETS = 32


@cute.kernel
def order_by_count(
    counts: cute.Pointer, order: cute.Pointer, units: Int32, bucket_shift: Int32
):
    """Group longer units first. Each bucket claims a distinct range of launch slots."""
    tid = Int32(cute.arch.thread_idx()[0])
    hist = cute.arch.get_dyn_smem(cutlass.Int32, alignment=16)
    base = Int32(hist.toint())
    if tid < ORDER_BUCKETS:
        cute.arch.store(sptr(Int32, base + tid * 4), Int32(0))
    barrier_cta_sync(Int32(0), thread_count=NTHR)
    for slot in cutlass.range(tid, units, NTHR, unroll=1):
        count = cute.arch.load(gptr(Int32, counts.toint() + Int64(slot) * 4), Int32)
        bucket = (ORDER_BUCKETS - 1) - (count >> bucket_shift)
        cute.arch.atomic_add(sptr(Int32, base + bucket * 4), Int32(1))
    barrier_cta_sync(Int32(0), thread_count=NTHR)
    if tid < ORDER_BUCKETS:
        prefix = cute.arch.load(sptr(Int32, base + tid * 4), Int32)
        own = prefix
        for log_distance in cutlass.range_constexpr(5):
            distance = 1 << log_distance
            other = cute.arch.shuffle_sync_up(prefix, offset=distance)
            if tid >= distance:
                prefix += other
        cute.arch.store(sptr(Int32, base + tid * 4), prefix - own)
    barrier_cta_sync(Int32(0), thread_count=NTHR)
    for slot in cutlass.range(tid, units, NTHR, unroll=1):
        count = cute.arch.load(gptr(Int32, counts.toint() + Int64(slot) * 4), Int32)
        bucket = (ORDER_BUCKETS - 1) - (count >> bucket_shift)
        position = cute.arch.atomic_add(sptr(Int32, base + bucket * 4), Int32(1))
        cute.arch.store(gptr(Int32, order.toint() + Int64(position) * 4), slot)


def _make_attention_launcher(kernel, pv_mass_skip):
    @cute.jit
    def attn_launch(
        q_ptr: cute.Pointer,
        k_ptr: cute.Pointer,
        qsf_ptr: cute.Pointer,
        ksf_ptr: cute.Pointer,
        score_scale_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        vs_ptr: cute.Pointer,
        vm_ptr: cute.Pointer,
        o_ptr: cute.Pointer,
        part_ptr: cute.Pointer,
        flags_ptr: cute.Pointer,
        valid_tokens,
        tail_tile,
        sink_ptr,
        membership_ptr: cute.Pointer,
        tile_ptr: cute.Pointer,
        counts_ptr: cute.Pointer,
        order_ptr: cute.Pointer,
        bucket_shift: Int32,
        S: Int32,
        H: Int32,
        B: Int32,
        n_full: Int32,
        n_tail: Int32,
        parts: Int32,
        stream: cuda.CUstream,
    ):
        order_by_count(counts_ptr, order_ptr, n_full, bucket_shift).launch(
            grid=[1, 1, 1], block=[NTHR, 1, 1], smem=ORDER_BUCKETS * 4, stream=stream
        )
        kernel(
            q_ptr,
            qsf_ptr,
            score_scale_ptr,
            vs_ptr,
            o_ptr,
            part_ptr,
            flags_ptr,
            k_ptr,
            v_ptr,
            S,
            H,
            n_full,
            parts,
            valid_tokens,
            tail_tile,
            sink_ptr,
            membership_ptr,
            tile_ptr,
            counts_ptr,
            order_ptr,
            pv_mass_skip,
        ).launch(
            grid=[n_full + n_tail * parts, 1, 1],
            block=[NTHR, 1, 1],
            smem=SMEM_BYTES + cutlass.max(INDEX_BYTES, parts * 4),
            stream=stream,
        )

    return attn_launch


_ATTENTION_LAUNCHERS = {
    (False, False): _make_attention_launcher(attn_kernel, False),
    (True, False): _make_attention_launcher(attn_kernel, True),
    (False, True): _make_attention_launcher(attn_kernel_t800, False),
    (True, True): _make_attention_launcher(attn_kernel_t800, True),
}
attn_launch = _ATTENTION_LAUNCHERS[False, False]


@cute.jit
def merge_launch(
    part_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    vs_ptr: cute.Pointer,
    lens_ptr,
    S: Int32,
    H: Int32,
    n_full: Int32,
    n_tail: Int32,
    parts: Int32,
    stream: cuda.CUstream,
):
    merge_partial_kernel(part_ptr, o_ptr, vs_ptr, S, H, parts, n_full, lens_ptr).launch(
        grid=[n_tail, 1, 1], block=[NTHR, 1, 1], smem=QT * EP, stream=stream
    )


def scratch(
    B: int, S: int, H: int, nsm: int
) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    """Return the scratch of the attention, name -> (dtype, shape), which every call writes before it reads it."""
    nT = (S + KT - 1) // KT
    _, n_tail, parts = split_plan(nT * H * B, nT, nsm)
    return {"partial": (torch.float32, (max(1, n_tail * parts * PART_N * NTHR),))}


_compiled: dict[tuple[object, ...], Callable[..., object]] = {}


def run(
    buffers,
    o,
    index,
    counts,
    *,
    valid_tokens=None,
    sinks=None,
    sorted_unique=False,
    pv_mass_skip=False,
    skip_v_mean_compensation=False,
):
    """Run experimental Q64/K64 DeCo for finite MHA inputs.

    Inputs are prepared by #10437 FP8-PV. S must be at least 128 and
    divisible by 128. valid_tokens masks a common real prefix in the padded input.
    Counts in [0, capacity] and active indices in [0, S//64) are caller
    preconditions, not checked on GPU. Repeated and unordered selected blocks
    retain input order. Set sorted_unique when each active prefix is strictly
    increasing to enable the single-partial-tile specialization. Non-finite
    inputs need further qualification.
    """
    q4 = buffers["q4"]
    B, S, H, _ = q4.shape
    dev = q4.device
    if S < 128 or S % 128:
        raise ValueError("requires S divisible by 128 and at least 128")
    if valid_tokens is not None:
        if not 0 < valid_tokens <= S:
            raise ValueError("valid_tokens must be in (0, padded length]")
        if valid_tokens == S:
            valid_tokens = None
    nq = S // 64
    if (
        not isinstance(index, torch.Tensor)
        or index.ndim != 4
        or index.shape[:3] != (B, H, nq)
        or index.shape[3] < 1
        or index.dtype != torch.int32
        or index.device != dev
        or not index.is_contiguous()
    ):
        raise ValueError(
            "index must be contiguous int32 [B,H,S//64,capacity] on the input device with positive capacity"
        )
    if index.shape[-1] > max(IDX_LIMIT, nq):
        raise ValueError("index capacity exceeds the allocated per-query limit")
    smem_bytes = SMEM_BYTES + max(INDEX_BYTES, index.shape[-1] * 4)
    smem_limit = torch.cuda.get_device_properties(dev).shared_memory_per_block_optin
    if smem_bytes > smem_limit:
        raise ValueError(
            f"index capacity requires {smem_bytes} bytes of per-block shared memory "
            f"but the device limit is {smem_limit} bytes"
        )
    if (
        not isinstance(counts, torch.Tensor)
        or counts.shape != (B, H, nq)
        or counts.dtype != torch.int32
        or counts.device != dev
        or not counts.is_contiguous()
    ):
        raise ValueError(
            "counts must be contiguous int32 [B,H,S//64] on the input device"
        )
    if (
        not isinstance(o, torch.Tensor)
        or o.device != dev
        or o.dtype != torch.bfloat16
        or o.shape != (B, S, H, 128)
        or not o.is_contiguous()
        or o.data_ptr() % 16
    ):
        raise ValueError(
            "output must be contiguous BF16 [B,S,H,128] on input device and 16-byte aligned"
        )
    stream = current_stream(dev)
    ops = (
        (cutlass.Uint8, q4),
        (cutlass.Uint8, buffers["k4"]),
        (cutlass.Uint8, buffers["q_sf"]),
        (cutlass.Uint8, buffers["k_sf"]),
        (cutlass.Float32, buffers["score_scale"]),
        (cutlass.Uint8, buffers["v8"]),
        (cutlass.Float32, buffers["v8_scale"]),
        (cutlass.Uint8, buffers["v_mean"]),
        (cutlass.BFloat16, o),
    )
    ptrs = [gmem_ptr(dt, x, 16) for dt, x in ops]
    partial = gmem_ptr(cutlass.Float32, buffers["partial"], 16)
    flags = gmem_ptr(cutlass.Int32, buffers["v_flags"], 16)
    meta = [gmem_ptr(cutlass.Int32, x, 4) for x in (counts, index, counts)]
    order = torch.empty((B * H * nq,), device=dev, dtype=torch.int32)
    order_ptr = gmem_ptr(cutlass.Int32, order, 4)
    bucket_shift = max(0, index.shape[-1].bit_length() - 5)
    sizes = (S, H, B, B * H * nq, 0, index.shape[-1])
    sink_dtype = None
    sink_ptr = None
    if sinks is not None:
        sink_dtype = {
            torch.float32: cutlass.Float32,
            torch.bfloat16: cutlass.BFloat16,
        }.get(sinks.dtype)
        if (
            sink_dtype is None
            or sinks.shape != (H,)
            or sinks.device != dev
            or not sinks.is_contiguous()
        ):
            raise ValueError(
                "sinks must be a contiguous fp32 or bf16 tensor with one logit per head"
            )
        sink_ptr = gmem_ptr(sink_dtype, sinks, sink_dtype.width // 8)
    valid_arg = None if valid_tokens is None else Int32(valid_tokens)
    tail_tile = None
    if sorted_unique and valid_tokens is not None and S - valid_tokens < 64:
        tail_tile = nq - 1
    tail_arg = None if tail_tile is None else Int32(tail_tile)
    args = (
        *ptrs,
        partial,
        flags,
        valid_arg,
        tail_arg,
        sink_ptr,
        *meta,
        order_ptr,
        Int32(bucket_shift),
        *(Int32(n) for n in sizes),
        stream,
    )
    launch = _ATTENTION_LAUNCHERS[pv_mass_skip, skip_v_mean_compensation]
    key = (
        dev.index,
        launch,
        "q64k64",
        valid_arg is not None,
        tail_arg is not None,
        sink_dtype,
    )
    compiled(_compiled, key, lambda: launch, *args)(
        *ptrs,
        partial,
        flags,
        valid_tokens,
        tail_tile,
        sink_ptr,
        *meta,
        order_ptr,
        bucket_shift,
        *sizes,
        stream,
    )


def prepare_buffers(buffers):
    # Build each bulk-copy input in the exact shared-memory layout consumed by ldmatrix.
    k = buffers["k4"]
    b, s, h, _ = k.shape
    codes = k.view(b, s // 64, 64, h, 128)[..., :96].unflatten(-1, (K_STEPS, 2, 16))
    codes = codes.permute(0, 3, 1, 4, 2, 5, 6)
    import torch

    flip = ((torch.arange(64, device=k.device) & 4) != 0).view(1, 1, 1, 1, 64, 1, 1)
    codes = torch.where(flip, codes.flip(-2), codes).flatten(-4)
    scales = buffers["k_sf"].reshape(b, h, s // 128, K_STEPS, 32, 2, 8)
    scales = scales.permute(0, 1, 2, 5, 3, 4, 6).reshape(b, h, s // 64, -1)
    return {**buffers, "k4": torch.cat((codes, scales), dim=-1)}
