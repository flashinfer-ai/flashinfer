# SPDX-License-Identifier: Apache-2.0
"""Launch the exported Cake Q64 MHA and GQA kernels on compact DeCo operands."""

from functools import cache
from hashlib import sha256
from pathlib import Path

import torch
import tvm_ffi

from ....jit import gen_jit_spec

_CSRC = Path(__file__).resolve().parent / "csrc"
_FFI_INCLUDE = _CSRC.parents[3] / "cake_sage_block_sparse_attention_backend" / "csrc"
ATTENTION_SMEM_BYTES = 37504
MAX_INDEX_CAPACITY = 908
_GQA_MAX_CAPACITY = 400
_GQA_MAX_TILES = 1 << 15
_GQA_KINDS = {
    (False, False): "off",
    (True, False): "t800",
    (False, True): "raw_v",
    (True, True): "both",
}
_ATTENTION_KINDS = {
    (False, False): "attention",
    (True, False): "attention_centered_t800",
    (False, True): "attention_uncentered",
    (True, True): "attention_t800",
}


@cache
def _load(name):
    paths = [_CSRC / f"{name}_{suffix}.cu" for suffix in ("kernel", "binding")]
    digest = sha256()
    for path in paths:
        digest.update(path.read_bytes())
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"Warm up the Cake DeCo launch {name} before CUDA Graph capture"
        )
    if name.startswith("deco_gqa_"):
        ptxas = "-Xptxas=--register-usage-level=0,-O1"
    else:
        register_usage = 8 if name == "deco_q64_attention" else 5
        ptxas = (
            "-Xptxas=--maxrregcount=212,--disable-optimizer-constants,"
            f"--register-usage-level={register_usage}"
        )
    digest.update(ptxas.encode())
    return (
        gen_jit_spec(
            f"{name}_{digest.hexdigest()[:16]}",
            paths,
            extra_cuda_cflags=[
                "-gencode=arch=compute_120a,code=sm_120a",
                ptxas,
            ],
            extra_include_paths=[_FFI_INCLUDE],
            use_fast_math=False,
        )
        .build_and_load()
        .run
    )


def supports_mha(q, indices, counts, valid_tokens, sinks, sorted_unique):
    batch, seq, heads, _ = q.shape
    tiles = seq // 64
    valid = seq if valid_tokens is None else valid_tokens
    return (
        batch == 1
        and seq >= 128
        and seq % 128 == 0
        and 0 < valid <= seq
        and seq - valid < 128
        and sorted_unique
        and indices.ndim == 4
        and indices.shape[:3] == (batch, heads, tiles)
        and 1 <= indices.shape[-1] <= min(MAX_INDEX_CAPACITY, tiles)
        and counts.shape == (batch, heads, tiles)
        and all(
            x.device == q.device and x.dtype == torch.int32 and x.is_contiguous()
            for x in (indices, counts)
        )
        and sinks is not None
        and sinks.shape == (heads,)
        and sinks.device == q.device
        and sinks.dtype == torch.bfloat16
        and sinks.is_contiguous()
        and torch.cuda.get_device_properties(q.device).shared_memory_per_block_optin
        >= ATTENTION_SMEM_BYTES
    )


def supports_gqa(kv_tokens, capacity):
    return (
        capacity <= _GQA_MAX_CAPACITY and (kv_tokens + 127) // 128 * 2 <= _GQA_MAX_TILES
    )


def run(
    buffers,
    out,
    indices,
    counts,
    *,
    valid_tokens=None,
    sinks=None,
    sorted_unique=False,
    pv_mass_skip=False,
    skip_v_mean_compensation=False,
):
    q4 = buffers["q4"]
    batch, seq, heads, _ = q4.shape
    device = q4.device
    tiles = seq // 64
    valid = seq if valid_tokens is None else valid_tokens
    if (
        batch != 1
        or seq < 128
        or seq % 128
        or not 0 < valid <= seq
        or seq - valid >= 128
    ):
        raise ValueError("Cake requires one document and fewer than 128 padding tokens")
    if not sorted_unique or indices.ndim != 4:
        raise ValueError(
            "Cake requires 4-D indices with strictly increasing active prefixes"
        )
    capacity = indices.shape[-1]
    if not 1 <= capacity <= min(MAX_INDEX_CAPACITY, tiles):
        raise ValueError("Cake supports at most 908 selected KV blocks per query tile")
    if indices.shape != (batch, heads, tiles, capacity) or counts.shape != (
        batch,
        heads,
        tiles,
    ):
        raise ValueError("invalid Cake block-sparse metadata shapes")
    for metadata in (indices, counts):
        if (
            metadata.device != device
            or metadata.dtype != torch.int32
            or not metadata.is_contiguous()
        ):
            raise ValueError(
                "indices and counts must be contiguous int32 on the input device"
            )
    if (
        sinks is None
        or sinks.shape != (heads,)
        or sinks.device != device
        or sinks.dtype != torch.bfloat16
        or not sinks.is_contiguous()
    ):
        raise ValueError("Cake requires a contiguous BF16 sink logit for each head")
    if (
        out.shape != (batch, seq, heads, 128)
        or out.device != device
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or out.data_ptr() % 16
    ):
        raise ValueError("out must be contiguous aligned BF16 BSHD on the input device")
    limit = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    if limit < ATTENTION_SMEM_BYTES:
        raise ValueError(
            f"Cake attention requires {ATTENTION_SMEM_BYTES} bytes of per-block "
            f"shared memory but the device limit is {limit} bytes"
        )

    units = heads * tiles
    order = torch.empty(units, device=device, dtype=torch.int32)
    kind = _ATTENTION_KINDS[pv_mass_skip, skip_v_mean_compensation]
    with torch.cuda.device(device), tvm_ffi.use_torch_stream():
        _load("deco_blk64_order")(
            counts, order, units, max(0, capacity.bit_length() - 5), 1, 1, 1
        )
        _load(f"deco_q64_{kind}")(
            q4.view(torch.uint8),
            buffers["q_sf"].view(torch.uint8),
            buffers["score_scale"],
            buffers["v8_scale"],
            out,
            buffers["partial"],
            buffers["v_flags"],
            buffers["k4"].view(torch.uint8),
            buffers["v8"].view(torch.uint8),
            seq,
            heads,
            units,
            capacity,
            valid,
            (valid - 1) // 64,
            sinks,
            counts,
            indices,
            counts,
            order,
            units,
            1,
            1,
        )
    return out


def run_gqa(
    buffers,
    out,
    indices,
    counts,
    q_sizes,
    kv_sizes,
    *,
    pv_mass_skip=False,
    skip_v_mean_compensation=False,
):
    q4, k4 = buffers["q4"], buffers["k4"]
    batch, sq, hq, _ = q4.shape
    _, hkv, k_tiles, _ = k4.shape
    q_tiles = sq // 64
    units = batch * hq * q_tiles
    order = torch.empty(units, device=q4.device, dtype=torch.int32)
    kind = _GQA_KINDS[pv_mass_skip, skip_v_mean_compensation]
    with torch.cuda.device(q4.device), tvm_ffi.use_torch_stream():
        _load("deco_gqa_order")(order, q_tiles, hq // hkv)
        _load(f"deco_gqa_q64_{kind}")(
            q4,
            buffers["q_sf"],
            buffers["score_scale"],
            buffers["v8_scale"],
            out,
            buffers["v_flags"],
            k4,
            buffers["v8"],
            indices,
            counts,
            order,
            q_sizes,
            kv_sizes,
            sq,
            k_tiles * 64,
            hq,
            hkv,
            indices.shape[-1],
            units,
            1,
            1,
        )
