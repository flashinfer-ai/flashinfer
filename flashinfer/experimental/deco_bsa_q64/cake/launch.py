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

# Export names by (pv_mass_skip, skip_v_mean_compensation). The MHA exports use older
# names: "attention_t800" enables both options, "attention_centered_t800" only the first.
_MHA_EXPORTS = {
    (False, False): "deco_q64_attention",
    (True, False): "deco_q64_attention_centered_t800",
    (False, True): "deco_q64_attention_uncentered",
    (True, True): "deco_q64_attention_t800",
}
_GQA_EXPORTS = {
    (False, False): "deco_gqa_q64_off",
    (True, False): "deco_gqa_q64_t800",
    (False, True): "deco_gqa_q64_raw_v",
    (True, True): "deco_gqa_q64_both",
}


@cache
def _load(name, return_lse=False):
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
    options = [ptxas]
    if name in _MHA_EXPORTS.values() or name in _GQA_EXPORTS.values():
        digest.update((_CSRC / "deco_lse.cuh").read_bytes())
    if return_lse:
        options.append("-DFLASHINFER_DECO_RETURN_LSE")
        digest.update(b"return_lse")
    return (
        gen_jit_spec(
            f"{name}_{digest.hexdigest()[:16]}",
            paths,
            extra_cuda_cflags=[
                "-gencode=arch=compute_120a,code=sm_120a",
                *options,
            ],
            extra_include_paths=[_FFI_INCLUDE],
            use_fast_math=False,
        )
        .build_and_load()
        .run
    )


def run_mha(
    buffers,
    out,
    indices,
    counts,
    *,
    valid_tokens,
    sinks,
    pv_mass_skip=False,
    skip_v_mean_compensation=False,
    lse=None,
):
    """Run MHA on inputs accepted by support.mha_unsupported_reason."""
    q4 = buffers["q4"]
    _, seq, heads, _ = q4.shape
    device = q4.device
    tiles = seq // 64
    capacity = indices.shape[-1]
    valid = seq if valid_tokens is None else valid_tokens
    units = heads * tiles
    order = torch.empty(units, device=device, dtype=torch.int32)
    export = _MHA_EXPORTS[pv_mass_skip, skip_v_mean_compensation]
    lse_args = (lse,) if lse is not None else ()
    with torch.cuda.device(device), tvm_ffi.use_torch_stream():
        _load("deco_blk64_order")(
            counts, order, units, max(0, capacity.bit_length() - 5), 1, 1, 1
        )
        _load(export, lse is not None)(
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
            *lse_args,
            units,
            1,
            1,
        )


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
    lse=None,
):
    """Run GQA on shapes accepted by support.gqa_unsupported_reason."""
    q4, k4 = buffers["q4"], buffers["k4"]
    batch, sq, hq, _ = q4.shape
    _, hkv, k_tiles, _ = k4.shape
    q_tiles = sq // 64
    units = batch * hq * q_tiles
    order = torch.empty(units, device=q4.device, dtype=torch.int32)
    export = _GQA_EXPORTS[pv_mass_skip, skip_v_mean_compensation]
    lse_args = (lse,) if lse is not None else ()
    with torch.cuda.device(q4.device), tvm_ffi.use_torch_stream():
        _load("deco_gqa_order")(order, q_tiles, hq // hkv)
        _load(export, lse is not None)(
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
            *lse_args,
            units,
            1,
            1,
        )
