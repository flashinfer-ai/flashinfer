"""Full MAGI-2 forward. No external Sol-Attn2 installation is required.

Adapted from NVlabs/Sana b7eae64b10f32fb0195670614f4c2db525247d27
under Apache-2.0. Uses one packed KV bank and a fused output epilogue.
"""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=2)
def _load(arch):
    from torch.utils.cpp_extension import load

    from ...jit import env as jit_env

    if os.environ.get("FLASHINFER_DISABLE_JIT"):
        raise RuntimeError(
            "Sol-Attn2 requires JIT compilation, disabled by FLASHINFER_DISABLE_JIT"
        )

    source = jit_env.FLASHINFER_CSRC_DIR / "sol_attn2.cu"
    include = jit_env.FLASHINFER_INCLUDE_DIR
    if not source.exists():
        # A raw source checkout has no wheel data symlinks.
        root = Path(__file__).resolve().parents[3]
        source, include = root / "csrc/sol_attn2.cu", root / "include"
    header = include / "flashinfer/attention/sol_attn2.cuh"
    flags = ["-O3", "--use_fast_math", f"-gencode=arch=compute_{arch},code=sm_{arch}"]
    if arch == "107a":
        flags.append("-DSOL_ATTN2_E2M1")
    build = (flags, torch.__version__, torch.version.cuda)
    digest = hashlib.sha256(
        repr(build).encode() + source.read_bytes() + header.read_bytes()
    )
    name = "fi_sol_attn2_" + digest.hexdigest()[:20]
    cache = jit_env.FLASHINFER_JIT_DIR / name
    cache.mkdir(parents=True, exist_ok=True)
    return load(
        name,
        [str(source)],
        extra_cuda_cflags=flags,
        extra_include_paths=[str(include)],
        build_directory=str(cache),
    )


def run(q, k, v, prefix, beta, sinks, padded, fp4_format):
    capability = torch.cuda.get_device_capability(q.device)
    if capability == (10, 3) and fp4_format == "int4":
        arch = "103a"
    elif capability == (10, 7) and fp4_format == "e2m1":
        arch = "107a"
    else:
        raise ValueError("supported fp4_format pairs are SM103/int4 and SM107/e2m1")
    with torch.cuda.device(q.device):
        return _forward(_load(arch), q, k, v, prefix, beta, sinks, padded)


def _forward(ext, q, k, v, prefix, beta, sinks, padded):
    t, heads, dim = q.shape
    nq, nb, nk = (t + 127) // 128, (t + 63) // 64, (t + 255) // 256

    def alloc(*shape, dtype=torch.uint8):
        return torch.empty(shape, dtype=dtype, device=q.device)

    q4 = alloc(heads, nq, 11264)
    k64 = alloc(1, nk * 4, 4096)
    sf64 = alloc(1, nb, 512)
    v64 = alloc(1, nk * 4, 4608)
    kc = alloc(1, (nb + 255) // 256, 18432)
    vc = alloc(1, (nb + 127) // 128, 9216)
    moments = alloc(heads, nq, 2, dtype=torch.float32)
    unused = alloc(1, dtype=torch.float32)
    ext.prep(
        q.unsqueeze(0),
        k.unsqueeze(0),
        v.unsqueeze(0),
        q4,
        k64,
        sf64,
        v64,
        alloc(1, nb, dim, dtype=q.dtype),
        kc,
        vc,
        unused,
        unused,
        moments,
        unused,
        unused,
        prefix,
        True,
    )
    if prefix == t:
        moments.zero_()
    else:
        query = alloc(heads, nq, dim, dtype=torch.float32)
        keys = alloc(heads, nb, dim, dtype=torch.float32)
        mean = alloc(heads, 1, dim, dtype=torch.float32)
        ext.decode_mean(q4, kc, query, keys, t)
        if not ext.center_keys(keys, mean):
            torch.mean(keys, 1, keepdim=True, out=mean)
            keys.sub_(mean)
        cov_query = ext.covariance_query(query, keys)
        ext.moment_dots(query, mean, cov_query, moments)

    # The CUDA core packs routing words and both FP32 normalizers together.
    nw = heads * nq * ((nb + 31) // 32)
    raw = alloc(4 * (nw + 2 * heads * t))
    output = alloc(padded, heads, dim, dtype=q.dtype)
    counters = torch.zeros(2, dtype=torch.int32, device=q.device)
    ext.run(
        q4,
        k64,
        sf64,
        v64,
        kc,
        vc,
        moments,
        unused,
        output,
        alloc(heads, nq, dtype=torch.int32),
        raw,
        counters,
        t,
        t,
        ((prefix + 63) // 64) * 64,
        beta,
        True,
        True,
        sinks if sinks is not None else alloc(0, dtype=torch.float32),
        prefix % t,
    )
    # The last CTA already writes the part of the padding inside its tile.
    if padded > nq * 128:
        output[nq * 128 :].zero_()
    words = raw[: 4 * nw].view(torch.uint32).reshape(heads, nq, -1)
    basis, denom = raw[4 * nw :].view(torch.float32).reshape(2, heads, t).unbind()
    return output, (words, basis, denom)
