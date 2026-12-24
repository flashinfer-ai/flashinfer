# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM8x dense ``mm_bf16_fp4`` on the SM80 W4A16 MoE GEMM (``csrc/w4a16_moe_sm80.cu``).

Every ``mm_bf16_fp4`` backend name keeps its SM100+ requirements and runs here as the SM80 W4A16
GEMM2 of one expert: activation none, top-k 1, no finalize, the MoE prep's identity row map. A
float16 (float32) output runs the BF16 module whose GEMM2 writes FP16 (``W4A16_SM80_OUT_F16``),
rounded once from FP32 (FP32, ``W4A16_SM80_OUT_F32``).

``prepare_bf16_fp4_weights`` on SM8x returns every backend's packed weights: ``b`` uint8
``[N, ceil(size / N)]`` whose first ``size`` bytes are the packed weights, ``b_descale`` an empty
float8_e4m3fn tensor, ``alpha`` unchanged. ``mm_bf16_fp4`` also takes each backend's SM100+
format (``cute-dsl-native``'s canonical weight among them) and packs per call.

``mm_fp4`` (NVFP4 or MXFP4) runs on SM8x for every backend as the prep's exact BF16 restore of
``a`` and the dense GEMM ``gemm_fp4``, which reads the ``[N, K/2]`` weight and its 128x4-swizzled
scales as given, with a scalar or per-token ``alpha``. MXFP4's restore leaves out ``a``'s E8M0
scales, which ``gemm_fp4`` applies with ``b``'s per 32-value block. ``trtllm``'s ``b`` and
``b_descale`` (``nvfp4_quantize(do_shuffle=True)``) are read in their row shuffle; an 8x4-swizzled
``a_descale`` is restored as such. ``mm_nvfp4_svdquant`` runs the same GEMM into FP32 and adds
the low-rank term there, rounded once to ``out``.
"""

import functools
from typing import List, Optional, Tuple

import torch

from ..api_logging import _is_current_stream_capturing
from ..autotuner import (
    AutoTuner,
    ConstraintSpec,
    DynamicTensorSpec,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
)
from ..fused_moe.w4a16_moe_sm80 import _SM80_NO_EPILOGUE_EXT, _w4a16_moe_sm80_module
from ..fused_moe.prepare import (
    W4A16_SM80_TACTICS,
    _sm80_pack_weights,
    _w4a16_sm80_geometry,
)
from ..jit.fused_moe import gen_w4a16_moe_sm80_module
from ..jit.gemm import gen_mm_fp4_dequant_cublas_sm8x_module
from ..quantization.nvfp4_quantization_utils import (
    _UNSET,
    NVFP44Over6Config,
    resolve_nvfp4_4over6,
)
from ..utils import get_compute_capability, get_device_sm_count, round_up

# (row tile, GEMM2 variant) of the MoE tactics, GEMM1's variant dropped
_TACTICS = tuple(dict.fromkeys((r, g2) for r, _, g2 in W4A16_SM80_TACTICS))
_DEFAULT_TACTIC = (64, 0)
# SM86 and SM89: 16-bit dense GEMMs are tuned between summing each k128 in FP16 and in FP32
# (GeForce runs FP32-accumulate HMMA at half the FP16 rate, the professional parts at the same);
# untuned calls sum in FP32
_F16_ACC_CCS = ((8, 6), (8, 9))

_ones_cache: dict = {}
_zeros_cache: dict = {}


def _ones(device: torch.device) -> torch.Tensor:
    """The fp32 scalar 1 for calls without an alpha (a constant, not derived from a weight)."""
    key = (device.type, device.index)
    value = _ones_cache.get(key)
    if value is None:
        with torch.cuda.device(device):
            if _is_current_stream_capturing():
                raise RuntimeError(
                    "SM8x dense FP4 needs a constant on the device; run one call "
                    "before capturing it in a CUDA graph."
                )
            value = torch.ones(1, dtype=torch.float32, device=device)
            # published only once written, so another stream can read it without waiting
            torch.cuda.current_stream().synchronize()
        _ones_cache[key] = value
    return value


def _zeros(device: torch.device) -> torch.Tensor:
    """The fp32 scalar 0 for cuBLAS beta (a constant, initialized outside graph capture)."""
    key = (device.type, device.index)
    value = _zeros_cache.get(key)
    if value is None:
        with torch.cuda.device(device):
            if _is_current_stream_capturing():
                raise RuntimeError(
                    "SM8x dense FP4 dequant+cuBLAS needs a zero constant on the device; "
                    "run one call before capturing it in a CUDA graph."
                )
            value = torch.zeros(1, dtype=torch.float32, device=device)
            torch.cuda.current_stream().synchronize()
        _zeros_cache[key] = value
    return value


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def _gemm_target(out: torch.Tensor, m: int, n: int) -> torch.Tensor:
    """``out`` if the GEMM can write it (N % 8 == 0, contiguous, 16 B aligned), else a pad."""
    if n % 8 == 0 and out.is_contiguous() and out.data_ptr() % 16 == 0:
        return out
    return torch.empty((m, round_up(n, 8)), dtype=out.dtype, device=out.device)


def _flat_bytes(t: torch.Tensor) -> torch.Tensor:
    """``t``'s bytes in storage order as a flat uint8 alias (no copy); a strided view must cover
    one dense block (the 6-D scale view of the SM10x cute-dsl prep)."""
    if t.is_contiguous():
        return _bytes(t).reshape(-1)
    if (
        t.dim() == 2 and (tt := t.mT).is_contiguous()
    ):  # the transposed scale of a GEMM's B
        return _bytes(tt).reshape(-1)
    span = 1
    for stride, size in sorted(
        (st, sz) for st, sz in zip(t.stride(), t.shape, strict=True) if sz != 1
    ):
        if stride != span:
            raise ValueError(
                f"b_descale of shape {tuple(t.shape)} and strides {t.stride()} is not a "
                "view of one dense block"
            )
        span *= size
    offset, nbytes = t.storage_offset() * t.element_size(), span * t.element_size()
    if t.untyped_storage().nbytes() - offset < nbytes:
        raise ValueError("b_descale's view runs past its storage")
    return torch.empty(0, dtype=torch.uint8, device=t.device).set_(
        t.untyped_storage(), offset, (nbytes,), (1,)
    )


def _prepared_size(n: int, k: int) -> int:
    return _w4a16_sm80_geometry(n, k, False)[3]


def _is_prepared(a: torch.Tensor, b: torch.Tensor, b_descale: torch.Tensor) -> bool:
    """Whether ``(b, b_descale)`` is the SM8x prep's packed weights of an ``[N, a.shape[1]]``
    weight."""
    if b.dim() != 2 or b.dtype != torch.uint8 or a.dim() != 2 or b_descale.numel():
        return False
    n, k = int(b.shape[0]), int(a.shape[1])
    return n > 0 and k > 0 and int(b.shape[1]) == -(-_prepared_size(n, k) // n)


def sm8x_prepared_weight_shape(
    a: torch.Tensor,
    b: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor],
    block_size: int,
) -> Optional[Tuple[int, int]]:
    """``(N, K)`` of SM8x packed weights ``b`` (checked as a backend checks its prepared weight), or
    None when ``a`` is not on an SM8x device or ``b`` is not packed weights."""
    if not a.is_cuda or get_compute_capability(a.device)[0] != 8:
        return None
    if not _is_prepared(a, b, b_descale):
        return None
    n, k = int(b.shape[0]), int(a.shape[1])
    if block_size != 16 or k % 16:
        raise ValueError(
            f"SM8x packed weights require block_size=16 and K%16=0; got {block_size}, K={k}"
        )
    if n * k >= 2**31:
        raise ValueError("SM8x packed weights require N*K below 2**31")
    if not b.is_contiguous() or b.data_ptr() % 16:
        raise ValueError("SM8x packed weights must be contiguous and 16 B aligned")
    tensors = [b, b_descale]
    if alpha is not None:
        if (
            alpha.dtype != torch.float32
            or tuple(alpha.shape) != (1,)
            or not alpha.is_contiguous()
        ):
            raise ValueError("alpha must be a contiguous float32 tensor of shape (1,)")
        tensors.append(alpha)
    if any(t.device != a.device for t in tensors):
        raise ValueError("a, b, b_descale and alpha must be on the same device")
    return n, k


def check_sm8x_blackwell_prepared_weight(
    a: torch.Tensor,
    b: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor],
    block_size: int,
    backend: str,
) -> bool:
    """The source-built Blackwell backends' checks on SM8x packed weights (False: not packed
    weights)."""
    nk = sm8x_prepared_weight_shape(a, b, b_descale, alpha, block_size)
    if nk is None:
        return False
    n, _ = nk
    if a.dtype != torch.bfloat16:
        raise ValueError(
            "source-built BF16 x FP4 GEMM expects a as bfloat16 [M, K]; "
            f"got dtype={a.dtype}, shape={tuple(a.shape)}"
        )
    if backend == "blackwell-native":
        if out_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"blackwell-native supports bfloat16 or float16 output; got {out_dtype}"
            )
    elif backend == "blackwell-tiled":
        if n % 64 != 0:
            raise ValueError(
                f"blackwell-tiled requires N to be a multiple of 64; got N={n}"
            )
        if out_dtype != torch.bfloat16:
            raise ValueError(
                f"blackwell-tiled requires bfloat16 output; got {out_dtype}"
            )
    else:
        raise ValueError(f"unknown source-built BF16 x FP4 backend {backend!r}")
    m = int(a.shape[0])
    if out is not None and (
        tuple(out.shape) != (m, n)
        or out.dtype != out_dtype
        or out.device != a.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "out must be contiguous, on the same device, and have shape/dtype "
            f"{(m, n)}/{out_dtype}"
        )
    if not a.is_contiguous():
        raise ValueError("a, b, and b_descale must be contiguous")
    if m <= 0:
        raise ValueError(f"M and N must be positive; got M={m}, N={n}")
    return True


def _unswizzle(b_descale: torch.Tensor, n: int, k_sf: int) -> torch.Tensor:
    """Linear ``(N, K_sf)`` uint8 scales of a 128x4-swizzled buffer (1-D, 2-D or the 6-D view)."""
    from .gemm_bf16_fp4 import _unswizzle_sf_128x4

    nbytes = round_up(n, 128) * round_up(k_sf, 4)
    flat = _flat_bytes(b_descale)
    if flat.numel() < nbytes:
        raise ValueError(
            f"b_descale has {flat.numel()} bytes but the 128x4-swizzled layout for "
            f"N={n}, K_sf={k_sf} requires at least {nbytes}"
        )
    return _unswizzle_sf_128x4(flat, n, k_sf)


def _unpack_tiled(b: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """``(N, K/2)`` uint8 of the int32 ``(K/16, 2N)`` cute-dsl repack (its byte gather inverted)."""
    from .gemm_bf16_fp4_cute_dsl import _cute_dsl_pack_fp4_weight

    idx = torch.arange(512, device=b.device)
    lo, hi = (
        _cute_dsl_pack_fp4_weight(v.to(torch.uint8).view(8, 64))  # one 16 K x 64 N tile
        .view(torch.uint8)
        .reshape(-1)
        .long()
        for v in (idx & 255, idx >> 8)
    )
    src = hi * 256 + lo  # packed byte j holds tile byte src[j]
    k_tiles, n_tiles = k // 16, n // 64
    tile = torch.empty((k_tiles, n_tiles, 512), dtype=torch.uint8, device=b.device)
    tile[:, :, src] = b.contiguous().view(torch.uint8).view(k_tiles, n_tiles, 512)
    return (
        tile.view(k_tiles, n_tiles, 8, 64)
        .permute(0, 2, 1, 3)
        .reshape(k // 2, n)
        .t()
        .contiguous()
    )


def _pack_sm80_weights(w: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """Packed weights ``[1, size]`` of ``w`` uint8 ``(N, K/2)`` and linear E4M3 ``sf``
    ``(N, K/16)``."""
    return _sm80_pack_weights(w.contiguous()[None], sf.contiguous()[None], gated=False)


def _format_of(backend: str, b: torch.Tensor) -> str:
    """The SM100+ format of ``backend``'s prepared ``b``."""
    if backend in ("cudnn", "blackwell-native"):
        return "linear"
    if backend == "blackwell-tiled":
        return "tiled"
    if backend == "cute-dsl-native":
        return "swz128x4"
    if backend == "cute-dsl":
        return "swz128x4" if b.dtype == torch.uint8 else "tiled"
    raise ValueError(f"unknown mm_bf16_fp4 backend {backend!r}")


def _call_prepared_weight(
    a: torch.Tensor, b: torch.Tensor, b_descale: torch.Tensor, backend: str
) -> Tuple[torch.Tensor, int]:
    """Packed weights ``[1, size]`` and N of one call's weight: SM8x packed weights as given, an
    SM100+ format converted."""
    k = int(a.shape[1])
    if _is_prepared(a, b, b_descale):
        n = int(b.shape[0])
        if not b.is_contiguous() or b.data_ptr() % 16 or b.device != a.device:
            raise ValueError(
                "SM8x packed weights must be contiguous, 16 B aligned and on a's device"
            )
        size = _prepared_size(n, k)
        return b.view(-1)[:size].view(1, size), n
    fmt = _format_of(backend, b)
    if fmt == "tiled":
        if b.dim() != 2 or b.dtype != torch.int32 or int(b.shape[1]) % 128:
            raise ValueError(
                f"{backend} expects the int32 [K/16, N*2] weight; got {b.dtype} "
                f"{tuple(b.shape)}"
            )
        n, kb = int(b.shape[1]) // 2, int(b.shape[0]) * 16
    else:
        if b.dim() != 2 or b.dtype != torch.uint8:
            raise ValueError(
                f"{backend} expects the uint8 [N, K/2] weight; got {b.dtype} "
                f"{tuple(b.shape)}"
            )
        n, kb = int(b.shape[0]), int(b.shape[1]) * 2
    if kb != k:
        raise ValueError(f"a.shape[1]={k} but prepared b encodes K={kb}")
    if b.device != a.device or b_descale.device != a.device:
        raise ValueError("a, b, and b_descale must be on the same device")
    k_sf = k // 16
    if fmt == "linear":
        if tuple(b_descale.shape) != (n, k_sf) or b_descale.element_size() != 1:
            raise ValueError(
                f"{backend} expects linear E4M3 scales of shape {(n, k_sf)}; got "
                f"{b_descale.dtype} {tuple(b_descale.shape)}"
            )
        return _pack_sm80_weights(b, b_descale.view(torch.uint8)), n
    if fmt == "swz128x4":
        return _pack_sm80_weights(b, _unswizzle(b_descale, n, k_sf)), n
    if b_descale.dtype != torch.uint8 or tuple(b_descale.shape) != (k_sf, n):
        raise ValueError(
            f"{backend} expects S0E5M3 uint8 scales of shape {(k_sf, n)}; got "
            f"{b_descale.dtype} {tuple(b_descale.shape)}"
        )
    # S0E5M3 (FP16 bits 14..7 of the positive E4M3 value) back to E4M3
    sf = (
        (b_descale.t().to(torch.int16) << 7)
        .view(torch.float16)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    return _pack_sm80_weights(_unpack_tiled(b, n, k), sf), n


def sm8x_prepare_bf16_fp4_weights(
    b: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor],
    block_size: int,
    backend: str,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """``prepare_bf16_fp4_weights`` on SM8x (after its common checks): the packed weights of the
    canonical weight, under ``backend``'s own preparation checks."""
    n, k = int(b.shape[0]), int(b.shape[1]) * 2
    if backend == "cute-dsl-native":
        from .kernels.native_bf16_fp4.support import check_weights

        check_weights(b, b_descale, alpha, block_size)
    elif backend in ("blackwell-native", "blackwell-tiled"):
        if block_size != 16:
            raise ValueError(
                "source-built BF16 x FP4 preparation requires block_size=16; "
                f"got {block_size}"
            )
        if b.device != b_descale.device:
            raise ValueError(
                "b and b_descale must be on the same device; got "
                f"{b.device} and {b_descale.device}"
            )
        if alpha is not None and alpha.device != b.device:
            raise ValueError(
                f"alpha must be on the same device as b ({b.device}); got {alpha.device}"
            )
        if backend == "blackwell-tiled" and n % 64 != 0:
            raise ValueError(
                f"blackwell-tiled requires N to be a multiple of 64; got N={n}"
            )
    rec = _pack_sm80_weights(b, _unswizzle(b_descale, n, k // block_size))
    size = int(rec.shape[1])
    row = -(-size // n)
    buf = torch.zeros(n * row, dtype=torch.uint8, device=b.device)
    buf[:size] = rec.view(-1)
    return (
        buf.view(n, row),
        torch.empty(0, dtype=torch.float8_e4m3fn, device=b.device),
        alpha,
    )


@functools.cache
def _out_module(dtype: torch.dtype):
    """The BF16 module whose GEMM2 writes ``dtype``, float16 or float32."""
    out = "f16" if dtype == torch.float16 else "f32"
    return gen_w4a16_moe_sm80_module(out=out).build_and_load()


def _route_bufs(
    device: torch.device, rows: int, prep_groups: int, r: int, max_blocks: int
) -> Tuple[torch.Tensor, ...]:
    """The int32 ``meta``, ``rowmap`` and ``workspace`` of ``_route_rows`` (the last the W4A16
    prep's for routing ``prep_groups`` groups; 0: no prep routing), one allocation."""
    ints = 1 + 2 * max_blocks, max_blocks * r, (-(-rows // 2048) + 1) * prep_groups
    return torch.empty(sum(ints), dtype=torch.int32, device=device).split(ints)


def _run(
    a: torch.Tensor,
    rec: torch.Tensor,
    n: int,
    alpha: torch.Tensor,
    out: torch.Tensor,
    tactic: Tuple[int, int],
) -> None:
    """``out[:, :n] = a @ W^T * alpha`` (``out`` BF16 or FP16) on the packed weights: one expert's
    GEMM2, rows in token order."""
    r, g2 = tactic
    m, k = int(a.shape[0]), int(a.shape[1])
    max_blocks = -(-m // r)
    meta, rowmap, workspace = _route_bufs(a.device, m, 1, r, max_blocks)
    topk_ids = torch.zeros((m, 1), dtype=torch.int32, device=a.device)
    module = _w4a16_moe_sm80_module(None, False, None, False)
    # the BF16 module's prep; an FP16 or FP32 output takes that output module's GEMM2
    gemm = module.gemm if out.dtype == torch.bfloat16 else _out_module(out.dtype).gemm
    module.prep(
        topk_ids, meta, rowmap, workspace, 1, r, max_blocks, None, None, None, False, None,
        None, 0, None, None, None, None, None,
    )  # fmt: skip
    cols = _w4a16_sm80_geometry(n, k, False)[0]
    gemm(
        rec, alpha, a, meta, rowmap, out, r, 0, 1, cols, k, int(out.shape[1]), max_blocks,
        g2, None, None, None, None, None, None, None, 1, *_SM80_NO_EPILOGUE_EXT,
    )  # fmt: skip


class Sm8xBf16Fp4Runner(TunableRunner):
    """``_run`` behind ``mm_bf16_fp4`` as an autotuner candidate; inputs ``[a, packed_weights,
    b_descale, alpha, out_dtype, out]`` (``out`` the GEMM target, of ``out_dtype``); tactic
    (row tile, GEMM2 variant)."""

    def __init__(self, key: tuple, n: int):
        self.key, self.n = key, n

    def __hash__(self) -> int:
        return hash((self.key, self.n))

    def get_cache_key_extras(self, inputs) -> tuple:
        return (self.key, inputs[0].dtype, inputs[4])

    def get_valid_tactics(self, inputs, profile: OptimizationProfile) -> List:
        return list(_TACTICS)

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        a, rec, _, alpha, _, out = inputs
        if tactic is None or tactic == -1:
            tactic = _DEFAULT_TACTIC
        _run(a, rec, self.n, alpha, out, tuple(tactic))
        return out


def sm8x_mm_bf16_fp4(
    a: torch.Tensor,
    b: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor],
    *,
    backend: str,
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    """``mm_bf16_fp4`` on SM8x (after the backend's requirement check), with that backend's
    output contract. An unaligned, strided or N % 8 != 0 output is written through a buffer
    of its dtype."""
    if backend == "cute-dsl" and out_dtype != torch.bfloat16:
        raise NotImplementedError(
            f"cute-dsl currently requires a bfloat16 output; got {out_dtype}."
        )
    if not a.is_contiguous():
        raise ValueError("a, b, and b_descale must be contiguous")
    rec, n = _call_prepared_weight(a, b, b_descale, backend)
    m = int(a.shape[0])
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=out_dtype)
    elif tuple(out.shape) != (m, n):
        raise ValueError(f"out shape {tuple(out.shape)} != expected {(m, n)}")
    elif out.dtype != out_dtype:
        raise TypeError(f"out dtype {out.dtype} != requested out_dtype {out_dtype}")
    elif out.device != a.device:
        raise ValueError(f"out is on {out.device} but a is on {a.device}")
    if m == 0:
        return out
    if a.data_ptr() % 16:
        a = a.clone()
    if alpha is None:
        alpha = _ones(a.device)
    target = _gemm_target(out, m, n)
    from .gemm_bf16_fp4_cudnn import _BF16_FP4_TUNING_CONFIG

    runner = Sm8xBf16Fp4Runner(("mm_bf16_fp4", backend), n)
    inputs = [a, rec, b_descale, alpha, out_dtype, target]
    chosen, tactic = AutoTuner.get().choose_one(
        "bf16_fp4_gemm", [runner], _BF16_FP4_TUNING_CONFIG, inputs
    )
    chosen(inputs=inputs, tactic=tactic)
    if target is not out:
        out.copy_(target[:, :n])
    return out


@functools.cache
def _f16acc_module(nvfp4_4over6_config=None):
    """The FP16 module whose dense GEMM sums each k128 in FP16 (FP16 output; SM86's and
    SM89's NVFP4 ``mm_fp4``)."""
    return gen_w4a16_moe_sm80_module(
        nvfp4_4over6_config, False, None, "acc"
    ).build_and_load()


def _mm_module(dtype: torch.dtype, nvfp4: bool, f16_acc: bool):
    """The BF16 module, or an FP16 or FP32 output's (its prep and GEMM both); with ``f16_acc``
    an FP16 output of unshuffled NVFP4 operands with 128x4 scales (``nvfp4``), the
    FP16-accumulate one."""
    if dtype == torch.bfloat16:
        return _w4a16_moe_sm80_module(None, False, None, False)
    if dtype == torch.float16 and nvfp4 and f16_acc:
        return _f16acc_module(None)
    return _out_module(dtype)


def _run_fp4(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor],
    out: torch.Tensor,
    r: int,
    mx: bool,
    shuffled: bool,
    sf_8x4: bool,
    split: int,
    workspace: Optional[torch.Tensor] = None,
    f16_acc: bool = False,
) -> None:
    """``out = (a @ b) * alpha`` for ``mm_fp4``'s NVFP4 (MXFP4: ``mx``) operands: the prep
    restores ``a`` to BF16 exactly (MXFP4: without its scales; ``sf_8x4``: its scales 8x4
    swizzled), then the dense GEMM (``gemm_fp4``) reads ``b`` and its 128x4-swizzled scales as
    given (MXFP4: and ``a``'s; ``shuffled``: both in the trtllm row shuffle). ``split`` > 1
    (NVFP4, unshuffled, K % 128 == 0): each output tile's K is split over ``split`` CTAs, whose
    FP32 partial sums the tile's last CTA adds in split order (``gemm_fp4_split_k``). One host
    call takes the operands as given and runs both. ``workspace``: the current stream's byte
    buffer for their scratch if large enough. ``f16_acc``: an FP16 output of unshuffled NVFP4
    operands sums each k128 in FP16."""
    m = int(a.shape[0])
    if m == 0:
        return
    if alpha is None:
        alpha = _ones(a.device)
    elif not alpha.is_contiguous():  # a per-token view; the GEMMs read it densely
        alpha = alpha.contiguous()
    module = _mm_module(out.dtype, not (mx or shuffled or sf_8x4), f16_acc)
    # the dense prep (split > 1's arrival counts are in the call's scratch, zeroed by the prep)
    args = (r, 5 if mx else 6 if sf_8x4 else 0, shuffled, split, workspace)
    if module.mm_fp4(a, b, a_descale, b_descale, alpha, out, *args):
        return
    # an operand's layout or alignment the one call does not take: normalized first
    a = _bytes(a)  # mm_fp4 also takes the native packed FP4 dtype
    if not a.is_contiguous() or a.data_ptr() % 16:
        a = a.clone(memory_format=torch.contiguous_format)
    w = _bytes(b).t()
    if not w.is_contiguous() or w.data_ptr() % 16:
        w = w.clone(memory_format=torch.contiguous_format)
    sf = _flat_bytes(b_descale)
    if sf.data_ptr() % 16:
        sf = sf.clone()
    asf = _flat_bytes(a_descale)
    if asf.data_ptr() % 4:
        asf = asf.clone()
    n = int(b.shape[1])
    target = _gemm_target(out, m, n)
    if not module.mm_fp4(a, w.t(), asf, sf, alpha, target, *args):
        raise RuntimeError("mm_fp4 on SM8x: normalized operands were not taken")
    if target is not out:
        out.copy_(target[:, :n])


_FP4_SPLITS = tuple(range(2, 17))
_R64_CTA_SMEM = 80896  # a gemm_ow R 64 CTA's shared memory with the driver's 1 KiB


def _r64_resident(device: torch.device) -> int:
    """The CTAs of a gemm_ow R 64 kernel resident at once (the launch's P)."""
    smem = torch.cuda.get_device_properties(device).shared_memory_per_multiprocessor
    return get_device_sm_count(device) * min(2, smem // _R64_CTA_SMEM)


def _last_wave(tiles: int, resident: int) -> int:
    """The tiles after whole waves of ``resident`` (one tile a CTA): in 1 .. resident."""
    return tiles - (tiles - 1) // resident * resident


def _grouped_split(device: torch.device, m: int, n: int, k: int, split: int) -> int:
    """``split`` -2, -3 at the M's own tiles: a tactic tuned at a bucket's M can meet fewer
    tiles, under its window of over half the resident CTAs (-2: the last wave's, after whole
    waves of all; -3: up to twice all), where a tile would span over 3 CTAs. The base split 2
    below the window, 1 above."""
    resident = _r64_resident(device)
    tiles = -(-m // 64) * -(-n // 128)
    window = _last_wave(tiles, resident) if split == -2 else tiles
    if resident // 2 < window <= (resident if split == -2 else 2 * resident) and (
        resident * tiles * (k // 128) + resident
        <= 2**31 - 1  # the kernel's int k-step indices
    ):
        return split
    return 2 if tiles <= resident // 2 else 1


def _tactics(
    device: torch.device,
    m: int,
    k: int,
    n: int,
    splittable,
    prune_high_occ_small_r: bool = False,
) -> List:
    """The row tiles, then with ``splittable`` and K % 128 == 0 the (row tile, split) pairs
    whose CTAs fit 8 per SM.

    When ``prune_high_occ_small_r`` is enabled (opt-in for the SM80 BF16 unshuffled 128x4
    NVFP4 dequant-eligible path), ``m >= 64`` with at least two full resident ``R=64``
    waves prunes smaller row tiles (8, 16, 32), which lost 19/19 paired cold-L2 comparisons
    against ``R=64`` (1.07x-1.82x slower). All other paths keep ``(8, 16, 32, 64)`` unchanged."""
    resident = _r64_resident(device)
    tiles = -(-m // 64) * -(-n // 128)
    row_tiles = (
        (64,)
        if (prune_high_occ_small_r and m >= 64 and tiles >= 2 * resident)
        else (8, 16, 32, 64)
    )
    tactics: List = list(row_tiles)
    if splittable and k % 128 == 0 and m != 0:
        sms = get_device_sm_count(device)
        for r in row_tiles:
            r_tiles = -(-m // r) * -(-n // 128)
            tactics += [
                (r, s) for s in _FP4_SPLITS if s <= k // 128 and r_tiles * s <= 8 * sms
            ]
        # the grouped splits of R 64 (split -2: groups of tiles of the last wave of all resident CTAs,
        # the whole waves before it a tile a CTA; -3: all tiles one group, up to twice all, a tile on
        # at most 2 CTAs): the (last wave's) tiles over half the resident CTAs
        if k >= 256 and resident * tiles * (k // 128) + resident <= 2**31 - 1:
            last = _last_wave(tiles, resident)
            # -2 on 2 CTAs an SM (an A100) at K 5120, the one K measured: the last wave's idle
            # share (1 - last / resident) over 0.039 (200 / 5120) of a wave for each whole wave
            # before it; any other K or a 1 CTA an SM keeps every -2 that has a window
            pays = (
                resident != 2 * sms
                or k != 5120
                or (
                    (resident - last) * 5120
                    > 200 * resident * ((tiles - 1) // resident)
                )
            )
            tactics += [(64, -2)] * (resident // 2 < last and pays)
            tactics += [(64, -3)] * (resident // 2 < tiles <= 2 * resident)
    return tactics


class Sm8xMmFp4Runner(TunableRunner):
    """``_run_fp4`` behind ``mm_fp4`` as an autotuner candidate on ``mm_fp4``'s inputs; tactic:
    the row tile, or (row tile, split) for a split over K (NVFP4, unshuffled, K % 128 == 0, at
    most 8 CTAs per SM, which bounds the partial sums' scratch). ``f16_acc``: the candidate
    that sums each k128 of an FP16 output of NVFP4 operands in FP16; ``f32_acc_rival``: the
    FP32-accumulate candidate tuned against it, tagged in the cache key (the autotuner's file
    key leaves the runner's hash out, and an untagged SM86/SM89 entry is the FP16 one's)."""

    def __init__(
        self,
        shuffled: bool,
        sf_8x4: bool,
        f16_acc: bool = False,
        f32_acc_rival: bool = False,
        prune_high_occ_small_r: bool = False,
    ):
        self.shuffled = shuffled
        self.sf_8x4 = sf_8x4
        self.f16_acc = f16_acc
        self.f32_acc_rival = f32_acc_rival
        self.prune_high_occ_small_r = prune_high_occ_small_r

    def __hash__(self) -> int:
        # the value ``TunableRunner.__hash__`` computes over ``__dict__``, without the walk
        return hash(
            (
                self.shuffled,
                self.sf_8x4,
                self.f16_acc,
                self.f32_acc_rival,
                self.prune_high_occ_small_r,
            )
        )

    def _acc_tag(self) -> tuple:
        return ("f32_acc",) if self.f32_acc_rival else ()

    def get_cache_key_extras(self, inputs) -> tuple:
        alpha_rows = inputs[4] is not None and inputs[4].numel() > 1
        return (inputs[5], alpha_rows, inputs[8], self.shuffled, self.sf_8x4) + (
            self._acc_tag()
        )

    def get_valid_tactics(self, inputs, profile: OptimizationProfile) -> List:
        a, b = inputs[0], inputs[1]
        return _tactics(
            a.device,
            int(a.shape[0]),
            2 * int(a.shape[1]),
            int(b.shape[1]),
            inputs[8] and not self.shuffled,
            prune_high_occ_small_r=self.prune_high_occ_small_r,
        )

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        a, b, a_descale, b_descale, alpha, _, out = inputs[:7]
        if tactic is None or tactic == -1:
            tactic = 64
        r, split = (tactic, 1) if isinstance(tactic, int) else tuple(tactic)
        if split < 0:
            split = _grouped_split(
                a.device,
                int(a.shape[0]),
                int(b.shape[1]),
                2 * int(a.shape[1]),
                split,
            )
        _run_fp4(
            a,
            b,
            a_descale,
            b_descale,
            alpha,
            out,
            r,
            not inputs[8],
            self.shuffled,
            self.sf_8x4,
            split,
            inputs[9] if len(inputs) > 9 else None,
            self.f16_acc,
        )
        return out

    __call__ = forward  # the base's ``__call__`` only forwards


@functools.cache
def _runner(
    shuffled: bool,
    sf_8x4: bool,
    f16_acc: bool,
    f32_acc_rival: bool = False,
    prune_high_occ_small_r: bool = False,
) -> Sm8xMmFp4Runner:
    """One runner per layout and accumulator: its attributes are read-only, so calls share it."""
    return Sm8xMmFp4Runner(
        shuffled, sf_8x4, f16_acc, f32_acc_rival, prune_high_occ_small_r
    )


_DEQUANT_W_BUDGET_BYTES = 128 << 20


@functools.cache
def _dequant_cublas_module():
    return gen_mm_fp4_dequant_cublas_sm8x_module().build_and_load()


def _dequant_chunk_tactics(k: int, n: int) -> List[int]:
    """Single N-chunk row count (multiple of 128) bounding the BF16 weight workspace.

    A fixed 128 MiB budget bounds transient weight scratch above L2 while keeping large
    cuBLAS N-tiles, avoiding sub-chunk heuristic non-monotonicity and extra tuning cost.
    Returns an empty list when even a single 128-row tile exceeds the budget."""
    if k <= 0 or n <= 0:
        return []
    rows = (_DEQUANT_W_BUDGET_BYTES // (2 * k)) // 128 * 128
    if rows < 128:
        return []
    return [min(rows, round_up(n, 128))]


class Sm8xMmFp4DequantCublasRunner(TunableRunner):
    """SM8x NVFP4 BF16 ``mm_fp4`` candidate: linear BF16 dequantization + cuBLAS BF16 GEMM
    (FP32 compute, ``CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION``; matches
    ``Sm8xMmFp4Runner`` bit-exact on tested ``alpha=None`` shapes, and within 1 BF16 ULP for
    non-unit alpha except rare near-zero points within ``1e-6 * max(|alpha|, 1)``).
    Tactic: N-chunk row count (multiple of 128)."""

    def __init__(self, disallow_rpr: bool = True):
        self.disallow_rpr = disallow_rpr

    def __hash__(self) -> int:
        return hash((type(self).__name__, self.disallow_rpr))

    def get_cache_key_extras(self, inputs) -> tuple:
        return ("dequant_cublas", inputs[5], inputs[8], self.disallow_rpr)

    def get_valid_tactics(self, inputs, profile: OptimizationProfile) -> List:
        a, b = inputs[0], inputs[1]
        return _dequant_chunk_tactics(2 * int(a.shape[1]), int(b.shape[1]))

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        a, b, a_descale, b_descale, alpha, _, out = inputs[:7]
        m = int(a.shape[0])
        if m == 0:
            return out
        k = 2 * int(a.shape[1])
        n = int(b.shape[1])
        if tactic is None or tactic == -1:
            tactics = _dequant_chunk_tactics(k, n)
            if not tactics:
                raise ValueError(
                    f"Sm8xMmFp4DequantCublasRunner: K={k} exceeds the "
                    f"{_DEQUANT_W_BUDGET_BYTES // (1 << 20)} MiB weight chunk budget"
                )
            n_chunk_rows = tactics[0]
        else:
            n_chunk_rows = int(tactic)
        if alpha is None:
            alpha = _ones(a.device)
        elif not alpha.is_contiguous():
            alpha = alpha.contiguous()
        beta_zero = _zeros(a.device)
        workspace = inputs[9] if len(inputs) > 9 else None
        module = _dequant_cublas_module()
        with torch.cuda.device(a.device):
            cublas_handle = torch.cuda.current_blas_handle()
        if module.mm_fp4_dequant_cublas_sm8x(
            a,
            b,
            a_descale,
            b_descale,
            alpha,
            beta_zero,
            out,
            cublas_handle,
            n_chunk_rows,
            self.disallow_rpr,
            workspace,
        ):
            return out
        # Normalize unaligned / non-contiguous layout before launching.
        a = _bytes(a)
        if not a.is_contiguous() or a.data_ptr() % 16:
            a = a.clone(memory_format=torch.contiguous_format)
        w = _bytes(b).t()
        if not w.is_contiguous() or w.data_ptr() % 16:
            w = w.clone(memory_format=torch.contiguous_format)
        asf = _flat_bytes(a_descale)
        if asf.data_ptr() % 4:
            asf = asf.clone()
        sf = _flat_bytes(b_descale)
        if sf.data_ptr() % 16:
            sf = sf.clone()
        target = _gemm_target(out, m, n)
        if not module.mm_fp4_dequant_cublas_sm8x(
            a,
            w.t(),
            asf,
            sf,
            alpha,
            beta_zero,
            target,
            cublas_handle,
            n_chunk_rows,
            self.disallow_rpr,
            workspace,
        ):
            raise RuntimeError(
                "mm_fp4_dequant_cublas_sm8x: normalized operands were not taken"
            )
        if target is not out:
            out.copy_(target[:, :n])
        return out

    __call__ = forward


@functools.cache
def _dequant_cublas_runner(disallow_rpr: bool = True) -> Sm8xMmFp4DequantCublasRunner:
    return Sm8xMmFp4DequantCublasRunner(disallow_rpr)


def sm8x_mm_fp4_runners(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    out: torch.Tensor,
    use_8x4_sf_layout: bool,
    use_shuffled_weight: bool = False,
    use_nvfp4: bool = True,
) -> List[TunableRunner]:
    """The ``mm_fp4`` runners of every backend on SM8x (after the backend's requirement
    check); ``use_shuffled_weight``: ``b`` and its scales in the trtllm backend's row shuffle.
    On SM86 and SM89 an FP16 output of NVFP4 operands with 128x4 scales, unshuffled, has the
    FP32-accumulate runner first (the untuned default) and the FP16-accumulate one after it.
    On SM8x a BF16 output of unshuffled NVFP4 operands with 128x4 scales, scalar alpha, and
    N % 8 == 0 also offers ``Sm8xMmFp4DequantCublasRunner`` as an autotuner candidate after
    the default ``Sm8xMmFp4Runner``; high-occupancy small-R pruning stays SM80-only because
    R=16/R=32 outperform R=64 on SM86/SM89."""
    m, k, n = int(a.shape[0]), 2 * int(a.shape[1]), int(b.shape[1])
    if k % 32:
        raise ValueError(f"mm_fp4 on SM8x requires K % 32 == 0, got K={k}")
    if out.shape != (m, n):  # torch.Size is a tuple: equal to the tuple (m, n)
        raise ValueError(f"out shape {tuple(out.shape)} != expected {(m, n)}")
    if out.dtype != out_dtype:
        raise TypeError(f"out dtype {out.dtype} != requested out_dtype {out_dtype}")
    device = a.device
    for t in (b, a_descale, b_descale, alpha, out):
        if t is not None and t.device != device:
            raise ValueError(
                "a, b, a_descale, b_descale, alpha and out must be on one device"
            )
    if alpha is None:
        _ones(device)  # outside a tuner's graph capture
    cc = get_compute_capability(device)
    if (
        out_dtype == torch.float16
        and use_nvfp4
        and not (use_shuffled_weight or use_8x4_sf_layout)
        and cc in _F16_ACC_CCS
    ):
        return [_runner(False, False, False, True), _runner(False, False, True)]
    runners: List[TunableRunner] = [
        _runner(use_shuffled_weight, use_8x4_sf_layout, False)
    ]
    if (
        out_dtype == torch.bfloat16
        and use_nvfp4
        and not (use_shuffled_weight or use_8x4_sf_layout)
        and (alpha is None or alpha.numel() == 1)
        and n % 8 == 0
        and cc[0] == 8
        and bool(_dequant_chunk_tactics(k, n))
    ):
        # Prepare beta=0 eagerly when outside graph capture so the runner list stays
        # deterministic without failing untuned/cache-miss captures that select
        # Sm8xMmFp4Runner. If Sm8xMmFp4DequantCublasRunner is actually invoked under
        # capture before _zeros is prepared, its forward() raises explicitly via _zeros().
        dev_key = (device.type, device.index)
        if dev_key not in _zeros_cache:
            with torch.cuda.device(device):
                capturing = _is_current_stream_capturing()
            if not capturing:
                _zeros(device)
        return [
            _runner(False, False, False, False, cc == (8, 0)),
            _dequant_cublas_runner(True),
        ]
    return runners


def _row_tuning(*constraints: ConstraintSpec) -> TuningConfig:
    """Input 0's rows bucketed, ``constraints`` sizing the other inputs from them."""
    from ..fused_moe.utils import (
        get_hybrid_num_tokens_buckets,
        map_to_hybrid_bucket_uncapped,
    )

    return TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                (0,), (0,), get_hybrid_num_tokens_buckets, map_to_hybrid_bucket_uncapped
            ),
        ),
        constraint_specs=constraints,
    )


@functools.cache
def _nvfp4_svdquant_tuning() -> TuningConfig:
    return _row_tuning(
        ConstraintSpec(
            2, 0, lambda s: round_up(s[0][0], 128) * round_up(s[0][1] // 8, 4)
        ),
        ConstraintSpec(6, 0, lambda s: s[0][0]),
    )


def sm8x_mm_nvfp4_svdquant(
    a: torch.Tensor,
    b: torch.Tensor,
    a_sf: torch.Tensor,
    b_sf: torch.Tensor,
    alpha: torch.Tensor,
    d: torch.Tensor,
    l1: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
) -> None:
    """``mm_nvfp4_svdquant`` on SM8x: ``out = alpha * (a @ b.T + d @ l1.T) + bias`` from the
    FP32 product of the NVFP4 ``a`` ``(M, K/2)`` and ``b`` ``(N, K/2)`` with their
    128x4-swizzled scales, rounded once; one ``alpha`` on the summed terms as the SM100
    epilogue."""
    m, n = int(out.shape[0]), int(out.shape[1])
    if m == 0:
        return
    acc = torch.empty((m, n), dtype=torch.float32, device=a.device)
    inputs = [
        a, b.t(), _flat_bytes(a_sf), _flat_bytes(b_sf), _ones(a.device), torch.float32,
        acc, 16, True,
    ]  # fmt: skip
    chosen, tactic = AutoTuner.get().choose_one(
        "mm_nvfp4_svdquant_sm8x",
        [Sm8xMmFp4Runner(False, False)],
        _nvfp4_svdquant_tuning(),
        inputs,
    )
    chosen(inputs=inputs, tactic=tactic)
    acc += d.float() @ l1.float().t()
    acc *= alpha.reshape(1)
    if bias is not None:
        acc += bias.float()
    out.copy_(acc)


@functools.cache
def _quantize_a_module(dtype: torch.dtype, f16_acc: bool, nvfp4_4over6_config):
    """The module whose dense prep quantizes a 16-bit ``a`` under ``nvfp4_4over6_config``
    (fp4_quantize's software converter) and restores it: the FP16 or BF16 module, or with
    ``f16_acc`` the FP16-accumulate one (for BF16: restores ``a`` to FP16, writes BF16)."""
    if dtype == torch.float16 and f16_acc:
        return _f16acc_module(nvfp4_4over6_config)
    f16 = True if dtype == torch.float16 else ("acc_bf16" if f16_acc else False)
    return gen_w4a16_moe_sm80_module(
        nvfp4_4over6_config, False, None, f16
    ).build_and_load()


_ACT_BUDGET_BYTES = (
    128 << 20
)  # the BF16 activation one ``mm_fp4`` call of a 16-bit ``a`` restores


def _act_rows(m: int, k: int) -> int:
    """The rows of a call: all ``m`` within the budget, else equal chunks of whole 64-row tiles."""
    rows = max(64, _ACT_BUDGET_BYTES // (2 * k) // 64 * 64)
    if m <= rows:
        return m
    chunks = -(-m // rows)
    return round_up(-(-m // chunks), 64)


class Sm8xMmFp4QuantizeARunner(Sm8xMmFp4Runner):
    """``Sm8xMmFp4Runner`` on ``[a, b, a_global_scale, b_descale, alpha, out_dtype, out]`` with
    ``a`` 16-bit ``[M, K]`` (the output's type), quantized by the prep; ``f16_acc``: each k128
    summed in FP16."""

    def __init__(
        self, nvfp4_4over6_config, f16_acc: bool = False, f32_acc_rival: bool = False
    ):
        super().__init__(False, False, f16_acc, f32_acc_rival)
        self.nvfp4_4over6_config = nvfp4_4over6_config

    def __hash__(self) -> int:
        return hash((self.nvfp4_4over6_config, self.f16_acc, self.f32_acc_rival))

    def get_cache_key_extras(self, inputs) -> tuple:
        return (inputs[5], inputs[4].numel() > 1, self.nvfp4_4over6_config) + (
            self._acc_tag()
        )

    def get_valid_tactics(self, inputs, profile: OptimizationProfile) -> List:
        a, b = inputs[0], inputs[1]
        return _tactics(
            a.device,
            int(a.shape[0]),
            2 * int(b.shape[0]),
            int(b.shape[1]),
            True,
        )

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        a, b, gs, b_descale, alpha, _, out = inputs[:7]
        if tactic is None or tactic == -1:
            tactic = 64
        r, split = (tactic, 1) if isinstance(tactic, int) else tuple(tactic)
        m, k = int(a.shape[0]), 2 * int(b.shape[0])
        if split < 0:
            split = _grouped_split(a.device, m, int(b.shape[1]), k, split)
        module = _quantize_a_module(out.dtype, self.f16_acc, self.nvfp4_4over6_config)
        # the restored activation is a scratch of M x K x 2 bytes: past the budget, row chunks
        # reuse it (a split over K, at the few tiles of a small M, keeps its one call)
        rows = _act_rows(m, k) if split == 1 else m
        # the per-token alpha is read as a flat buffer of M floats ([M], [M, 1] or [1, M])
        row_alpha = alpha.reshape(-1) if alpha.numel() > 1 else None
        for r0 in range(0, m, rows):
            r1 = min(m, r0 + rows)
            chunk_alpha = row_alpha[r0:r1] if row_alpha is not None else alpha
            if not module.mm_fp4(
                a[r0:r1],
                b,
                gs,
                b_descale,
                chunk_alpha,
                out[r0:r1],
                r,
                0,
                False,
                split,
                None,
            ):
                raise RuntimeError("sm8x_mm_fp4_quantize_a: operands not taken")
        return out

    __call__ = forward


@functools.cache
def _quantize_a_tuning(per_token_alpha: bool) -> TuningConfig:
    from dataclasses import replace

    from .gemm_base import _MM_FP4_TUNING_CONFIG_128x4

    rows = (6, 4) if per_token_alpha else (6,)  # out, and a per-token alpha
    return replace(
        _MM_FP4_TUNING_CONFIG_128x4,
        # Rank the candidates from a cold L2 over a chain of 16 launches per sample,
        # each on its own lane of the weights and their scales, so that the event
        # resolution and the launch latency do not hide the few-microsecond gaps
        # between split-K candidates at small M (as for the BF16 and TF32 GEMMs).
        use_cold_l2_graph_replay=True,
        cold_chain_launches=16,
        profile_arena_input_indices=(1, 3),  # b, b_descale
        constraint_specs=tuple(
            ConstraintSpec(i, 0, lambda shapes: shapes[0][0]) for i in rows
        ),
    )


def sm8x_mm_fp4_quantize_a(
    a: torch.Tensor,
    a_global_scale: torch.Tensor,
    b: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: torch.Tensor,
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
) -> torch.Tensor:
    """``mm_fp4(*fp4_quantize(a, a_global_scale, nvfp4_4over6=nvfp4_4over6), b, b_descale,
    alpha, a.dtype)`` on SM8x with the quantize in the dense prep: ``a`` FP16 or BF16 ``[M, K]``
    contiguous, ``a_global_scale`` FP32 [1], ``b`` ``[K/2, N]`` uint8 (the transposed weight),
    ``b_descale`` 128x4-swizzled bytes; ``nvfp4_4over6`` resolved as ``fp4_quantize`` does.
    Each k128 is summed in FP32; on SM86 and SM89 the autotuner may instead pick the candidate
    that sums it in FP16, which loses products below FP16's subnormal range. An internal hook
    for vLLM's linear layers, not exported from ``flashinfer``."""
    nvfp4_4over6_config = resolve_nvfp4_4over6(nvfp4_4over6)
    m, n = int(a.shape[0]), int(b.shape[1])
    k = 2 * int(b.shape[0])
    if k % 32 or int(a.shape[1]) % 16 or not 0 <= k - int(a.shape[1]) < 32:
        raise ValueError(
            "a [M, K] needs K % 16 == 0 and b [K_pad / 2, N], K_pad = K rounded up to 32 "
            f"with the pad zero: a K={int(a.shape[1])}, b K_pad={k}"
        )
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    if m == 0:
        return out
    if not a.is_contiguous() or a.data_ptr() % 16:  # the prep reads 16 B aligned rows
        a = a.clone(memory_format=torch.contiguous_format)
    target = _gemm_target(out, m, n)
    inputs = [a, b, a_global_scale, _flat_bytes(b_descale), alpha, a.dtype, target]
    # SM86 and SM89: the FP32-accumulate candidate first (the untuned default), the
    # FP16-accumulate one after it
    if get_compute_capability(a.device) in _F16_ACC_CCS:
        runners = [
            Sm8xMmFp4QuantizeARunner(nvfp4_4over6_config, False, True),
            Sm8xMmFp4QuantizeARunner(nvfp4_4over6_config, True),
        ]
    else:
        runners = [Sm8xMmFp4QuantizeARunner(nvfp4_4over6_config)]
    runner, tactic = AutoTuner.get().choose_one(
        "mm_fp4_quantize_a_sm8x",
        runners,
        _quantize_a_tuning(alpha.numel() > 1),
        inputs,
    )
    runner(inputs=inputs, tactic=tactic)
    if target is not out:
        out.copy_(target[:, :n])
    return out
