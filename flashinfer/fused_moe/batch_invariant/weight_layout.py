# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch weight-layout transforms and lifecycle helpers for batch-invariant MoE.

Provides:
* 8-row gate/up interleaving and its exact inverse (out-of-place and expert-by-expert
  in-place, supporting both canonical ``[up; gate]`` and framework ``[gate; up]``
  via ``gate_first=True``).
* 128x4 swizzled scale scatter/unswizzle helpers (with optional ``out=`` buffer reuse
  and shape-truncating restoration).
* Weight-view preparation (supporting ``inplace``, ``gate_first``, ``prepared``, and
  ``out``) and symmetric ``restore_weights`` for all five batch-invariant MoE backends,
  without requiring CuTe-DSL at import or execution time.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ...batch_invariant.quantization import layout as _quant_layout
from ...batch_invariant.support import compute_capability, unsupported
from ...gemm.batch_invariant.schedule import chunks_for, mx_class_for
from ...gemm.batch_invariant.heuristic import family_of
from . import spec as S
from .pair_fp4 import Fp4Pair
from .reference_w4a16 import scales_ktile_major, scales_row_major
from .spec_fp8bs import BLOCK as FP8BS_BLOCK_K
from .spec_fp8bs import BLOCKS as FP8BS_BLOCKS
from .spec_fp8bs import CLASS as FP8BS_CLASS
from .spec_fp8bs import CLASS_OF as FP8BS_CLASS_OF
from .spec_fp8bs import VIEW_PAIR as FP8BS_VIEW_PAIR
from .spec_fp8bs import check_block as check_fp8bs_block
from .spec_mxfp8 import BLOCK as MXFP8_BLOCK
from .spec_mxfp8 import CLASS as MXFP8_CLASS
from .spec_mxfp8 import VIEW_PAIR as MXFP8_VIEW_PAIR
from .spec_nvfp4 import CLASS as NV_CLASS
from .spec_nvfp4 import INTERMEDIATES as FP4_INTERMEDIATES
from .spec_w4a16 import K_ALIGN as W4A16_K_ALIGN
from .spec_w4a16 import MX_BLOCK as W4A16_MX_BLOCK

#: Rows per gate/up interleave group in GEMM1's B operand.
GROUP = 8
#: Maximum experts per launch.
MAX_E = 1024

#: Base-address alignment (bytes) required by TMA weight descriptors.
WEIGHT_BASE_ALIGN = 16
UNPACKED_E2M1_BASE_ALIGN = 32


def check_weight_base(
    cls: str, name: str, w: torch.Tensor, align: int = WEIGHT_BASE_ALIGN
) -> None:
    """Refuse a CUDA weight tensor whose base address is not ``align``-byte aligned."""
    if w.device.type != "cuda":
        return
    off = w.data_ptr() % align
    if off:
        raise ValueError(
            f"{cls}: {name} must start at a {align}-byte-aligned address (the kernels' TMA alignment), got "
            f"data_ptr() % {align} == {off}; pass a copy ({name}.clone())"
        )


def _indexed_device(device: Any) -> torch.device:
    """Resolve ``torch.device('cuda')`` to an indexed device so equality checks work."""
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return d


class _WeightView(dict):
    """Weight view stored in ``MoEWeightPack`` that tracks mutations to invalidate cached runner weights."""

    __slots__ = ("_token", "_kept")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._token: object = object()
        self._kept: Optional[tuple] = None

    def _retire(self) -> None:
        self._kept = None
        self._token = object()

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        self._retire()

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(key)
        self._retire()

    def __ior__(self, other: Any) -> "_WeightView":  # type: ignore[misc]
        try:
            super().update(other)
        finally:
            self._retire()
        return self

    def update(self, *args: Any, **kwargs: Any) -> None:
        try:
            super().update(*args, **kwargs)
        finally:
            self._retire()

    def setdefault(self, key: Any, default: Any = None) -> Any:
        value = super().setdefault(key, default)
        self._retire()
        return value

    def pop(self, *args: Any) -> Any:
        try:
            return super().pop(*args)
        finally:
            self._retire()

    def popitem(self) -> Tuple[Any, Any]:
        try:
            return super().popitem()
        finally:
            self._retire()

    def clear(self) -> None:
        super().clear()
        self._retire()

    def copy(self) -> Dict[Any, Any]:
        return dict(self)

    def __reduce__(self) -> tuple:
        return (OrderedDict, (), None, None, iter(self.items()))


# ----------------------------------------------------------------------------- layout primitives


def _as_byte_view(t: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.dtype]]:
    """View 1-byte float8 dtypes as uint8 for portable reshape/stack/cat/copy across CPU & CUDA."""
    if t.element_size() == 1 and t.dtype != torch.uint8:
        return t.view(torch.uint8), t.dtype
    return t, None


def interleave_fc1(w1: torch.Tensor, *, gate_first: bool = False) -> torch.Tensor:
    """Permute ``w1 [E, 2I, K]`` into 8-row interleaved ``[u_0..u_7, g_0..g_7, ...]`` layout.

    ``gate_first=False`` (default) treats ``w1`` as FlashInfer's canonical ``[up; gate]``;
    ``gate_first=True`` treats ``w1`` as ``[gate; up]`` (vLLM / SGLang / HF checkpoint order).
    """
    if w1.dim() != 3:
        raise ValueError(
            f"interleave_fc1 expects a 3-D tensor [E, 2I, K], got {tuple(w1.shape)}"
        )
    E, N2, K = w1.shape
    I = N2 // 2
    if N2 % (2 * GROUP):
        raise ValueError(f"intermediate size {I} must be a multiple of {GROUP}")
    wb, orig_dtype = _as_byte_view(w1)
    if gate_first:
        gate, up = wb[:, :I], wb[:, I:]
    else:
        up, gate = wb[:, :I], wb[:, I:]
    out = (
        torch.stack(
            [
                up.reshape(E, I // GROUP, GROUP, K),
                gate.reshape(E, I // GROUP, GROUP, K),
            ],
            dim=2,
        )
        .reshape(E, N2, K)
        .contiguous()
    )
    return out.view(orig_dtype) if orig_dtype is not None else out


def interleave_fc1_(w1: torch.Tensor, *, gate_first: bool = False) -> torch.Tensor:
    """In-place version of :func:`interleave_fc1`: permutes one expert at a time preserving ``data_ptr()``."""
    if w1.dim() != 3 or not w1.is_contiguous():
        raise ValueError(
            f"interleave_fc1_ requires a contiguous 3-D tensor [E, 2I, K], got shape={tuple(w1.shape)}, contiguous={w1.is_contiguous()}"
        )
    E, N2, _ = w1.shape
    if N2 % (2 * GROUP):
        raise ValueError(f"intermediate size {N2 // 2} must be a multiple of {GROUP}")
    wb, _ = _as_byte_view(w1)
    for e in range(E):
        wb[e].copy_(interleave_fc1(wb[e : e + 1], gate_first=gate_first)[0])
    return w1


def uninterleave_fc1(w1: torch.Tensor, *, gate_first: bool = False) -> torch.Tensor:
    """Exact inverse of :func:`interleave_fc1`: 8-row interleaved -> ``[up; gate]`` (or ``[gate; up]``)."""
    if w1.dim() != 3:
        raise ValueError(
            f"uninterleave_fc1 expects a 3-D tensor [E, 2I, K], got {tuple(w1.shape)}"
        )
    E, N2, K = w1.shape
    I = N2 // 2
    if N2 % (2 * GROUP):
        raise ValueError(f"intermediate size {I} must be a multiple of {GROUP}")
    wb, orig_dtype = _as_byte_view(w1.contiguous())
    pairs = wb.reshape(E, I // GROUP, 2, GROUP, K)
    up = pairs[:, :, 0].reshape(E, I, K)
    gate = pairs[:, :, 1].reshape(E, I, K)
    out = torch.cat([gate, up] if gate_first else [up, gate], dim=1).contiguous()
    return out.view(orig_dtype) if orig_dtype is not None else out


def uninterleave_fc1_(w1: torch.Tensor, *, gate_first: bool = False) -> torch.Tensor:
    """In-place version of :func:`uninterleave_fc1`: restores one expert at a time preserving ``data_ptr()``."""
    if w1.dim() != 3 or not w1.is_contiguous():
        raise ValueError(
            f"uninterleave_fc1_ requires a contiguous 3-D tensor [E, 2I, K], got shape={tuple(w1.shape)}, contiguous={w1.is_contiguous()}"
        )
    E, N2, _ = w1.shape
    if N2 % (2 * GROUP):
        raise ValueError(f"intermediate size {N2 // 2} must be a multiple of {GROUP}")
    wb, _ = _as_byte_view(w1)
    for e in range(E):
        wb[e].copy_(uninterleave_fc1(wb[e : e + 1], gate_first=gate_first)[0])
    return w1


def swap_fc1_halves(t: torch.Tensor) -> torch.Tensor:
    """Swap the two halves along dim 1 of a 3-D tensor ``[E, 2M, K]`` (``[gate; up] <-> [up; gate]``)."""
    if t.dim() != 3 or t.shape[1] % 2 != 0:
        raise ValueError(f"swap_fc1_halves expects [E, 2M, K], got {tuple(t.shape)}")
    half = t.shape[1] // 2
    tb, orig_dtype = _as_byte_view(t)
    out = torch.cat([tb[:, half:], tb[:, :half]], dim=1).contiguous()
    return out.view(orig_dtype) if orig_dtype is not None else out


def swap_fc1_halves_(t: torch.Tensor) -> torch.Tensor:
    """In-place expert-by-expert version of :func:`swap_fc1_halves`, preserving ``data_ptr()``."""
    if t.dim() != 3 or t.shape[1] % 2 != 0 or not t.is_contiguous():
        raise ValueError(
            f"swap_fc1_halves_ requires contiguous [E, 2M, K], got shape={tuple(t.shape)}, contiguous={t.is_contiguous()}"
        )
    tb, _ = _as_byte_view(t)
    half = tb.shape[1] // 2
    for e in range(tb.shape[0]):
        tmp = tb[e, :half].clone()
        tb[e, :half].copy_(tb[e, half:])
        tb[e, half:].copy_(tmp)
    return t


def _validate_swizzle_out(
    out: Optional[torch.Tensor],
    E: int,
    numel: int,
    dev: torch.device,
    *,
    align_cls: Optional[str] = None,
    name: str = "out",
) -> None:
    if out is None:
        return
    if (
        not isinstance(out, torch.Tensor)
        or tuple(out.shape) != (E, numel)
        or out.dtype != torch.uint8
        or _indexed_device(out.device) != _indexed_device(dev)
        or not out.is_contiguous()
    ):
        raise ValueError(
            f"out buffer for 128x4 scales must be contiguous uint8 {(E, numel)} on {dev}, "
            f"got {type(out).__name__}"
            + (
                f" {tuple(out.shape)} {out.dtype} on {out.device}"
                if isinstance(out, torch.Tensor)
                else ""
            )
        )
    if align_cls is not None:
        check_weight_base(align_cls, name, out)


def _swizzle_128x4_scatter(
    sf: torch.Tensor,
    E: int,
    numel: int,
    idx: torch.Tensor,
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    src = sf.view(torch.uint8).reshape(E, -1)
    if out is not None:
        if _tensors_overlap(src, out):
            src = src.clone()
        out.zero_()
        out[:, idx] = src
        return out
    buf = torch.zeros(E, numel, dtype=torch.uint8, device=sf.device)
    buf[:, idx] = src
    return buf


def swizzle_128x4_experts(
    sf: torch.Tensor,
    rows: int,
    K: int,
    block: int,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Scatter linear ``[E, rows, K // block]`` scale bytes into 128x4 swizzled ``[E, sf_numel]`` uint8."""
    E = sf.shape[0]
    dev = sf.device
    numel = _quant_layout.sf_numel(rows, K, block, "128x4")
    _validate_swizzle_out(out, E, numel, dev)
    idx = _quant_layout._offsets(rows, K, block, "128x4", dev).reshape(-1)
    return _swizzle_128x4_scatter(sf, E, numel, idx, out)


def unswizzle_128x4_experts(
    sf_flat: torch.Tensor, rows: int, K: int, block: int
) -> torch.Tensor:
    """Gather 128x4 swizzled ``[E, sf_numel]`` uint8 back to linear ``[E, rows, K // block]`` uint8."""
    if sf_flat.dim() != 2:
        raise ValueError(
            f"unswizzle_128x4_experts expects 2-D [E, sf_numel], got {tuple(sf_flat.shape)}"
        )
    E, got = sf_flat.shape
    want = _quant_layout.sf_numel(rows, K, block, "128x4")
    if got != want:
        raise ValueError(
            f"swizzled scale buffer has {got} bytes per expert, expected {want} for rows={rows}, K={K}, block={block}"
        )
    idx = _quant_layout._offsets(rows, K, block, "128x4", sf_flat.device).reshape(-1)
    nb = _quant_layout.num_blocks(K, block)
    return sf_flat.view(torch.uint8)[:, idx].reshape(E, rows, nb).contiguous()


def _check_prepared_tensor(
    cls: str, name: str, t: torch.Tensor, dev: torch.device
) -> None:
    if _indexed_device(t.device) != _indexed_device(dev) or not t.is_contiguous():
        raise ValueError(
            f"{cls}: prepared=True aliases {name} with no copy: {name} must be contiguous on {dev}, "
            f"got {t.device}, contiguous={t.is_contiguous()}"
        )


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if (
        _indexed_device(a.device) != _indexed_device(b.device)
        or a.numel() == 0
        or b.numel() == 0
    ):
        return False
    a_start = a.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_start = b.data_ptr()
    b_end = b_start + b.numel() * b.element_size()
    return a_start < b_end and b_start < a_end


def _validate_copy_dst(
    src: torch.Tensor,
    dst: Optional[torch.Tensor],
    name: str,
    *,
    align_cls: Optional[str] = None,
    check_host_align: bool = False,
) -> None:
    target = src if dst is None else dst
    if dst is not None and (
        not isinstance(dst, torch.Tensor)
        or tuple(dst.shape) != tuple(src.shape)
        or dst.dtype != src.dtype
        or _indexed_device(dst.device) != _indexed_device(src.device)
        or not dst.is_contiguous()
    ):
        raise ValueError(
            f"out[{name!r}] must be contiguous {src.dtype} {tuple(src.shape)} on {src.device}"
        )
    if align_cls is not None:
        if check_host_align:
            if target.data_ptr() % WEIGHT_BASE_ALIGN:
                raise ValueError(
                    f"{align_cls}: {name} must start at a {WEIGHT_BASE_ALIGN}-byte-aligned address"
                )
        else:
            check_weight_base(align_cls, name, target)


def _validate_copies(
    entries: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor], str, Optional[str]]],
    *,
    check_host_align: bool = False,
) -> None:
    for src, dst, name, align_cls in entries:
        _validate_copy_dst(
            src,
            dst,
            name,
            align_cls=align_cls,
            check_host_align=check_host_align,
        )
    for i, (_, dst_i, name_i, _) in enumerate(entries):
        if dst_i is None:
            continue
        for _, dst_j, name_j, _ in entries[i + 1 :]:
            if dst_j is not None and _tensors_overlap(dst_i, dst_j):
                raise ValueError(
                    f"out[{name_i!r}] and out[{name_j!r}] must not share overlapping storage"
                )


def _commit_copies(
    entries: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor], str, Optional[str]]],
) -> List[torch.Tensor]:
    staged: List[torch.Tensor] = [src for src, _, _, _ in entries]
    for i, (src, dst, _, _) in enumerate(entries):
        if dst is not None and (
            (src.data_ptr() != dst.data_ptr() and _tensors_overlap(src, dst))
            or any(
                entries[j][1] is not None and _tensors_overlap(src, entries[j][1])
                for j in range(i)
            )
        ):
            staged[i] = src.clone()
    out_list: List[torch.Tensor] = []
    for src, (_, dst, _, _) in zip(staged, entries, strict=True):
        if dst is None:
            out_list.append(src)
        else:
            if src.data_ptr() != dst.data_ptr():
                dst.copy_(src)
            out_list.append(dst)
    return out_list


def _check_inplace_prepared(inplace: bool, prepared: bool, who: str) -> None:
    if inplace and prepared:
        raise ValueError(
            f"{who}: inplace=True and prepared=True are mutually exclusive "
            "(prepared=True aliases already-prepared tensors without modifying them)."
        )


def _out_tensor(out: Optional[Dict[str, Any]], key: str) -> Optional[torch.Tensor]:
    if out is None:
        return None
    val = out.get(key)
    return val if isinstance(val, torch.Tensor) else None


def _validate_act(
    gated: bool, act: Optional[str], params: Sequence[Optional[float]]
) -> Tuple[str, Tuple[Optional[float], ...]]:
    act_name = act if act is not None else ("silu" if gated else "relu2")
    if act_name not in (S.ACTS if gated else S.UNGATED_ACTS):
        raise ValueError(f"no {'gated' if gated else 'ungated'} chain {act_name!r}")
    key: Tuple[Optional[float], ...] = S.params_key(params)
    if len(key) != len(S.ACT_PARAMS.get(act_name, ())):
        raise ValueError(
            f"chain {act_name!r} takes parameters {S.ACT_PARAMS.get(act_name, ())}, got {key!r}"
        )
    return act_name, key


# ----------------------------------------------------------------------------- BF16


def prepare_bf16_weights(
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    gated: bool = True,
    act: Optional[str] = None,
    params: Sequence[Optional[float]] = (),
    device: Optional[torch.device] = None,
    inplace: bool = False,
    gate_first: bool = False,
    prepared: bool = False,
) -> Dict[str, Any]:
    _check_inplace_prepared(
        inplace, prepared, "BatchInvariantBf16Config.prepare_weights"
    )
    act_name, key = _validate_act(gated, act, params)
    if (
        w1.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or w1.dim() != 3
        or w2.dim() != 3
    ):
        raise TypeError(
            "the bf16 MoE classes take bf16 expert weights fc1 [E, N1, H], fc2 [E, H, I]"
        )
    E, N1, H = w1.shape
    if not 1 <= E <= MAX_E:
        raise ValueError(
            f"the bf16 MoE classes take 1 to {MAX_E} experts (the plan's and the grouped GEMMs' tables), got {E}"
        )
    I = N1 // 2 if gated else N1
    if tuple(w2.shape) != (E, H, I) or (gated and N1 % 2):
        raise ValueError(
            f"fc2 {tuple(w2.shape)} does not match fc1 {tuple(w1.shape)} (gated={gated})"
        )
    if H % 8 or I % 8:
        raise ValueError(
            "H and I must be multiples of 8 (16-byte-aligned bf16 operands)"
        )
    dev = w1.device if device is None else torch.device(device)
    if prepared:
        _check_prepared_tensor("moe.bf16", "w1", w1, dev)
        _check_prepared_tensor("moe.bf16", "w2", w2, dev)
        check_weight_base("moe.bf16", "w1", w1)
        check_weight_base("moe.bf16", "w2", w2)
        w1i, w2v = w1, w2
    elif inplace:
        if _indexed_device(w1.device) != _indexed_device(dev) or not w1.is_contiguous():
            raise ValueError(
                f"moe.bf16: inplace=True permutes w1 in its own storage: w1 must be contiguous on {dev}, "
                f"got {w1.device}, contiguous={w1.is_contiguous()}"
            )
        check_weight_base("moe.bf16", "w1", w1)
        w2v = w2.to(dev).contiguous()
        check_weight_base("moe.bf16", "w2", w2v)
        if gated:
            interleave_fc1_(w1, gate_first=gate_first)
        w1i = w1
    else:
        w2v = w2.to(dev).contiguous()
        check_weight_base("moe.bf16", "w2", w2v)
        w1d = w1.to(dev)
        w1i = interleave_fc1(w1d, gate_first=gate_first) if gated else w1d.contiguous()
        check_weight_base("moe.bf16", "w1", w1i)
    return _WeightView(
        {
            "w1i": w1i,
            "w2": w2v,
            "gated": gated,
            "act": act_name,
            "params": key,
        }
    )


def restore_bf16_weights(
    w1: torch.Tensor,
    *,
    gated: bool = True,
    inplace: bool = True,
    gate_first: bool = False,
) -> torch.Tensor:
    if not gated:
        return w1 if inplace else w1.clone()
    return (
        uninterleave_fc1_(w1, gate_first=gate_first)
        if inplace
        else uninterleave_fc1(w1, gate_first=gate_first)
    )


# ----------------------------------------------------------------------------- FP8 Per-Tensor


def _fp8_scale_tensor(
    s: Any,
    name: str,
    dev: torch.device,
    *,
    kind: str = "scale",
    validate: bool = True,
    clone: bool = True,
    prepared: bool = False,
) -> torch.Tensor:
    cls = "moe.e4m3"
    if isinstance(s, torch.Tensor) and not s.is_floating_point():
        raise TypeError(f"{cls}: {name} must be a floating {kind}, got {s.dtype}")
    if prepared:
        if (
            not isinstance(s, torch.Tensor)
            or s.dtype != torch.float32
            or s.numel() != 1
            or _indexed_device(s.device) != _indexed_device(dev)
            or not s.is_contiguous()
        ):
            raise ValueError(
                f"{cls}: {name} with prepared=True must be a contiguous 1-element fp32 tensor on {dev}"
            )
        return s.reshape(1)
    if isinstance(s, torch.Tensor):
        if s.numel() != 1:
            raise ValueError(
                f"{cls}: {name} must be one fp32 value, got shape {tuple(s.shape)}"
            )
        t = s.reshape(1).to(device=dev, dtype=torch.float32)
        if clone:
            t = t.clone()
    else:
        t = torch.as_tensor(s, dtype=torch.float32, device=dev)
        if t.numel() != 1:
            raise ValueError(
                f"{cls}: {name} must be one fp32 value, got shape {tuple(t.shape)}"
            )
        t = t.reshape(1)
    if validate:
        tiny = torch.finfo(torch.float32).tiny
        v = float(t.item())
        if not (v >= tiny and v != float("inf")):
            raise ValueError(
                f"{cls}: {name} must be a finite positive normal fp32 {kind} (at least {tiny:.4g}), got {v}"
            )
    return t.contiguous()


def _fp8_expert_scales(
    s: Any,
    name: str,
    E: int,
    dev: torch.device,
    *,
    validate: bool = True,
    clone: bool = True,
    prepared: bool = False,
) -> torch.Tensor:
    cls = "moe.e4m3"
    if isinstance(s, torch.Tensor) and not s.is_floating_point():
        raise TypeError(
            f"{cls}: {name} must be floating dequantization scales, got {s.dtype}"
        )
    if prepared:
        if (
            not isinstance(s, torch.Tensor)
            or tuple(s.shape) != (E,)
            or s.dtype != torch.float32
            or _indexed_device(s.device) != _indexed_device(dev)
            or not s.is_contiguous()
        ):
            raise ValueError(
                f"{cls}: {name} with prepared=True must be a contiguous fp32 tensor of shape [{E}] on {dev}"
            )
        return s
    v = torch.as_tensor(s, dtype=torch.float32)
    if tuple(v.shape) not in ((), (1,), (E,)):
        hint = (
            ": the gate and up rows of an expert share one scale (requantize the two halves to one scale per expert first)"
            if tuple(v.shape) == (E, 2)
            else ""
        )
        raise ValueError(
            f"{cls}: {name} must have shape [{E}] (one dequantization scale per expert), got {tuple(v.shape)}{hint}"
        )
    v = v.reshape(-1).expand(E).to(dev)
    if clone or not v.is_contiguous():
        v = v.clone(memory_format=torch.contiguous_format)
    if validate:
        tiny = torch.finfo(torch.float32).tiny
        if not bool(torch.isfinite(v).all()) or not bool((v >= tiny).all()):
            raise ValueError(
                f"{cls}: {name} must be finite positive normal fp32 dequantization scales (at least {tiny:.4g})"
            )
    return v


def prepare_fp8_per_tensor_quantized_weights(
    w1: torch.Tensor,
    w1_scale: Any,
    w2: torch.Tensor,
    w2_scale: Any,
    w1_input_scale: Any,
    w2_input_scale: Any,
    *,
    w1_input_scale_inv: Optional[Any] = None,
    w2_input_scale_inv: Optional[Any] = None,
    gated: bool = True,
    act: Optional[str] = None,
    params: Sequence[Optional[float]] = (),
    device: Optional[torch.device] = None,
    inplace: bool = False,
    gate_first: bool = False,
    prepared: bool = False,
    out: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cls = "moe.e4m3"
    _check_inplace_prepared(
        inplace, prepared, "BatchInvariantFp8PerTensorConfig.prepare_quantized_weights"
    )
    act_name, key = _validate_act(gated, act, params)
    e4m3 = torch.float8_e4m3fn
    if w1.dtype != e4m3 or w2.dtype != e4m3 or w1.dim() != 3 or w2.dim() != 3:
        raise TypeError(
            f"{cls}: the pre-quantized experts are float8_e4m3fn w1 [E, N1, H] and w2 [E, H, I], got w1 "
            f"{w1.dtype} {tuple(w1.shape)}, w2 {w2.dtype} {tuple(w2.shape)} (bf16 experts: prepare)"
        )
    E, N1, H = w1.shape
    I = N1 // 2 if gated else N1
    if tuple(w2.shape) != (E, H, I) or (gated and N1 % 2):
        raise ValueError(
            f"fc2 {tuple(w2.shape)} does not match fc1 {tuple(w1.shape)} (gated={gated})"
        )
    if H <= 0 or I <= 0 or H % 16 or I % 16:
        raise unsupported(
            cls,
            f"hidden size {H}, intermediate size {I}",
            "positive multiples of 16 (16-byte e4m3 rows)",
        )
    if not 1 <= E <= MAX_E:
        raise unsupported(cls, f"num_experts {E}", f"1 <= num_experts <= {MAX_E}")
    dev = w1.device if device is None else torch.device(device)
    if inplace and (
        _indexed_device(w1.device) != _indexed_device(dev) or not w1.is_contiguous()
    ):
        raise ValueError(
            f"{cls}: inplace=True permutes w1 in its own storage: w1 must be contiguous on {dev}, got "
            f"{w1.device}, contiguous={w1.is_contiguous()}"
        )
    validate = not prepared
    clone_scales = not prepared
    s_w1 = _fp8_expert_scales(
        w1_scale,
        "w1_scale",
        E,
        dev,
        validate=validate,
        clone=clone_scales,
        prepared=prepared,
    )
    s_w2 = _fp8_expert_scales(
        w2_scale,
        "w2_scale",
        E,
        dev,
        validate=validate,
        clone=clone_scales,
        prepared=prepared,
    )
    kind = "dequantization scale"
    s_x = _fp8_scale_tensor(
        w1_input_scale,
        "w1_input_scale",
        dev,
        kind=kind,
        validate=validate,
        clone=clone_scales,
        prepared=prepared,
    )
    s_inter = _fp8_scale_tensor(
        w2_input_scale,
        "w2_input_scale",
        dev,
        kind=kind,
        validate=validate,
        clone=clone_scales,
        prepared=prepared,
    )
    if w1_input_scale_inv is not None:
        m_x = _fp8_scale_tensor(
            w1_input_scale_inv,
            "w1_input_scale_inv",
            dev,
            kind="reciprocal scale",
            validate=validate,
            clone=clone_scales,
            prepared=prepared,
        )
    else:
        m_x = _fp8_scale_tensor(
            torch.reciprocal(s_x),
            "1 / w1_input_scale",
            dev,
            validate=validate,
            clone=False,
        )
    if w2_input_scale_inv is not None:
        m_inter = _fp8_scale_tensor(
            w2_input_scale_inv,
            "w2_input_scale_inv",
            dev,
            kind="reciprocal scale",
            validate=validate,
            clone=clone_scales,
            prepared=prepared,
        )
    else:
        m_inter = _fp8_scale_tensor(
            torch.reciprocal(s_inter),
            "1 / w2_input_scale",
            dev,
            validate=validate,
            clone=False,
        )

    scale_copies = [
        (s_w1, _out_tensor(out, "s_w1"), "s_w1", None),
        (s_w2, _out_tensor(out, "s_w2"), "s_w2", None),
        (s_x, _out_tensor(out, "s_x"), "s_x", None),
        (s_inter, _out_tensor(out, "s_inter"), "s_inter", None),
        (m_x, _out_tensor(out, "m_x"), "m_x", None),
        (m_inter, _out_tensor(out, "m_inter"), "m_inter", None),
    ]
    _validate_copies(scale_copies)

    if prepared:
        _check_prepared_tensor(cls, "w1", w1, dev)
        _check_prepared_tensor(cls, "w2", w2, dev)
        check_weight_base(cls, "w1", w1)
        check_weight_base(cls, "w2", w2)
        w1i, w2v = w1, w2
    elif inplace:
        check_weight_base(cls, "w1", w1)
        w2v = w2.to(dev).contiguous()
        check_weight_base(cls, "w2", w2v)
        w1i = w1
    else:
        w2v = w2.to(dev).contiguous()
        check_weight_base(cls, "w2", w2v)
        w1d = w1.to(dev)
        w1i = interleave_fc1(w1d, gate_first=gate_first) if gated else w1d.contiguous()
        check_weight_base(cls, "w1", w1i)

    s_w1, s_w2, s_x, s_inter, m_x, m_inter = _commit_copies(scale_copies)
    if inplace and gated:
        interleave_fc1_(w1, gate_first=gate_first)
    return _WeightView(
        {
            "w1q": w1i,
            "w2q": w2v,
            "s_w1": s_w1,
            "s_w2": s_w2,
            "s_x": s_x,
            "s_inter": s_inter,
            "m_x": m_x,
            "m_inter": m_inter,
            "m_w1": None,
            "m_w2": None,
            "gated": gated,
            "act": act_name,
            "params": key,
        }
    )


def restore_fp8_per_tensor_weights(
    w1: torch.Tensor,
    *,
    gated: bool = True,
    inplace: bool = True,
    gate_first: bool = False,
) -> torch.Tensor:
    if not gated:
        return w1 if inplace else w1.clone()
    return (
        uninterleave_fc1_(w1, gate_first=gate_first)
        if inplace
        else uninterleave_fc1(w1, gate_first=gate_first)
    )


# ----------------------------------------------------------------------------- FP8 Block (DeepSeekFp8 & MXFP8)


def _check_fp8bs_scales_finite(sf: torch.Tensor, what: str, name: str) -> None:
    tiny = torch.finfo(torch.float32).tiny
    if not bool(torch.isfinite(sf).all()) or not bool((sf >= tiny).all()):
        raise ValueError(
            f"{name}: {what} block scales must be finite positive normal fp32 values (at least {tiny:.4g})"
        )


def prepare_fp8_block_quantized_weights(
    pair_name: str,
    w1: torch.Tensor,
    w1_block_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_block_scale: torch.Tensor,
    *,
    gated: bool = True,
    act: Optional[str] = None,
    params: Sequence[Optional[float]] = (),
    deepseek_fp8_block_size: Optional[int] = None,
    device: Optional[torch.device] = None,
    inplace: bool = False,
    gate_first: bool = False,
    prepared: bool = False,
    out: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    _check_inplace_prepared(
        inplace, prepared, "BatchInvariantFp8BlockConfig.prepare_quantized_weights"
    )
    act_name, key = _validate_act(gated, act, params)
    e4m3 = torch.float8_e4m3fn
    if w1.dtype != e4m3 or w2.dtype != e4m3 or w1.dim() != 3 or w2.dim() != 3:
        raise TypeError(
            f"BatchInvariantFp8BlockConfig.prepare_quantized_weights takes e4m3 w1 [E, N1, H] and w2 [E, H, I], "
            f"got w1 {w1.dtype} {tuple(w1.shape)}, w2 {w2.dtype} {tuple(w2.shape)}"
        )
    E, N1, H = w1.shape
    I = N1 // 2 if gated else N1
    if tuple(w2.shape) != (E, H, I) or (gated and N1 % 2):
        raise ValueError(
            f"w2 {tuple(w2.shape)} does not match w1 {tuple(w1.shape)} (gated={gated})"
        )
    dev = w1.device if device is None else torch.device(device)

    if pair_name == FP8BS_VIEW_PAIR:
        if w1_block_scale.dim() != 3 or w2_block_scale.dim() != 3:
            raise ValueError(
                f"{FP8BS_CLASS}: block scales must be 3-D fp32 [E, N / block, K / block]"
            )
        if w1_block_scale.shape[1] == 0 or N1 % w1_block_scale.shape[1]:
            raise ValueError(
                f"{FP8BS_CLASS}: w1_block_scale {tuple(w1_block_scale.shape)} does not tile w1 {tuple(w1.shape)}"
            )
        inferred_block = N1 // w1_block_scale.shape[1]
        if deepseek_fp8_block_size is None:
            block = inferred_block
            if block not in FP8BS_BLOCKS:
                raise unsupported(
                    FP8BS_CLASS,
                    f"a scale block of {block} rows",
                    f"one of {FP8BS_BLOCKS} (deepseek_fp8_block_size)",
                )
        else:
            block = check_fp8bs_block(deepseek_fp8_block_size)
        if block != inferred_block:
            raise ValueError(
                f"{FP8BS_CLASS}: deepseek_fp8_block_size={block} does not match w1_block_scale implied block={inferred_block}"
            )
        name = FP8BS_CLASS_OF[block]
        if H <= 0 or I <= 0 or H % FP8BS_BLOCK_K or I % FP8BS_BLOCK_K:
            raise unsupported(
                name,
                f"hidden size {H}, intermediate size {I}",
                f"positive multiples of {FP8BS_BLOCK_K} (whole smem stages of scale blocks of every operand)",
            )
        if not 1 <= E <= MAX_E:
            raise unsupported(name, f"num_experts {E}", f"1 <= num_experts <= {MAX_E}")
        NB1, KB1, NB2, KB2 = N1 // block, H // block, H // block, I // block
        for sf, shape, what in (
            (w1_block_scale, (E, NB1, KB1), "w1"),
            (w2_block_scale, (E, NB2, KB2), "w2"),
        ):
            if tuple(sf.shape) != shape or sf.dtype != torch.float32:
                raise ValueError(
                    f"{name}: the block scales are fp32 [E, N / {block}, K / {block}] of each weight "
                    f"({what}: {tuple(sf.shape)} {sf.dtype} for {shape})"
                )
            if not prepared:
                _check_fp8bs_scales_finite(sf, what, name)
        if prepared:
            _check_prepared_tensor(name, "w1", w1, dev)
            _check_prepared_tensor(name, "w2", w2, dev)
            _check_prepared_tensor(name, "w1_block_scale", w1_block_scale, dev)
            _check_prepared_tensor(name, "w2_block_scale", w2_block_scale, dev)
            check_weight_base(name, "w1", w1)
            check_weight_base(name, "w2", w2)
            sf_copies = [
                (w1_block_scale, _out_tensor(out, "w1_sf"), "w1_sf", name),
                (w2_block_scale, _out_tensor(out, "w2_sf"), "w2_sf", name),
            ]
            _validate_copies(sf_copies)
            s1v, s2v = _commit_copies(sf_copies)
            w1v, w2v = w1, w2
        elif inplace:
            if (
                _indexed_device(w1.device) != _indexed_device(dev)
                or not w1.is_contiguous()
            ):
                raise ValueError(
                    f"{name}: inplace=True permutes w1 in its own storage: w1 must be contiguous on {dev}, "
                    f"got {w1.device}, contiguous={w1.is_contiguous()}"
                )
            check_weight_base(name, "w1", w1)
            w2v = w2.to(dev).contiguous()
            check_weight_base(name, "w2", w2v)
            swap_s1_inplace = (
                gated
                and gate_first
                and out is None
                and _indexed_device(w1_block_scale.device) == _indexed_device(dev)
                and w1_block_scale.is_contiguous()
            )
            s2_src = w2_block_scale.to(dev).contiguous()
            if swap_s1_inplace:
                check_weight_base(name, "w1_sf", w1_block_scale)
                sf_copies = [(s2_src, _out_tensor(out, "w2_sf"), "w2_sf", name)]
                _validate_copies(sf_copies)
                (s2v,) = _commit_copies(sf_copies)
                s1v = swap_fc1_halves_(w1_block_scale)
            else:
                s1_src = (
                    swap_fc1_halves(w1_block_scale.to(dev))
                    if (gated and gate_first)
                    else w1_block_scale.to(dev).contiguous()
                )
                sf_copies = [
                    (s1_src, _out_tensor(out, "w1_sf"), "w1_sf", name),
                    (s2_src, _out_tensor(out, "w2_sf"), "w2_sf", name),
                ]
                _validate_copies(sf_copies)
                s1v, s2v = _commit_copies(sf_copies)
            if gated:
                interleave_fc1_(w1, gate_first=gate_first)
            w1v = w1
        else:
            w2v = w2.to(dev).contiguous()
            check_weight_base(name, "w2", w2v)
            w1d = w1.to(dev)
            w1v = (
                interleave_fc1(w1d, gate_first=gate_first)
                if gated
                else w1d.contiguous()
            )
            check_weight_base(name, "w1", w1v)
            s1d = w1_block_scale.to(dev)
            s1_src = (
                swap_fc1_halves(s1d) if (gated and gate_first) else s1d.contiguous()
            )
            s2_src = w2_block_scale.to(dev).contiguous()
            sf_copies = [
                (s1_src, _out_tensor(out, "w1_sf"), "w1_sf", name),
                (s2_src, _out_tensor(out, "w2_sf"), "w2_sf", name),
            ]
            _validate_copies(sf_copies)
            s1v, s2v = _commit_copies(sf_copies)
        return _WeightView(
            {
                "quant": FP8BS_VIEW_PAIR,
                "w1": w1v,
                "w1_sf": s1v,
                "w2": w2v,
                "w2_sf": s2v,
                "gated": gated,
                "act": act_name,
                "params": key,
                "deepseek_fp8_block_size": block,
            }
        )

    if pair_name == MXFP8_VIEW_PAIR:
        if deepseek_fp8_block_size is not None and (
            isinstance(deepseek_fp8_block_size, bool)
            or not isinstance(deepseek_fp8_block_size, int)
            or deepseek_fp8_block_size != 128
        ):
            raise ValueError(
                "deepseek_fp8_block_size is a dimension of the DeepSeekFp8 pair only"
            )
        if H <= 0 or I <= 0 or H % MXFP8_BLOCK or I % MXFP8_BLOCK:
            raise unsupported(
                MXFP8_CLASS,
                f"hidden_size {H}, intermediate_size {I}",
                f"positive multiples of {MXFP8_BLOCK} (whole UE8M0 scale blocks)",
            )
        if not 1 <= E <= MAX_E:
            raise unsupported(
                MXFP8_CLASS, f"num_experts {E}", f"1 <= num_experts <= {MAX_E}"
            )
        if chunks_for(N1, H, "mxfp8") != 1 or chunks_for(H, I, "mxfp8") != 1:
            raise unsupported(
                MXFP8_CLASS,
                f"expert weights (N1 = {N1}, H = {H}) / (H = {H}, I = {I})",
                "weight shapes the dense MXFP8 class folds in one chunk (the grouped class takes unsplit weights)",
            )
        sf_dtypes = tuple(
            d
            for d in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
            if d is not None
        )
        if prepared:
            for what, sf, rows, K in (
                ("w1_block_scale", w1_block_scale, N1, H),
                ("w2_block_scale", w2_block_scale, H, I),
            ):
                want = (E, _quant_layout.sf_numel(rows, K, MXFP8_BLOCK, "128x4"))
                if sf.dtype not in sf_dtypes or tuple(sf.shape) != want:
                    raise unsupported(
                        MXFP8_CLASS,
                        f"{what} {sf.dtype} {tuple(sf.shape)}",
                        f"128x4 swizzled UE8M0 scales {list(want)} when prepared=True",
                    )
            _check_prepared_tensor(MXFP8_CLASS, "w1", w1, dev)
            _check_prepared_tensor(MXFP8_CLASS, "w2", w2, dev)
            _check_prepared_tensor(MXFP8_CLASS, "w1_block_scale", w1_block_scale, dev)
            _check_prepared_tensor(MXFP8_CLASS, "w2_block_scale", w2_block_scale, dev)
            check_weight_base(MXFP8_CLASS, "w1", w1)
            check_weight_base(MXFP8_CLASS, "w2", w2)
            sf_copies = [
                (
                    w1_block_scale.view(torch.uint8),
                    _out_tensor(out, "w1_sf"),
                    "w1_sf",
                    MXFP8_CLASS,
                ),
                (
                    w2_block_scale.view(torch.uint8),
                    _out_tensor(out, "w2_sf"),
                    "w2_sf",
                    MXFP8_CLASS,
                ),
            ]
            _validate_copies(sf_copies)
            s1v, s2v = _commit_copies(sf_copies)
            w1v, w2v = w1, w2
        else:
            for what, sf, rows, K in (
                ("w1_block_scale", w1_block_scale, N1, H),
                ("w2_block_scale", w2_block_scale, H, I),
            ):
                want_lin = (E, rows, _quant_layout.num_blocks(K, MXFP8_BLOCK))
                if sf.dtype not in sf_dtypes or tuple(sf.shape) != want_lin:
                    raise unsupported(
                        MXFP8_CLASS,
                        f"{what} {sf.dtype} {tuple(sf.shape)}",
                        f"linear UE8M0 scales {list(want_lin)} (row-major; pass prepared=True for 128x4 swizzled buffers)",
                    )
            if inplace:
                if (
                    _indexed_device(w1.device) != _indexed_device(dev)
                    or not w1.is_contiguous()
                ):
                    raise ValueError(
                        f"{MXFP8_CLASS}: inplace=True permutes w1 in its own storage: w1 must be contiguous on {dev}, "
                        f"got {w1.device}, contiguous={w1.is_contiguous()}"
                    )
                check_weight_base(MXFP8_CLASS, "w1", w1)
            w2v = w2.to(dev).contiguous()
            check_weight_base(MXFP8_CLASS, "w2", w2v)
            numel1 = _quant_layout.sf_numel(N1, H, MXFP8_BLOCK, "128x4")
            numel2 = _quant_layout.sf_numel(H, I, MXFP8_BLOCK, "128x4")
            out_s1 = _out_tensor(out, "w1_sf")
            out_s2 = _out_tensor(out, "w2_sf")
            _validate_swizzle_out(
                out_s1, E, numel1, dev, align_cls=MXFP8_CLASS, name="w1_sf"
            )
            _validate_swizzle_out(
                out_s2, E, numel2, dev, align_cls=MXFP8_CLASS, name="w2_sf"
            )
            if (
                out_s1 is not None
                and out_s2 is not None
                and _tensors_overlap(out_s1, out_s2)
            ):
                raise ValueError(
                    "out['w1_sf'] and out['w2_sf'] must not share overlapping storage"
                )
            idx1 = _quant_layout._offsets(N1, H, MXFP8_BLOCK, "128x4", dev).reshape(-1)
            idx2 = _quant_layout._offsets(H, I, MXFP8_BLOCK, "128x4", dev).reshape(-1)
            s1_lin = w1_block_scale.to(dev).view(torch.uint8)
            if gated:
                s1_lin = interleave_fc1(s1_lin, gate_first=gate_first)
            s2_lin = w2_block_scale.to(dev).view(torch.uint8)
            if out_s1 is not None and _tensors_overlap(s2_lin, out_s1):
                s2_lin = s2_lin.clone()
            if not inplace:
                w1d = w1.to(dev)
                w1v = (
                    interleave_fc1(w1d, gate_first=gate_first)
                    if gated
                    else w1d.contiguous()
                )
                check_weight_base(MXFP8_CLASS, "w1", w1v)
            s1v = _swizzle_128x4_scatter(s1_lin, E, numel1, idx1, out_s1)
            s2v = _swizzle_128x4_scatter(s2_lin, E, numel2, idx2, out_s2)
            if inplace:
                if gated:
                    interleave_fc1_(w1, gate_first=gate_first)
                w1v = w1
        return _WeightView(
            {
                "quant": MXFP8_VIEW_PAIR,
                "w1": w1v,
                "w1_sf": s1v,
                "w2": w2v,
                "w2_sf": s2v,
                "gated": gated,
                "act": act_name,
                "params": key,
            }
        )

    raise ValueError(f"Unknown fp8-block pair {pair_name!r}")


def restore_fp8_block_weights(
    pair_name: str,
    w1: torch.Tensor,
    *,
    w1_block_scale: Optional[torch.Tensor] = None,
    w2_block_scale: Optional[torch.Tensor] = None,
    hidden_size: Optional[int] = None,
    intermediate_size: Optional[int] = None,
    gated: bool = True,
    inplace: bool = True,
    gate_first: bool = False,
) -> Any:
    E, N1, H_w1 = w1.shape
    if gated and N1 % 2:
        raise ValueError(f"gated w1 must have even N1, got {tuple(w1.shape)}")
    I_w1 = N1 // 2 if gated else N1
    if hidden_size is not None and int(hidden_size) != H_w1:
        raise ValueError(
            f"hidden_size={hidden_size} does not match w1 width {H_w1} (w1 {tuple(w1.shape)})"
        )
    if intermediate_size is not None and int(intermediate_size) != I_w1:
        raise ValueError(
            f"intermediate_size={intermediate_size} does not match w1 intermediate {I_w1} "
            f"(w1 {tuple(w1.shape)}, gated={gated})"
        )
    H, I = H_w1, I_w1
    if pair_name not in (FP8BS_VIEW_PAIR, MXFP8_VIEW_PAIR):
        raise ValueError(f"Unknown fp8-block pair {pair_name!r}")

    s1_out = None
    s2_out = None
    swap_s1_inplace = False
    for sf_name, sf in (
        ("w1_block_scale", w1_block_scale),
        ("w2_block_scale", w2_block_scale),
    ):
        if sf is not None and (sf.dim() < 2 or sf.shape[0] != E):
            raise ValueError(
                f"{sf_name} expert count {sf.shape[0] if sf.dim() >= 1 else sf.shape} does not match w1 ({E})"
            )
    if w1_block_scale is not None or w2_block_scale is not None:
        if pair_name == FP8BS_VIEW_PAIR:
            if w1_block_scale is not None:
                if gated and gate_first:
                    if inplace:
                        if (
                            w1_block_scale.dim() != 3
                            or w1_block_scale.shape[1] % 2
                            or not w1_block_scale.is_contiguous()
                        ):
                            raise ValueError(
                                f"w1_block_scale must be contiguous 3-D with even N-blocks for gated restore, "
                                f"got shape={tuple(w1_block_scale.shape)}, contiguous={w1_block_scale.is_contiguous()}"
                            )
                        swap_s1_inplace = True
                    else:
                        s1_out = swap_fc1_halves(w1_block_scale)
                else:
                    s1_out = w1_block_scale if inplace else w1_block_scale.clone()
            if w2_block_scale is not None:
                s2_out = w2_block_scale if inplace else w2_block_scale.clone()
        else:
            if w1_block_scale is not None:
                lin1 = unswizzle_128x4_experts(w1_block_scale, N1, H, MXFP8_BLOCK)
                s1_out = (
                    uninterleave_fc1(lin1, gate_first=gate_first) if gated else lin1
                )
                if w1_block_scale.dtype != torch.uint8:
                    s1_out = s1_out.view(w1_block_scale.dtype)
            if w2_block_scale is not None:
                s2_out = unswizzle_128x4_experts(w2_block_scale, H, I, MXFP8_BLOCK)
                if w2_block_scale.dtype != torch.uint8:
                    s2_out = s2_out.view(w2_block_scale.dtype)

    w1_out = (
        (
            uninterleave_fc1_(w1, gate_first=gate_first)
            if inplace
            else uninterleave_fc1(w1, gate_first=gate_first)
        )
        if gated
        else (w1 if inplace else w1.clone())
    )
    if swap_s1_inplace:
        assert w1_block_scale is not None
        s1_out = swap_fc1_halves_(w1_block_scale)
    if w1_block_scale is None and w2_block_scale is None:
        return w1_out
    if w2_block_scale is None:
        return w1_out, s1_out
    if w1_block_scale is None:
        return w1_out, s2_out
    return w1_out, s1_out, s2_out


# ----------------------------------------------------------------------------- FP4 (NVFP4 / MXFP4 / MXFP4xMXFP8)


def _fp4_scale_vector(
    s: Any,
    name: str,
    E: int,
    dev: torch.device,
    *,
    validate: bool = True,
    clone: bool = True,
    prepared: bool = False,
) -> torch.Tensor:
    limit = (
        f"{name}: finite, positive and normal floating multipliers of shape [{E}] "
        f"(one per expert; one element broadcasts) on the weights' device or the host"
    )
    if isinstance(s, torch.Tensor):
        if not s.is_floating_point():
            raise TypeError(
                f"{NV_CLASS}: {name} must be floating multipliers, got {s.dtype}"
            )
        if s.device.type != "cpu" and _indexed_device(s.device) != _indexed_device(dev):
            raise unsupported(
                NV_CLASS, f"{name} on {s.device} with weights on {dev}", limit
            )
    if prepared:
        if (
            not isinstance(s, torch.Tensor)
            or tuple(s.shape) != (E,)
            or s.dtype != torch.float32
            or _indexed_device(s.device) != _indexed_device(dev)
            or not s.is_contiguous()
        ):
            raise unsupported(
                NV_CLASS,
                f"{name} with prepared=True",
                f"a contiguous fp32 tensor of shape [{E}] on {dev}",
            )
        return s
    v = torch.as_tensor(s, dtype=torch.float32)
    if tuple(v.shape) not in ((), (1,), (E,)):
        raise unsupported(NV_CLASS, f"{name} of shape {tuple(v.shape)}", limit)
    v = v.reshape(-1).expand(E).to(dev)
    if clone or not v.is_contiguous():
        v = v.clone(memory_format=torch.contiguous_format)
    if validate:
        tiny = torch.finfo(torch.float32).tiny
        if not bool(torch.isfinite(v).all()) or not bool((v >= tiny).all()):
            raise unsupported(
                NV_CLASS,
                f"{name} with non-finite, non-positive or subnormal entries",
                limit,
            )
    return v


def _fp4_in_fmt(pair: Fp4Pair, dev: torch.device) -> Optional[str]:
    if not pair.mixed or dev.type != "cuda":
        return None
    return mx_class_for("mxfp4w8a", family_of(compute_capability(dev)))


def _check_fp4_shape(
    pair: Fp4Pair,
    H: int,
    I: int,
    E: int,
    gated: bool,
    in_fmt: Optional[str],
) -> None:
    align = 32
    gran = 128 if in_fmt == "mxfp4w8a" else align

    def _bad(what: str, limit: str) -> None:
        raise unsupported(pair.cls, f"{what} (H={H}, I={I}, E={E})", limit)

    if I <= 0 or I % align or H <= 0 or H % align:
        _bad(
            f"hidden size {H} / intermediate size {I}",
            f"positive multiples of {align} (16-byte rows of the quantized activations and weights)",
        )
    if gran != align and (I % gran or H % gran):
        _bad(
            f"hidden size {H} / intermediate size {I} on the {in_fmt} class",
            f"multiples of {gran} (the SM100 / SM103 instruction reads the e2m1 weight through the TMA's unpacking format in "
            f"{gran}-element runs)",
        )
    if not 1 <= E <= MAX_E:
        _bad(f"{E} experts", f"1 <= num_experts <= {MAX_E}")
    n1 = 2 * I if gated else I
    fmt = in_fmt if in_fmt is not None else (pair.fmts[0] if pair.mixed else pair.name)
    if chunks_for(n1, H, fmt) != 1 or chunks_for(H, I, fmt) != 1:
        _bad(
            "the expert weight shapes",
            "unsplit expert weights (the dense class would K-split this shape)",
        )


def prepare_fp4_quantized_weights(
    pair: Fp4Pair,
    w1: torch.Tensor,
    w1_block_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_block_scale: torch.Tensor,
    *,
    global_scales: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    gated: bool = True,
    act: Optional[str] = None,
    params: Sequence[Optional[float]] = (),
    intermediate: str = "per_token",
    intermediate_scales: Optional[torch.Tensor] = None,
    intermediate_scales_inv: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    inplace: bool = False,
    gate_first: bool = False,
    prepared: bool = False,
    out: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    _check_inplace_prepared(
        inplace, prepared, "BatchInvariantFp4Config.prepare_quantized_weights"
    )
    if intermediate not in FP4_INTERMEDIATES:
        raise ValueError(
            f"intermediate must be one of {FP4_INTERMEDIATES}, not {intermediate!r}"
        )
    if not pair.scaled and (
        intermediate != "per_token"
        or intermediate_scales is not None
        or intermediate_scales_inv is not None
    ):
        raise unsupported(
            pair.cls,
            f"intermediate={intermediate!r}",
            "the intermediate quantized per 32-element block by the class itself (the static class is the NVFP4 pair's)",
        )
    if (
        intermediate_scales is not None or intermediate_scales_inv is not None
    ) and intermediate != "static":
        raise unsupported(
            pair.cls,
            f"intermediate_scales with intermediate={intermediate!r}",
            "intermediate scales with intermediate='static' alone (the per-token class derives its scales from the rows)",
        )
    act_name, key = _validate_act(gated, act, params)
    if (
        w1.dtype != torch.uint8
        or w2.dtype != torch.uint8
        or w1.dim() != 3
        or w2.dim() != 3
    ):
        raise TypeError(
            f"the pre-quantized {pair.name} experts are packed uint8 w1 [E, N1, H/2] and w2 [E, H, I/2] (two e2m1 "
            f"codes per byte), got w1 {w1.dtype} {tuple(w1.shape)}, w2 {w2.dtype} {tuple(w2.shape)} "
            "(floating experts: prepare)"
        )
    E, N1, H2 = w1.shape
    H = 2 * H2
    I = N1 // 2 if gated else N1
    if tuple(w2.shape) != (E, H, I // 2) or (gated and N1 % 2):
        raise ValueError(
            f"w2 {tuple(w2.shape)} does not match w1 {tuple(w1.shape)} (packed fp4, gated={gated}: "
            f"expected w2 {(E, H, I // 2)})"
        )
    dev = w1.device if device is None else torch.device(device)
    in_fmt = _fp4_in_fmt(pair, dev)
    _check_fp4_shape(pair, H, I, E, gated, in_fmt)

    sf_dtypes = (
        (torch.float8_e4m3fn, torch.uint8)
        if pair.scaled
        else tuple(
            d
            for d in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
            if d is not None
        )
    )
    if prepared:
        for name, sf, rows, K in (
            ("w1_block_scale", w1_block_scale, N1, H),
            ("w2_block_scale", w2_block_scale, H, I),
        ):
            want_swiz = (E, pair.sf_numel(rows, K))
            if sf.dtype not in sf_dtypes or tuple(sf.shape) != want_swiz:
                raise unsupported(
                    pair.cls,
                    f"{name} {sf.dtype} {tuple(sf.shape)}",
                    f"128x4 swizzled block scales {list(want_swiz)} when prepared=True",
                )
    else:
        for name, sf, rows, K in (
            ("w1_block_scale", w1_block_scale, N1, H),
            ("w2_block_scale", w2_block_scale, H, I),
        ):
            want = (E, rows, _quant_layout.num_blocks(K, pair.block))
            if sf.dtype not in sf_dtypes or tuple(sf.shape) != want:
                raise unsupported(
                    pair.cls,
                    f"{name} {sf.dtype} {tuple(sf.shape)}",
                    f"the linear block scales {list(want)} of dtype "
                    + " / ".join(str(d).replace("torch.", "") for d in sf_dtypes)
                    + f" (one scale per {pair.block} elements of a row, row-major; a swizzled or flattened buffer "
                    "is not taken unless prepared=True)",
                )
    if pair.scaled and global_scales is None:
        raise unsupported(
            pair.cls,
            "pre-quantized experts without their global scales",
            "w1_global_scale and w2_global_scale [E], the per-expert dequantization global scales",
        )
    if not pair.scaled and global_scales is not None:
        raise unsupported(
            pair.cls,
            "global scales",
            "the block scales alone (the MX pairs have no global scale)",
        )
    alpha1 = alpha2 = gs_inter = inv_inter = None
    validate = not prepared
    clone_scales = not prepared
    scale_copies: List[
        Tuple[torch.Tensor, Optional[torch.Tensor], str, Optional[str]]
    ] = []
    if pair.scaled:
        assert global_scales is not None
        alpha1 = _fp4_scale_vector(
            global_scales[0],
            "w1_global_scale",
            E,
            dev,
            validate=validate,
            clone=clone_scales,
            prepared=prepared,
        )
        alpha2 = _fp4_scale_vector(
            global_scales[1],
            "w2_global_scale",
            E,
            dev,
            validate=validate,
            clone=clone_scales,
            prepared=prepared,
        )
        scale_copies.extend(
            [
                (alpha1, _out_tensor(out, "gemm1_alpha"), "gemm1_alpha", None),
                (alpha2, _out_tensor(out, "gemm2_alpha"), "gemm2_alpha", None),
            ]
        )
        if intermediate == "static":
            gs_inter_src = (
                torch.ones(E, dtype=torch.float32, device=dev)
                if intermediate_scales is None
                else _fp4_scale_vector(
                    intermediate_scales,
                    "intermediate_scales",
                    E,
                    dev,
                    validate=validate,
                    clone=clone_scales,
                    prepared=prepared,
                )
            )
            if intermediate_scales_inv is not None:
                inv_inter_src = _fp4_scale_vector(
                    intermediate_scales_inv,
                    "intermediate_scales_inv",
                    E,
                    dev,
                    validate=validate,
                    clone=clone_scales,
                    prepared=prepared,
                )
            else:
                inv_inter_src = torch.reciprocal(gs_inter_src).contiguous()
            scale_copies.extend(
                [
                    (
                        gs_inter_src,
                        _out_tensor(out, "intermediate_scale"),
                        "intermediate_scale",
                        None,
                    ),
                    (
                        inv_inter_src,
                        _out_tensor(out, "intermediate_inv_scale"),
                        "intermediate_inv_scale",
                        None,
                    ),
                ]
            )

    align = UNPACKED_E2M1_BASE_ALIGN if in_fmt == "mxfp4w8a" else WEIGHT_BASE_ALIGN
    if prepared:
        _check_prepared_tensor(pair.cls, "w1", w1, dev)
        _check_prepared_tensor(pair.cls, "w2", w2, dev)
        _check_prepared_tensor(pair.cls, "w1_block_scale", w1_block_scale, dev)
        _check_prepared_tensor(pair.cls, "w2_block_scale", w2_block_scale, dev)
        check_weight_base(pair.cls, "w1", w1, align)
        check_weight_base(pair.cls, "w2", w2, align)
        scale_copies.extend(
            [
                (
                    w1_block_scale.view(torch.uint8),
                    _out_tensor(out, "gemm1_weights_scale"),
                    "gemm1_weights_scale",
                    pair.cls,
                ),
                (
                    w2_block_scale.view(torch.uint8),
                    _out_tensor(out, "gemm2_weights_scale"),
                    "gemm2_weights_scale",
                    pair.cls,
                ),
            ]
        )
        _validate_copies(scale_copies)
        committed = _commit_copies(scale_copies)
        w1_sf, w2_sf = committed[-2], committed[-1]
        if pair.scaled:
            alpha1, alpha2 = committed[0], committed[1]
            if intermediate == "static":
                gs_inter, inv_inter = committed[2], committed[3]
        w1p, w2p = w1, w2
    else:
        if inplace:
            if (
                _indexed_device(w1.device) != _indexed_device(dev)
                or not w1.is_contiguous()
            ):
                raise ValueError(
                    f"{pair.cls}: inplace=True permutes w1 in its own storage: w1 must be contiguous on {dev}, got "
                    f"{w1.device}, contiguous={w1.is_contiguous()}"
                )
            check_weight_base(pair.cls, "w1", w1, align)
        w2p = w2.to(dev).contiguous()
        check_weight_base(pair.cls, "w2", w2p, align)
        _validate_copies(scale_copies)
        numel1 = pair.sf_numel(N1, H)
        numel2 = pair.sf_numel(H, I)
        out_s1 = _out_tensor(out, "gemm1_weights_scale")
        out_s2 = _out_tensor(out, "gemm2_weights_scale")
        _validate_swizzle_out(
            out_s1, E, numel1, dev, align_cls=pair.cls, name="gemm1_weights_scale"
        )
        _validate_swizzle_out(
            out_s2, E, numel2, dev, align_cls=pair.cls, name="gemm2_weights_scale"
        )
        if (
            out_s1 is not None
            and out_s2 is not None
            and _tensors_overlap(out_s1, out_s2)
        ):
            raise ValueError(
                "out['gemm1_weights_scale'] and out['gemm2_weights_scale'] must not share overlapping storage"
            )
        idx1 = _quant_layout._offsets(N1, H, pair.block, "128x4", dev).reshape(-1)
        idx2 = _quant_layout._offsets(H, I, pair.block, "128x4", dev).reshape(-1)
        s1 = w1_block_scale.to(dev).view(torch.uint8)
        if gated:
            s1 = interleave_fc1(s1, gate_first=gate_first)
        s2 = w2_block_scale.to(dev).view(torch.uint8)
        if out_s1 is not None and _tensors_overlap(s2, out_s1):
            s2 = s2.clone()
        if not inplace:
            w1d = w1.to(dev)
            w1p = (
                interleave_fc1(w1d, gate_first=gate_first)
                if gated
                else w1d.contiguous()
            )
            check_weight_base(pair.cls, "w1", w1p, align)
        committed = _commit_copies(scale_copies)
        if pair.scaled:
            alpha1, alpha2 = committed[0], committed[1]
            if intermediate == "static":
                gs_inter, inv_inter = committed[2], committed[3]
        w1_sf = _swizzle_128x4_scatter(s1, E, numel1, idx1, out_s1)
        w2_sf = _swizzle_128x4_scatter(s2, E, numel2, idx2, out_s2)
        del s1, s2
        if inplace:
            if gated:
                interleave_fc1_(w1, gate_first=gate_first)
            w1p = w1

    v: Dict[str, Any] = {
        "quant": pair.name,
        "gemm1_weights": w1p,
        "gemm1_weights_scale": w1_sf,
        "gemm2_weights": w2p,
        "gemm2_weights_scale": w2_sf,
        "hidden_size": H,
        "intermediate_size": I,
        "gated": gated,
        "act": act_name,
        "params": key,
        "intermediate": intermediate,
    }
    if pair.scaled:
        v.update(
            gemm1_alpha=alpha1,
            gemm2_alpha=alpha2,
            intermediate_scale=gs_inter,
            intermediate_inv_scale=inv_inter,
        )
    return _WeightView(v)


def restore_fp4_weights(
    pair: Fp4Pair,
    w1: torch.Tensor,
    *,
    w1_block_scale: Optional[torch.Tensor] = None,
    w2_block_scale: Optional[torch.Tensor] = None,
    hidden_size: Optional[int] = None,
    intermediate_size: Optional[int] = None,
    gated: bool = True,
    inplace: bool = True,
    gate_first: bool = False,
) -> Any:
    E, N1, H2 = w1.shape
    if gated and N1 % 2:
        raise ValueError(f"gated w1 must have even N1, got {tuple(w1.shape)}")
    H_w1 = 2 * H2
    I_w1 = N1 // 2 if gated else N1
    if hidden_size is not None and int(hidden_size) != H_w1:
        raise ValueError(
            f"hidden_size={hidden_size} does not match w1 width {H_w1} (packed w1 {tuple(w1.shape)})"
        )
    if intermediate_size is not None and int(intermediate_size) != I_w1:
        raise ValueError(
            f"intermediate_size={intermediate_size} does not match w1 intermediate {I_w1} "
            f"(w1 {tuple(w1.shape)}, gated={gated})"
        )
    H, I = H_w1, I_w1
    for sf_name, sf in (
        ("w1_block_scale", w1_block_scale),
        ("w2_block_scale", w2_block_scale),
    ):
        if sf is not None and (sf.dim() < 2 or sf.shape[0] != E):
            raise ValueError(
                f"{sf_name} expert count {sf.shape[0] if sf.dim() >= 1 else sf.shape} does not match w1 ({E})"
            )
    s1_out = None
    s2_out = None
    if w1_block_scale is not None:
        lin1 = unswizzle_128x4_experts(w1_block_scale, N1, H, pair.block)
        s1_out = uninterleave_fc1(lin1, gate_first=gate_first) if gated else lin1
        if w1_block_scale.dtype != torch.uint8:
            s1_out = s1_out.view(w1_block_scale.dtype)
    if w2_block_scale is not None:
        s2_out = unswizzle_128x4_experts(w2_block_scale, H, I, pair.block)
        if w2_block_scale.dtype != torch.uint8:
            s2_out = s2_out.view(w2_block_scale.dtype)
    w1_out = (
        (
            uninterleave_fc1_(w1, gate_first=gate_first)
            if inplace
            else uninterleave_fc1(w1, gate_first=gate_first)
        )
        if gated
        else (w1 if inplace else w1.clone())
    )
    if w1_block_scale is None and w2_block_scale is None:
        return w1_out
    if w2_block_scale is None:
        return w1_out, s1_out
    if w1_block_scale is None:
        return w1_out, s2_out
    return w1_out, s1_out, s2_out


# ----------------------------------------------------------------------------- W4A16 (MXFP4 x BF16)


def prepare_w4a16_quantized_weights(
    w1: torch.Tensor,
    w1_block_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_block_scale: torch.Tensor,
    *,
    gated: bool = True,
    act: Optional[str] = None,
    params: Sequence[Optional[float]] = (),
    device: Optional[torch.device] = None,
    inplace: bool = False,
    gate_first: bool = False,
    prepared: bool = False,
    out: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    _check_inplace_prepared(
        inplace, prepared, "BatchInvariantW4A16Config.prepare_quantized_weights"
    )
    act_name, key = _validate_act(gated, act, params)
    if (
        w1.dtype != torch.uint8
        or w2.dtype != torch.uint8
        or w1.dim() != 3
        or w2.dim() != 3
    ):
        raise TypeError(
            f"MoEWeightsW4A16: w1 and w2 must be 3-D uint8 tensors, got w1 {w1.dtype} {tuple(w1.shape)}, w2 {w2.dtype} {tuple(w2.shape)}"
        )
    E, N1, HB = w1.shape
    H = 2 * HB
    I = N1 // 2 if gated else N1
    if not 1 <= E <= MAX_E:
        raise ValueError(f"the W4A16 MoE classes take 1 to {MAX_E} experts, got {E}")
    if tuple(w2.shape) != (E, H, I // 2) or (gated and N1 % 2):
        raise ValueError(
            f"w2 {tuple(w2.shape)} does not match w1 {tuple(w1.shape)} (gated={gated})"
        )
    if H <= 0 or I <= 0 or H % W4A16_K_ALIGN or I % W4A16_K_ALIGN:
        raise ValueError(
            f"H ({H}) and I ({I}) must be positive multiples of {W4A16_K_ALIGN} (whole 128-element decode stages)"
        )
    s1_out, s2_out = _out_tensor(out, "s1t"), _out_tensor(out, "s2t")
    if any(t is not None and t.is_neg() for t in (s1_out, s2_out)):
        raise ValueError("W4A16 output scales must not be negative views")
    dev = w1.device if device is None else torch.device(device)
    align_cls = "MoEWeightsW4A16.from_quantized"
    if prepared:
        for name, st, want in (
            ("w1_block_scale", w1_block_scale, (E, H // W4A16_K_ALIGN, N1)),
            ("w2_block_scale", w2_block_scale, (E, I // W4A16_K_ALIGN, H)),
        ):
            if st.dtype != torch.int32 or tuple(st.shape) != want:
                raise ValueError(
                    f"MoEWeightsW4A16: when prepared=True, {name} must be k-tile-major int32 {want}, got {st.dtype} {tuple(st.shape)}"
                )
        _check_prepared_tensor("moe.w4a16", "w1", w1, dev)
        _check_prepared_tensor("moe.w4a16", "w2", w2, dev)
        _check_prepared_tensor("moe.w4a16", "w1_block_scale", w1_block_scale, dev)
        _check_prepared_tensor("moe.w4a16", "w2_block_scale", w2_block_scale, dev)
        if w1.data_ptr() % WEIGHT_BASE_ALIGN:
            raise ValueError(
                f"{align_cls}: w1 must start at a {WEIGHT_BASE_ALIGN}-byte-aligned address"
            )
        if w2.data_ptr() % WEIGHT_BASE_ALIGN:
            raise ValueError(
                f"{align_cls}: w2 must start at a {WEIGHT_BASE_ALIGN}-byte-aligned address"
            )
        scale_copies = [
            (w1_block_scale, s1_out, "s1t", align_cls),
            (w2_block_scale, s2_out, "s2t", align_cls),
        ]
        _validate_copies(scale_copies, check_host_align=True)
        s1t, s2t = _commit_copies(scale_copies)
        w1v, w2v = w1, w2
    else:
        for name, sf, want in (
            ("w1_scale", w1_block_scale, (E, N1, H // W4A16_MX_BLOCK)),
            ("w2_scale", w2_block_scale, (E, H, I // W4A16_MX_BLOCK)),
        ):
            if sf.dtype != torch.uint8 or sf.dim() != 3:
                raise TypeError(
                    f"MoEWeightsW4A16: {name} must be a 3-D uint8 tensor, got {sf.dtype} {tuple(sf.shape)}"
                )
            if tuple(sf.shape) != want:
                raise ValueError(
                    f"scales {tuple(w1_block_scale.shape)} / {tuple(w2_block_scale.shape)} do not match the weights "
                    f"(one UE8M0 byte per {W4A16_MX_BLOCK} elements of a row)"
                )
        if inplace:
            if (
                _indexed_device(w1.device) != _indexed_device(dev)
                or not w1.is_contiguous()
            ):
                raise ValueError(
                    f"moe.w4a16: inplace=True permutes w1 in its own storage: w1 must be contiguous on {dev}, "
                    f"got {w1.device}, contiguous={w1.is_contiguous()}"
                )
            if w1.data_ptr() % WEIGHT_BASE_ALIGN:
                raise ValueError(
                    f"{align_cls}: w1 must start at a {WEIGHT_BASE_ALIGN}-byte-aligned address"
                )
        w2v = w2.to(dev).contiguous()
        if w2v.data_ptr() % WEIGHT_BASE_ALIGN:
            raise ValueError(
                f"{align_cls}: w2 must start at a {WEIGHT_BASE_ALIGN}-byte-aligned address"
            )
        s1_src = w1_block_scale.to(dev)
        if gated:
            s1_src = interleave_fc1(s1_src, gate_first=gate_first)
        s1t_src = scales_ktile_major(s1_src.contiguous())
        s2t_src = scales_ktile_major(w2_block_scale.to(dev).contiguous())
        scale_copies = [
            (s1t_src, s1_out, "s1t", align_cls),
            (s2t_src, s2_out, "s2t", align_cls),
        ]
        _validate_copies(scale_copies, check_host_align=True)
        if not inplace:
            w1d = w1.to(dev)
            w1v = (
                interleave_fc1(w1d, gate_first=gate_first)
                if gated
                else w1d.contiguous()
            )
            if w1v.data_ptr() % WEIGHT_BASE_ALIGN:
                raise ValueError(
                    f"{align_cls}: w1 must start at a {WEIGHT_BASE_ALIGN}-byte-aligned address"
                )
        s1t, s2t = _commit_copies(scale_copies)
        if inplace:
            if gated:
                interleave_fc1_(w1, gate_first=gate_first)
            w1v = w1
    return _WeightView(
        {
            "w1i": w1v,
            "s1t": s1t,
            "w2": w2v,
            "s2t": s2t,
            "gated": gated,
            "act": act_name,
            "params": key,
        }
    )


def restore_w4a16_weights(
    w1: torch.Tensor,
    *,
    w1_block_scale: Optional[torch.Tensor] = None,
    w2_block_scale: Optional[torch.Tensor] = None,
    gated: bool = True,
    inplace: bool = True,
    gate_first: bool = False,
) -> Any:
    E = w1.shape[0]
    for sf_name, sf in (
        ("w1_block_scale", w1_block_scale),
        ("w2_block_scale", w2_block_scale),
    ):
        if sf is not None and (sf.dim() < 2 or sf.shape[0] != E):
            raise ValueError(
                f"{sf_name} expert count {sf.shape[0] if sf.dim() >= 1 else sf.shape} does not match w1 ({E})"
            )
    s1_out = None
    s2_out = None
    uninterleave_s1_inplace = False
    if w1_block_scale is not None:
        s1_rm = (
            scales_row_major(w1_block_scale)
            if w1_block_scale.dtype == torch.int32
            else w1_block_scale
        )
        if gated:
            if inplace and w1_block_scale.dtype != torch.int32:
                if (
                    s1_rm.dim() != 3
                    or s1_rm.shape[1] % (2 * GROUP)
                    or not s1_rm.is_contiguous()
                ):
                    raise ValueError(
                        f"w1_block_scale must be contiguous 3-D with intermediate multiple of {GROUP}, "
                        f"got shape={tuple(s1_rm.shape)}, contiguous={s1_rm.is_contiguous()}"
                    )
                uninterleave_s1_inplace = True
            else:
                s1_out = uninterleave_fc1(s1_rm, gate_first=gate_first)
        else:
            s1_out = (
                s1_rm
                if (inplace or w1_block_scale.dtype == torch.int32)
                else s1_rm.clone()
            )
    if w2_block_scale is not None:
        s2_out = (
            scales_row_major(w2_block_scale)
            if w2_block_scale.dtype == torch.int32
            else (w2_block_scale if inplace else w2_block_scale.clone())
        )
    w1_out = (
        (
            uninterleave_fc1_(w1, gate_first=gate_first)
            if inplace
            else uninterleave_fc1(w1, gate_first=gate_first)
        )
        if gated
        else (w1 if inplace else w1.clone())
    )
    if uninterleave_s1_inplace:
        assert w1_block_scale is not None
        s1_out = uninterleave_fc1_(w1_block_scale, gate_first=gate_first)
    if w1_block_scale is None and w2_block_scale is None:
        return w1_out
    if w2_block_scale is None:
        return w1_out, s1_out
    if w1_block_scale is None:
        return w1_out, s2_out
    return w1_out, s1_out, s2_out


__all__ = [
    "GROUP",
    "MAX_E",
    "UNPACKED_E2M1_BASE_ALIGN",
    "WEIGHT_BASE_ALIGN",
    "_WeightView",
    "_indexed_device",
    "check_weight_base",
    "interleave_fc1",
    "interleave_fc1_",
    "prepare_bf16_weights",
    "prepare_fp4_quantized_weights",
    "prepare_fp8_block_quantized_weights",
    "prepare_fp8_per_tensor_quantized_weights",
    "prepare_w4a16_quantized_weights",
    "restore_bf16_weights",
    "restore_fp4_weights",
    "restore_fp8_block_weights",
    "restore_fp8_per_tensor_weights",
    "restore_w4a16_weights",
    "swap_fc1_halves",
    "swap_fc1_halves_",
    "swizzle_128x4_experts",
    "uninterleave_fc1",
    "uninterleave_fc1_",
    "unswizzle_128x4_experts",
]
