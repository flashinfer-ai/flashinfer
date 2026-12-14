# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The bf16 MoE classes ``moe.bf16.swiglu`` and ``moe.bf16.relu2``: routing, the deterministic permutation, the grouped
GEMMs (placements of the dense GEMM class), the slot-order combine.

``route`` turns router logits into ``(experts, weights)`` in slot order; ``fused_moe`` runs the FFN on pre-routed tokens
(the pre-routed convention of FlashInfer's MoE operators: ``token_selected_experts [T, k]`` int32,
``token_final_scales [T, k]`` fp32); ``moe_ffn`` composes the two. Every output bit is a function of the token's own row,
its ``k`` experts and routing weights, and the expert weights: batch size, batch composition, row position, expert load
and the configuration chosen for the grouped GEMMs never enter the dataflow (the specification is :mod:`.spec`; the
proofs are the ``MoE`` Lean module of the mode).
"""

from __future__ import annotations

import copy
import enum
import math
import operator
from collections import OrderedDict
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch

from ...batch_invariant.support import LazyNames
from ...gemm.batch_invariant.api import (
    _CO_RESIDENT,
    _device_key,
    persistent_clusters,
    sm_count_of,
)
from ...gemm.batch_invariant.generator import Knobs
from ...gemm.batch_invariant.heuristic import on_rank_cache_clear
from . import spec as S
from .blocks.epilogue import GROUP, GroupedChain, GroupedEpilogueBlock
from .blocks.scheduler import MAX_E

_CONST: Dict[Tuple[int, int, float], torch.Tensor] = {}
_CONST_VALUES = (
    0.0,
    1.0,
)  # the cached constants: the absent bias (per expert count) and the unit scale


def _const(dev: torch.device, n: int, value: float) -> torch.Tensor:
    """An fp32 constant tensor (``value`` repeated ``n`` times) the route kernel reads for an absent bias or scale. The
    defaults (``+0`` per expert count, ``1``) are cached per device, so the cache is bounded by the devices and the expert
    counts seen; a cached constant is built on the host and copied with a blocking copy, so its bytes are on the device
    before the call returns and any stream may read it -- a captured call reads it too (no node in the graph). Any other
    value, and a default first met under CUDA graph capture (a graph-pool allocation whose fill runs only at replay: it
    serves that capture alone and is not cached), is a fresh device fill, one more kernel in the caller's stream or graph
    (a tensor argument, or one call outside capture, avoids it)."""
    cacheable = value in _CONST_VALUES and math.copysign(1.0, value) > 0
    if not cacheable:
        return torch.full((n,), value, dtype=torch.float32, device=dev)
    key = (
        dev.index if dev.index is not None else torch.cuda.current_device(),
        n,
        value,
    )
    t = _CONST.get(key)
    if t is None:
        if torch.cuda.is_current_stream_capturing():
            return torch.full((n,), value, dtype=torch.float32, device=dev)
        t = torch.full((n,), value, dtype=torch.float32).to(dev)
        _CONST[key] = t
    return t


_IN = {torch.float32: "f32", torch.bfloat16: "bf16"}
_OUT = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}
_DTYPE_OF = {v: k for k, v in _OUT.items()}


def interleave_fc1(w1: torch.Tensor) -> torch.Tensor:
    """FlashInfer's canonical ``fc1 [E, 2I, H]`` (up rows first, then gate rows) -> the GEMM1 weight with gate and up
    interleaved in groups of ``GROUP`` rows (``u_0..u_7, g_0..g_7, u_8..``), so the two accumulators of one SwiGLU term
    sit in one thread's fragment. A row permutation: no arithmetic."""
    from .blocks.epilogue import GROUP

    E, N2, H = w1.shape
    I = N2 // 2
    if N2 % (2 * GROUP):
        raise ValueError(f"intermediate size {I} must be a multiple of {GROUP}")
    up, gate = w1[:, :I], w1[:, I:]
    return (
        torch.stack(
            [
                up.reshape(E, I // GROUP, GROUP, H),
                gate.reshape(E, I // GROUP, GROUP, H),
            ],
            dim=2,
        )
        .reshape(E, N2, H)
        .contiguous()
    )


def interleave_w13_(w13: torch.Tensor, *, gate_first: bool = False) -> torch.Tensor:
    """Permute ``w13 [E, 2I, K]`` in place into the batch-invariant 8-row interleaved layout."""
    from ..api import BatchInvariantBf16Config

    return BatchInvariantBf16Config.interleave_w13_(w13, gate_first=gate_first)


def uninterleave_w13_(w13: torch.Tensor, *, gate_first: bool = False) -> torch.Tensor:
    """Inverse of :func:`interleave_w13_`: restore ``w13 [E, 2I, K]`` in place to ``[up; gate]`` or ``[gate; up]``."""
    from ..api import BatchInvariantBf16Config

    return BatchInvariantBf16Config.uninterleave_w13_(w13, gate_first=gate_first)


def _prepared_fp32_vec(
    t: Any, cls: str, name: str, E: int, device: torch.device
) -> torch.Tensor:
    """Validate a caller-owned prepared fp32 ``[E]`` scale tensor without D2H sync and return it aliased."""
    if not isinstance(t, torch.Tensor) or t.dtype != torch.float32:
        got = f"{t.dtype}" if isinstance(t, torch.Tensor) else type(t).__name__
        raise TypeError(
            f"{cls}: prepared=True requires a float32 Tensor for {name}, got {got}"
        )
    if t.device != device or not t.is_contiguous() or tuple(t.shape) != (E,):
        raise ValueError(
            f"{cls}: prepared=True requires contiguous float32 {name} of shape ({E},) on {device}, "
            f"got shape {tuple(t.shape)} on {t.device}, contiguous={t.is_contiguous()}"
        )
    return t


def _prepared_fp32_scalar(
    t: Any, cls: str, name: str, device: torch.device
) -> torch.Tensor:
    """Validate a caller-owned prepared 1-element fp32 scale tensor without D2H sync and return a ``[1]`` alias."""
    if not isinstance(t, torch.Tensor) or t.dtype != torch.float32:
        got = f"{t.dtype}" if isinstance(t, torch.Tensor) else type(t).__name__
        raise TypeError(
            f"{cls}: prepared=True requires a float32 Tensor for {name}, got {got}"
        )
    if t.device != device or not t.is_contiguous() or tuple(t.shape) not in ((), (1,)):
        raise ValueError(
            f"{cls}: prepared=True requires contiguous 1-element float32 {name} (shape () or (1,)) on {device}, "
            f"got shape {tuple(t.shape)} on {t.device}, contiguous={t.is_contiguous()}"
        )
    return t if t.ndim == 1 else t.reshape(1)


#: bytes: the base alignment of a weight operand -- the TMA alignment the grouped GEMMs' bindings check (a smaller offset is
#: refused at the first forward: ``Misaligned Tensor data``), and 32 for the e2m1 weight the SM100 / SM103 mixed class's
#: TMA reads through its unpacking format (a ``16U4_ALIGN16B`` tensor map needs a 32-byte-aligned global address,
#: ``cuTensorMapEncodeTiled``; 16-byte offsets pass the binding and fault on a B200: misaligned address)
WEIGHT_BASE_ALIGN = 16
UNPACKED_E2M1_BASE_ALIGN = 32


def check_weight_base(
    cls: str, name: str, w: torch.Tensor, align: int = WEIGHT_BASE_ALIGN
) -> None:
    """A CUDA weight the view keeps in the caller's storage starts at an ``align``-byte-aligned address: refused at
    preparation, naming the tensor, instead of at the first forward. A fresh tensor of the caching allocator always is; a
    view at an offset inside a larger buffer may not be. A host tensor is not checked: no TMA reads it, and its move to
    the device is a fresh allocation."""
    if w.device.type != "cuda":
        return
    off = w.data_ptr() % align
    if off:
        raise ValueError(
            f"{cls}: {name} must start at a {align}-byte-aligned address (the kernels' TMA alignment), got "
            f"data_ptr() % {align} == {off}; pass a copy ({name}.clone())"
        )


def _indexed_device(device) -> torch.device:
    """``device`` with its index: ``"cuda"`` is the current CUDA device, so it compares equal to that device's ``"cuda:N"``
    (a ``torch.device("cuda")`` does not)."""
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return d


class _WeightView(dict):
    """The weight view a :class:`flashinfer.fused_moe.MoEWeightPack` stores: a mapping that keeps the weights object a
    runner built and checked from it (:func:`kept_weights` / :func:`keep_weights`), so a layer reads and checks a weight
    pack once instead of at every call. Setting, deleting or updating an item retires what was kept, and it is handed out
    only while every tensor of the view is in the state it was checked in (:func:`_tensor_state`,
    :func:`_inference_tensor_state`). The kept object lives
    in the view and dies with it: a runner holds nothing of a weight pack between calls. A copy (``dict(view)``,
    ``copy``, pickle) is a builtin mapping of the items, read and checked at every call."""

    __slots__ = ("_token", "_kept")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._token: object = object()
        self._kept: Optional[tuple] = None

    def _retire(self) -> None:
        # after the write: a reader that took the token before it keeps under a token that is no longer the view's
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
            self._retire()  # an update that raises part-way has already replaced items
        return self

    def update(self, *args: Any, **kwargs: Any) -> None:
        try:
            super().update(*args, **kwargs)
        finally:
            self._retire()  # an update that raises part-way has already replaced items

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
        # copies and pickles carry the items alone, as a builtin mapping every loader accepts
        return (OrderedDict, (), None, None, iter(self.items()))


_DATA_PTR = operator.methodcaller("data_ptr")
_STRIDE = operator.methodcaller("stride")
_SHAPE_DTYPE = operator.attrgetter("shape", "dtype")
_VERSION_SHAPE_DTYPE = operator.attrgetter("_version", "shape", "dtype")
_IS_INFERENCE = operator.methodcaller("is_inference")


def _tensor_state(tensors: Tuple[torch.Tensor, ...]) -> tuple:
    """What changes when a tensor is changed in place: its version counter (a write, ``resize_``, ``set_``, an in-place
    transpose or re-stride) and what a ``.data`` assignment replaces without a version: its data pointer, shape,
    strides and dtype (another layout or format at the same address is another tensor to the kept operands)."""
    return (
        tuple(map(_VERSION_SHAPE_DTYPE, tensors)),
        tuple(map(_DATA_PTR, tensors)),
        tuple(map(_STRIDE, tensors)),
    )


def _inference_tensor_state(tensors: Tuple[torch.Tensor, ...]) -> tuple:
    """:func:`_tensor_state` for a view that holds inference tensors, which track no version: what the checks read of a
    tensor -- its data pointer, shape, strides and dtype."""
    return (
        tuple(map(_SHAPE_DTYPE, tensors)),
        tuple(map(_DATA_PTR, tensors)),
        tuple(map(_STRIDE, tensors)),
    )


_IMMUTABLE = (
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    enum.Enum,
    torch.dtype,
    torch.device,
)


def _immutable(value: Any) -> bool:
    """Whether a non-tensor item of a view cannot change in place: a scalar, a string, or a tuple / frozenset of such."""
    if isinstance(value, _IMMUTABLE):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(map(_immutable, value))
    return False


def _mutable_items(view: Any) -> tuple:
    """``(item, copy)`` of every non-tensor item of ``view`` that can change in place (a list of activation parameters):
    what was kept from the view is good only while each still equals the copy taken with it. The prepared views hold
    none."""
    return tuple(
        (v, copy.deepcopy(v))
        for v in view.values()
        if not isinstance(v, torch.Tensor) and not _immutable(v)
    )


def _unchanged(items: tuple) -> bool:
    try:
        return all(bool(v == snap) for v, snap in items)
    except Exception:  # noqa: BLE001 -- an item that cannot be compared is not known to be unchanged
        return False


def kept_weights(view: Any, key: Any) -> Tuple[Any, Any]:
    """``(w, ticket)``: the weights object kept for ``view`` under ``key`` (what the runner's checks depend on besides the
    view), or ``None`` when nothing is kept, the view changed since, one of its tensors was changed in place or one of
    its other items no longer equals what it was (a list changed in place) -- then with the ticket for
    :func:`keep_weights`: the view's token, its tensors and their state (and how it is taken) and its mutable items,
    taken before the view is read and checked. A plain mapping keeps nothing (no ticket), nor does a view with an item
    that cannot be copied: it is read and checked at every call."""
    if type(view) is not _WeightView:
        return None, None
    token, kept = view._token, view._kept
    if kept is not None and kept[0] is token and kept[1] == key:
        if kept[4](kept[3]) == kept[5] and (not kept[6] or _unchanged(kept[6])):
            return kept[2], None
    tensors = tuple(v for v in view.values() if isinstance(v, torch.Tensor))
    state = (
        _inference_tensor_state if any(map(_IS_INFERENCE, tensors)) else _tensor_state
    )
    try:
        mutable = _mutable_items(view)
    except Exception:  # noqa: BLE001 -- an item that cannot be copied cannot be compared later: nothing is kept
        return None, None
    return None, (token, tensors, state, state(tensors), mutable)


def _tensors_in(obj: Any) -> Iterator[torch.Tensor]:
    """The tensors of ``obj``: itself, or those of a (nested) tuple or list."""
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _tensors_in(item)


def _storages(tensors: Iterable[torch.Tensor]) -> frozenset:
    """The storages of ``tensors``, by address: two tensors alias one memory when they share one."""
    return frozenset(t.untyped_storage().data_ptr() for t in tensors)


#: In a kept weights object's operands: this set is built at every launch (one of its tensors is a copy).
_PER_LAUNCH: tuple = ("per launch",)


def keep_weights(view: Any, ticket: Any, key: Any, w: Any) -> None:
    """Keep ``w``, built and checked from ``view`` after ``ticket`` was taken, for the next :func:`kept_weights` under
    ``key``. A view that changed in between has another token and a tensor changed in between another state, so what is
    kept here is never handed out for either. Kept only when every tensor of ``w`` aliases a tensor of the view: a copy
    would not follow a write to the view's tensor that leaves its version and pointer as they were (a write under
    ``torch.inference_mode()``, through ``.data`` or through another alias of the memory)."""
    if ticket is not None:
        token, tensors, state, checked, mutable = ticket
        own = _storages(tensors)
        if not _storages(_tensors_in(list(vars(w).values()))) <= own:
            return
        # the runner's own object, never a caller's: what the launch derives from it may stay with it
        w.__dict__["_ops"] = {}
        w.__dict__["_own"] = own
        view._kept = (token, key, w, tensors, state, checked, mutable)


def launch_operands(w: Any, build: Callable[..., tuple], *args: Any) -> tuple:
    """``build(w, *args)``: what a fused launch derives from the weights alone (the kernel views of the weight tensors, the
    chain objects), built once per ``args`` for a weights object a view keeps (:func:`keep_weights`: read, checked and
    dropped with the view) and at every call for any other (a caller's object may change between calls). Only operands
    that alias the weights' memory stay: a set with a tensor that is a copy (the flattened bytes of a scale buffer that
    is not contiguous) is built at every launch, as for a caller's object, so it follows every write to the weights and a
    graph captured after an eager call records the copy."""
    kept = w.__dict__.get("_ops")
    if kept is None:
        return build(w, *args)
    ops = kept.get(args)
    if ops is None:
        ops = build(w, *args)
        aliases = _storages(_tensors_in(ops)) <= w.__dict__["_own"]
        kept[args] = ops if aliases else _PER_LAUNCH
    elif ops is _PER_LAUNCH:
        ops = build(w, *args)
    return ops


@dataclass
class MoEWeights:
    """The expert weights as the kernels consume them: ``w1i [E, 2I, H]`` interleaved (gated: the (gate, up) pair in one
    thread's fragment) or ``w1i [E, I, H]`` as given (``gated=False``: no gate / up pairing), ``w2 [E, H, I]``; the GEMM1
    chain ``act`` (a gated chain of ``spec.ACTS`` or an ungated one of ``spec.UNGATED_ACTS``) with its ``params``."""

    w1i: torch.Tensor
    w2: torch.Tensor
    gated: bool = True
    act: str = "silu"
    params: Tuple[Optional[float], ...] = ()

    @staticmethod
    def prepare(
        fc1: torch.Tensor,
        fc2: torch.Tensor,
        interleaved: bool = False,
        gated: bool = True,
        act: Optional[str] = None,
        params: Sequence[Optional[float]] = (),
    ) -> "MoEWeights":
        """``act`` defaults to the class's default chain of the gating (``silu`` gated, ``relu2`` ungated)."""
        act = act if act is not None else ("silu" if gated else "relu2")
        if act not in (S.ACTS if gated else S.UNGATED_ACTS):
            raise ValueError(f"no {'gated' if gated else 'ungated'} chain {act!r}")
        key: Tuple[Optional[float], ...] = S.params_key(params)
        if len(key) != len(S.ACT_PARAMS.get(act, ())):
            raise ValueError(
                f"chain {act!r} takes parameters {S.ACT_PARAMS.get(act, ())}, got {key!r}"
            )
        if (
            fc1.dtype != torch.bfloat16
            or fc2.dtype != torch.bfloat16
            or fc1.dim() != 3
            or fc2.dim() != 3
        ):
            raise TypeError(
                "the bf16 MoE classes take bf16 expert weights fc1 [E, N1, H], fc2 [E, H, I]"
            )
        E, N1, H = fc1.shape
        if not 1 <= E <= MAX_E:
            raise ValueError(
                f"the bf16 MoE classes take 1 to {MAX_E} experts (the plan's and the grouped GEMMs' tables), got {E}"
            )
        I = N1 // 2 if gated else N1
        if tuple(fc2.shape) != (E, H, I):
            raise ValueError(
                f"fc2 {tuple(fc2.shape)} does not match fc1 {tuple(fc1.shape)} (gated={gated})"
            )
        if H % 8 or I % 8:
            raise ValueError(
                "H and I must be multiples of 8 (16-byte-aligned bf16 operands)"
            )
        if not gated:
            return MoEWeights(fc1.contiguous(), fc2.contiguous(), False, act, key)
        return MoEWeights(
            fc1.contiguous() if interleaved else interleave_fc1(fc1),
            fc2.contiguous(),
            True,
            act,
            key,
        )

    @property
    def num_experts(self) -> int:
        return self.w1i.shape[0]

    @property
    def hidden_size(self) -> int:
        return self.w1i.shape[2]

    @property
    def intermediate_size(self) -> int:
        return self.w1i.shape[1] // 2 if self.gated else self.w1i.shape[1]

    @property
    def chain1(self) -> GroupedChain:
        """The GEMM1 epilogue chain of the class: the gated ``act`` on the (gate, up) pair or the ungated ``act`` on the
        single accumulator, with the parameters."""
        return GroupedChain(
            "glu" if self.gated else "act", self.act, "bf16", self.params
        )

    def view(self) -> Dict[str, object]:
        """The weight view a :class:`flashinfer.fused_moe.MoEWeightPack` stores for this backend."""
        return _WeightView(
            {
                "w1i": self.w1i,
                "w2": self.w2,
                "gated": self.gated,
                "act": self.act,
                "params": self.params,
            }
        )

    @staticmethod
    def from_view(view: Dict[str, object]) -> "MoEWeights":
        gated = bool(view.get("gated", True))
        return MoEWeights(
            view["w1i"],  # type: ignore[arg-type]
            view["w2"],  # type: ignore[arg-type]
            gated,
            str(view.get("act", "silu" if gated else "relu2")),
            tuple(view.get("params", ())),  # type: ignore[arg-type]
        )


def _check_weight_tensor(
    name: str,
    what: str,
    w: torch.Tensor,
    dtype: torch.dtype,
    kind: str,
    w_align: int,
    k_align: int,
    n_align: int,
    w_pack: int = 1,
) -> Tuple[int, int, int]:
    """The grouped entries' rules on one weight of a view, ``w [E, N, K / w_pack]`` (:func:`_check_grouped_operands`'s
    without the rows; returns ``(E, N, K)``): the class's stored ``dtype``, K-contiguous rows, the expert stride a multiple
    of ``w_align`` stored elements, K and N multiples of ``k_align`` / ``n_align``, 1 to ``MAX_E`` experts."""
    if w.dtype != dtype or w.dim() != 3:
        raise TypeError(
            f"{name}: the weight view's {what} must be a {kind} [E, N, K], got {tuple(w.shape)} of {w.dtype}"
        )
    E, N, Kw = w.shape
    K = Kw * w_pack
    if not 1 <= E <= MAX_E:
        raise ValueError(f"{name}: {E} experts; the group tables hold 1 to {MAX_E}")
    st = w.stride()
    if st[2] != 1 or st[1] != Kw or st[0] % w_align or K % k_align or N % n_align:
        raise ValueError(
            f"{name}: the weight view's {what} must be K-contiguous with 16-byte-aligned rows (K a multiple of {k_align}, "
            f"N of {n_align}, the expert stride of {w_align} stored elements), got {tuple(w.shape)} with strides {tuple(st)}"
        )
    return E, N, K


def _check_weight_pair(
    name: str, first: Tuple[int, int, int], second: Tuple[int, int, int], gated: bool
) -> None:
    """The two weights of a view as one FFN: GEMM1's ``(E, N1, H)`` in whole gate / up column pairs when gated, GEMM2's
    ``(E, H, I)`` on GEMM1's output width ``I`` (``N1 / 2`` gated, ``N1`` ungated)."""
    E, N1, H = first
    if gated and N1 % (2 * GROUP):
        raise ValueError(
            f"{name}: a gated weight view takes whole gate / up column pairs; N1 = {N1} is not a multiple of {2 * GROUP}"
        )
    if second != (E, H, N1 // 2 if gated else N1):
        raise ValueError(
            f"{name}: the weight view's second weight {second} does not match the first {first} "
            f"({'gated' if gated else 'ungated'}: [E, H, I] for [E, {'2 I' if gated else 'I'}, H])"
        )


def check_weights(w: MoEWeights, name: str = "fused_moe") -> None:
    """The weight view's tensors as the bodies read them: the grouped entries' rules on the weights (``prepare`` builds
    them so; ``from_view`` takes a view's tensors as given). Checked where a view enters a call -- the runner's pack, the
    public fused entry -- since the bodies run on validated operands."""
    first = _check_weight_tensor(name, "w1i", w.w1i, torch.bfloat16, "bf16", 8, 8, 8)
    second = _check_weight_tensor(name, "w2", w.w2, torch.bfloat16, "bf16", 8, 8, 8)
    _check_weight_pair(name, first, second, w.gated)


def _check_grouped_operands(
    name: str,
    a: torch.Tensor,
    w: torch.Tensor,
    counts: torch.Tensor,
    Tk: Optional[int],
    out: Optional[torch.Tensor],
    dtype: torch.dtype,
    align: int,
    kind: str,
    *,
    k_align: Optional[int] = None,
    n_align: Optional[int] = None,
    w_dtype: Optional[torch.dtype] = None,
    w_pack: int = 1,
    w_align: Optional[int] = None,
) -> Tuple[int, int, int, int, int]:
    """The grouped GEMM entries' shared operand rules (``(R, K, E, N, Tk)``): ``a [R, K]`` and ``w [E, N, K]`` of the
    class's operand ``dtype``, K-contiguous and 16-byte-aligned (``align`` elements; N and K multiples of it, or of the
    class's own ``k_align`` / ``n_align`` -- a block-scaled class takes K in whole scale blocks and N at its weight-row
    rule), one K, at most ``MAX_E`` experts, ``Tk`` in ``[0, R]`` (the rows of ``out`` by default, else of ``a``),
    ``counts`` a contiguous int32 ``[E]``. A class whose weight is stored in another format (the mixed classes' byte-packed
    e2m1 weight ``[E, N, K / 2]``) names it: ``w_dtype`` the stored dtype, ``w_pack`` the elements per stored element (2 for
    two 4-bit codes per byte), ``w_align`` the stored elements per 16-byte row (``align`` by default)."""
    k_align = align if k_align is None else k_align
    n_align = align if n_align is None else n_align
    w_dtype = dtype if w_dtype is None else w_dtype
    w_align = align if w_align is None else w_align
    if a.dtype != dtype or w.dtype != w_dtype or a.dim() != 2 or w.dim() != 3:
        raise TypeError(f"{name} takes {kind} a [Tk, K] and w [E, N, K]")
    R, K = a.shape
    E, N, Kw = w.shape
    K2 = Kw * w_pack
    if E > MAX_E:
        raise ValueError(f"{name}: {E} experts; the group tables hold at most {MAX_E}")
    if Tk is None:
        Tk = out.shape[0] if out is not None else R
    if not 0 <= Tk <= R:
        raise ValueError(f"{name}: Tk {Tk} must lie in [0, {R}] (the rows of a)")
    if (
        K != K2
        or a.stride(1) != 1
        or w.stride(2) != 1
        or w.stride(1) != Kw
        or a.stride(0) % align
        or w.stride(0) % w_align
        or K % k_align
        or N % n_align
    ):
        rule = (
            f"N and K multiples of {align}"
            if k_align == n_align == align
            else f"K a multiple of {k_align}, N of {n_align}"
        )
        if w_align != align or align != 16 // a.element_size():
            rule += f"; row strides multiples of {align} elements, the expert stride of {w_align} stored elements"
        raise ValueError(
            f"{name}: K-contiguous, 16-byte-aligned operands of one K ({rule}) "
            f"(a {tuple(a.shape)} strides {tuple(a.stride())}, w {tuple(w.shape)} strides {tuple(w.stride())})"
        )
    if (
        counts.dtype != torch.int32
        or tuple(counts.shape) != (E,)
        or not counts.is_contiguous()
    ):
        raise ValueError(f"{name}: counts must be a contiguous int32 [E]")
    return R, K, E, N, Tk


def _check_grouped_chain(name: str, N: int, chain: GroupedEpilogueBlock) -> int:
    """The chain's shape rules on ``w [E, N, K]``, as host errors before any record is consulted: a paired (gate / up) chain
    takes whole column pairs (N a multiple of ``2 x GROUP``), and the output width (N, or N / 2 for a paired chain) is a
    multiple of the output format's 16-byte row alignment. Returns the output width."""
    from .blocks.compile import OUT_ALIGN_OF
    from .blocks.epilogue import GROUP

    if chain.pair and N % (2 * GROUP):
        raise ValueError(
            f"{name}: the paired chain {chain.describe()} takes whole gate / up column pairs; "
            f"N = {N} is not a multiple of {2 * GROUP}"
        )
    n_out = N // 2 if chain.pair else N
    oal = OUT_ALIGN_OF[chain.out_fmt]
    if n_out % oal:
        raise ValueError(
            f"{name}: an output width of {n_out} {chain.out_fmt} columns is not a multiple of {oal} "
            f"(16-byte rows); N = {N}"
        )
    return n_out


def _grouped_out(
    name: str,
    out: Optional[torch.Tensor],
    Tk: int,
    n_out: int,
    out_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """The output buffer of a grouped GEMM entry: ``[Tk, n_out]`` of the chain's dtype, row-major and 16-byte-aligned
    (allocated when not given)."""
    if out is None:
        out = torch.empty(Tk, n_out, dtype=out_dtype, device=device)
    oal = 16 // out.element_size()
    if (
        tuple(out.shape) != (Tk, n_out)
        or out.dtype != out_dtype
        or out.stride(1) != 1
        or out.stride(0) % oal
        or out.data_ptr() % 16
    ):
        raise ValueError(
            f"{name}: out must be a 16-byte-aligned row-major [Tk, n_out] of the chain's dtype"
        )
    return out


def _load_kernels() -> Dict[str, Any]:
    from . import combine, permute, route, route_plan
    from .blocks import compile as bodies
    from .combine import warps_per_token
    from .permute import PLAN_BLOCK, THREADS, plan_threads, warps_per_row
    from .route_plan import ROUTE_PLAN_MAX_SLOTS
    from .schedule import default_configs, launch_tile_bound

    # the kernel getters are read through their modules at the call: a getter replaced on its module is the one called
    return dict(
        bodies=bodies,
        combine=combine,
        permute=permute,
        route=route,
        route_plan=route_plan,
        warps_per_token=warps_per_token,
        PLAN_BLOCK=PLAN_BLOCK,
        plan_threads=plan_threads,
        THREADS=THREADS,
        warps_per_row=warps_per_row,
        ROUTE_PLAN_MAX_SLOTS=ROUTE_PLAN_MAX_SLOTS,
        default_configs=default_configs,
        launch_tile_bound=launch_tile_bound,
    )


#: The fused flow's kernel modules, warp rules and the launch's tile bound, imported on first use (the package keeps its
#: imports light: the CuTe-DSL modules load when a kernel is first needed).
_k = LazyNames(_load_kernels)


class LaunchHandle(NamedTuple):
    """What a grouped launch needs besides its tensors: the compiled kernel, the device's co-resident cluster count for
    the record (the persistent grid is their minimum with the launch's tile bound, a function of the shape alone) and the
    record's raster-order argument (the grouped body's; the swapped bodies' constant is in their object)."""

    kernel: Any
    clusters: int
    raster: int


# the launch handles by (device index, record, what else selects the compiled object)
_HANDLES: Dict[tuple, LaunchHandle] = {}


def clear_kernel_cache() -> None:
    """Forget every cached launch handle of the MoE classes: the one supported way to drop them (tests; a device
    re-registration, which also forgets the rankings). A new table, not the old one emptied: a handle another thread
    is still building is stored in the table its lookup read and is never handed out after the clear."""
    global _HANDLES
    _HANDLES = {}


on_rank_cache_clear(clear_kernel_cache)


def launch_handle(
    device: torch.device,
    config: Knobs,
    key: tuple,
    build: Callable[..., Any],
    *args: Any,
) -> LaunchHandle:
    """The launch handle of ``config`` on ``device`` for ``key`` (what else selects the compiled object): the kernel from
    ``build(*args)`` with the device's co-resident cluster count for the record, kept per (device index, record, key) once
    the count is the device's answer: the record's own grid, or the count recorded for the device (a count returned while
    the occupancy query is still being retried is a fallback, even when another thread records the answer meanwhile: the
    handle is then built again on the next call, as ``persistent_clusters`` asks again)."""
    index = _device_key(device)
    k = (index, config, *key)
    handles = _HANDLES  # the table this call reads and stores in (a clear in between replaces it)
    h = handles.get(k)
    if h is None:
        from .blocks.compile import raster_arg

        kernel = build(
            *args
        )  # first: a record outside the space is refused by its compile
        clusters = persistent_clusters(device, config)
        h = LaunchHandle(kernel, clusters, raster_arg(config))
        if (
            config.grid_clusters
            or _CO_RESIDENT.get((index, config.cluster_m * config.cluster_n))
            == clusters
        ):
            handles[k] = h
    return h


def launch_grid(device: torch.device, config: Knobs, Tk: int, E: int, N: int) -> int:
    """The persistent grid of a grouped launch: the device's co-resident cluster capacity for the record's cluster size,
    clipped to the launch's tile bound (a placement: which CTA computes a tile, never the bits)."""
    return min(
        persistent_clusters(device, config), _k.launch_tile_bound(config, Tk, E, N)
    )


def _body_kernel(config: Knobs, chain: GroupedEpilogueBlock) -> Any:
    """The compiled body of a bf16-class record: the swapped body for a swapped record, the grouped body otherwise. A
    grouped record's raster order is a launch argument, so the object does not name it: an order outside the record
    space is refused here, where an empty call asks for the body too."""
    if config.swap_ab:
        return _k.bodies.get_compiled_swapped(config, chain)
    from .blocks.compile import raster_arg

    raster_arg(config)
    return _k.bodies.get_compiled_grouped(config, chain)


def _gather_kernel(config: Knobs, chain: GroupedEpilogueBlock) -> Any:
    return _k.bodies.get_compiled_swapped(config, chain, gather=True)


def _grouped_launch(
    a: torch.Tensor,
    w3: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    config: Knobs,
    chain: GroupedEpilogueBlock,
    Tk: int,
    E: int,
    N: int,
    grid: Optional[int] = None,
) -> None:
    """The body of ``config`` on prepared operands: ``a [R >= Tk, K]`` (the grouped body reads the output's rows, the
    swapped body's R is free), ``w3 (N, K, E)`` the weight's kernel view, ``out [Tk, Nout]``; the persistent grid is the
    handle's cluster count clipped to the launch's tile bound, or ``grid`` as given. The callers validated the operands."""
    if Tk == 0:
        return
    h = launch_handle(a.device, config, ("body", chain), _body_kernel, config, chain)
    if not config.swap_ab and Tk != a.shape[0]:
        a = a[:Tk]
    if grid is None:
        grid = min(h.clusters, _k.launch_tile_bound(config, Tk, E, N))
    if config.swap_ab:
        h.kernel(a.unsqueeze(-1), w3, out, counts, grid)
    else:
        h.kernel(a.unsqueeze(-1), w3, out, counts, grid, h.raster)


def _gather_launch(
    x: torch.Tensor,
    src: torch.Tensor,
    k_div: int,
    w3: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    config: Knobs,
    chain: GroupedEpilogueBlock,
    Tk: int,
    E: int,
    N: int,
    grid: Optional[int] = None,
) -> None:
    """The swapped body's gather form on prepared operands (:func:`grouped_gemm_gather`'s launch): the kernel reads the
    token rows of ``x [T, K]`` through ``src``. The callers validated the operands."""
    if Tk == 0:
        return
    h = launch_handle(
        x.device, config, ("gather", chain), _gather_kernel, config, chain
    )
    if grid is None:
        grid = min(h.clusters, _k.launch_tile_bound(config, Tk, E, N))
    h.kernel(x, src, int(k_div), w3, out, counts, grid)


def grouped_gemm(
    a: torch.Tensor,
    w: torch.Tensor,
    counts: torch.Tensor,
    config: Knobs,
    chain: Union[str, GroupedChain] = "plain",
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    Tk: Optional[int] = None,
    grid: Optional[int] = None,
) -> torch.Tensor:
    """``out[p] = chain(a[p] @ w[e(p)].T)`` for the expert segments ``counts`` (int32 ``[E]``, group order = expert order;
    rows ``[off_e, off_e + counts[e])`` of ``a`` belong to expert ``e``). ``a [R >= Tk, K]`` bf16 row-major, ``w [E, N, K]``
    bf16 row-major; ``chain`` ``plain`` -> ``[Tk, N]`` in ``out_dtype`` (bf16 / f16 / f32), ``swiglu`` -> ``[Tk, N / 2]`` bf16
    (``w`` interleaved as :func:`interleave_fc1`), ``relu2`` -> ``[Tk, N]`` bf16 (the ungated chain). The record selects the
    body: a dense record runs the grouped body, a swapped record (``config.swap_ab``: a 128- or 64-row weight tile x 8 / 16 /
    32 tokens, the weights on the MMA's M side, :mod:`.blocks.swap`) the swapped body on the same dense rows -- a
    placement, the same bits. ``Tk`` (default: the rows of ``out``, else of ``a``) is the expanded row count; ``a`` may carry more rows (the
    swapped body's last token box then stays inside the buffer instead of being zero-filled past it). The persistent grid is a
    launch argument: the device's co-resident cluster capacity for the record's cluster size, clipped to the launch's static
    tile bound (`schedule.launch_tile_bound`), or ``grid`` as given."""
    R, K, E, N, Tk = _check_grouped_operands(
        "grouped_gemm", a, w, counts, Tk, out, torch.bfloat16, 8, "bf16"
    )
    if isinstance(chain, str):
        if chain not in ("plain", "swiglu", "relu2"):
            raise ValueError(f"unknown chain {chain!r}")
        chain = GroupedChain.legacy(chain, _OUT[out_dtype])
    n_out = _check_grouped_chain("grouped_gemm", N, chain)
    # the chain's output format (the gated chains convert once, to bf16)
    out = _grouped_out(
        "grouped_gemm", out, Tk, n_out, _DTYPE_OF[chain.out_fmt], a.device
    )
    if Tk == 0:
        # an empty call still compiles the object (the public entry's contract); a call with rows gets it from the launch
        _body_kernel(config, chain)
    _grouped_launch(a, w.permute(1, 2, 0), out, counts, config, chain, Tk, E, N, grid)
    return out


def grouped_gemm_gather(
    x: torch.Tensor,
    src: torch.Tensor,
    k_div: int,
    w: torch.Tensor,
    counts: torch.Tensor,
    config: Knobs,
    chain: Union[str, GroupedChain] = "plain",
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    Tk: Optional[int] = None,
    grid: Optional[int] = None,
) -> torch.Tensor:
    """``out[p] = chain(x[src[p] // k_div] @ w[e(p)].T)`` for the expert segments ``counts``: :func:`grouped_gemm` on a
    swapped record with the rows gathered by the kernel (the TMA's gather4 mode) from the unpermuted ``x [T, K]`` bf16 -- no
    permuted activation tensor, no gather launch; ``src [>= Tk]`` int32 the plan's slot of every expanded row. The same bits
    as :func:`grouped_gemm` on the materialised permutation (the stage holds the same bytes, the fold is the same). The
    gather form belongs to the swapped records (a dense record raises)."""
    if (
        x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or x.dim() != 2
        or w.dim() != 3
    ):
        raise TypeError("grouped_gemm_gather takes bf16 x [T, K] and w [E, N, K]")
    if not config.swap_ab:
        raise ValueError(
            "grouped_gemm_gather: the gather form belongs to the swapped records"
        )
    T, K = x.shape
    E, N, K2 = w.shape
    if E > MAX_E:
        raise ValueError(
            f"grouped_gemm_gather: {E} experts; the group tables hold at most {MAX_E}"
        )
    src = src.reshape(-1)
    if Tk is None:
        Tk = out.shape[0] if out is not None else int(src.shape[0])
    if (
        K != K2
        or x.stride(1) != 1
        or w.stride(2) != 1
        or w.stride(1) != K
        or x.stride(0) % 8
        or w.stride(0) % 8
    ):
        raise ValueError(
            "grouped_gemm_gather: K-contiguous, 16-byte-aligned operands of one K "
            f"(x {tuple(x.shape)} strides {tuple(x.stride())}, w {tuple(w.shape)} strides {tuple(w.stride())})"
        )
    if (
        counts.dtype != torch.int32
        or tuple(counts.shape) != (E,)
        or not counts.is_contiguous()
    ):
        raise ValueError("grouped_gemm_gather: counts must be a contiguous int32 [E]")
    if (
        src.dtype != torch.int32
        or not src.is_contiguous()
        or src.shape[0] < Tk
        or k_div < 1
    ):
        raise ValueError(
            "grouped_gemm_gather: src must be a contiguous int32 [>= Tk] and k_div >= 1"
        )
    if isinstance(chain, str):
        if chain not in ("plain", "swiglu", "relu2"):
            raise ValueError(f"unknown chain {chain!r}")
        chain = GroupedChain.legacy(chain, _OUT[out_dtype])
    n_out = N // 2 if chain.pair else N
    out_dtype = _DTYPE_OF[chain.out_fmt]
    if out is None:
        out = torch.empty(Tk, n_out, dtype=out_dtype, device=x.device)
    if (
        tuple(out.shape) != (Tk, n_out)
        or out.dtype != out_dtype
        or out.stride(1) != 1
        or out.stride(0) % 8
    ):
        raise ValueError(
            "grouped_gemm_gather: out must be a 16-byte-aligned row-major [Tk, n_out] of the chain's dtype"
        )
    if Tk == 0:
        # an empty call still compiles the object; a call with rows gets it from the launch
        _gather_kernel(config, chain)
    _gather_launch(
        x, src, k_div, w.permute(1, 2, 0), out, counts, config, chain, Tk, E, N, grid
    )
    return out


def expert_bucket(E: int) -> int:
    return max(32, S.pow2ceil(E))


def _routing_args(
    name: str,
    logits: torch.Tensor,
    top_k: int,
    method: Union[S.RoutingMethod, str],
    bias: Optional[torch.Tensor],
    scaling_factor: Optional[Union[float, torch.Tensor]],
) -> Tuple[S.RoutingMethod, int, int, torch.Tensor, torch.Tensor]:
    """The routing entry points' shared validation and constants: ``(method, T, E, bias, scale)`` for :func:`route` and
    :func:`route_plan` (``name`` prefixes the errors). The bounds (``E <= MAX_E``: the route kernels' widest bucket is the
    plan's table size; ``1 <= top_k <= min(E, MAX_TOP_K)``), the group rule of a group-limited method
    (:func:`.spec.group_rule_error`: the groups a term of the DeepSeekV3 method alone, its shape rule), a bias exactly for the
    methods that select on ``sigmoid(l) + bias`` and a scaling factor exactly for the scaled methods; a method name resolves
    through :func:`.spec.method_named` (a grouped name as ``<method>_g<n>x<t>``); the absent bias and the unit scale are the
    cached constants (:func:`_const`), a Python scaling factor other than ``1`` a fill per call, a one-element tensor read as
    given."""
    method = S.method_named(method) if isinstance(method, str) else method
    if logits.dim() != 2 or logits.stride(1) != 1 or logits.dtype not in _IN:
        raise TypeError(f"{name}: logits must be a row-major f32 or bf16 [T, E]")
    T, E = logits.shape
    if E > MAX_E:
        raise ValueError(
            f"{name}: {E} experts; the routing kernels score at most {MAX_E} experts"
        )
    if not 1 <= top_k <= min(E, S.MAX_TOP_K):
        raise ValueError(f"{name}: top_k {top_k} must be in [1, min(E, {S.MAX_TOP_K})]")
    rule = S.group_rule_error(method, E, top_k)
    if rule is not None:
        raise ValueError(
            f"{name}: n_group {method.n_group}, topk_group {method.topk_group} over {E} experts for top_k "
            f"{top_k}: {rule}"
        )
    if (bias is not None) != method.bias:
        raise ValueError(
            f"{name}: a bias is given iff the method selects on sigmoid(l) + bias"
        )
    if (scaling_factor is not None) != method.scaled:
        raise ValueError(
            f"{name}: a scaling factor is given iff the method scales the weights"
        )
    dev = logits.device
    b = (
        bias.to(device=dev, dtype=torch.float32).contiguous()
        if bias is not None
        else _const(dev, E, 0.0)
    )
    if tuple(b.shape) != (E,):
        raise ValueError(f"{name}: bias must be [E] = [{E}]")
    if scaling_factor is None:
        s = _const(dev, 1, 1.0)
    elif isinstance(scaling_factor, torch.Tensor):
        s = scaling_factor.to(device=dev, dtype=torch.float32).reshape(1)
    else:
        s = _const(dev, 1, float(scaling_factor))
    return method, T, E, b, s


def route(
    logits: torch.Tensor,
    top_k: int,
    method: Union[S.RoutingMethod, str] = S.SOFTMAX_RENORM,
    bias: Optional[torch.Tensor] = None,
    scaling_factor: Optional[Union[float, torch.Tensor]] = None,
    experts: Optional[torch.Tensor] = None,
    weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(experts [T, k] int32, weights [T, k] f32)`` in slot (rank) order from ``logits [T, E]`` (f32 or bf16): the
    class's routing (:mod:`.spec`: the declared ``exp``, the strict selection order ``(score desc, index asc)`` on exact
    binary32 scores, the method's weight formula). A NaN logit is never selected and contributes nothing to the softmax
    normalisation (its term is ``+0``; the row maximum skips it); when fewer than ``top_k`` experts of a row have a
    non-NaN score, each remaining slot takes the lowest expert index the row has not taken, with a NaN weight (the row's
    output is NaN; every id stays in ``[0, E)``). A Python ``scaling_factor`` other than ``1`` costs a fill per call; a
    one-element tensor is read as given."""
    method, T, E, b, s = _routing_args(
        "route", logits, top_k, method, bias, scaling_factor
    )
    dev = logits.device
    if experts is None:
        experts = torch.empty(T, top_k, dtype=torch.int32, device=dev)
    if weights is None:
        weights = torch.empty(T, top_k, dtype=torch.float32, device=dev)
    if tuple(experts.shape) != (T, top_k) or tuple(weights.shape) != (T, top_k):
        raise ValueError("route: experts and weights must be [T, top_k]")
    if not experts.is_contiguous() or not weights.is_contiguous():
        raise ValueError("route: experts and weights must be contiguous")
    if T:
        _k.route.get_compiled_route(expert_bucket(E), top_k, method, _IN[logits.dtype])(
            logits, b, s, experts, weights, T, E
        )
    return experts, weights


def route_plan(
    logits: torch.Tensor,
    top_k: int,
    method: Union[S.RoutingMethod, str] = S.SOFTMAX_RENORM,
    bias: Optional[torch.Tensor] = None,
    scaling_factor: Optional[Union[float, torch.Tensor]] = None,
    align: int = 1,
    dual: bool = False,
    pad_align: int = 128,
    local: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, ...]:
    """``route`` and ``permute_plan`` in one launch for small token counts: ``(experts [T, k] int32, weights [T, k] f32,
    counts [E] int32, dest [T, k] int32, src [T k] int32)``, the same bits and integers as the two calls (the routing is the
    route kernel's per-token code, the plan the two-launch plan's ranking); ``T k <= route_plan.ROUTE_PLAN_MAX_SLOTS``.
    ``local = (offset, E_local)``: an expert-parallel shard -- the routing over the ``E`` global experts as given (global
    ids in ``experts``), the plan over the local experts ``[offset, offset + E_local)`` by their local ids (``counts
    [E_local]``), every other slot dropped (``dest -1``): the integers of ``permute_plan(experts - offset, E_local)``.
    ``align > 1``: the group offsets rounded up to ``align`` rows (the block-scaled classes' padded packing) and ``src`` of the
    padded bound's rows with ``-1`` in every padding slot, as the padded two-launch plan gives them. ``dual`` (with ``align = 1``):
    ``(..., dest_pad [T, k] int32, pos_pad [T k] int32)`` follow -- the positions with the groups padded to ``pad_align`` rows and
    the padded position of every dense row, ``permute_plan_dual``'s integers (the block-scaled classes' dense packing)."""
    method, T, E, b, s = _routing_args(
        "route_plan", logits, top_k, method, bias, scaling_factor
    )
    dev = logits.device
    if T * top_k > _k.ROUTE_PLAN_MAX_SLOTS:
        raise ValueError(
            f"route_plan: {T * top_k} expanded rows; the fused plan holds at most {_k.ROUTE_PLAN_MAX_SLOTS}"
        )
    if align < 1 or align & (align - 1):
        raise ValueError(f"route_plan: align {align} must be a power of two")
    if dual and (align > 1 or pad_align < 2):
        raise ValueError(
            "route_plan: the dual form takes align 1 and a padded alignment above 1"
        )
    e_off, E_plan = (0, E) if local is None else (int(local[0]), int(local[1]))
    if not (e_off >= 0 and E_plan >= 1 and e_off + E_plan <= E):
        raise ValueError(
            f"route_plan: local experts [{e_off}, {e_off + E_plan}) must lie in [0, {E})"
        )
    n = T * top_k
    check_padded_positions("route_plan", n, E_plan, pad_align if dual else align)
    n_src = n if align == 1 else -(-(n + (align - 1) * min(E_plan, n)) // align) * align
    experts = torch.empty(T, top_k, dtype=torch.int32, device=dev)
    weights = torch.empty(T, top_k, dtype=torch.float32, device=dev)
    counts = torch.empty(E_plan, dtype=torch.int32, device=dev)
    dest = torch.empty(n, dtype=torch.int32, device=dev)
    src = torch.empty(n_src, dtype=torch.int32, device=dev)
    dest_pad = torch.empty(n, dtype=torch.int32, device=dev) if dual else dest
    pos_pad = torch.empty(n, dtype=torch.int32, device=dev) if dual else dest
    if T:
        _k.route_plan.get_compiled_route_plan(
            expert_bucket(E), top_k, method, _IN[logits.dtype], align, dual, pad_align
        )(
            logits,
            b,
            s,
            experts,
            weights,
            counts,
            dest,
            src,
            dest_pad,
            pos_pad,
            T,
            E,
            E_plan,
            e_off,
        )
    else:
        counts.zero_()
    if dual:
        return (
            experts,
            weights,
            counts,
            dest.view(T, top_k),
            src,
            dest_pad.view(T, top_k),
            pos_pad,
        )
    return experts, weights, counts, dest.view(T, top_k), src


PLAN_MULTI_MIN_N = 16384  # from this many slots the plan runs as the two-launch block form (the same outputs)


def _check_fused_inputs(
    name: str,
    x: torch.Tensor,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    out: Optional[torch.Tensor],
    w_hidden: int,
    dtype: torch.dtype,
    align: int,
    kind: str,
) -> Tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The fused entries' shared input rules (``(T, H, k, experts, scales, out)``): ``x [T, H]`` of the class's operand
    ``dtype``, row-major and 16-byte-aligned (``align`` elements), its H the weights', ``token_selected_experts [T, k]`` int32
    with ``1 <= k <= MAX_TOP_K`` (a shard's k is the global routing's, so E does not bound it here), ``token_final_scales [T,
    k]`` fp32, ``out`` a row-major 16-byte-aligned bf16 ``[T, H]`` (allocated when not given)."""
    if x.dtype != dtype or x.dim() != 2 or x.stride(1) != 1 or x.stride(0) % align:
        raise TypeError(f"{name}: x must be a row-major, 16-byte-aligned {kind} [T, H]")
    T, H = x.shape
    if w_hidden != H:
        raise ValueError(f"{name}: x has H = {H}, the weights H = {w_hidden}")
    k = token_selected_experts.shape[1]
    if (
        tuple(token_selected_experts.shape) != (T, k)
        or token_selected_experts.dtype != torch.int32
    ):
        raise TypeError(f"{name}: token_selected_experts must be an int32 [T, k]")
    if not 1 <= k <= S.MAX_TOP_K:
        raise ValueError(
            f"{name}: {k} slots per token; the plan, gather and combine kernels fold at most {S.MAX_TOP_K}"
        )
    if (
        tuple(token_final_scales.shape) != (T, k)
        or token_final_scales.dtype != torch.float32
    ):
        raise TypeError(f"{name}: token_final_scales must be a float32 [T, k]")
    if out is None:
        out = torch.empty(T, H, dtype=torch.bfloat16, device=x.device)
    if (
        tuple(out.shape) != (T, H)
        or out.dtype != torch.bfloat16
        or out.stride(1) != 1
        or out.stride(0) % 8
        or out.data_ptr() % 16
    ):
        raise ValueError(
            f"{name}: out must be a row-major, 16-byte-aligned bf16 [T, H] (rows and base address: the combine's 16-byte stores)"
        )
    return (
        T,
        H,
        k,
        token_selected_experts.contiguous(),
        token_final_scales.contiguous(),
        out,
    )


def gather_rows(
    x: torch.Tensor, src: torch.Tensor, k: int, Tk: int, pad: int, fmt: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The permuted rows of the fused flow: ``(x_buf [Tk + pad, H], x_perm = x_buf[:Tk])`` of ``x``'s dtype, gathered by the
    shared gather kernel through the plan's slots (``fmt`` names the row format of the kernel: ``bf16`` / ``e4m3``). The pad
    rows past the live ones are a swapped record's token box; they are never stored."""
    T, H = x.shape
    x_buf = torch.empty(Tk + pad, H, dtype=x.dtype, device=x.device)
    x_perm = x_buf[:Tk]
    if Tk:
        al = 16 // x.element_size()
        _k.permute.get_compiled_gather(
            k, fmt, _k.warps_per_row(Tk, H // al, sm_count_of(x.device))
        )(x, src, x_perm, Tk, H)
    return x_buf, x_perm


def combine_rows(
    y: torch.Tensor,
    dest: torch.Tensor,
    scales: torch.Tensor,
    out: torch.Tensor,
    k: int,
    w_round: bool,
) -> None:
    """The slot-order combine of the fused flow: ``out[t] = cvt_bf16(fold_r add(acc, mul(f32(y[dest[t, r]]), w[t, r])))``
    through the shared combine kernel (``w_round``: the f32 weights enter as their bf16 rounding)."""
    T, H = out.shape
    if T:
        _k.combine.get_compiled_combine(
            k, "bf16", "bf16", _k.warps_per_token(T, H, sm_count_of(y.device)), w_round
        )(y, dest, scales, out, T, H)


def swapped_pads(config1: Knobs, config2: Knobs) -> Tuple[int, int]:
    """A swapped record reads a token box of its tile's rows at every group's row: the dense buffer it reads carries that
    many rows past the live ones, so the last tiles' boxes stay inside it (rows past the live ones are computed and never
    stored); 0 for a dense record."""
    return (
        config1.tile_n if config1.swap_ab else 0,
        config2.tile_n if config2.swap_ab else 0,
    )


_INT32_MAX = 2**31 - 1


def check_padded_positions(name: str, n: int, E: int, align: int) -> None:
    """The plan's padded positions are int32: the largest one (`padded_rows_bound` of ``n`` rows in up to ``E`` groups at
    ``align``) must fit, whatever alignment the caller names."""
    if align > 1 and padded_rows_bound(n, 1, E, align) > _INT32_MAX:
        raise ValueError(
            f"{name}: the padded positions of {n} rows in up to {E} groups at an alignment of {align} exceed int32 "
            f"(at most {_INT32_MAX})"
        )


def padded_rows_bound(T: int, k: int, E: int, align: int = 128) -> int:
    """An upper bound of the padded expanded row count ``sum_e roundup(counts[e], align)`` from the static sizes alone (no
    device read, so CUDA-graph safe): every active expert pads at most ``align - 1`` rows; ``align`` defaults to the
    block-scaled classes' 128-row scale-factor atom (the one bound every class takes)."""
    n = T * k
    if n == 0:
        return 0
    return -(-(n + (align - 1) * min(E, n)) // align) * align


def padded_rows_max(T: int, k: int, E: int, align: int = 128) -> int:
    """The largest padded expanded row count a routing of the ``T k`` slots over ``E`` experts gives (``sum_e
    roundup(counts[e], align)`` at its maximum: one row in every active expert but one, the rest in the last): the rows a
    caller's padded ``src`` must hold for the launches to stay inside it whatever the routing. At most one ``align``
    under :func:`padded_rows_bound`, the bound the op's own buffers take."""
    n = T * k
    active = min(E, n)
    return (active + (n - active) // align) * align


_PLAN = ("counts", "dest", "src")
_PLAN_DUAL = _PLAN + ("dest_pad", "pos_pad")
#: the plan's maps indexed by (token, slot): read as ``[T, k]`` (the others are flat)
_PLAN_SLOT_MAPS = ("dest", "dest_pad")


def check_plan(
    name: str,
    plan: Sequence[torch.Tensor],
    T: int,
    k: int,
    E: int,
    dual: bool = False,
    n_src: Optional[int] = None,
) -> tuple:
    """A caller's plan as host errors before a launch reads it: ``counts`` a contiguous int32 ``[E]``, every map a contiguous
    int32 covering the entries the launches read through it (``T k``; ``n_src`` for ``src`` where the form's row count is
    another). ``dual``: the dual form's five tensors. The entries are the caller's: a map's values are not read on the host.
    Returns the plan in the shapes the launches read: the slots' row maps (``dest``, ``dest_pad``) as ``[T, k]`` (the
    first ``T k`` entries of a longer map), the other maps flat -- a map given in the other shape is the same entries."""
    names = _PLAN_DUAL if dual else _PLAN
    if len(plan) != len(names):
        raise ValueError(
            f"{name}: the plan is ({', '.join(names)}), got {len(plan)} entries"
        )
    n = T * k
    shaped = []
    for label, t in zip(names, plan, strict=True):
        need = n_src if label == "src" and n_src is not None else n
        if (
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.int32
            or not t.is_contiguous()
            or (tuple(t.shape) != (E,) if label == "counts" else t.numel() < need)
        ):
            rule = f"[E] (E = {E})" if label == "counts" else f"of at least {need} entries"  # fmt: skip
            raise ValueError(
                f"{name}: the plan's {label} must be a contiguous int32 {rule} "
                f"(the plan of these {T} x {k} slots over these experts)"
            )
        if label in _PLAN_SLOT_MAPS:
            t = t.reshape(-1)[:n].reshape(
                T, k
            )  # the slots' entries: a longer map's spare entries are not read
        elif label != "counts":
            t = t.reshape(-1)
        shaped.append(t)
    return tuple(shaped)


def permute_plan(
    experts: torch.Tensor,
    E: int,
    *,
    align: int = 1,
    dual: bool = False,
    pad_align: int = 128,
) -> Tuple[torch.Tensor, ...]:
    """``(counts [E] int32, dest [T, k] int32, src [Tk] int32)``: the deterministic permutation of the expanded rows,
    grouped by expert in expert order and, inside a group, in token-slot order (a function of the routing alone). An id
    outside ``[0, E)`` is a dropped slot: ``counts`` excludes it, its ``dest`` is ``-1`` and ``src`` holds ``-1`` past
    the valid rows. ``align > 1``: the group offsets rounded up to ``align`` rows (the block-scaled classes' padded
    packing; ``src`` of ``padded_rows_bound`` rows with ``-1`` in every padding slot). ``dual`` (with ``align = 1``):
    ``(..., dest_pad [T, k] int32, pos_pad [Tk] int32)`` follow -- the positions with the groups padded to ``pad_align``
    rows and the padded position of every dense row (the block-scaled classes' dense packing: the rows dense, the scale
    factors at the padded positions). The same integers as ``route_plan``'s forms."""
    if not 1 <= E <= MAX_E:
        raise ValueError(
            f"permute_plan: E {E} must lie in [1, {MAX_E}] (the plan kernel's expert tables)"
        )
    if align < 1 or align & (align - 1):
        raise ValueError(f"permute_plan: align {align} must be a power of two")
    if dual and (align > 1 or pad_align < 2):
        raise ValueError(
            "permute_plan: the dual form takes align 1 and a padded alignment above 1"
        )
    T, k = experts.shape
    if not 1 <= k <= S.MAX_TOP_K:
        raise ValueError(
            f"permute_plan: {k} slots per token; the kernels fold at most {S.MAX_TOP_K}"
        )
    flat = experts.reshape(-1)
    if not flat.is_contiguous() or flat.dtype != torch.int32:
        raise TypeError("permute_plan: experts must be a contiguous int32 [T, k]")
    return _permute_plan_run(flat, T, k, E, align, dual, pad_align)


def _permute_plan_run(
    flat: torch.Tensor, T: int, k: int, E: int, align: int, dual: bool, pad_align: int
) -> Tuple[torch.Tensor, ...]:
    """:func:`permute_plan` on validated arguments (``flat`` the contiguous int32 ids, ``E`` and ``k`` within the kernels'
    bounds, the form's arguments admissible)."""
    n = T * k
    check_padded_positions("permute_plan", n, E, pad_align if dual else align)
    dev = flat.device
    dest = torch.empty(n, dtype=torch.int32, device=dev)
    if align > 1:
        src = torch.full(
            (padded_rows_bound(T, k, E, align),), -1, dtype=torch.int32, device=dev
        )
    else:
        src = torch.empty(n, dtype=torch.int32, device=dev)
    counts = torch.empty(E, dtype=torch.int32, device=dev)
    dest_pad = torch.empty(n, dtype=torch.int32, device=dev) if dual else dest
    pos_pad = torch.empty(n, dtype=torch.int32, device=dev) if dual else dest
    if n == 0:
        counts.zero_()
    elif n >= PLAN_MULTI_MIN_N:
        nb = (n + _k.PLAN_BLOCK - 1) // _k.PLAN_BLOCK
        hist_blk = torch.empty(nb * E, dtype=torch.int32, device=dev)
        _k.permute.get_compiled_plan_multi(align, dual, pad_align)(
            flat, counts, dest, src, dest_pad, pos_pad, hist_blk, n, E, nb
        )
    else:
        # the dual form's CTA width follows the slot count (`plan_threads`: a placement of the same tables)
        _k.permute.get_compiled_plan(
            align, dual, pad_align, _k.plan_threads(n) if dual else _k.THREADS
        )(flat, counts, dest, src, dest_pad, pos_pad, n, E)
    if dual:
        return counts, dest.view(T, k), src, dest_pad.view(T, k), pos_pad
    return counts, dest.view(T, k), src


# The gather form's token tiles: the swapped GEMM1 gathers the tokens' rows itself (no gather launch) when its token tile is
# at most this wide. The gather stage streams one swizzle atom of K at a time where the box form's stage streams two, and a
# wide token tile exposes that slower stream; the narrow tiles of the decode regime hide it behind the launch they save
# (declared empirical: the in-op A/B of the two forms per token tile).
GATHER_TOKEN_TILE_MAX = 16
#: GEMM2's chain of the bf16 classes (the ``plain`` legacy name at the bf16 output): one object, built once.
GEMM2_CHAIN_BF16 = GroupedChain.legacy("plain", "bf16")


def fused_moe(
    x: torch.Tensor,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    w: Union[MoEWeights, Tuple[torch.Tensor, torch.Tensor]],
    out: Optional[torch.Tensor] = None,
    config1: Optional[Knobs] = None,
    config2: Optional[Knobs] = None,
    return_intermediates: bool = False,
    plan: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    finalize: bool = True,
    gather: Optional[bool] = None,
    grid_clip: bool = True,
    w_round: bool = False,
):
    """The MoE FFN for pre-routed tokens: ``out[t] = sum_r w[t, r] * act(x_t W1[e]^T) W2[e]^T`` with the class's rounding
    (gated: ``act`` = SwiGLU on the gate / up pair; ungated: ReLU^2 on the single accumulator), the ``k`` slots folded in
    slot order in fp32 and converted once. An expert id outside ``[0, E)`` is a dropped slot: neither gathered nor
    computed, the term ``+0`` in its token's fold whatever its weight (a token whose slots are all dropped gives a zero
    row). ``config1`` / ``config2``: the grouped GEMMs' records (any record of the space gives the same bits; the
    dispatcher's pick by default). ``finalize=False`` skips the combine launch and leaves ``out`` as given: the per-slot
    rows ``y`` and the positions ``dest`` of ``return_intermediates`` are then the unfinalized form of the op (a placement:
    the rows are the class's own intermediates, a function of the token, its expert and the routing alone). ``gather``:
    whether GEMM1 gathers the tokens' rows itself (the swapped body's gather form: no gather launch, no permuted tensor;
    ``x_perm`` of the intermediates is then None) -- by default when GEMM1's record is a swapped one with a narrow token
    tile (`GATHER_TOKEN_TILE_MAX`), a placement with the same bits either way; ``True`` on a dense record raises. ``grid_clip``: the GEMMs' persistent grids clipped to
    the launch's tile bound (the default), or the device's capacity (a placement either way). ``w_round``: the f32 ``weights`` enter the fold as their bf16
    rounding, done by the combine kernel (the pre-routed packed-word convention: the bits of rounding them on the host first,
    without the host's passes over the slots)."""
    if not isinstance(w, MoEWeights):
        w = MoEWeights.prepare(*w)
    check_weights(w)
    T, H, k, experts, scales, out = _check_fused_inputs(
        "fused_moe",
        x,
        token_selected_experts,
        token_final_scales,
        out,
        w.hidden_size,
        torch.bfloat16,
        8,
        "bf16",
    )
    E, I = w.num_experts, w.intermediate_size
    if E > MAX_E:
        raise ValueError(
            f"fused_moe: {E} experts; the plan and the grouped GEMMs hold at most {MAX_E}"
        )
    if config1 is None or config2 is None:
        c1, c2 = _k.default_configs(T, k, H, I, E, *_part(x.device), gated=w.gated)
        config1, config2 = config1 or c1, config2 or c2
    if gather and not config1.swap_ab:
        raise ValueError("fused_moe: the gather form belongs to the swapped records")
    if plan is not None:
        plan = check_plan("fused_moe", plan, T, k, E)
    if T == 0:
        # an empty call still asks for the two bodies (the public entry's contract, as the grouped entries'): a record
        # outside the space is refused by its compile; nothing is launched
        gather1 = _gather_default(config1) if gather is None else gather
        (_gather_kernel if gather1 else _body_kernel)(config1, w.chain1)
        _body_kernel(config2, GEMM2_CHAIN_BF16)
    return _fused_moe_run(
        x, experts, scales, w, out, config1, config2, T, H, k, E, I,
        plan=plan, finalize=finalize, return_intermediates=return_intermediates,
        gather=gather, grid_clip=grid_clip, w_round=w_round,
    )  # fmt: skip


def _gather_default(config1: Knobs) -> bool:
    """GEMM1's default form: the gather form for a swapped record of a narrow token tile, the box form otherwise."""
    return bool(config1.swap_ab) and config1.tile_n <= GATHER_TOKEN_TILE_MAX


def _weight_operands(w: MoEWeights) -> tuple:
    """The bf16 fused launch's operands of the weights alone: the two weights' kernel views ``(N, K, E)`` and GEMM1's chain."""
    return w.w1i.permute(1, 2, 0), w.w2.permute(1, 2, 0), w.chain1


def _fused_moe_run(
    x: torch.Tensor,
    experts: torch.Tensor,
    scales: torch.Tensor,
    w: MoEWeights,
    out: torch.Tensor,
    config1: Knobs,
    config2: Knobs,
    T: int,
    H: int,
    k: int,
    E: int,
    I: int,
    *,
    plan: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    finalize: bool = True,
    return_intermediates: bool = False,
    gather: Optional[bool] = None,
    grid_clip: bool = True,
    w_round: bool = False,
):
    """:func:`fused_moe` on validated operands with the records chosen: the runner's launch (its pack proved every rule the
    public entry checks, so nothing is checked twice per call) and the public entry's body."""
    counts, dest, src = (
        plan if plan is not None else _permute_plan_run(experts.reshape(-1), T, k, E, 1, False, 128)
    )  # fmt: skip  # ``plan``: ``route_plan``'s outputs, the same integers
    Tk = T * k
    pad1, pad2 = swapped_pads(config1, config2)
    dev = x.device
    a_buf = torch.empty(Tk + pad2, I, dtype=torch.bfloat16, device=dev)
    g1 = None if grid_clip else persistent_clusters(dev, config1)
    g2 = None if grid_clip else persistent_clusters(dev, config2)
    if gather is None:
        gather = _gather_default(config1)
    a = a_buf[:Tk]
    n1 = w.w1i.shape[1]
    w1_3, w2_3, chain1 = launch_operands(w, _weight_operands)
    if gather:
        # the swapped GEMM1 gathers the tokens' rows itself through the plan's slots: no gather launch, no permuted tensor
        x_perm = None
        _gather_launch(
            x, src, k, w1_3, a, counts, config1, chain1, Tk, E, n1, g1
        )  # [Tk, I] bf16
    else:
        x_buf, x_perm = gather_rows(x, src, k, Tk, pad1, "bf16")
        _grouped_launch(
            x_buf, w1_3, a, counts, config1, chain1, Tk, E, n1, g1
        )  # [Tk, I] bf16
    y = torch.empty(Tk, H, dtype=torch.bfloat16, device=dev)
    _grouped_launch(
        a_buf, w2_3, y, counts, config2, GEMM2_CHAIN_BF16, Tk, E, H, g2
    )  # [Tk, H] bf16
    if finalize:
        combine_rows(y, dest, scales, out, k, w_round)
    if return_intermediates:
        return out, dict(
            counts=counts,
            dest=dest,
            src=src,
            x_perm=x_perm,
            a=a,
            y=y,
            config1=config1,
            config2=config2,
        )
    return out


def combine_unfinalized(
    gemm2_output: torch.Tensor,
    expert_weights: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The class's combine over the layer's unfinalized triple (``MoEFinalizeConfig(do_finalize=False)``: ``[gemm2_output,
    expert_weights, expanded_idx_to_permuted_idx]``): ``out[t] = cvt_bf16(fold_r add(acc, mul(f32(y[map[t, r]]), w[t, r])))``,
    the fold in slot order from ``+0``, a dropped slot (``map = -1``) the term ``+0`` whatever its weight -- the finalized
    layer's output bit for bit, through the combine kernel the finalized forward runs. ``gemm2_output [rows, H]`` bf16 (the
    rows in the class's permutation), ``expert_weights [T, k]`` fp32 or bf16 (a bf16 weight widens exactly: the fold is the
    same), ``expanded_idx_to_permuted_idx`` int32 of ``T k`` entries (flat or ``[T, k]``), each in ``[0, rows)`` or ``-1``
    (the triple as the layer returned it; the map is not validated on the host). The receiver of expert-parallel ranks'
    triples folds the ranks' rows the same way (one row buffer, one map, every token's ``k`` slots)."""
    from .combine import get_compiled_combine, warps_per_token

    y, w, dest = gemm2_output, expert_weights, expanded_idx_to_permuted_idx
    if y.dtype != torch.bfloat16 or y.dim() != 2 or y.stride(1) != 1 or y.stride(0) % 8:
        raise TypeError(
            "combine_unfinalized: gemm2_output must be a row-major, 16-byte-aligned bf16 [rows, H]"
        )
    if w.dim() != 2 or w.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(
            "combine_unfinalized: expert_weights must be an fp32 or bf16 [T, k]"
        )
    T, k = w.shape
    H = y.shape[1]
    if dest.dtype != torch.int32 or dest.numel() != T * k:
        raise TypeError(
            f"combine_unfinalized: expanded_idx_to_permuted_idx must be an int32 of {T} x {k} entries"
        )
    if not 1 <= k <= S.MAX_TOP_K:
        raise ValueError(
            f"combine_unfinalized: {k} slots per token; the combine kernel folds at most {S.MAX_TOP_K}"
        )
    if out is None:
        out = torch.empty(T, H, dtype=torch.bfloat16, device=y.device)
    if (
        tuple(out.shape) != (T, H)
        or out.dtype != torch.bfloat16
        or out.stride(1) != 1
        or out.stride(0) % 8
    ):
        raise ValueError(
            "combine_unfinalized: out must be a row-major, 16-byte-aligned bf16 [T, H]"
        )
    if T:
        get_compiled_combine(
            k, "bf16", "bf16", warps_per_token(T, H, sm_count_of(y.device)), False
        )(
            y,
            dest.reshape(T, k).contiguous(),
            w.to(torch.float32).contiguous(),
            out,
            T,
            H,
        )
    return out


def _part(device: torch.device) -> Tuple[int, str]:
    """``(sm_count, family)`` of the device for the dispatcher (the GEMM class's part detection)."""
    from ...gemm.batch_invariant.api import part_of

    return part_of(device)


def moe_ffn(
    x: torch.Tensor,
    router_logits: torch.Tensor,
    w: Union[MoEWeights, Tuple[torch.Tensor, torch.Tensor]],
    top_k: int,
    method: Union[S.RoutingMethod, str] = S.SOFTMAX_RENORM,
    bias: Optional[torch.Tensor] = None,
    scaling_factor: Optional[Union[float, torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
    config1: Optional[Knobs] = None,
    config2: Optional[Knobs] = None,
) -> torch.Tensor:
    """Routing + the FFN (the shape of call of the routing-fused MoE operators)."""
    experts, weights = route(router_logits, top_k, method, bias, scaling_factor)
    return fused_moe(x, experts, weights, w, out, config1, config2)
