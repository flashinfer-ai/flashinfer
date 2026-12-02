# Copyright (c) 2026 by FlashInfer team.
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

"""Specialized kernel ``mxfp4_w4a4_sm100``: routed MXFP4 x MXFP4 MoE on SM100 /
SM103 that owns its weight view.

Not a public API: ``MoELayer`` reaches it through its ``specialized`` backend
(:class:`flashinfer.fused_moe.SpecializedMoEConfig`).

It computes the routed MXFP4 x MXFP4 MoE: BF16 hidden states quantised to
MXFP4 in-kernel (E2M1 with one UE8M0 scale per 32 elements, the
``mxfp4_quantize`` rule), GEMM1 with the packed W13, SwiGLU, the intermediate
re-quantised to MXFP4 by the same rule, GEMM2 with the packed W2, the
routing-weighted fp32 sum and a BF16 output. Routing is precomputed (top-k ids
and weights) or DeepSeek-V3 from router logits (one group).

It owns its weight view: :meth:`Mxfp4W4a4Sm100Kernel.prepare_view` builds
the one layout every pipeline reads, so a layer holds a single copy of its
experts. ``SpecializedMoEConfig.prepare_weights`` decides once per layer
whether the kernel serves it; a layer whose weights it prepared runs every call
on it (there is no per-call fallback: the layer holds no other weight copy). A
layer it does not serve is prepared for another backend instead
(``BatchInvariantFp4Config`` serves MXFP4 x MXFP4 on SM100 / SM103 for the
full expert set).

Served envelope (``envelope.json``): SM100 / SM103 with the CuTe DSL; top-k 8;
128 to 384 experts, all local or an equal expert-parallel slice of at least
``1 / expert_parallel_max_split`` of them; hidden size 4096 to 7168 and
intermediate size 256 to 2048, both multiples of 256; the default ``SwiGLU()``;
BF16 output with ``do_finalize=True``; router logits only with single-group
DeepSeek-V3 routing. Every token count up to the layer's
``tune_max_num_tokens`` (``MoELayer`` rejects a larger call): the pipelines are
built for at most ``max_tokens`` (16384) tokens per launch, and a larger call
(a ceiling above ``max_tokens``) runs as full ``max_tokens`` slices followed by
the remainder, on the same workspaces (:func:`token_slices`).

Every call picks one of several CuTe DSL pipelines from its token count
(``dispatch.pipeline_for``). Every token count up to the layer's ceiling
(``tune_max_num_tokens``, capped at ``max_tokens``) is compiled, and every
pipeline is launched once on a dummy problem, by the first eager call (or by
``prepare_weights`` when it is given the layer's ``MoEConfig``), never inside a
CUDA-graph capture; the workspaces are shared by the layers of one geometry on
a device. Nothing here imports the CuTe DSL at module scope.
"""

from __future__ import annotations

import functools
import json
import sys
import threading
import time
from importlib import resources
from typing import Any, Dict, List, Mapping, Optional

import torch

from ......jit.core import logger
from .....api import QuantFormat, RoutingInputMode, SwiGLU
from ...kernel import SpecializedMoEKernel, is_capturing

NAME = "mxfp4_w4a4_sm100"
# Own views are registered under the specialized backend's key.
WEIGHT_VIEW = "specialized"
_ENVELOPE_FILE = "envelope.json"
_DISPATCH_MODULE = __name__.rsplit(".", 1)[0] + ".dispatch"

# Logged once per process at the first dispatch (grep-able).
DISPATCH_MARKER = f"flashinfer specialized kernel: MoELayer specialized/{NAME}"
# Prefix of the once-per-reason rejection lines (debug level).
FALLBACK_MARKER = (
    f"flashinfer specialized kernel declined (MoELayer specialized/{NAME})"
)

# Weight-view keys and the pipelines' names for the same tensors.
_WEIGHT_KEYS = ("w1_weight", "w1_weight_sf", "w2_weight", "w2_weight_sf")
_PIPELINE_KEYS = ("w13", "w13_sf", "w2", "w2_sf")

_lock = threading.Lock()
_marker_logged = [False]
_announced_reasons: set = set()

# Diagnostics (see :func:`stats`).
STATS: Dict[str, Any] = {
    "views_prepared": 0,
    "calls": 0,
    "dispatch_count": 0,
    "capture_dispatch_count": 0,
    "dispatched_num_tokens": {},
    "dispatch_by_pipeline": {},
    "sliced_calls": 0,
    "rejects": {},
    "precompile_seconds": {},
    "precompile_errors": [],
    "run_errors": [],
}


def _reject(reason: str, detail: str = "") -> bool:
    rejects = STATS["rejects"]
    rejects[reason] = rejects.get(reason, 0) + 1
    if reason not in _announced_reasons:
        _announced_reasons.add(reason)
        logger.debug(
            f"{FALLBACK_MARKER}: reason={reason}"
            + (f" ({detail})" if detail else "")
            + "; first occurrence in this process, later ones are counted in stats()"
        )
    return False


@functools.cache
def load_envelope() -> Dict[str, Any]:
    """The served envelope (package data)."""
    payload = json.loads(
        resources.files(__package__).joinpath(_ENVELOPE_FILE).read_text()
    )
    return {
        "compute_capabilities": tuple(
            tuple(int(v) for v in cc) for cc in payload["compute_capabilities"]
        ),
        "top_k": tuple(int(v) for v in payload["top_k"]),
        "num_experts": (
            int(payload["num_experts"]["min"]),
            int(payload["num_experts"]["max"]),
        ),
        "expert_parallel_max_split": int(payload["expert_parallel_max_split"]),
        "hidden_size": tuple(
            int(payload["hidden_size"][k]) for k in ("min", "max", "multiple_of")
        ),
        "intermediate_size": tuple(
            int(payload["intermediate_size"][k]) for k in ("min", "max", "multiple_of")
        ),
        "max_tokens": int(payload["max_tokens"]),
    }


@functools.cache
def cute_dsl_available() -> bool:
    from ......cute_dsl.availability import is_cute_dsl_available

    return is_cute_dsl_available()


def _size_rejection(name: str, value: int, bounds: tuple) -> Optional[str]:
    lo, hi, multiple = bounds
    if not (lo <= value <= hi and value % multiple == 0):
        return f"serves {name} {lo}..{hi} in multiples of {multiple}, got {value}"
    return None


def _arch_rejection(arch: int) -> Optional[str]:
    archs = {
        major * 10 + minor for major, minor in load_envelope()["compute_capabilities"]
    }
    if arch not in archs:
        return f"requires SM100 / SM103, got SM{arch}"
    return None


def config_rejection(config: Any, arch: int) -> Optional[str]:
    """Why ``config`` (a ``MoEConfig``) on compute capability ``arch`` is outside
    the served envelope, or ``None``. The quantization pair, output format,
    activation class, fused shared experts and per-token scales are checked
    earlier from the kernel's declarations. The hidden size is not part of a
    ``MoEConfig``; it is checked when the weights are prepared."""
    from ......tllm_enums import RoutingMethodType

    env = load_envelope()
    reason = _arch_rejection(arch)
    if reason is not None:
        return reason
    routing, experts, quant = config.routing, config.experts, config.quant
    if routing.top_k not in env["top_k"]:
        return f"serves top_k in {list(env['top_k'])}, got {routing.top_k}"
    lo, hi = env["num_experts"]
    if not lo <= routing.num_experts <= hi:
        return f"serves {lo}..{hi} experts, got {routing.num_experts}"
    local = (
        routing.num_experts
        if experts.local_num_experts is None
        else experts.local_num_experts
    )
    split = env["expert_parallel_max_split"]
    if (
        local <= 0
        or routing.num_experts % local
        or routing.num_experts // local > split
        or experts.local_expert_offset < 0
        or experts.local_expert_offset + local > routing.num_experts
    ):
        return (
            f"serves all experts or an equal slice of at least 1/{split} of them, got "
            f"local_num_experts={local}, local_expert_offset="
            f"{experts.local_expert_offset} of {routing.num_experts}"
        )
    reason = _size_rejection(
        "intermediate_size", experts.intermediate_size, env["intermediate_size"]
    )
    if reason is not None:
        return reason
    if routing.method == RoutingMethodType.DeepSeekV3 and (routing.n_group or 1) > 1:
        return "does not serve grouped DeepSeek-V3 routing (n_group > 1)"
    if config.activation != SwiGLU():
        return f"serves only the default SwiGLU(), got {config.activation!r}"
    if quant.swizzled_scale_factors is True:
        return "takes BF16 activations (no activation scale layout)"
    if not config.finalize.do_finalize:
        return "requires do_finalize=True"
    if not cute_dsl_available():
        return "requires the CuTe DSL (nvidia-cutlass-dsl)"
    return None


def view_rejection(
    *,
    quant: Any,
    activation: Any,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    arch: int,
    config: Any,
) -> Optional[str]:
    """Why this kernel does not prepare its weight view for these weights, or ``None``."""
    if quant.pair != (QuantFormat.MXFP4, QuantFormat.MXFP4):
        return f"serves only MXFP4 x MXFP4, got {quant!r}"
    if quant.output is not QuantFormat.BF16:
        return f"writes only BF16 output, got {quant.output.name}"
    if activation != SwiGLU():
        return f"serves only the default SwiGLU(), got {activation!r}"
    reason = _arch_rejection(arch)
    if reason is not None:
        return reason
    env = load_envelope()
    for name, value in (
        ("hidden_size", hidden_size),
        ("intermediate_size", intermediate_size),
    ):
        reason = _size_rejection(name, value, env[name])
        if reason is not None:
            return reason
    if config is not None:
        reason = config_rejection(config, arch)
        if reason is not None:
            return reason
        local = config.experts.local_num_experts or config.routing.num_experts
        if (
            config.experts.intermediate_size != intermediate_size
            or local != num_local_experts
        ):
            return (
                "the weights do not match the layer's MoEConfig "
                f"(intermediate_size {intermediate_size} vs "
                f"{config.experts.intermediate_size}, local experts "
                f"{num_local_experts} vs {local})"
            )
    elif not cute_dsl_available():
        return "requires the CuTe DSL (nvidia-cutlass-dsl)"
    return None


def _quantize_mxfp4(w: torch.Tensor) -> tuple:
    """``[E, R, C]`` BF16 -> packed E2M1 ``uint8 [E, R, C/2]`` and linear UE8M0
    ``uint8 [E, R, C/32]`` (the ``mxfp4_quantize`` rule, linear scales)."""
    from ......quantization.fp4_quantization import fp4_quantize

    num_experts, rows, cols = w.shape
    q, sf = fp4_quantize(
        w.reshape(num_experts * rows, cols),
        global_scale=torch.ones(1, dtype=torch.float32, device=w.device),
        sf_vec_size=32,
        sf_use_ue8m0=True,
        is_sf_swizzled_layout=False,
    )
    return (
        q.view(torch.uint8).reshape(num_experts, rows, cols // 2),
        sf.view(torch.uint8).reshape(num_experts, rows, cols // 32),
    )


def prepare_view(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
    config: Any,
) -> Dict[str, Any]:
    """The kernel's weight view from canonical BF16 weights (``w1`` ``[E, 2I, H]``
    rows ``[up; gate]``, ``w2`` ``[E, H, I]``): MXFP4 weights in the one layout
    every pipeline reads. With the layer's ``config``, the pipelines of its
    geometry are also compiled and warmed up here."""
    from .dispatch import prepare_weights

    expected = (
        (num_local_experts, 2 * intermediate_size, hidden_size),
        (num_local_experts, hidden_size, intermediate_size),
    )
    for w, shape in zip((w1_bf16, w2_bf16), expected, strict=True):
        if tuple(w.shape) != shape:
            raise ValueError(
                f"MoELayer specialized/{NAME}: expected weights of shape {shape}, "
                f"got {tuple(w.shape)}"
            )
    with torch.no_grad():
        w1_q, w1_sf = _quantize_mxfp4(w1_bf16.to(device=device, dtype=torch.bfloat16))
        w2_q, w2_sf = _quantize_mxfp4(w2_bf16.to(device=device, dtype=torch.bfloat16))
        prepared = prepare_weights(w1_q, w1_sf, w2_q, w2_sf, intermediate_size)
        del w1_q, w1_sf, w2_q, w2_sf
    view: Dict[str, Any] = {
        key: prepared[name]
        for key, name in zip(_WEIGHT_KEYS, _PIPELINE_KEYS, strict=True)
    }
    view["hidden_size"] = hidden_size
    view["intermediate_size"] = intermediate_size
    view["num_local_experts"] = num_local_experts
    STATS["views_prepared"] += 1
    if config is not None:
        _group(device, config, view).prepare(prepared)
    return view


def _geometry(config: Any, view: Mapping[str, Any]):
    from .dispatch import Geometry

    routing = config.routing
    return Geometry(
        num_experts=int(routing.num_experts),
        top_k=int(routing.top_k),
        hidden_size=int(view["hidden_size"]),
        intermediate_size=int(view["intermediate_size"]),
        num_local_experts=int(view["num_local_experts"]),
    )


def launch_ceiling(config: Any) -> int:
    """Token ceiling of the layer's compiled pipelines: its
    ``tune_max_num_tokens``, capped at the envelope's ``max_tokens``. Larger calls
    run in slices (:func:`token_slices`)."""
    return max(
        1,
        min(int(config.execution.tune_max_num_tokens), load_envelope()["max_tokens"]),
    )


def token_slices(num_tokens: int, ceiling: int) -> List[tuple]:
    """``[start, end)`` row ranges of a ``num_tokens`` call on pipelines built for
    at most ``ceiling`` tokens: the call itself when it fits, else full slices of
    ``ceiling`` tokens and the remainder last (a call's time grows less than
    linearly with its token count, so full slices beat equal ones). Host
    arithmetic on Python ints only: under CUDA-graph capture the slices are
    views of the call's tensors, launched in order on the same stream and
    workspaces."""
    return [
        (start, min(start + ceiling, num_tokens))
        for start in range(0, num_tokens, ceiling)
    ]


def _group(device: torch.device, config: Any, view: Mapping[str, Any]):
    from .dispatch import group_for

    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    return group_for(
        device,
        _geometry(config, view),
        launch_ceiling(config),
        int(num_sms),
    )


def _dense(t: Any, shape: tuple, *dtypes: torch.dtype) -> bool:
    """A tensor of this shape and one of these dtypes (``pack_inputs`` makes it
    contiguous and converts the dtype the pipelines read)."""
    return isinstance(t, torch.Tensor) and t.dtype in dtypes and tuple(t.shape) == shape


# The pipelines read their inputs with 16-byte vector loads and TMA.
_INPUT_ALIGNMENT = 16


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """``t`` contiguous and starting on a 16-byte boundary: a copy only for a
    tensor that is not (e.g. a view at an odd element offset); an aligned dense
    tensor is passed as is."""
    t = t.contiguous()
    if t.data_ptr() % _INPUT_ALIGNMENT:
        t = t.clone(memory_format=torch.contiguous_format)
    return t


def _contract_rejection(
    act: Any, view: Mapping[str, Any], config: Any, device: torch.device
) -> Optional[str]:
    """Reject reason of the per-call tensor contract, or ``None``."""
    from ......tllm_enums import RoutingMethodType

    if view.get("kernel") != NAME or any(
        not isinstance(view.get(k), torch.Tensor) for k in _WEIGHT_KEYS
    ):
        return "weight_view"
    hidden = act.hidden_states_q
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2:
        return "input_layout"
    num_tokens = int(hidden.shape[0])
    hidden_size = int(view["hidden_size"])
    if (
        not _dense(hidden, (num_tokens, hidden_size), torch.bfloat16)
        or act.hidden_states_scale is not None
        or act.per_token_scale is not None
    ):
        return "input_layout"
    routing = config.routing
    mode = act.routing_input_mode
    if mode == RoutingInputMode.FromLogits:
        if routing.method != RoutingMethodType.DeepSeekV3:
            return "routing_method"
        logits = act.routing_logits
        if not (
            isinstance(logits, torch.Tensor)
            and logits.dtype in (torch.float32, torch.bfloat16)
            and tuple(logits.shape) == (num_tokens, routing.num_experts)
        ):
            return "routing_layout"
        bias = act.routing_bias
        if bias is not None and not (
            isinstance(bias, torch.Tensor)
            and bias.dtype in (torch.float32, torch.bfloat16)
            and tuple(bias.shape) == (routing.num_experts,)
        ):
            return "routing_layout"
    elif mode == RoutingInputMode.PackedPrecomputed:
        if not (
            _dense(act.topk_ids, (num_tokens, routing.top_k), torch.int32)
            and _dense(
                act.topk_weights,
                (num_tokens, routing.top_k),
                torch.float32,
                torch.bfloat16,
            )
        ):
            return "routing_layout"
    else:
        return "routing_input_mode"
    # Every tensor the call's mode consumes is on the layer's device
    # (MoEActivationPack checks this when it is built; a pack changed later, or
    # a direct call of the kernel, is checked here).
    tensors = [hidden, *(view[k] for k in _WEIGHT_KEYS)]
    if mode == RoutingInputMode.FromLogits:
        tensors.append(act.routing_logits)
        if act.routing_bias is not None:
            tensors.append(act.routing_bias)
    else:
        tensors += [act.topk_ids, act.topk_weights]
    if device.type != "cuda" or any(t.device != device for t in tensors):
        return "device"
    return None


def stats() -> Dict[str, Any]:
    """Dispatch / build diagnostics of the kernel.

    Side-effect free and cheap: never imports the CuTe DSL or the kernel
    programs, never builds, never touches CUDA, never reads package data.

    ``views_prepared``: weight views built in this process; ``calls``: per-call
    admission checks; ``dispatch_count`` / ``capture_dispatch_count``: launches
    (eager + capture / capture only), ``dispatch_by_pipeline`` the same by
    pipeline; ``sliced_calls``: calls above ``launch_max_tokens`` run in
    slices; ``rejects``: declined calls by reason; ``groups``: per (device,
    geometry, token ceiling) the buckets, compiled programs, workspace bytes and
    build state; ``compiled_variants``: programs compiled in this process.
    """
    dispatch = sys.modules.get(_DISPATCH_MODULE)
    groups: List[Dict[str, Any]] = []
    compiled = 0
    envelope = None
    cache_info = getattr(load_envelope, "cache_info", None)
    if cache_info is not None and cache_info().currsize:
        envelope = load_envelope()  # cached: no file read
    if dispatch is not None:
        try:
            compiled = dispatch.compiled_program_count()
            for g in dispatch.groups():
                groups.append(
                    {
                        "device": g.device.index,
                        "geometry": g.geometry._asdict(),
                        "max_tokens": g.max_tokens,
                        "state": g.state,
                        "buckets": len(g.buckets),
                        "programs": len(g.programs),
                        "pipelines": sorted({b.pipeline for b in g.buckets}),
                        "workspace_bytes": g.workspace_bytes(),
                        "seconds": {k: round(v, 3) for k, v in g.seconds.items()},
                        "error": g.error,
                    }
                )
        except Exception:
            pass
    return {
        "views_prepared": STATS["views_prepared"],
        "calls": STATS["calls"],
        "dispatch_count": STATS["dispatch_count"],
        "capture_dispatch_count": STATS["capture_dispatch_count"],
        "dispatched_num_tokens": dict(
            sorted(dict(STATS["dispatched_num_tokens"]).items())
        ),
        "dispatch_by_pipeline": dict(STATS["dispatch_by_pipeline"]),
        "rejects": dict(STATS["rejects"]),
        "kernel_module_loaded": dispatch is not None,
        "compiled_variants": compiled,
        "compile_cache_key": "(pipeline, compile key) per token bucket; geometry, SM count",
        "precompiled": sorted({g["device"] for g in groups if g["state"] == "ready"}),
        "failed_devices": sorted(
            {g["device"] for g in groups if g["state"] == "failed"}
        ),
        # A kernel that owns its view serves every token count (``max`` None);
        # a call above the per-launch ceiling runs in slices.
        "allowlist": None
        if envelope is None
        else {"min": 1, "max": None, "exclude": []},
        "launch_max_tokens": None if envelope is None else envelope["max_tokens"],
        "sliced_calls": STATS["sliced_calls"],
        "groups": groups,
        "precompile_seconds": dict(STATS["precompile_seconds"]),
        "precompile_errors": list(STATS["precompile_errors"]),
        "run_errors": list(STATS["run_errors"]),
    }


def _reset_for_tests() -> None:
    """Forget per-process counters -- tests only. Groups (compiled programs,
    workspaces) stay cached."""
    _marker_logged[0] = False
    _announced_reasons.clear()
    STATS["views_prepared"] = 0
    STATS["calls"] = 0
    STATS["dispatch_count"] = 0
    STATS["capture_dispatch_count"] = 0
    STATS["dispatched_num_tokens"] = {}
    STATS["dispatch_by_pipeline"] = {}
    STATS["sliced_calls"] = 0
    STATS["rejects"] = {}
    STATS["precompile_seconds"] = {}
    STATS["precompile_errors"] = []
    STATS["run_errors"] = []


class Mxfp4W4a4Sm100Kernel(SpecializedMoEKernel):
    """Routed MXFP4 x MXFP4 MoE on SM100 / SM103 with its own weight view.

    Serves the envelope of ``envelope.json`` (see the module docstring) for
    every token count up to the layer's ``tune_max_num_tokens`` (above
    ``max_tokens`` in slices); calls take BF16
    hidden states (``MoEActivationPack.hidden_states_q`` ``bfloat16 [M, H]``, no
    scale) and either precomputed top-k ids + FP32 weights or, with
    single-group DeepSeek-V3 routing, router logits (FP32 or BF16) and an
    optional bias.
    """

    name = NAME
    weight_view = WEIGHT_VIEW
    owns_weight_view = True
    quant_variants = ((QuantFormat.MXFP4, QuantFormat.MXFP4),)
    routing_modes = (RoutingInputMode.PackedPrecomputed, RoutingInputMode.FromLogits)
    activation_classes = (SwiGLU,)
    compute_capabilities = (100, 103)
    supports_expert_parallelism = True

    def __init__(self, config: Any, device: torch.device) -> None:
        super().__init__(config, device)
        self._groups: Dict[int, Any] = {}

    @classmethod
    def config_rejection(
        cls, config: Any, arch: int, device: torch.device
    ) -> Optional[str]:
        return config_rejection(config, arch)

    @classmethod
    def view_rejection(cls, **kwargs: Any) -> Optional[str]:
        return view_rejection(**kwargs)

    @classmethod
    def prepare_view(
        cls,
        w1_bf16: torch.Tensor,
        w2_bf16: torch.Tensor,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return prepare_view(w1_bf16, w2_bf16, **kwargs)

    def accepts(self, act: Any, view: Mapping[str, Any]) -> bool:
        """Whether this call runs here: the view is this kernel's and the call
        keeps the tensor contract. The first eager call builds the layer's
        pipelines (every token count); under capture a call is admitted without
        building, and ``forward`` raises if nothing was built. Never raises."""
        STATS["calls"] += 1
        try:
            reason = _contract_rejection(act, view, self.config, self.device)
            if reason is not None:
                return _reject(reason)
            if not is_capturing(self.device) and not self._ready(
                int(view["hidden_size"])
            ):
                try:
                    self._build(*(view[k] for k in _WEIGHT_KEYS))
                except Exception as exc:
                    return _reject("precompile_failed", f"{str(exc)[:500]}")
            return True
        except Exception as exc:  # a guard failure must never break the layer
            return _reject("guard_error", f"{type(exc).__name__}: {str(exc)[:500]}")

    def _ready(self, hidden_size: int) -> bool:
        group = self._groups.get(hidden_size)
        return group is not None and group.state == "ready"

    def pack_inputs(self, act: Any, view: Mapping[str, Any]) -> List[Any]:
        reason = _contract_rejection(act, view, self.config, self.device)
        if reason is not None:
            raise ValueError(
                f"MoELayer specialized/{NAME}: call outside the served tensor "
                f"contract ({reason})"
            )
        # The pipelines read dense, 16-byte aligned BF16 hidden states, FP32 logits
        # / bias / weights and int32 ids; anything else in the contract is
        # converted (or copied to an aligned buffer) here.
        hidden = _aligned(act.hidden_states_q)
        logits = bias = ids = weights = None
        if act.routing_input_mode == RoutingInputMode.FromLogits:
            logits = _aligned(act.routing_logits.float())
            if act.routing_bias is not None:
                bias = _aligned(act.routing_bias.float())
        else:
            ids = _aligned(act.topk_ids)
            weights = _aligned(act.topk_weights.float())
        output = torch.empty(
            (hidden.shape[0], hidden.shape[1]),
            dtype=torch.bfloat16,
            device=hidden.device,
        )
        return [
            hidden,
            logits,
            bias,
            ids,
            weights,
            *(view[k] for k in _WEIGHT_KEYS),
            output,
        ]

    def forward(self, inputs: List[Any]) -> torch.Tensor:
        """Run one packed call ``[hidden_states, routing_logits, routing_bias,
        topk_ids, topk_weights, w13, w13_sf, w2, w2_sf, output]`` (the routing
        inputs its mode does not consume are ``None``) into ``output``.

        A call above the group's token ceiling (``max_tokens`` of the envelope,
        or the layer's smaller ``tune_max_num_tokens``) runs as consecutive row
        slices of at most that many tokens (:func:`token_slices`): views of the
        call's tensors, launched in order on the same stream and workspaces, so
        it allocates nothing and records into a CUDA graph like any call."""
        from .dispatch import ROUTING_FROM_LOGITS, ROUTING_PRECOMPUTED

        hidden, logits, bias, ids, weights, w13, w13_sf, w2, w2_sf, output = inputs
        num_tokens = int(hidden.shape[0])
        if num_tokens == 0:
            return output
        capturing = is_capturing(self.device)
        group = self._groups.get(int(hidden.shape[1]))
        if group is None or group.state != "ready":
            if capturing:
                raise RuntimeError(
                    f"MoELayer specialized/{NAME}: the pipelines of this layer are "
                    "not built; run one eager call of the layer before CUDA-graph "
                    "capture (it compiles every token count up to "
                    "tune_max_num_tokens)."
                )
            group = self._build(w13, w13_sf, w2, w2_sf)
        routing = self.config.routing
        expert_weights = {"w13": w13, "w13_sf": w13_sf, "w2": w2, "w2_sf": w2_sf}
        kwargs = dict(
            local_expert_offset=int(self.config.experts.local_expert_offset),
            n_group=int(routing.n_group or 1),
            topk_group=int(routing.topk_group or 1),
            routed_scaling_factor=float(
                1.0
                if routing.routed_scaling_factor is None
                else routing.routed_scaling_factor
            ),
            routing_mode=ROUTING_FROM_LOGITS
            if logits is not None
            else ROUTING_PRECOMPUTED,
        )
        slices = token_slices(num_tokens, group.max_tokens)
        pipelines: List[str] = []
        try:
            for start, end in slices:
                rows = slice(start, end)
                pipelines.append(
                    group.launch(
                        hidden[rows],
                        None if logits is None else logits[rows],
                        bias,
                        None if ids is None else ids[rows],
                        None if weights is None else weights[rows],
                        expert_weights,
                        output[rows],
                        **kwargs,
                    )
                )
        except Exception as exc:
            STATS["run_errors"].append(
                {
                    "num_tokens": num_tokens,
                    "capturing": capturing,
                    "error": f"{type(exc).__name__}: {exc}"[:2000],
                }
            )
            raise
        STATS["dispatch_count"] += 1
        if capturing:
            STATS["capture_dispatch_count"] += 1
        if len(slices) > 1:
            STATS["sliced_calls"] += 1
        by_pipeline = STATS["dispatch_by_pipeline"]
        for pipeline in pipelines:  # one launch per slice
            by_pipeline[pipeline] = by_pipeline.get(pipeline, 0) + 1
        seen = STATS["dispatched_num_tokens"]
        seen[num_tokens] = seen.get(num_tokens, 0) + 1
        if not _marker_logged[0]:
            _marker_logged[0] = True
            logger.info(
                f"{DISPATCH_MARKER}: first dispatch num_tokens={num_tokens} "
                f"pipeline={','.join(pipelines)} cuda_graph_capture={capturing}"
            )
        return output

    def _build(
        self,
        w13: torch.Tensor,
        w13_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
    ) -> Any:
        """Compile and warm up every token count of this layer's ceiling on its
        device (eager; shared with the other layers of the geometry)."""
        weights = {"w13": w13, "w13_sf": w13_sf, "w2": w2, "w2_sf": w2_sf}
        shape = {
            "hidden_size": int(w2.shape[1]),
            "intermediate_size": int(w2.shape[2]) * 2,
            "num_local_experts": int(w2.shape[0]),
        }
        group = _group(self.device, self.config, shape)
        if group.state != "ready":
            key = f"cuda:{self.device.index}"
            start = time.perf_counter()
            # A group that already failed re-raises its recorded error without
            # building: that build is in precompile_errors once, and the calls
            # it declines are counted under rejects["precompile_failed"].
            failed_before = group.state == "failed"
            try:
                group.prepare(weights)
            except Exception as exc:
                if not failed_before:
                    STATS["precompile_errors"].append(
                        {
                            "device": self.device.index,
                            "error": f"{type(exc).__name__}: {exc}"[:2000],
                        }
                    )
                raise RuntimeError(
                    f"MoELayer specialized/{NAME}: the pipelines failed to build on "
                    f"{self.device} ({type(exc).__name__}: {str(exc)[:1000]})"
                ) from exc
            STATS["precompile_seconds"][key] = round(time.perf_counter() - start, 3)
            logger.info(
                f"MoELayer specialized/{NAME}: built {len(group.programs)} programs for "
                f"{len(group.buckets)} token buckets (1..{group.max_tokens}) on "
                f"{self.device}, workspace {group.workspace_bytes() / 2**20:.0f} MiB, "
                f"{time.perf_counter() - start:.1f} s"
            )
        with _lock:
            self._groups[shape["hidden_size"]] = group
        return group

    @classmethod
    def stats(cls) -> Dict[str, Any]:
        return stats()
