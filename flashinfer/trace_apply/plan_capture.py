# Copyright (c) 2025 by FlashInfer team.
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

"""Plan/run state recovery for stateful Wrapper-class APIs.

Wrapper classes (``BatchDecodeWithPagedKVCacheWrapper`` et al.) split a call
across ``plan()`` and ``run()``: ``run()`` gets the query + paged KV cache,
while the indexing tensors (``kv_indptr``/``kv_indices``/…) and ``sm_scale`` are
passed to ``plan()`` and stored on the instance. A solution is written against
the *Definition's inputs*, so to extract axes and invoke the solution we recover
the plan-time tensors and merge them into the run() namespace.

Two recovery sources, in priority order:
1. **Instance attributes** (``self_attrs``) — robust to fast-path planners that
   bypass the public ``plan()`` (e.g. SGLang's ``fast_decode_plan``).
2. **Stashed plan() kwargs** — when the public ``plan()`` was wrapped and ran.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

import torch

from flashinfer.trace.template import Scalar


@dataclass(slots=True, frozen=True)
class StatefulAdapter:
    plan_attr: str  # name of the plan method on the same class
    # template_input_json_key -> plan() parameter name
    plan_inputs: dict[str, str] = field(default_factory=dict)
    # template_input_json_key -> wrapper-instance attribute name (preferred path)
    self_attrs: dict[str, str] = field(default_factory=dict)
    # template_input_json_key -> wrapper-instance attribute holding the device
    # copy plan() makes of that input. Read only for a solution in a GPU kernel
    # language, in place of a host tensor passed to plan()
    # (``device_plan_inputs``).
    device_attrs: dict[str, str] = field(default_factory=dict)


# Keyed by fi_api (module.qualname of the wrapper's run method).
STATEFUL_ADAPTERS: dict[str, StatefulAdapter] = {
    "flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper.run": StatefulAdapter(
        plan_attr="plan",
        plan_inputs={
            "kv_indptr": "indptr",
            "kv_indices": "indices",
            "sm_scale": "sm_scale",
        },
        self_attrs={
            "kv_indptr": "_paged_kv_indptr_buf",
            "kv_indices": "_paged_kv_indices_buf",
            "sm_scale": "_sm_scale",
        },
        device_attrs={
            "kv_indptr": "_paged_kv_indptr_buf",
            "kv_indices": "_paged_kv_indices_buf",
        },
    ),
    "flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper.run": StatefulAdapter(
        plan_attr="plan",
        plan_inputs={
            "qo_indptr": "qo_indptr",
            "kv_indptr": "paged_kv_indptr",
            "kv_indices": "paged_kv_indices",
            "sm_scale": "sm_scale",
        },
        self_attrs={"sm_scale": "_sm_scale"},
        device_attrs={
            "qo_indptr": "_qo_indptr_buf",
            "kv_indptr": "_paged_kv_indptr_buf",
            "kv_indices": "_paged_kv_indices_buf",
        },
    ),
    "flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper.run": StatefulAdapter(
        plan_attr="plan",
        plan_inputs={
            "qo_indptr": "qo_indptr",
            "kv_indptr": "kv_indptr",
            "sm_scale": "sm_scale",
        },
        self_attrs={"sm_scale": "_sm_scale"},
        device_attrs={
            "qo_indptr": "_qo_indptr_buf",
            "kv_indptr": "_kv_indptr_buf",
        },
    ),
    "flashinfer.mla._core.BatchMLAPagedAttentionWrapper.run": StatefulAdapter(
        plan_attr="plan",
        plan_inputs={
            "kv_indptr": "kv_indptr",
            "kv_indices": "kv_indices",
            "sm_scale": "sm_scale",
        },
        self_attrs={
            "kv_indptr": "_kv_indptr_buf",
            "kv_indices": "_kv_indices_buf",
            "sm_scale": "_sm_scale",
        },
        device_attrs={
            "kv_indptr": "_kv_indptr_buf",
            "kv_indices": "_kv_indices_buf",
        },
    ),
    "flashinfer.mla._batch_mla._wrapper.BatchMLAPagedAttentionWrapper.run": StatefulAdapter(
        plan_attr="plan",
        plan_inputs={
            "kv_indptr": "kv_indptr",
            "kv_indices": "kv_indices",
            "sm_scale": "sm_scale",
        },
        self_attrs={
            "kv_indptr": "_kv_indptr_buf",
            "kv_indices": "_kv_indices_buf",
            "sm_scale": "_sm_scale",
        },
        device_attrs={
            "kv_indptr": "_kv_indptr_buf",
            "kv_indices": "_kv_indices_buf",
        },
    ),
}


def adapter_for(fi_api: str) -> StatefulAdapter | None:
    return STATEFUL_ADAPTERS.get(fi_api)


def is_stateful(fi_api: str) -> bool:
    return fi_api in STATEFUL_ADAPTERS


# ---------------------------------------------------------------------------
# Plan-kwargs stash (keyed by the wrapper instance; freed when it is GC'd)
# ---------------------------------------------------------------------------

_plan_lock = Lock()
_plan_by_instance: "weakref.WeakKeyDictionary[Any, tuple[Any, dict[str, Any]]]" = (
    weakref.WeakKeyDictionary()
)


def _own_planner(instance: Any) -> Any:
    """A weak reference to the planner set on the instance itself, as in
    ``wrapper.plan = partial(fast_decode_plan, wrapper)``, or None. Weak, as
    the planner may hold the instance."""
    planner = getattr(instance, "__dict__", {}).get("plan")
    return None if planner is None else weakref.ref(planner)


def stash_plan_kwargs(instance: Any, kwargs: dict[str, Any]) -> None:
    """Record the bound kwargs seen at ``plan()`` time for this instance."""
    try:
        with _plan_lock:
            _plan_by_instance[instance] = (_own_planner(instance), dict(kwargs))
    except TypeError:
        # Instance not weak-referenceable (unusual); skip rather than leak/crash
        # — run() will fall back to reading instance attributes.
        pass


def fetch_plan_kwargs(instance: Any) -> dict[str, Any]:
    """The recorded kwargs, or {} while a planner set later on the instance is in
    place: its plans are recorded only if it calls the wrapped ``plan()``.
    A ``begin_forward`` set on the instance leaves ``plan()`` callable. Either one
    may have made the current plan, so the record is not used then."""
    with _plan_lock:
        planner, kwargs = _plan_by_instance.get(instance, (None, {}))
    if "begin_forward" in getattr(instance, "__dict__", {}):
        return {}
    return dict(kwargs) if planner == _own_planner(instance) else {}


def plan_is_wrapped(instance: Any) -> bool:
    """True while Trace Apply wraps an adapter's plan method (``plan_attr``) on
    the instance's class or a base."""
    names = {adapter.plan_attr for adapter in STATEFUL_ADAPTERS.values()}
    return any(
        getattr(vars(cls).get(name), "_trace_apply", False)
        for cls in type(instance).__mro__
        for name in names
    )


def forget_unwrapped_plans() -> None:
    """Drop the kwargs of each instance whose class ``plan()`` is not wrapped now:
    its next ``plan()`` would not be recorded, and would leave them out of date."""
    with _plan_lock:
        for instance in list(_plan_by_instance):
            if not plan_is_wrapped(instance):
                del _plan_by_instance[instance]


def _ns_key(template: Any, json_key: str) -> str:
    """The namespace (param) name a template input is read under."""
    desc = template.inputs.get(json_key) if template is not None else None
    return (getattr(desc, "param", None) or json_key) if desc is not None else json_key


def plan_namespace_keys(adapter: StatefulAdapter, template: Any) -> set[str]:
    """The namespace names ``augment_namespace`` fills from the wrapper's plan."""
    return {
        _ns_key(template, json_key)
        for json_key in (*adapter.self_attrs, *adapter.plan_inputs)
    }


def augment_namespace(
    adapter: StatefulAdapter,
    template: Any,
    namespace: dict[str, Any],
    self_obj: Any,
) -> dict[str, Any]:
    """Merge plan-derived inputs into the run() namespace, in place.

    Prefers reading the buffers off the wrapper instance (robust to fast-path
    planners); falls back to the kwargs stashed by a wrapped public ``plan()``.
    """
    if self_obj is None:
        return namespace
    for json_key, attr in adapter.self_attrs.items():
        val = getattr(self_obj, attr, None)
        if val is not None:
            namespace[_ns_key(template, json_key)] = val
    plan_bound = fetch_plan_kwargs(self_obj)
    for json_key, plan_param in adapter.plan_inputs.items():
        if json_key == "sm_scale" and hasattr(
            self_obj, adapter.self_attrs.get(json_key, "")
        ):
            # None is the current plan's scale: fast_decode_plan() sets the
            # attribute, but its kwargs are not recorded.
            continue
        key = _ns_key(template, json_key)
        if namespace.get(key) is None:
            val = plan_bound.get(plan_param)
            if val is not None:
                namespace[key] = val
    return namespace


def device_plan_inputs(
    adapter: StatefulAdapter,
    template: Any,
    namespace: dict[str, Any],
    self_obj: Any,
) -> bool:
    """Replace tensors passed to ``plan()`` with the copies ``plan()`` made.

    Used for a solution in a GPU kernel language, for every tensor input the
    adapter fills from the plan except a template scalar. ``plan()`` takes its
    index metadata on the host and copies it to the wrapper's device.
    A tensor already on the wrapper's device is left as it is and not checked,
    in every mode. That is the usual case for decode and MLA, whose adapters
    read the wrapper's own buffers first. If the wrapper names no CUDA device,
    a tensor on any CUDA device is left as it is too.
    For a tensor off the wrapper's device, the copy named in
    ``adapter.device_attrs`` is used if it is on that device, of the same
    dtype and the same length. Both it and the host tensor must be 1-D. For a
    wrapper in CUDA-graph mode, such a tensor keeps the original API. Its
    ``plan()`` fills the front of preallocated buffers, so a later ``plan()``
    can change the length a captured solution saw.
    Returns False if a tensor off the wrapper's device has no such copy. That
    is the case when the wrapper keeps the copy in another dtype, as the cuDNN
    backend keeps int64 metadata as int32. So a solution never gets a dtype
    other than the one passed to ``plan()``. It is also the case for a
    batch-invariant wrapper, whose ``plan()`` refreshes those buffers only in
    CUDA-graph mode. No copy is made here, so the answer is the same in eager
    mode and inside CUDA-graph capture. A call that keeps the original API
    inside a capture has kept it in the eager calls before it too.
    """
    device = getattr(self_obj, "device", None)
    target = torch.device(device) if isinstance(device, (str, torch.device)) else None
    if target is not None and target.type != "cuda":
        target = None

    def on_target(tensor: torch.Tensor) -> bool:
        return tensor.device.type == "cuda" and (
            target is None
            or target.index is None
            or tensor.device.index == target.index
        )

    graph_mode = bool(getattr(self_obj, "_use_cuda_graph", False))
    attrs: dict[str, str | None] = dict.fromkeys(adapter.plan_inputs)
    if getattr(self_obj, "_batch_invariant", None) is None:
        attrs.update(adapter.device_attrs)
    for json_key, attr in attrs.items():
        desc = template.inputs.get(json_key) if template is not None else None
        if isinstance(desc, Scalar):
            continue
        key = _ns_key(template, json_key)
        val = namespace.get(key)
        if not isinstance(val, torch.Tensor) or on_target(val):
            continue
        buf = getattr(self_obj, attr, None) if attr is not None else None
        if graph_mode or not (
            isinstance(buf, torch.Tensor)
            and on_target(buf)
            and buf.dtype == val.dtype
            and buf.dim() == val.dim() == 1
            and buf.numel() == val.numel()
        ):
            return False
        namespace[key] = buf
    return True


__all__ = [
    "STATEFUL_ADAPTERS",
    "StatefulAdapter",
    "adapter_for",
    "augment_namespace",
    "device_plan_inputs",
    "fetch_plan_kwargs",
    "forget_unwrapped_plans",
    "is_stateful",
    "plan_is_wrapped",
    "plan_namespace_keys",
    "stash_plan_kwargs",
]
