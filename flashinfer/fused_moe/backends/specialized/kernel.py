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

"""Interface of one kernel of the ``specialized`` MoE backend, and the helpers
every kernel shares (the kill switch and CUDA-graph capture detection).

A kernel serves one configuration: a model's expert geometry, routing,
quantization and token counts on one GPU architecture. By default it reads the
weight view another backend already prepares (``weight_view``), so a default
``MoELayer`` needs no extra weight preparation for it. The contract, which
:class:`SpecializedMoERunner` relies on and the backend's tests check for every
kernel that borrows a view:

* :meth:`SpecializedMoEKernel.config_rejection` is the configuration guard: any
  configuration other than the served one is rejected at ``MoELayer``
  construction, so the kernel costs nothing per call elsewhere;
* :meth:`SpecializedMoEKernel.accepts` is the per-call guard. It never raises,
  and it rejects every call while ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1``
  (the runner also checks the switch before asking any kernel). It builds the
  kernel for the device on the first eager call it admits; under CUDA-graph
  capture it admits a call only when the kernel is built and the same binding
  already admitted that token count eagerly (``eager_num_tokens``), that is,
  when ``MoELayer`` already selected its winner for that call outside capture.
  ``MoELayer.reset_winner()`` clears those records with the winners, and a
  winner-cache miss under capture leaves this backend out of the selection.
  Nothing is built or timed inside a capture;
* :meth:`SpecializedMoEKernel.forward` computes the data path of the backend
  whose weight view it reads (same roundings, fp32 accumulation), and runs that
  backend instead for a call whose launch fails;
* :meth:`SpecializedMoEKernel.stats` reports dispatch and build diagnostics
  without side effects (no build, no CUDA call, no file read).

A kernel that sets ``owns_weight_view`` instead reads a weight view of its own,
which ``SpecializedMoEConfig.prepare_weights`` builds
(:meth:`SpecializedMoEKernel.prepare_view`) and the caller registers under the
backend's key, ``"specialized"``; the view names its kernel (``"kernel"``). It
serves whole layers, so whether it serves one is decided once, when the
weights are prepared: the kill switch, the kernel's
:meth:`SpecializedMoEKernel.view_rejection` and, when the layer's ``MoEConfig``
is given, :meth:`SpecializedMoEKernel.config_rejection`. A layer whose weights
it did not prepare keeps the other backend's view and runs on that backend. A
layer holding the kernel's view holds no other copy of its experts, so the
kernel admits every call of that layer that keeps its tensor contract, also
while the kill switch is set later and under CUDA-graph capture, and never
falls back per call. It builds every token count up to the layer's
``tune_max_num_tokens`` on the first eager call (or when the weights are
prepared with the layer's ``MoEConfig``), so a capture never compiles; a call
captured before any eager call raises.
"""

from __future__ import annotations

import abc
import os
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Set, Tuple

import torch

from ...api import QuantFormat, RoutingInputMode

# ``1`` keeps every call off the specialized backend (read at call time). The
# same variable switches FlashInfer's other specialized kernels off.
KILL_SWITCH_ENV = "FLASHINFER_SPECIALIZED_KERNEL_DISABLE"


def kill_switch_engaged() -> bool:
    """Whether ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` is set now."""
    return os.environ.get(KILL_SWITCH_ENV, "") == "1"


def is_capturing(device: Optional[torch.device] = None) -> bool:
    """Whether the current CUDA stream of ``device`` is capturing a graph.

    ``torch.cuda.is_current_stream_capturing()`` reads the current device's
    stream, so a capture on ``device`` while another device is current is read
    under ``torch.cuda.device(device)`` (as ``MoELayer`` checks it). ``None`` (or
    a device without an index) means the current device."""
    index = getattr(device, "index", None)
    try:
        if index is None or index == torch.cuda.current_device():
            return bool(torch.cuda.is_current_stream_capturing())
        with torch.cuda.device(index):
            return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


class SpecializedMoEKernel(abc.ABC):
    """One kernel of the specialized backend, bound to one ``MoELayer`` runner.

    A subclass declares what it serves in the class attributes below and is
    exported as ``KERNEL`` by its subpackage of
    ``flashinfer/fused_moe/backends/specialized/kernels/``, whose name equals
    :attr:`name`. :class:`SpecializedMoERunner` binds one instance per layer for
    each kernel whose :meth:`config_rejection` admits the layer's configuration;
    process-wide state (per-device builds, statistics) belongs to the kernel's
    module.
    """

    #: Registry name: the kernel's subpackage name.
    name: ClassVar[str] = ""
    #: Key of the weight view the kernel reads: another backend's, or
    #: ``"specialized"`` for a kernel that owns its view.
    weight_view: ClassVar[str] = ""
    #: Whether the kernel reads a weight view of its own (see the module
    #: docstring) instead of another backend's.
    owns_weight_view: ClassVar[bool] = False
    #: (weight, activation) quantization pairs it serves.
    quant_variants: ClassVar[Tuple[Tuple[QuantFormat, QuantFormat], ...]] = ()
    #: Output formats it writes.
    output_formats: ClassVar[Tuple[QuantFormat, ...]] = (QuantFormat.BF16,)
    #: Routing input modes it consumes.
    routing_modes: ClassVar[Tuple[RoutingInputMode, ...]] = ()
    #: Activation classes it computes.
    activation_classes: ClassVar[Tuple[type, ...]] = ()
    #: Compute capabilities (``major * 10 + minor``) it runs on.
    compute_capabilities: ClassVar[Tuple[int, ...]] = ()
    supports_expert_parallelism: ClassVar[bool] = False
    supports_fused_shared_experts: ClassVar[bool] = False
    supports_per_token_scale: ClassVar[bool] = False

    def __init__(self, config: Any, device: torch.device) -> None:
        self.config = config
        self.device = device
        # Token counts this binding admitted outside CUDA-graph capture; under
        # capture only these are admitted (see the module docstring).
        self.eager_num_tokens: Set[int] = set()

    @classmethod
    @abc.abstractmethod
    def config_rejection(
        cls, config: Any, arch: int, device: torch.device
    ) -> Optional[str]:
        """Why this kernel does not serve ``config`` (a ``MoEConfig``) on
        ``device`` of compute capability ``arch`` (``major * 10 + minor``), or
        ``None`` when it does. The quantization pair, output format, activation
        class, routing modes, expert parallelism and fused shared experts are
        checked from the declarations before this is called."""

    def view_of(self, weights: Any) -> Optional[Mapping[str, Any]]:
        """The weight view this kernel reads from a ``MoEWeightPack``, if prepared."""
        view = weights.native_views.get(self.weight_view)
        if self.owns_weight_view and (
            not isinstance(view, Mapping) or view.get("kernel") != self.name
        ):
            return None
        return view

    @classmethod
    def view_rejection(
        cls,
        *,
        quant: Any,
        activation: Any,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        arch: int,
        config: Any,
    ) -> Optional[str]:
        """A kernel that owns its weight view: why it does not prepare that view
        for these weights on compute capability ``arch``, or ``None``. ``config``
        is the layer's ``MoEConfig`` when the caller gives it (else ``None``);
        :meth:`config_rejection` is checked with it separately."""
        return "reads another backend's weight view"

    @classmethod
    def prepare_view(
        cls,
        w1_bf16: torch.Tensor,
        w2_bf16: torch.Tensor,
        *,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        device: torch.device,
        config: Any,
    ) -> Dict[str, Any]:
        """A kernel that owns its weight view: the view, from the canonical BF16
        weights every ``prepare_weights`` takes (``w1`` ``[E, 2I, H]`` with rows
        ``[up; gate]``, ``w2`` ``[E, H, I]``). Called only after
        :meth:`view_rejection` (and, with ``config``, :meth:`config_rejection`)
        admitted the layer."""
        raise NotImplementedError(f"{cls.__name__} reads another backend's view")

    @abc.abstractmethod
    def accepts(self, act: Any, view: Mapping[str, Any]) -> bool:
        """Whether this call (activation pack, weight view) runs on the kernel.
        Never raises; builds the kernel on the first eager call it admits."""

    @abc.abstractmethod
    def pack_inputs(self, act: Any, view: Mapping[str, Any]) -> List[Any]:
        """The kernel's positional inputs for one call, including its output.
        Raises ``ValueError`` for a call outside the kernel's tensor contract."""

    @abc.abstractmethod
    def forward(self, inputs: List[Any]) -> torch.Tensor:
        """Run one packed call and return its output."""

    def refresh(self) -> None:
        """Forget the token counts admitted eagerly (``MoELayer.reset_winner`` and
        ``MoELayer.refresh_backends`` clear the layer's winners, which those counts
        stand for)."""
        self.eager_num_tokens.clear()

    @classmethod
    @abc.abstractmethod
    def stats(cls) -> Dict[str, Any]:
        """Dispatch and build diagnostics; side-effect free."""

    @classmethod
    def aot_jit_specs(cls, sm_capabilities: Mapping[str, bool]) -> List[Any]:
        """JIT specs to precompile into the AOT package for ``sm_capabilities``
        (the dictionary ``flashinfer.aot`` builds); none by default."""
        return []
