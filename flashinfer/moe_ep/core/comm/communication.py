"""Expert-parallel communication for split MoE layers.

A :class:`MoEEpCommunication` instance owns the workspace for an EP group.
Each step dispatches tokens to the ranks that own their selected experts
and combines the results on each token's source rank. See
:class:`MoEEpDispatchResult` for the receive layout.

The NVLink backends implement this interface. NCCL-EP and NIXL-EP use
:class:`~flashinfer.moe_ep.core.comm.fleet.Fleet` and
:class:`~flashinfer.moe_ep.core.comm.handle.Handle`. Both interfaces work
with ``SplitConfig(comm=...)``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Optional, Sequence

if TYPE_CHECKING:
    import torch

    from ....fused_moe.api import QuantFormat
    from ...config import BootstrapConfig


_COMMUNICATION_REGISTRY: "dict[str, type[MoEEpCommunication]]" = {}


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


# Bytes one token's activations occupy on the wire in each QuantFormat a
# dispatch can carry: the values plus their per-block scale factors. A
# per-tensor scale is a scalar and does not travel with the tokens.
_DISPATCH_BYTES_PER_TOKEN: "dict[str, Callable[[int], int]]" = {
    "BF16": lambda hidden: 2 * hidden,
    "FP16": lambda hidden: 2 * hidden,
    "FP8PerTensor": lambda hidden: hidden,
    "DeepSeekFp8": lambda hidden: hidden + 4 * _ceil_div(hidden, 128),
    "MXFP8": lambda hidden: hidden + _ceil_div(hidden, 32),
    "NVFP4": lambda hidden: _ceil_div(hidden, 2) + _ceil_div(hidden, 16),
    "MXFP4": lambda hidden: _ceil_div(hidden, 2) + _ceil_div(hidden, 32),
}


@dataclass(frozen=True)
class MoEEpCommParams:
    """Describe the expert group and size the communication buffers.

    ``max_tokens_per_rank`` is the maximum number of input tokens any rank
    can dispatch in one call. Set it when creating the backend. For smaller
    batches, pass a lower ``runtime_max_tokens_per_rank`` to
    :meth:`MoEEpCommunication.dispatch` to reduce the number of receive slots.

    The EP group divides ``num_experts`` evenly among its ranks. Each token
    selects ``top_k`` experts by global ID in ``[0, num_experts)``.
    Reserve an ``invalid_expert_id`` outside this range for padding.

    ``hidden_size`` and ``dtype`` describe the unquantized activations and the
    expert outputs. For quantized dispatch, set ``dispatch_format`` to the
    :class:`~flashinfer.fused_moe.QuantFormat` of the input activations.
    :attr:`dispatch_bytes_per_token` includes per-token scale factors.
    """

    num_experts: int
    top_k: int
    max_tokens_per_rank: int
    hidden_size: int
    dtype: "torch.dtype | None" = None
    dispatch_format: "QuantFormat | None" = None
    invalid_expert_id: int = -1

    def __post_init__(self) -> None:
        for name in ("num_experts", "top_k", "max_tokens_per_rank", "hidden_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"MoEEpCommParams.{name} must be a positive int")
        if self.top_k > self.num_experts:
            raise ValueError(
                f"MoEEpCommParams.top_k ({self.top_k}) exceeds num_experts "
                f"({self.num_experts})"
            )
        if 0 <= self.invalid_expert_id < self.num_experts:
            raise ValueError(
                "MoEEpCommParams.invalid_expert_id must lie outside "
                f"[0, num_experts={self.num_experts}), got {self.invalid_expert_id}"
            )
        if self.dispatch_format is not None:
            from ....fused_moe.api import QuantFormat

            if (
                not isinstance(self.dispatch_format, QuantFormat)
                or self.dispatch_format.name not in _DISPATCH_BYTES_PER_TOKEN
            ):
                raise ValueError(
                    "MoEEpCommParams.dispatch_format must be one of QuantFormat."
                    f"{{{', '.join(_DISPATCH_BYTES_PER_TOKEN)}}} or None, got "
                    f"{self.dispatch_format!r}"
                )

    @property
    def token_dtype(self) -> "torch.dtype":
        """``dtype``, defaulting to BF16."""
        import torch

        return torch.bfloat16 if self.dtype is None else self.dtype

    @property
    def dispatch_bytes_per_token(self) -> int:
        """Bytes of one token's dispatched activations, scale factors included."""
        if self.dispatch_format is None:
            return self.hidden_size * self.token_dtype.itemsize
        return _DISPATCH_BYTES_PER_TOKEN[self.dispatch_format.name](self.hidden_size)


@dataclass(frozen=True)
class MoEEpDispatchResult:
    """Tokens and routing information returned by :meth:`MoEEpCommunication.dispatch`.

    For ``recv = comm.dispatch(...)``, ``recv.tokens_per_rank`` is the input
    limit per rank for this step. It equals ``runtime_max_tokens_per_rank``
    unless you omit that argument or pass ``None``, in which case it equals
    ``MoEEpCommParams.max_tokens_per_rank``.

    **Layout.** The receive buffer has ``ep_size * recv.tokens_per_rank`` slots.
    All per-token tensors use the same slot for a given token. Write the
    expert result to that slot for :meth:`MoEEpCommunication.combine`.

    * :class:`NVLinkOneSidedAlltoAll` reserves a block for each source rank
      ``src`` starting at ``src * recv.tokens_per_rank``. Fence packs valid slots
      at the start of each block in unspecified order. Sentinel preserves
      the source token index, so gaps can occur anywhere in the block.
      Both protocols set every expert ID in each unused slot to
      ``invalid_expert_id``.
    * :class:`NVLinkTwoSidedAlltoAll` packs tokens by source rank with no
      gaps between sources. Unused slots follow all received tokens.
    * :class:`CakeAlltoAll` uses fixed blocks starting at
      ``src * recv.tokens_per_rank`` and packs valid slots at the start of each
      active source's block.

    Ignore all data other than expert IDs in unused slots.

    .. list-table::
       :header-rows: 1
       :widths: 34 66

       * - Field
         - Type, shape and meaning
       * - ``hidden_states``
         - Activations of shape ``[ep_size * recv.tokens_per_rank, hidden_size]``
           for unpacked inputs. For packed inputs, the width matches the
           packed tensor passed to ``dispatch()``.
       * - ``topk_ids``
         - Global expert IDs of shape ``[ep_size * recv.tokens_per_rank, top_k]``.
           Evaluate only IDs that belong to this rank. Other ranks' IDs
           may be masked with ``invalid_expert_id``.
       * - ``topk_weights``
         - Routing weights of shape ``[ep_size * recv.tokens_per_rank, top_k]``,
           or ``None`` if omitted.
       * - ``tokens_per_rank``
         - ``int``. Upper bound on input tokens per rank for this step,
           including padding.
       * - ``hidden_states_scale``
         - Scale factors of shape ``[ep_size * recv.tokens_per_rank, num_scales]``,
           or ``None`` if omitted.
       * - ``eplb_gathered_stats``
         - Expert-parallel load balancing (EPLB) statistics of shape
           ``[ep_size, eplb_local_stats.numel()]`` and dtype ``int32``,
           or ``None`` if ``eplb_local_stats`` was omitted.
       * - ``extra_payloads``
         - Tuple of ``[ep_size * recv.tokens_per_rank, cols]`` tensors in
           dispatch order. Each keeps its input width and dtype.
           The tuple is empty if none were sent.

    These tensors may share workspace memory. Copy any data you need to
    keep before calling :meth:`MoEEpCommunication.combine`.
    """

    hidden_states: "torch.Tensor"
    topk_ids: "torch.Tensor"
    topk_weights: "torch.Tensor | None"
    tokens_per_rank: int
    hidden_states_scale: "torch.Tensor | None" = None
    eplb_gathered_stats: "torch.Tensor | None" = None
    extra_payloads: "tuple[torch.Tensor, ...]" = ()


class MoEEpCommunication(ABC):
    """Dispatch tokens to expert ranks and combine the results on their source ranks.

    Use :func:`create_communication` to create an instance for the EP group.
    Reuse it across steps. All ranks must call :meth:`dispatch` and
    :meth:`combine` in the same order. Finish each pair before starting
    another dispatch on the same workspace.
    """

    backend_name: ClassVar[str]
    # Whether a dispatch/combine pair may be recorded into a CUDA graph (after
    # an eager warmup with the same shapes).
    supports_cuda_graph: ClassVar[bool] = True
    # Whether combine reads only the expert-output rows whose received token
    # has an expert on this rank, so the expert computation may leave the
    # other rows unwritten.
    combine_reads_only_local_expert_rows: ClassVar[bool] = False

    def __init__(
        self,
        bootstrap: "BootstrapConfig",
        params: MoEEpCommParams,
    ) -> None:
        if not self.is_platform_supported():
            raise RuntimeError(
                f"{type(self).__name__} is not supported on this platform."
            )
        self.bootstrap = bootstrap
        self.params = params
        self.ep_rank = bootstrap.rank
        self.ep_size = bootstrap.world_size
        if params.num_experts % self.ep_size != 0:
            raise ValueError(
                f"{type(self).__name__} requires num_experts ({params.num_experts}) "
                f"divisible by the EP size ({self.ep_size})"
            )
        self.num_local_experts = params.num_experts // self.ep_size

    @classmethod
    @abstractmethod
    def is_platform_supported(cls) -> bool:
        """Whether this backend can run on the current machine.

        Callable before construction; performs no collective work.
        """

    def _resolve_runtime_max_tokens_per_rank(
        self, runtime_max_tokens_per_rank: Optional[int]
    ) -> int:
        """The ``tokens_per_rank`` of one :meth:`dispatch`."""
        capacity = self.params.max_tokens_per_rank
        if runtime_max_tokens_per_rank is None:
            return capacity
        if not 0 < runtime_max_tokens_per_rank <= capacity:
            raise ValueError(
                f"runtime_max_tokens_per_rank={runtime_max_tokens_per_rank} "
                f"must be in (0, {capacity}]"
            )
        return runtime_max_tokens_per_rank

    @abstractmethod
    def dispatch(
        self,
        hidden_states: "torch.Tensor",
        topk_ids: "torch.Tensor",
        topk_weights: "torch.Tensor | None" = None,
        *,
        hidden_states_scale: "torch.Tensor | None" = None,
        runtime_max_tokens_per_rank: Optional[int] = None,
        eplb_local_stats: "torch.Tensor | None" = None,
        extra_payloads: "Sequence[torch.Tensor]" = (),
    ) -> MoEEpDispatchResult:
        """Send each token to the ranks that own its selected experts.

        Each destination receives the token once, even if it owns several
        of the selected experts. All ranks must agree on which optional
        tensors they supply. A rank with no input tokens still participates
        with empty per-token tensors.

        Parameters
        ----------
        hidden_states : torch.Tensor
            Unpacked activations have shape ``[local_num_tokens, hidden_size]``.
            For packed activations, the width depends on
            ``MoEEpCommParams.dispatch_format``.
        topk_ids : torch.Tensor
            ``[local_num_tokens, top_k]`` global expert IDs.
        topk_weights : torch.Tensor, optional
            ``[local_num_tokens, top_k]`` routing weights for the selected
            experts. The one-sided and Cake backends reserve four bytes
            per weight. Use FP32 for one-sided sentinel dispatch.
        hidden_states_scale : torch.Tensor, optional
            Scale factors of shape ``[local_num_tokens, num_scales]`` for
            quantized activations. Each token has ``num_scales`` scale factors.
        runtime_max_tokens_per_rank : int, optional
            Positive upper bound on the number of input tokens on any rank
            in this step. Pass the same value on every rank. It cannot exceed
            ``MoEEpCommParams.max_tokens_per_rank``. The default (``None``)
            uses that full capacity.
        eplb_local_stats : torch.Tensor, optional
            A 1-D ``int32`` tensor of expert load statistics for expert-parallel
            load balancing (EPLB). Dispatch gathers these statistics from all ranks.
        extra_payloads : Sequence[torch.Tensor], optional
            Additional contiguous ``[local_num_tokens, cols]`` tensors on the
            same device as ``hidden_states``. All ranks must agree on their
            number, order, widths and dtypes. See the selected backend for
            alignment requirements.

            When creating the backend with :class:`NVLinkOneSidedConfig` or
            :class:`CakeAlltoAllConfig`, set ``extra_payload_bytes_per_token``
            to at least
            ``sum(t.shape[1] * t.element_size() for t in extra_payloads)``.
            If ``topk_weights`` uses more than four bytes per weight, add
            ``top_k * (topk_weights.element_size() - 4)`` bytes per token.
            Reserve the largest per-token total across steps.
            One-sided dispatch also requires ``sync_protocol="fence"`` for
            extra payloads.

        Returns
        -------
        :class:`MoEEpDispatchResult`
            Received tokens and routing information, grouped by source rank.
        """

    @abstractmethod
    def combine(
        self,
        expert_output: "torch.Tensor",
        *,
        output: "torch.Tensor | None" = None,
    ) -> "torch.Tensor":
        """Sum each token's expert outputs and return the result to its source rank.

        Parameters
        ----------
        expert_output : torch.Tensor
            For the result ``recv`` of :meth:`dispatch`, use shape
            ``[ep_size * recv.tokens_per_rank, hidden_size]`` or
            ``[ep_size, recv.tokens_per_rank, hidden_size]``. For each received
            token, apply the routing weights, sum the local expert outputs
            and store the result in the corresponding receive slot.
        output : torch.Tensor, optional
            Reusable ``[local_num_tokens, hidden_size]`` result buffer with
            the same dtype as ``expert_output``. If omitted, the backend
            allocates the result.

        Returns
        -------
        torch.Tensor
            Combined results in the original local token order. If you
            supplied ``output``, the method returns that tensor.
        """

    def get_combine_input_buffer(self, dtype: "torch.dtype") -> "torch.Tensor | None":
        """Return a buffer for local expert outputs, or ``None`` if unavailable.

        For the result ``recv`` of :meth:`dispatch`, the view has shape
        ``[ep_size * recv.tokens_per_rank, hidden_size]``. Set ``dtype`` to the
        expert output type. It determines how the view interprets the
        workspace and how many bytes it needs. No data is converted.

        Writing directly into this buffer can save a copy. Use it only between
        :meth:`dispatch` and the matching :meth:`combine`.
        """
        return None

    def destroy(self) -> None:  # noqa: B027 - intentional no-op default
        """Release this instance's resources on every EP rank.

        For an instance created with :func:`create_communication`, call this
        after all ranks have finished their last :meth:`combine` and any
        CUDA graph replays, before tearing down the process group. Repeated
        calls are safe. If a split layer created the instance, calling
        ``layer.destroy()`` also releases it.
        """


def register_communication(
    name: str,
) -> Callable[[type[MoEEpCommunication]], type[MoEEpCommunication]]:
    """Class decorator registering a :class:`MoEEpCommunication` backend."""

    def decorator(cls: type[MoEEpCommunication]) -> type[MoEEpCommunication]:
        cls.backend_name = name
        _COMMUNICATION_REGISTRY[name] = cls
        return cls

    return decorator


def communication_backend_name(backend: Any) -> str:
    """Resolve a backend string or config object to its registered name."""
    name = getattr(backend, "backend_name", backend)
    if not isinstance(name, str):
        raise TypeError(
            "backend must be a string or have a .backend_name str attr; "
            f"got {backend!r}"
        )
    return name


def is_communication_backend(backend: Any) -> bool:
    """Whether ``backend`` names a registered communication backend."""
    try:
        return communication_backend_name(backend) in _COMMUNICATION_REGISTRY
    except TypeError:
        return False


def available_communication_backends() -> list[str]:
    """Registered communication backends usable on this machine."""
    return sorted(
        name
        for name, cls in _COMMUNICATION_REGISTRY.items()
        if cls.is_platform_supported()
    )


def create_communication(
    bootstrap: "BootstrapConfig",
    params: MoEEpCommParams,
    backend: Any,
    **options: Any,
) -> MoEEpCommunication:
    """Create a dispatch and combine backend for an expert-parallel group.

    Call this on every EP rank with a :class:`BootstrapConfig` identifying
    the group and :class:`MoEEpCommParams` describing the tokens and experts.
    Select the backend by name or with a config such as
    :class:`NVLinkOneSidedConfig`. Additional keyword arguments go to the
    backend constructor.

    Reuse the returned :class:`MoEEpCommunication` across steps. Call
    :meth:`MoEEpCommunication.destroy` on each rank after the last step.
    """
    name = communication_backend_name(backend)
    cls = _COMMUNICATION_REGISTRY.get(name)
    if cls is None:
        raise KeyError(
            f"unknown communication backend {name!r}; available: "
            f"{sorted(_COMMUNICATION_REGISTRY)}"
        )
    if not isinstance(backend, str):
        options["config"] = backend
    return cls(bootstrap, params, **options)
