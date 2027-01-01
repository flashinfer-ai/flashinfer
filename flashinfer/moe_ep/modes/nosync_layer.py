"""Small-batch option of :func:`~flashinfer.moe_ep.MoEEpLayer`: the SM120 nosync kernel.

``MoEEpLayer(..., backend=<unchanged>, nosync=NosyncOptions())`` builds the layer the
deployment configures, exactly as without the option, and next to it the SM120 MXFP4 x MXFP8
nosync MegaMoE kernel (``sm120_mxfp4_mxfp8_bf16_nosync``). A call whose tokens per rank stay
within ``NosyncOptions.max_tokens_per_rank`` and whose routes average at most
``NosyncOptions.max_tokens_per_expert`` tokens per expert runs the nosync kernel; every other call
runs the configured layer. The option needs pre-quantized MXFP4 weights, the input of the
cake and cutedsl SM120 MegaMoE backends, whose packed FP4 tensors it shares. Where the nosync
kernel cannot run (not compute capability 12.0, weights that are not MXFP4 such as the BF16
weights of a ``SplitConfig`` layer, a cake layer with its in-kernel shared expert, an unsupported
geometry), the option does nothing and every call runs the configured layer.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.nn as nn

from ..config import BootstrapConfig, FleetParams
from ..core.bootstrap_utils import bootstrap_comm_group
from ..core.validation.common import MoEEpConfigError
from ..weights import MoEWeightPack
from .config import AutoConfig, MegaConfig

if TYPE_CHECKING:
    from ..tensors import MoEEpTensors

logger = logging.getLogger(__name__)

__all__ = ["MoEEpNosyncLayer", "NosyncOptions"]


@dataclass
class NosyncOptions:
    """Run small calls on the nosync kernel.

    Incompatible with ``batch_invariant=True``, which requires cuDNN for every call.

    A call runs the nosync kernel when every rank holds at most ``max_tokens_per_rank`` tokens
    (at most 224, the kernel's capacity) and the call's tokens on all ranks times ``top_k``
    average at most ``max_tokens_per_expert`` per expert; the layer bounds the total by the
    largest rank's count times the EP size. Both must be the same on every rank. The defaults
    (224 per rank, 128 per expert) are where the kernel stops winning, measured on RTX 6000D (EP8
    on one host, EP16 across two, cold L2, balanced routing, DeepSeek-V4.1-Flash and
    GLM-5.3-Flash): up to 224 tokens per rank it is 6-25% faster than cake but for one point
    within 0.2%, from 256 cake is up to 5% faster and from 384 21-25%. The crossing follows the
    tokens per rank at both EP sizes (28-114 tokens per expert there), so the per-expert bound
    only caps the averages. Where the kernel stops winning depends on the model, the routing and
    how the ranks are connected, so for the best performance measure it on the deployment
    (``benchmarks/bench_megamoe_mxfp4_sm120.py``) and set both.
    ``transport`` and
    ``tokens_per_item`` are the nosync kernel's
    (:class:`~flashinfer.moe_ep.Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig`); ``transport``
    ``None`` (default) takes the per-pair table the configured cake backend resolved
    (``transport_table``, including ``"auto"`` / ``"tuned"``), so both kernels move data
    between each pair of ranks the same way; ``"p2p"`` with any other backend. The cake table
    is resolved with the layer's default workspace, so the nosync kernel is then built at
    :meth:`MoEEpNosyncLayer.warmup` or the first call: configure the default workspace
    (``create_workspace``) before either. ``top_k`` and
    ``swiglu_limit`` (``inf`` for unclamped SwiGLU) default to the configured backend's when it
    is the cake or cutedsl SM120 MXFP4 backend; set them for any other backend. ``activation`` is
    the nosync kernel's activation format, ``"mxfp8"`` (default) or ``"mxfp4"`` (W4A4); the
    configured backend's large calls keep their own.
    """

    max_tokens_per_rank: int = 224
    max_tokens_per_expert: int = 128
    transport: str | tuple[int, ...] | None = None
    tokens_per_item: int | None = None
    top_k: int | None = None
    swiglu_limit: float | None = None
    activation: str = "mxfp8"


def nosync_token_limit(
    max_tokens_per_rank: int,
    max_tokens_per_expert: int,
    num_experts: int,
    ep_size: int,
    top_k: int,
) -> int:
    """Largest per-rank token bound a call may have to run the nosync kernel (0: never): the
    per-rank cap, and ``bound * ep_size * top_k / num_experts <= max_tokens_per_expert``."""
    return min(
        max_tokens_per_rank, max_tokens_per_expert * num_experts // (ep_size * top_k)
    )


def _configured(backend: Any, name: str) -> Any:
    """``name`` of the configured backend's kernel config, when it has one."""
    kernel = getattr(backend, "megakernel", None) or getattr(backend, "kernel", None)
    return getattr(kernel, name, None)


def _validate_nosync_backend(backend: Any, base: nn.Module | None = None) -> None:
    def batch_invariant(config):
        candidates = config.candidates if isinstance(config, AutoConfig) else (config,)
        return any(_configured(c, "batch_invariant") for c in candidates)

    # Direct callers can pass a different backend from the one bound to base.
    if (
        batch_invariant(backend)
        or batch_invariant(getattr(base, "_config", None))
        or getattr(getattr(base, "_kernel", None), "is_batch_invariant", False)
    ):
        raise MoEEpConfigError(
            "NosyncOptions cannot be used with batch_invariant=True because "
            "every batch must run through cuDNN MoeEp"
        )


def _configured_quantize_input(base: nn.Module, backend: Any) -> bool:
    """The configured layer's activation format (``MegaConfig.quantize_input``)."""
    config = getattr(base, "_mega_config", None) or backend
    return bool(getattr(config, "quantize_input", True))


def _configured_swiglu_limit(backend: Any) -> float | None:
    kernel = getattr(backend, "megakernel", None)
    name = getattr(kernel, "kernel_name", None)
    if name == "sm120_mxfp4_mxfp8_bf16_cake":
        return float(kernel.swiglu_limit) if kernel.swiglu_limit else math.inf
    if name == "sm120_mxfp4_mxfp8_bf16_cutedsl":
        limit = kernel.gate_up_clamp
        if limit is None:
            limit = kernel.activation_clamp
        return math.inf if limit is None else float(limit)
    return None


class MoEEpNosyncLayer(nn.Module):
    """The configured layer (``base``) plus the nosync kernel for small calls.

    Every rank must take the same kernel for a call. The layer decides by the call's token
    bound: ``compile_tokens_per_rank`` of :meth:`stage_inputs` when given, the call's own token
    count during CUDA graph capture (a captured bucket holds the same padded count on every
    rank), and otherwise the largest token count of any rank (one all-reduce and a host
    synchronization). Attributes the layer does not define come from ``base``.

    When the nosync kernel follows the cake table, it is built (collectively) at :meth:`warmup`
    or the first call, after the default workspace is configured; call :meth:`warmup` on every
    rank before capturing a CUDA graph.
    """

    def __init__(
        self,
        base: nn.Module,
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
        weights: MoEWeightPack,
        backend: Any,
        options: NosyncOptions,
    ) -> None:
        super().__init__()
        _validate_nosync_backend(backend, base)
        self.base = base
        self.nosync: Optional[nn.Module] = None
        self.last_call_nosync = False
        self._group = bootstrap_comm_group(bootstrap)
        self._world = bootstrap.world_size
        self._staged: Optional[nn.Module] = None
        # the nosync layer's arguments while it waits for the cake table (built by _ensure_nosync)
        self._pending: Optional[tuple[Any, ...]] = None
        reason = self._build(bootstrap, fleet_params, weights, backend, options)
        if reason is not None:
            self._off(reason, stacklevel=4)

    def _off(self, reason: str, stacklevel: int) -> None:
        warnings.warn(
            f"NosyncOptions: the nosync kernel is off ({reason}); every call runs the "
            "configured backend",
            UserWarning,
            stacklevel=stacklevel,
        )

    def _build(self, bootstrap, fleet_params, weights, backend, options) -> str | None:
        from ..backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_nosync import (
            Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig,
        )
        from ..backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_nosync.config import (
            MAX_TOKENS_PER_RANK,
        )
        from ..backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_nosync.weights import (
            is_mxfp4_pack,
            preprocess_mega_weights,
            shared_fp4,
        )
        from ..core.kernel.registry import create_mega_kernel

        if not 1 <= options.max_tokens_per_rank <= MAX_TOKENS_PER_RANK:
            raise MoEEpConfigError(
                f"NosyncOptions.max_tokens_per_rank must be in [1, {MAX_TOKENS_PER_RANK}]"
            )
        if options.max_tokens_per_expert < 1:
            raise MoEEpConfigError("NosyncOptions.max_tokens_per_expert must be >= 1")
        if options.activation not in ("mxfp8", "mxfp4"):
            raise MoEEpConfigError(
                f"NosyncOptions.activation must be 'mxfp8' or 'mxfp4', got "
                f"{options.activation!r} ('nvfp4' needs NVFP4 weights, which the cake and cutedsl "
                "backends this option follows do not take: configure the nosync backend itself)"
            )
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            return "it needs compute capability 12.0"
        if not is_mxfp4_pack(weights):
            return "the weights are not pre-quantized MXFP4"
        if _configured(backend, "shared_expert") is not None:
            # the nosync kernel computes the routed experts only
            return "the configured backend adds a shared expert, which the nosync kernel does not"
        quantize_input = _configured_quantize_input(self.base, backend)
        if not quantize_input and options.activation != "mxfp8":
            return (
                "the configured backend takes pre-quantized inputs (quantize_input=False), "
                f"which requires activation='mxfp8', not {options.activation!r}"
            )
        top_k = (
            options.top_k
            if options.top_k is not None
            else _configured(backend, "top_k")
        )
        limit = options.swiglu_limit
        if limit is None:
            limit = _configured_swiglu_limit(backend)
        if top_k is None or limit is None:
            raise MoEEpConfigError(
                "NosyncOptions needs top_k and swiglu_limit for this backend (set "
                "NosyncOptions(top_k=..., swiglu_limit=...), inf for unclamped SwiGLU)"
            )
        token_limit = nosync_token_limit(
            min(fleet_params.max_tokens_per_rank, options.max_tokens_per_rank),
            options.max_tokens_per_expert,
            fleet_params.num_experts,
            bootstrap.world_size,
            top_k,
        )
        if token_limit < 1:
            return (
                f"one token per rank averages more than {options.max_tokens_per_expert} "
                "tokens per expert"
            )
        intermediate = weights.w13.shape[1] // 2
        hidden = fleet_params.token_hidden_size
        kernel_name = _configured(backend, "kernel_name")
        follow_cake = (
            options.transport is None and kernel_name == "sm120_mxfp4_mxfp8_bf16_cake"
        )
        config = Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig(
            intermediate_size=intermediate,
            top_k=top_k,
            swiglu_limit=limit,
            transport="p2p" if options.transport is None else options.transport,
            tokens_per_item=options.tokens_per_item,
            activation=options.activation,
        )
        params = FleetParams(
            num_experts=fleet_params.num_experts,
            max_tokens_per_rank=min(
                fleet_params.max_tokens_per_rank, options.max_tokens_per_rank
            ),
            token_hidden_size=hidden,
        )
        # the geometry the nosync kernel covers, before its weights are transformed
        kernel = create_mega_kernel(config)
        kernel.bind_ep_bootstrap(bootstrap)
        try:
            kernel.validate_init(bootstrap, params)
        except MoEEpConfigError as error:
            return str(error)
        transformed = getattr(self.base, "_transformed", None)
        fp4 = shared_fp4(transformed, kernel_name) if transformed is not None else None
        nosync_weights = preprocess_mega_weights(
            weights, hidden_size=hidden, intermediate_size=intermediate, fp4=fp4
        )
        if fp4 is None:
            extra = nosync_weights.w13.nbytes + nosync_weights.w2.nbytes
            logger.info(
                "NosyncOptions: the configured backend keeps its own weight layout; the nosync "
                "kernel holds a copy of the packed weights (%.2f GiB on this rank)",
                extra / 2**30,
            )
        self._limit = token_limit
        mega = MegaConfig(
            megakernel=config,
            quantize_input=quantize_input,
            preprocess_weights=False,
            transformed_weights=nosync_weights,
        )
        # the layer takes the transformed weights; it does not keep the source pack
        self._pending = (bootstrap, params, mega)
        if follow_cake:
            return None  # built at warmup() or the first call, once the cake table is known
        return self._make_nosync(None)

    def _make_nosync(self, transport: tuple[int, ...] | None) -> str | None:
        from .mega_layer import MoEEpMegaLayer

        bootstrap, params, mega = self._pending
        self._pending = None
        if transport is not None:
            mega = dataclasses.replace(
                mega,
                megakernel=dataclasses.replace(mega.megakernel, transport=transport),
            )
        try:
            self.nosync = MoEEpMegaLayer(bootstrap, params, None, mega)
        except MoEEpConfigError as error:  # geometry the nosync kernel does not cover
            return str(error)
        self.nosync._ensure_workspace()  # collective: every rank builds the layer together
        return None

    def _ensure_nosync(self) -> None:
        """Build the nosync layer on the cake table (collective) when it is still pending."""
        if self._pending is None:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise MoEEpConfigError(
                "the nosync kernel is built on the cake table at warmup() or the first call; "
                "call warmup() on all EP ranks before capturing"
            )
        # collective, like the nosync workspace; the default workspace (lazy, or the handle
        # create_workspace() made for the default profile) resolves the cake table
        table = self.base._ensure_workspace().transport_table
        transport = tuple(int(c) for c in table.cells)
        logger.info(
            "NosyncOptions: transport follows the cake table %s %s",
            table.name,
            transport,
        )
        reason = self._make_nosync(transport)
        if reason is not None:
            self._off(reason, stacklevel=4)

    def warmup(self, t: Optional["MoEEpTensors"] = None, **kwargs: Any) -> None:
        """``base.warmup``, after building the nosync kernel when it waits for the cake table.
        COLLECTIVE, like ``base.warmup``."""
        self._ensure_nosync()
        self.base.warmup(t, **kwargs)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._modules["base"], name)

    def _uses_nosync(self, rows: int, bound: int | None) -> bool:
        self._ensure_nosync()
        if self.nosync is None:
            return False
        if bound is None:
            bound = rows
            if self._world > 1 and not torch.cuda.is_current_stream_capturing():
                largest = torch.tensor([rows], dtype=torch.int32, device="cuda")
                torch.distributed.all_reduce(
                    largest, op=torch.distributed.ReduceOp.MAX, group=self._group
                )
                bound = int(largest.item())
        return bound <= self._limit

    def forward(self, t: "MoEEpTensors", **kwargs: Any) -> torch.Tensor:
        """``base.forward`` for large calls; the nosync kernel for small ones (``kwargs`` of
        ``base.forward`` that select its workspaces or graph state do not apply there)."""
        self.last_call_nosync = self._uses_nosync(t.num_tokens, None)
        if self.last_call_nosync:
            view = bool(kwargs.get("return_workspace_view", False))
            return self.nosync.forward(t, return_workspace_view=view)
        return self.base.forward(t, **kwargs)

    def stage_inputs(
        self,
        t: "MoEEpTensors",
        *,
        compile_tokens_per_rank: int | None = None,
        **kwargs: Any,
    ) -> None:
        self.last_call_nosync = self._uses_nosync(t.num_tokens, compile_tokens_per_rank)
        self._staged = self.nosync if self.last_call_nosync else self.base
        if self.last_call_nosync:
            self.nosync.stage_inputs(t, compile_tokens_per_rank=compile_tokens_per_rank)
        else:
            self.base.stage_inputs(
                t, compile_tokens_per_rank=compile_tokens_per_rank, **kwargs
            )

    def compute_staged(self, *, output: torch.Tensor | None) -> torch.Tensor:
        if self._staged is None:
            raise MoEEpConfigError(
                "compute_staged() requires a prior stage_inputs() call"
            )
        return self._staged.compute_staged(output=output)

    def destroy(self) -> None:
        if self.nosync is not None:
            self.nosync.destroy()
        self.base.destroy()
