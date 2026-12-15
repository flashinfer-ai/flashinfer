"""MoELayer — stateful cross-backend MoE dispatcher with autotune.

Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Builds one runner per compatible backend, picks the cross-backend winner
by measuring each runner's best tactic on serving-like inputs (see
``selection``), then dispatches to the winner.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

import torch

from ..api_logging import flashinfer_api
from ..trace.templates.moe_layer import moe_layer_trace
from ..autotuner import AutoTuner
from ..quantization.nvfp4_quantization_utils import _UNSET
from ..utils import get_compute_capability
from .api import (
    ColonelsBf16Config,
    ColonelsFp8BlockConfig,
    BackendOptions,
    CudnnFrostBf16Config,
    CudnnFrostMxfp8Config,
    CudnnFrostNvfp4Config,
    CudnnFrostMxfp8Mxfp4Config,
    B12xNvfp4Config,
    B12xW4A16Config,
    SpecializedW4A16Config,
    CakeStepFunConfig,
    CakeWarpDecodeConfig,
    CudnnGroupedGemmBf16Config,
    CudnnGroupedGemmFp8PerTensorConfig,
    CudnnGroupedGemmMxfp8Config,
    CudnnGroupedGemmNvfp4Config,
    CutlassBf16Config,
    CutlassFp8BlockConfig,
    CutlassFp8PerTensorConfig,
    CutlassHummingConfig,
    CutlassMxfp8Config,
    CutlassMxfp8Mxfp4Config,
    CutlassNvfp4Config,
    CutlassW4A16Config,
    CutlassW4A8Config,
    CuTileBf16Config,
    CuTileFp8PerTensorBf16Config,
    CuTileFp8PerTensorConfig,
    CuTileMxfp4Bf16Config,
    CuTileMxfp4Config,
    CuTileMxfp4Mxfp8Config,
    CuTileMxfp8Bf16Config,
    CuTileMxfp8Config,
    CuTileNvfp4Bf16Config,
    CuTileNvfp4Config,
    CuteDslConfig,
    FireflyNvfp4Config,
    BatchInvariantBf16Config,
    BatchInvariantFp8BlockConfig,
    BatchInvariantFp8PerTensorConfig,
    BatchInvariantFp4Config,
    FrostLowLatencyConfig,
    MoEActivationPack,
    MoEConfig,
    MoEWeightPack,
    PrimsTsConfig,
    SM12xFp8Config,
    SpecializedFp8BlockConfig,
    SM12xMxfp8Mxfp4Config,
    SM12xNvfp4Bf16Config,
    SM12xNvfp4Config,
    SpecializedFp8BlockSmallTConfig,
    SpecializedMoEConfig,
    TrtllmBf16Config,
    TrtllmFp4Config,
    TrtllmFp8BlockConfig,
    TrtllmFp8PerTensorConfig,
    TrtllmMxInt4Config,
    W4A16MxFp4LatentConfig,
)
from .runners import (
    B12xNvfp4Runner,
    B12xW4A16Runner,
    SpecializedW4A16Runner,
    CakeStepFunRunner,
    CakeWarpDecodeRunner,
    CudnnGroupedGemmBf16Runner,
    CudnnGroupedGemmFp8PerTensorRunner,
    CudnnGroupedGemmMxfp8Runner,
    CudnnGroupedGemmNvfp4Runner,
    CutlassBf16Runner,
    CutlassFp8BlockRunner,
    CutlassFp8PerTensorRunner,
    CutlassHummingRunner,
    CutlassMxfp8Mxfp4Runner,
    CutlassMxfp8Runner,
    CutlassNvfp4Runner,
    CutlassW4A16Runner,
    CutlassW4A8Runner,
    CuTileBf16Runner,
    CuTileFp8PerTensorBf16Runner,
    CuTileFp8PerTensorRunner,
    CuTileMxfp4Bf16Runner,
    CuTileMxfp4Runner,
    CuTileMxfp4Mxfp8Runner,
    CuTileMxfp8Bf16Runner,
    CuTileMxfp8Runner,
    CuTileNvfp4Bf16Runner,
    CuTileNvfp4Runner,
    CuteDslRunner,
    FireflyNvfp4Runner,
    PrimsTsRunner,
    SM12xFp8Runner,
    SpecializedFp8BlockRunner,
    SM12xMxfp8Mxfp4Runner,
    SM12xNvfp4Bf16Runner,
    SM12xNvfp4Runner,
    SpecializedFp8BlockSmallTRunner,
    TrtllmBf16RoutedRunner,
    TrtllmFp4RoutedRunner,
    TrtllmFp8BlockRunner,
    TrtllmFp8PerTensorRunner,
    TrtllmMxInt4RoutedRunner,
    W4A16MxFp4LatentRunner,
)
from .backends.cudnn_frost.bf16.moe import CudnnFrostBf16MoeRunner
from .backends.cudnn_frost.mxfp8.moe import CudnnFrostMxfp8MoeRunner
from .backends.cudnn_frost.nvfp4.moe import CudnnFrostNvfp4MoeRunner
from .backends.cudnn_frost.mxfp8_mxfp4.moe import CudnnFrostMxfp8Mxfp4MoeRunner
from .backends.colonels.runner import ColonelsRunnerBF16, ColonelsRunnerFP8
from .backends.frost_low_latency.runner import FrostLowLatencyRunner
from .backends.specialized.runner import SpecializedMoERunner
from .batch_invariant.runner import BatchInvariantMoeRunner
from .batch_invariant.runner_fp8 import BatchInvariantFp8PerTensorRunner
from .batch_invariant.runner_fp8_block import BatchInvariantFp8BlockRunner
from .batch_invariant.runner_fp4 import BatchInvariantFp4Runner
from .selection import (
    representative_pack,
    selects_on_call_inputs,
    validate_expert_load,
)
from .utils import map_to_hybrid_bucket

# Concrete host runners for configured candidates; device kernel loading stays deferred.
_RunnerT = Union[
    ColonelsRunnerBF16,
    ColonelsRunnerFP8,
    SpecializedW4A16Runner,
    W4A16MxFp4LatentRunner,
    BatchInvariantMoeRunner,
    BatchInvariantFp8PerTensorRunner,
    FrostLowLatencyRunner,
    CakeStepFunRunner,
    CudnnFrostBf16MoeRunner,
    CudnnFrostMxfp8MoeRunner,
    CudnnFrostNvfp4MoeRunner,
    CudnnFrostMxfp8Mxfp4MoeRunner,
    CakeWarpDecodeRunner,
    CudnnGroupedGemmBf16Runner,
    CudnnGroupedGemmFp8PerTensorRunner,
    CudnnGroupedGemmMxfp8Runner,
    CudnnGroupedGemmNvfp4Runner,
    CutlassBf16Runner,
    CutlassFp8BlockRunner,
    CutlassFp8PerTensorRunner,
    CutlassHummingRunner,
    CutlassMxfp8Mxfp4Runner,
    CutlassMxfp8Runner,
    CutlassNvfp4Runner,
    CutlassW4A16Runner,
    CutlassW4A8Runner,
    CuTileBf16Runner,
    CuTileFp8PerTensorBf16Runner,
    CuTileFp8PerTensorRunner,
    CuTileMxfp4Bf16Runner,
    CuTileMxfp4Runner,
    CuTileMxfp4Mxfp8Runner,
    CuTileMxfp8Bf16Runner,
    CuTileMxfp8Runner,
    CuTileNvfp4Bf16Runner,
    CuTileNvfp4Runner,
    CuteDslRunner,
    FireflyNvfp4Runner,
    PrimsTsRunner,
    SM12xFp8Runner,
    SpecializedFp8BlockRunner,
    SM12xMxfp8Mxfp4Runner,
    SM12xNvfp4Bf16Runner,
    SM12xNvfp4Runner,
    SpecializedFp8BlockSmallTRunner,
    TrtllmFp4RoutedRunner,
    TrtllmBf16RoutedRunner,
    TrtllmFp8BlockRunner,
    TrtllmFp8PerTensorRunner,
    TrtllmMxInt4RoutedRunner,
    B12xNvfp4Runner,
    B12xW4A16Runner,
    BatchInvariantFp8BlockRunner,
    BatchInvariantFp4Runner,
    SpecializedMoERunner,
]

# Map backend-config class -> runner class


_BACKEND_RUNNERS: Dict[type, Type[_RunnerT]] = {
    ColonelsBf16Config: ColonelsRunnerBF16,
    ColonelsFp8BlockConfig: ColonelsRunnerFP8,
    SpecializedW4A16Config: SpecializedW4A16Runner,
    W4A16MxFp4LatentConfig: W4A16MxFp4LatentRunner,
    BatchInvariantBf16Config: BatchInvariantMoeRunner,
    FrostLowLatencyConfig: FrostLowLatencyRunner,
    CakeStepFunConfig: CakeStepFunRunner,
    CudnnFrostBf16Config: CudnnFrostBf16MoeRunner,
    CudnnFrostMxfp8Config: CudnnFrostMxfp8MoeRunner,
    CudnnFrostNvfp4Config: CudnnFrostNvfp4MoeRunner,
    CudnnFrostMxfp8Mxfp4Config: CudnnFrostMxfp8Mxfp4MoeRunner,
    CakeWarpDecodeConfig: CakeWarpDecodeRunner,
    CudnnGroupedGemmBf16Config: CudnnGroupedGemmBf16Runner,
    CudnnGroupedGemmFp8PerTensorConfig: CudnnGroupedGemmFp8PerTensorRunner,
    CudnnGroupedGemmMxfp8Config: CudnnGroupedGemmMxfp8Runner,
    CudnnGroupedGemmNvfp4Config: CudnnGroupedGemmNvfp4Runner,
    CutlassBf16Config: CutlassBf16Runner,
    CutlassFp8BlockConfig: CutlassFp8BlockRunner,
    CutlassFp8PerTensorConfig: CutlassFp8PerTensorRunner,
    CutlassHummingConfig: CutlassHummingRunner,
    CutlassMxfp8Config: CutlassMxfp8Runner,
    CutlassMxfp8Mxfp4Config: CutlassMxfp8Mxfp4Runner,
    CutlassNvfp4Config: CutlassNvfp4Runner,
    CutlassW4A16Config: CutlassW4A16Runner,
    CutlassW4A8Config: CutlassW4A8Runner,
    CuTileBf16Config: CuTileBf16Runner,
    CuTileFp8PerTensorBf16Config: CuTileFp8PerTensorBf16Runner,
    CuTileFp8PerTensorConfig: CuTileFp8PerTensorRunner,
    CuTileMxfp4Bf16Config: CuTileMxfp4Bf16Runner,
    CuTileMxfp4Config: CuTileMxfp4Runner,
    CuTileMxfp4Mxfp8Config: CuTileMxfp4Mxfp8Runner,
    CuTileMxfp8Bf16Config: CuTileMxfp8Bf16Runner,
    CuTileMxfp8Config: CuTileMxfp8Runner,
    CuTileNvfp4Bf16Config: CuTileNvfp4Bf16Runner,
    CuTileNvfp4Config: CuTileNvfp4Runner,
    CuteDslConfig: CuteDslRunner,
    FireflyNvfp4Config: FireflyNvfp4Runner,
    PrimsTsConfig: PrimsTsRunner,
    SM12xFp8Config: SM12xFp8Runner,
    SpecializedFp8BlockConfig: SpecializedFp8BlockRunner,
    SM12xMxfp8Mxfp4Config: SM12xMxfp8Mxfp4Runner,
    SM12xNvfp4Bf16Config: SM12xNvfp4Bf16Runner,
    SM12xNvfp4Config: SM12xNvfp4Runner,
    SpecializedFp8BlockSmallTConfig: SpecializedFp8BlockSmallTRunner,
    TrtllmFp4Config: TrtllmFp4RoutedRunner,
    TrtllmBf16Config: TrtllmBf16RoutedRunner,
    TrtllmFp8BlockConfig: TrtllmFp8BlockRunner,
    TrtllmFp8PerTensorConfig: TrtllmFp8PerTensorRunner,
    TrtllmMxInt4Config: TrtllmMxInt4RoutedRunner,
    B12xNvfp4Config: B12xNvfp4Runner,
    B12xW4A16Config: B12xW4A16Runner,
    BatchInvariantFp8PerTensorConfig: BatchInvariantFp8PerTensorRunner,
    BatchInvariantFp8BlockConfig: BatchInvariantFp8BlockRunner,
    BatchInvariantFp4Config: BatchInvariantFp4Runner,
    SpecializedMoEConfig: SpecializedMoERunner,
}


def _stream_capturing(device: Optional[torch.device] = None) -> bool:
    """Whether the current CUDA stream of ``device`` is capturing a graph.

    ``torch.cuda.is_current_stream_capturing()`` reads the current device's
    stream, so a capture on ``device`` while another device is current is
    read under ``torch.cuda.device(device)``. ``None`` (or a device without
    an index) means the current device.
    """
    index = getattr(device, "index", None)
    try:
        if index is None or index == torch.cuda.current_device():
            return bool(torch.cuda.is_current_stream_capturing())
        with torch.cuda.device(index):
            return bool(torch.cuda.is_current_stream_capturing())
    except (RuntimeError, AssertionError):  # no CUDA in this build
        return False


def _tuner_op(runner: Any) -> str:
    """The autotuner op name under which ``runner``'s tactics are tuned."""
    return f"moe_{runner.backend_key}"


class NoEligibleBackend(RuntimeError):
    """No configured backend supports the requested MoE configuration."""


class _PreferredWinner(tuple):
    """A cached ``(runner, tactic)`` winner taken because its runner prefers
    itself (``prefer_when_accepted``), without cross-backend timing.

    It unpacks and compares like the plain tuple; the type only marks the
    entry, so a later call under ``autotune(True)`` times every eligible
    backend for that bucket instead of reusing the untimed pick.
    """

    __slots__ = ()


class _CaptureWinner(tuple):
    """A cached ``(runner, tactic)`` winner taken inside a CUDA-graph capture,
    where nothing is timed, tuned or precompiled: the first candidate, untimed,
    with the tactic the autotuner already has for it (else the fallback).

    It unpacks and compares like the plain tuple; the type only marks the
    entry, so the next call of that bucket outside a capture selects again:
    it tunes the tactic, times the candidates and precompiles the bucket's
    variants, with one candidate as with several.
    """

    __slots__ = ()


class MoELayer:
    """Stateful MoE layer with cross-backend autotune.

    TRTLLM runners bind their immutable launch metadata to each packed input
    list, so interleaved ``pack_inputs -> forward`` pairs cannot exchange
    weights or routing configuration. Other backend adapters may still retain
    per-call workspace or prepared-weight state; use one ``MoELayer`` per
    thread/stream until those adapters adopt the same convention.

    Example
    -------
    >>> layer = MoELayer(config)
    >>> layer.warmup(act_pack, weight_pack)  # optional: select before capture
    >>> out = layer(act_pack, weight_pack)
    """

    # Set by __init__; a layer built without it checks capture on the current
    # device.
    device: Optional[torch.device] = None

    # Set by __init__; a layer built without it runs outside autotune(True).
    tuner: Optional[AutoTuner] = None

    @flashinfer_api
    def __init__(self, config: MoEConfig, device: Optional[torch.device] = None):
        """Build the layer and the set of backend runners it will autotune over.

        Every backend in ``config.backend`` whose hardware preconditions are
        satisfied by the target device gets a runner; the rest are skipped here rather
        than at call time, so an unsupported backend costs nothing per call.

        Parameters
        ----------
        config : MoEConfig
            Routing, quantization, expert geometry, activation, backend
            candidates and execution parameters. Cross-field constraints are
            validated by ``MoEConfig`` itself.
        device : torch.device or None
            Device whose compute capability selects the usable backends.
            ``None`` → the current CUDA device.

        Raises
        ------
        RuntimeError
            If no configured backend is usable on this device's architecture.
        """
        self.config = config
        self.device = device or torch.device("cuda", torch.cuda.current_device())
        self.tuner = AutoTuner.get()

        major, minor = get_compute_capability(self.device)
        arch = major * 10 + minor

        # Build one runner per compatible backend
        self.runners: List[_RunnerT] = []
        self._tuning_runner_ids: list[int] = []
        # check_support() raises a precise reason; keep it instead of letting
        # the filter swallow it, or every rejection reads "no usable backend".
        rejected: List[str] = []
        for backend_index, backend_cfg in enumerate(config.backend):
            if not backend_cfg.supported(arch):
                continue
            runner_cls = _BACKEND_RUNNERS.get(type(backend_cfg))
            if runner_cls is None:
                continue  # MVP scope — skip non-MVP backends silently
            if not runner_cls.supports_quant(config.quant):
                continue
            try:
                # Construction is inside the guard because a runner may reject an
                # unsupported config while binding backend resources; letting that
                # escape would abort selection instead of skipping the backend.
                # Repeated backend types may specify different stage tactics.
                # Bind this candidate, so each runner sees its own options.
                runner_config = replace(
                    config, backend=BackendOptions(candidates=(backend_cfg,))
                )
                runner = runner_cls(runner_config, device=self.device)
                runner.check_support()
            except (NotImplementedError, ValueError, RuntimeError) as exc:
                rejected.append(f"{runner_cls.__name__}: {exc}")
                continue
            runner.build()
            self.runners.append(runner)
            self._tuning_runner_ids.append(backend_index)

        if not self.runners:
            mvp = ", ".join(c.__name__ for c in _BACKEND_RUNNERS)
            # Show all shared-expert runners so a mismatched config or arch
            # does not produce an empty hint.
            hint = ""
            if config.experts.num_fused_shared_experts > 0:
                supporting = ", ".join(
                    r.__name__
                    for r in _BACKEND_RUNNERS.values()
                    if r.supports_fused_shared_experts
                )
                hint = (
                    f" Note num_fused_shared_experts="
                    f"{config.experts.num_fused_shared_experts}: fused shared "
                    f"experts are implemented only by [{supporting}], which must "
                    f"also be configured and supported on this arch."
                )
            local_num_experts = (
                config.experts.local_num_experts or config.routing.num_experts
            )
            if config.experts.local_expert_offset != 0 or (
                local_num_experts != config.routing.num_experts
            ):
                supporting = ", ".join(
                    r.__name__
                    for r in _BACKEND_RUNNERS.values()
                    if r.supports_expert_parallelism
                )
                hint += (
                    f" Note the config is an expert-parallel shard "
                    f"(local_expert_offset={config.experts.local_expert_offset}, "
                    f"local_num_experts={local_num_experts} of "
                    f"{config.routing.num_experts}): expert parallelism is "
                    f"implemented only by [{supporting}], which must also be "
                    f"configured and supported on this arch."
                )
            hint += (
                f" Note quant weight={config.quant.weight.name}, "
                f"activation={config.quant.activation.name}, "
                f"output={config.quant.output.name}."
            )
            # Name the runners that implement an explicit recipe; the filter
            # loop swallowed their _check_support() reasons.
            if config.quant.nvfp4_4over6 is not _UNSET:
                supporting = ", ".join(
                    r.__name__
                    for r in _BACKEND_RUNNERS.values()
                    if r.supports_nvfp4_4over6
                )
                hint += (
                    f" Note nvfp4_4over6={config.quant.nvfp4_4over6!r}: an "
                    f"explicit NVFP4 4over6 setting is implemented only by "
                    f"[{supporting}]; other backends read the "
                    f"FLASHINFER_NVFP4_4OVER6* environment variables, which "
                    f"leaving the field unset restores."
                )
            # Per-runner reasons last: they are the ground truth.
            reasons = ""
            if rejected:
                reasons = " Backends rejected this configuration: " + "; ".join(
                    rejected
                )
            raise NoEligibleBackend(
                f"MoELayer: none of the configured backends "
                f"{[type(c).__name__ for c in config.backend]} are usable on "
                f"arch sm{arch} for this configuration. Registered unified "
                f"runners: [{mvp}].{hint}{reasons}"
            )

        # Exact-shape candidates can introduce arbitrarily many winner keys.
        # Retain only the 128 most recently used selections.
        self._winners: OrderedDict[tuple, Tuple[_RunnerT, Any]] = OrderedDict()
        # Backend key selected on the most recent call (introspection hook).
        self._last_winner_backend: Optional[str] = None

    @flashinfer_api(trace=moe_layer_trace)
    def __call__(
        self,
        act_pack: MoEActivationPack,
        weight_pack: MoEWeightPack,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Run the MoE layer, selecting and caching the fastest usable backend.

        Only runners that support this pack's ``routing_input_mode`` compete —
        not every backend has an in-kernel router — and the winner is cached
        per token-count bucket, activation width, routing mode, eligible runners,
        and effective Prims-TS layout, bias, and finalization mode.
        Candidate pools containing Frost low-latency use exact token counts
        because their bounded tactics need not cover every row in a bucket.

        The first call of a bucket selects its winner. When several eligible
        backends are timed, they are timed on a synthetic pack with this call's shapes,
        dtypes, strides, weights and routing bias but serving-like values
        (iid routing, normal activations, fixed seed), not on this call's
        tensors: frameworks usually make that call with a warm-up batch on
        static, often zero-filled CUDA-graph buffers, whose tokens are all
        identical and so all pick the same experts, and backends rank
        differently on that than on served traffic. ``warmup()`` selects
        ahead of time, optionally on a recorded expert load or on the caller's
        own values.
        ``FLASHINFER_MOE_SELECT_ON_CALL_INPUTS=1`` (temporary, for A/B tests)
        times this call's tensors again.

        A backend whose runner sets ``prefer_when_accepted`` (a backend of
        kernels specialized for one served configuration) is the exception
        outside ``flashinfer.autotune(True)``: when it accepts the call it wins
        without being timed against the others, because its acceptance
        envelope is where it was measured faster than them. Under
        ``autotune(True)`` every eligible backend is timed, that backend
        included, and a bucket whose winner was taken untimed is selected
        again.

        Nothing is timed, tuned or precompiled inside a CUDA-graph capture
        (each synchronizes the device), also under ``autotune(True)``. A cached
        winner is replayed. A first call of a bucket takes the first eligible
        candidate in configured order untimed, leaving out runners that serve
        captured calls only for winners selected eagerly
        (``capture_requires_eager_selection``), with the tactic the autotuner
        already has for it, else the fallback tactic. The next call of that
        bucket outside a capture selects again among every eligible candidate,
        even when there is only one, so that it is tuned and precompiled then
        (timed on the serving-like pack above). Select before capture (an eager
        call or ``warmup()`` per captured token count) so that a graph records
        the selected winner. Capture is checked on the layer's device.

        Parameters
        ----------
        act_pack : MoEActivationPack
            Backend-native activations plus routing inputs for this call.
        weight_pack : MoEWeightPack
            Expert weights, prepared for the selected backend's native layout.

        Returns
        -------
        torch.Tensor or list of torch.Tensor
            The layer output. With ``config.finalize.do_finalize=False`` the
            unreduced intermediates are returned instead, as
            ``[gemm2_output, expert_weights, expanded_idx_to_permuted_idx]``,
            leaving the combine to the caller;
            ``expanded_idx_to_permuted_idx[token * top_k + slot]`` is the row
            of ``gemm2_output`` holding that assignment, or ``-1`` when its
            expert is not local.

        Raises
        ------
        ValueError
            If ``act_pack.num_tokens`` exceeds the
            ``execution.tune_max_num_tokens`` ceiling the layer was built with.
        NotImplementedError
            If no usable backend supports this pack's ``routing_input_mode``.
        """
        eligible = self._eligible_runners(act_pack, weight_pack)
        winner_key = self._winner_key(act_pack, weight_pack, eligible)
        winner = self._winners.get(winner_key)
        inputs = None
        if winner is not None and isinstance(cached_runner := winner[0], PrimsTsRunner):
            inputs = cached_runner.pack_inputs(act_pack, weight_pack)
            if not cached_runner.validate_tactic(inputs, winner[1]):
                winner = None
                inputs = None
        pool = eligible
        if winner is None and len(eligible) > 1 and _stream_capturing(self.device):
            # A miss inside a CUDA-graph capture selects without the runners that
            # serve captured calls only for winners timed eagerly (see
            # _select_winner). Key that selection by the pool it chose from, never
            # the full pool: an eager call of this bucket must still select among
            # every eligible runner.
            pool = (
                tuple(
                    index
                    for index in eligible
                    if not getattr(
                        self.runners[index], "capture_requires_eager_selection", False
                    )
                )
                or eligible
            )
            winner_key = self._winner_key(act_pack, weight_pack, eligible, pool=pool)
            winner = self._winners.get(winner_key)
            if winner is not None and isinstance(
                cached_runner := winner[0], PrimsTsRunner
            ):
                inputs = cached_runner.pack_inputs(act_pack, weight_pack)
                if not cached_runner.validate_tactic(inputs, winner[1]):
                    winner = None
                    inputs = None
        if winner is None or self._retime_untimed_winner(winner):
            # The inputs packed for a cached winner may not suit the new one.
            inputs = None
            runners = [self.runners[index] for index in pool]
            winner = self._preferred_winner(act_pack, weight_pack, runners)
            if winner is None:
                selection_pack = (
                    act_pack
                    if selects_on_call_inputs()
                    else self._selection_pack(act_pack, runners)
                )
                winner = self._select_winner(selection_pack, weight_pack, runners)
            self._cache_winner(winner_key, winner)
        else:
            self._winners.move_to_end(winner_key)
        runner, tactic = winner
        self._last_winner_backend = runner.backend_key
        if inputs is None:
            inputs = runner.pack_inputs(act_pack, weight_pack)
        return runner.forward(
            inputs,
            tactic=tactic,
            **runner.launch_kwargs_for(inputs),
        )

    @flashinfer_api
    def warmup(
        self,
        act_pack: MoEActivationPack,
        weight_pack: MoEWeightPack,
        *,
        expert_load: Optional[Union[torch.Tensor, Sequence[float]]] = None,
        use_pack_values: bool = False,
    ) -> str:
        """Select and cache the winner for ``act_pack``'s bucket before capture.

        An optional hook for integrations: call it once per token count the
        framework will capture, before capturing, to select on representative
        routing rather than on what the first call happens to carry. The
        selection replaces any winner already cached for that bucket (a
        captured graph keeps the winner it recorded). Without the hook,
        ``__call__`` selects on its first call of a bucket, on synthetic
        serving-like inputs.

        It selects as that first call would. Outside
        ``flashinfer.autotune(True)``, a backend that prefers itself
        (``prefer_when_accepted``) and accepts the pack wins untimed, and
        ``expert_load`` and ``use_pack_values`` then have no effect; under
        ``autotune(True)`` every eligible backend is timed, that one included.

        Parameters
        ----------
        act_pack : MoEActivationPack
            A pack with the geometry of the calls to serve: token count,
            routing input mode, dtypes and strides, and the routing bias.
            Its values are used only with ``use_pack_values=True``.
        weight_pack : MoEWeightPack
            The expert weights the calls will use.
        expert_load : torch.Tensor or sequence of float, optional
            Relative load of each global expert (``[routing.num_experts]``),
            e.g. a histogram of the experts served traffic selected. The
            synthetic routing then draws each token's ``top_k`` distinct
            experts in proportion to it (Gumbel top-k) instead of uniformly;
            for ``FromLogits`` the drawn experts get high logits, so the
            kernel's router selects them whatever the method. Grouped
            DeepSeekV3 routing draws ``topk_group`` groups first.
        use_pack_values : bool
            Time the candidates on ``act_pack``'s own activations and routing,
            e.g. logits recorded from served traffic, instead of synthetic
            values. Exclusive with ``expert_load``.

        Both apply only when the candidates are timed (see above).

        Returns
        -------
        str
            The backend key of the selected winner.

        Raises
        ------
        RuntimeError
            Inside a CUDA-graph capture on the layer's device: selection times
            the candidates and must run before capture.
        ValueError
            For a malformed ``expert_load``, both ``expert_load`` and
            ``use_pack_values``, or a token count above the layer's ceiling.
        NotImplementedError
            If no usable backend supports this pack's ``routing_input_mode``.
        """
        if _stream_capturing(self.device):
            raise RuntimeError(
                "MoELayer.warmup times the candidate backends and cannot run "
                "inside a CUDA-graph capture; call it before capturing."
            )
        if use_pack_values and expert_load is not None:
            raise ValueError("Pass expert_load or use_pack_values=True, not both.")
        validate_expert_load(expert_load, self.config.routing)
        eligible = self._eligible_runners(act_pack, weight_pack)
        runners = [self.runners[index] for index in eligible]
        # As on a first call: a preferred backend that accepts the pack wins
        # untimed outside autotune(True) (it is not timed on the synthetic pack
        # against the others), and under autotune(True) every backend is timed.
        winner = self._preferred_winner(act_pack, weight_pack, runners)
        if winner is None:
            selection_pack = (
                act_pack
                if use_pack_values
                else self._selection_pack(act_pack, runners, expert_load=expert_load)
            )
            winner = self._select_winner(selection_pack, weight_pack, runners)
        self._cache_winner(self._winner_key(act_pack, weight_pack, eligible), winner)
        return winner[0].backend_key

    def _winner_key(
        self,
        act_pack,
        weight_pack,
        eligible: tuple[int, ...],
        *,
        pool: Optional[tuple[int, ...]] = None,
    ) -> tuple:
        """Winner-cache key of a call: (token bucket, activation width, routing
        mode, candidate pool, Prims-TS layout, bias and finalization modes).

        The pool is ``eligible`` unless a selection inside a CUDA-graph capture
        chose from a reduced ``pool`` (see ``__call__``); the bucket and the
        Prims-TS modes are always those of the ``eligible`` runners."""
        runners = [self.runners[index] for index in eligible]
        bucket = map_to_hybrid_bucket(
            act_pack.num_tokens, self.config.execution.tune_max_num_tokens
        )
        # Frost's bounded decode tactics can require exactly T=4 or T=8.
        # Sharing their winner with T=3 or T=5..7 is not a valid specialization.
        # Other candidate pools retain hybrid bucketing; Frost admits at most
        # eight token counts, so exact keys remain bounded.
        if any(isinstance(runner, FrostLowLatencyRunner) for runner in runners):
            bucket = act_pack.num_tokens
        # Candidate positions distinguish different options for the same backend
        # and prevent changing weight views or shape eligibility from reusing a winner.
        # Prims-TS derives the layout from the current weight pack. Rubin's
        # fused-only tactics also depend on the effective finalization mode.
        prims_modes = tuple(
            (
                runner._weight_layout(view := weight_pack.get_view(runner.backend_key)),
                runner._expert_bias_key(view),
                runner._effective_fused_finalize(
                    zero_rows_without_local_expert=act_pack.zero_rows_without_local_expert
                ),
            )
            for runner in runners
            if isinstance(runner, PrimsTsRunner)
        )
        return (
            bucket,
            act_pack.hidden_states_q.shape[1],
            act_pack.routing_input_mode,
            eligible if pool is None else pool,
            prims_modes,
        )

    def _cache_winner(self, winner_key: tuple, winner: Tuple[_RunnerT, Any]) -> None:
        self._winners[winner_key] = winner
        self._winners.move_to_end(winner_key)
        if len(self._winners) > 128:
            self._winners.popitem(last=False)

    def _selection_pack(
        self,
        act_pack: MoEActivationPack,
        runners: List[_RunnerT],
        *,
        expert_load: Optional[Union[torch.Tensor, Sequence[float]]] = None,
    ) -> MoEActivationPack:
        """The pack ``_select_winner`` times the candidates on.

        A serving-like synthetic pack (``selection.representative_pack``),
        except with a single candidate (no cross-backend timing; its tactic
        choice never reads the pack's values) and inside a CUDA-graph capture
        on the layer's device, where nothing may be generated into the caller's
        graph (``_select_winner`` times nothing there).
        """
        if len(runners) < 2 or not isinstance(act_pack, MoEActivationPack):
            return act_pack
        if _stream_capturing(self.device):
            return act_pack
        return representative_pack(
            act_pack,
            self.config.routing,
            self.config.quant.activation,
            expert_load=expert_load,
        )

    def _eligible_runners(self, act_pack, weight_pack) -> tuple[int, ...]:
        ceiling = self.config.execution.tune_max_num_tokens
        if act_pack.num_tokens > ceiling:
            raise ValueError(
                f"num_tokens={act_pack.num_tokens} exceeds "
                f"tune_max_num_tokens={ceiling}. "
                f"Reconstruct MoELayer with a larger ceiling."
            )

        # Only runners that can execute this pack's routing input mode compete.
        # Not every backend has an in-kernel router (CuteDSL is pre-routed-only),
        # so a FromLogits pack must never reach an incapable runner — neither
        # here nor via a winner cached under the other mode, hence the
        # mode-qualified cache key below.
        mode = act_pack.routing_input_mode
        eligible = tuple(
            index
            for index, runner in enumerate(self.runners)
            if mode in runner.supported_routing_modes
            and runner.accepts(act_pack, weight_pack)
        )
        if not eligible:
            raise NotImplementedError(
                f"MoELayer: none of the usable backends "
                f"{[r.backend_key for r in self.runners]} support "
                f"routing_input_mode={mode!r} with these input/weight packs."
            )

        return eligible

    def _tuning_candidates(self, act_pack, weight_pack):
        """Enumerate tactics on the actual inputs without compute-only selection."""
        from ..autotuner.autotuner import (
            OptimizationProfile,
            StaticDim,
            _tactic_to_json_hashable,
        )

        candidates = []
        eligible = self._eligible_runners(act_pack, weight_pack)
        for index in eligible:
            runner = self.runners[index]
            inputs = runner.pack_inputs(act_pack, weight_pack)
            profile = OptimizationProfile(
                [
                    [StaticDim(d) for d in t.shape]
                    if isinstance(t, torch.Tensor)
                    else [StaticDim(0)]
                    for t in inputs
                ],
                [None] * len(inputs),
            )
            tactics = [
                _tactic_to_json_hashable(tactic)
                for tactic in self.tuner._blocklist.filter(
                    f"moe_{runner.backend_key}",
                    runner,
                    runner.get_valid_tactics(inputs, profile),
                )
            ]
            candidates.append(
                {
                    "runner": self._tuning_runner_ids[index],
                    "backend": runner.backend_key,
                    "implementation": type(runner).__name__,
                    "extras": runner.get_cache_key_extras(inputs),
                    "tactics": tactics,
                }
            )
        return candidates

    def _stored_selection_runner(self, act_pack, weight_pack, backend_index):
        """The runner of a stored selection, or ``None`` when that runner
        re-checks a stored selection (``stored_selection_requires_accepts``)
        and no longer accepts the call, e.g. the specialized backend while
        ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1``."""
        runner = self.runners[self._tuning_runner_ids.index(backend_index)]
        if getattr(runner, "stored_selection_requires_accepts", False) and not (
            act_pack.routing_input_mode in runner.supported_routing_modes
            and runner.accepts(act_pack, weight_pack)
        ):
            return None
        return runner

    def _prepare_tactic(self, act_pack, weight_pack, selection):
        from ..autotuner.autotuner import OptimizationProfile, StaticDim

        backend_index, tactic = selection
        runner = self._stored_selection_runner(act_pack, weight_pack, backend_index)
        if runner is None:
            return  # _run_tactic selects among the runners that accept the call
        inputs = runner.pack_inputs(act_pack, weight_pack)
        profile = OptimizationProfile(
            [
                [StaticDim(d) for d in t.shape]
                if isinstance(t, torch.Tensor)
                else [StaticDim(0)]
                for t in inputs
            ],
            [None] * len(inputs),
        )
        kwargs = runner.launch_kwargs_for(inputs)
        if not runner.precompile_tactics(inputs, [tactic], profile, **kwargs):
            runner.forward(inputs, tactic=tactic, do_preparation=True, **kwargs)

    def _run_tactic(self, act_pack, weight_pack, selection):
        """Pack and execute an already selected runner/tactic.

        A runner that no longer accepts the call (see
        ``_stored_selection_runner``) does not run it; the call is selected as
        in ``__call__`` instead.
        """
        backend_index, tactic = selection
        runner = self._stored_selection_runner(act_pack, weight_pack, backend_index)
        if runner is None:
            return self(act_pack, weight_pack)
        inputs = runner.pack_inputs(act_pack, weight_pack)
        return runner.forward(inputs, tactic=tactic, **runner.launch_kwargs_for(inputs))

    def _autotuning(self) -> bool:
        """Whether ``flashinfer.autotune(True)`` is active."""
        return bool(getattr(self.tuner, "is_tuning_mode", False))

    def _preferred_winner(
        self,
        act_pack: MoEActivationPack,
        weight_pack: MoEWeightPack,
        runners: List[_RunnerT],
    ) -> Optional[Tuple[_RunnerT, Any]]:
        """The winner among the eligible ``runners`` that is taken untimed, if any,
        as a ``_PreferredWinner``.

        Outside ``autotune(True)``, the first eligible runner that sets
        ``prefer_when_accepted`` wins without cross-backend timing: it accepted
        the call, and a backend sets the flag only when its acceptance envelope
        is where it was measured faster than the other backends. Its tactic is
        still chosen by the autotuner, as for a single candidate. Returns
        ``None``, and the caller selects as before, under ``autotune(True)``,
        with a single candidate (never timed against another) and inside a
        CUDA-graph capture (see ``_select_winner``).
        """
        if len(runners) < 2 or self._autotuning() or _stream_capturing(self.device):
            return None
        for runner in runners:
            if getattr(runner, "prefer_when_accepted", False):
                return _PreferredWinner(
                    self._select_winner(act_pack, weight_pack, [runner])
                )
        return None

    def _retime_untimed_winner(self, winner: tuple) -> bool:
        """Whether a cached winner that was taken untimed must be selected again.

        Never inside a CUDA-graph capture, which cannot time anything. Outside
        one: a pick made inside a capture (``_CaptureWinner``) on the next
        call, and a preferred backend taken untimed (``_PreferredWinner``)
        under ``autotune(True)``, so that autotuning times every eligible
        backend.
        """
        if isinstance(winner, _CaptureWinner):
            return not _stream_capturing(self.device)
        if isinstance(winner, _PreferredWinner):
            return self._autotuning() and not _stream_capturing(self.device)
        return False

    def _select_winner(
        self,
        act_pack: MoEActivationPack,
        weight_pack: MoEWeightPack,
        runners: List[_RunnerT],
    ) -> Tuple[_RunnerT, Any]:
        """Tune each runner, then select by packing + forward GPU latency.

        ``act_pack`` is the pack the candidates are timed on (see
        ``_selection_pack``). ``bench_gpu_time`` gathers every timing sample
        across the default ``torch.distributed`` group (maximum per sample)
        when one is initialized, so ranks that select together compare the
        same medians and pick the same winner.

        Inside a CUDA-graph capture nothing is timed, tuned or precompiled:
        the first candidate is returned untimed, with its tactic looked up
        (``_capture_tactic``), as a ``_CaptureWinner``.
        """
        if _stream_capturing(self.device):
            # A winner-cache miss inside a CUDA-graph capture, where nothing
            # that synchronizes the device may run: timing the candidates,
            # profiling a tactic (also under autotune(True)) or precompiling
            # the bucket's variants. Runners that serve captured calls only for
            # winners timed eagerly (the specialized backend) step aside, and
            # the first remaining candidate in configured order is taken
            # untimed. It is marked, with one candidate as with several, so
            # that __call__ selects the bucket again on its next call outside
            # a capture, which tunes, times and precompiles it.
            runner = next(
                (
                    r
                    for r in runners
                    if not getattr(r, "capture_requires_eager_selection", False)
                ),
                runners[0],
            )
            inputs = runner.pack_inputs(act_pack, weight_pack)
            return _CaptureWinner((runner, self._capture_tactic(runner, inputs)))

        best_time_ms = float("inf")
        best_runner: Optional[_RunnerT] = None
        best_tactic: Any = -1
        best_inputs: Optional[List[torch.Tensor]] = None

        for runner in runners:
            inputs = runner.pack_inputs(act_pack, weight_pack)
            launch_kwargs = runner.launch_kwargs_for(inputs)
            # Per-runner tactic selection via autotuner
            _, tactic = self.tuner.choose_one(
                custom_op=_tuner_op(runner),
                runners=[runner],
                tuning_config=runner.tuning_config_for(inputs),
                inputs=inputs,
                **launch_kwargs,
            )
            # Still select the best tactic, but no cross-backend measurement
            # can change the winner when only one runner is eligible. Keep
            # the common winner preparation below before caching it.
            if len(runners) == 1:
                best_runner = runner
                best_tactic = tactic
                best_inputs = inputs
                break
            from ..testing.utils import bench_gpu_time

            def run_candidate(r=runner, t=tactic):
                packed_inputs = r.pack_inputs(act_pack, weight_pack)
                return r.forward(
                    packed_inputs, tactic=t, **r.launch_kwargs_for(packed_inputs)
                )

            # Measure packing + forward GPU time after warmup.
            times = bench_gpu_time(
                run_candidate,
                dry_run_iters=5,
                repeat_iters=30,
                use_cuda_graph=True,
            )
            t_ms = median(times)
            if t_ms < best_time_ms:
                best_time_ms = t_ms
                best_runner = runner
                best_tactic = tactic
                best_inputs = inputs

        assert best_runner is not None  # runners is non-empty (checked by caller)
        assert best_inputs is not None
        precompile = getattr(best_runner, "_precompile_bucket_variants", None)
        if precompile is not None:
            # cuTile has a finite set of JIT dispatch variants inside each
            # autotune bucket. Compile them as part of selecting that bucket's
            # winner so ordinary serving calls need no separate warmup API.
            precompile(best_inputs, best_tactic)
        return best_runner, best_tactic

    def _capture_tactic(self, runner: _RunnerT, inputs: List[torch.Tensor]) -> Any:
        """``runner``'s tactic for ``inputs`` inside a CUDA-graph capture.

        It is looked up as ``AutoTuner.choose_one`` does outside
        ``autotune(True)``: with the active ``autotune()`` overrides and
        measurement policy applied, the cached tactic, else the fallback
        (``-1``). It never profiles, also under ``autotune(True)``, where
        ``choose_one`` would profile on a cache miss and the autotuner refuses
        profiling during a capture. ``is_tuning_mode`` is left as it is: it is
        process-wide.
        """
        tuner = self.tuner
        custom_op = _tuner_op(runner)
        if custom_op in tuner._effective_skip_ops:
            return -1
        tuning_config = runner.tuning_config_for(inputs)
        with tuner._lock:
            if (
                tuner._override_tuning_buckets is not None
                or tuner._override_round_up
                or tuner._override_cuda_graph_profile_replays is not None
            ):
                tuning_config = tuner._apply_tuning_overrides(tuning_config)
            measure_policy = tuner._effective_measure_policy
            if measure_policy is not None:
                tuning_config = tuner._apply_measure_policy(
                    tuning_config, measure_policy
                )
            _, _, tactic, _ = tuner.search_cache(
                custom_op,
                [runner],
                tuple(tuner._get_input_sizes(inputs)),
                tuning_config,
                inputs=inputs,
            )
        return tactic

    # ---- Introspection helpers ---------------------------------------------

    @property
    def winner_backend(self) -> Optional[str]:
        """Backend key selected on the most recent call, or None before first call."""
        return self._last_winner_backend

    def reset_winner(self) -> None:
        """Clear all cached per-bucket winners — next call re-tunes."""
        self._winners.clear()
        self._last_winner_backend = None
        # Runners that admit captured calls only for winners selected eagerly
        # (the specialized backend) forget those selections with the winners.
        for runner in self.runners:
            forget = getattr(runner, "forget_selections", None)
            if forget is not None:
                forget()

    def refresh_backends(self) -> None:
        """Refresh backend preparation and clear cached winners.

        Call outside CUDA Graph capture after changing compiler or artifact
        configuration. Backends with fixed preparation snapshots adopt the
        current configuration; active packed calls and captured graphs keep
        their existing resources. The next layer call selects a winner again.
        """
        self.reset_winner()
        seen = set()
        for runner in self.runners:
            if id(runner) in seen:
                continue
            seen.add(id(runner))
            refresh = getattr(runner, "refresh", None)
            if refresh is not None:
                refresh()
