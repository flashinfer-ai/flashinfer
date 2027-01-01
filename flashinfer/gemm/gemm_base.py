"""
Copyright (c) 2024 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import functools
from collections import Counter, OrderedDict
from contextlib import nullcontext
from contextvars import ContextVar
import logging
import os
import struct
import threading
import warnings
import weakref
from dataclasses import astuple, fields, replace
from enum import Enum
from types import SimpleNamespace
from typing import (
    Any,
    Callable,
    cast,
    FrozenSet,
    List,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from packaging.version import Version
import torch
import tvm_ffi

from flashinfer.trtllm_low_latency_gemm import trtllm_low_latency_gemm

from ..api_logging import flashinfer_api
from ..trace.templates.gemm import (
    batch_deepgemm_fp8_nt_groupwise_trace,
    bmm_bf16_trace,
    bmm_fp8_trace_dispatch,
    bmm_mxfp8_trace_dispatch,
    fp8_blockscale_gemm_sm90_trace,
    gemm_fp8_nt_groupwise_trace,
    group_gemm_fp8_nt_groupwise_contiguous_trace,
    mm_bf16_trace,
    mm_tf32_trace,
    mm_fp4_trace,
    mm_fp8_trace,
    mm_mxfp8_trace,
)
from ..trace.templates.attention import segment_gemm_run_trace
from ..trace.templates.page import tgv_gemm_sm100_trace
from ..autotuner import (
    AutoTuner,
    ConstraintSpec,
    DynamicDim,
    DynamicTensorSpec,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
    autotune_max_candidates,
    cake_auto_candidate_open,
    is_in_profile_measurement,
)
from ..autotuner.initializers import autotuner_initializer_empty
from ..fused_moe.utils import (
    get_hybrid_num_tokens_buckets,
    map_to_hybrid_bucket_uncapped,
)
from .gemm_mm_fp4_cute_dsl import (
    _SM100_SPLITK_KERNEL_TYPE,
    _blockscaled_fp4_sm120_cache_key_files,
    _blockscaled_mxfp8_gemm_cache_key_files,
    _compile_block_scaled_gemm,
    _blockscaled_mxfp8_sm107_cache_key_files,
    _mm_mxfp8_sm107_cache_key,
    _mm_mxfp8_sm120_cache_key,
    _mxfp8_blockscaled_kernel_disk_name,
    _mxfp8_sm107_kernel_disk_name,
    _mxfp8_sm120_kernel_disk_name,
    _mm_fp4_cache_key,
    make_mm_fp4_kernel,
    mm_fp4_l2_policy,
    _mm_mxfp8_cache_key,
    _mm_mxfp8_use_clc_scheduler,
    _prepare_alpha_for_launch,
    per_token_alpha_mode,
    precompile_mm_fp4_tactics,
)
from .gemm_bf16_cute_dsl_precompile import (
    bf16_cute_dsl_scheduled,
    precompile_bf16_cute_dsl_tactics,
)
from .gemm_mm_mxfp8_precompile import precompile_mm_mxfp8_tactics
from .mxfp8_smallm_sm107 import (
    SpecializedMxfp8SmallMRunner,
    dispatch_mm_mxfp8_specialized,
    specialized_mm_mxfp8_eligible,
)
from .gemm_mm_mxfp8_cute_dsl import (
    _b12x_gemm_mxfp8_requirement,
    _b12x_gemm_mxfp8_runner,
)
from ..experimental.cake_nvfp4_per_token.support import cake_mm_fp4_requirement
from .kernels.utils import (
    _CLUSTER_SHAPE_MN_CANDIDATES,
    _SM100_MMA_TILER_MN_CANDIDATES,
    _SM107_MXFP8_MMA_INST_SHAPE_K,
    _SM107_MXFP8_MMA_TILER_K,
    _check_sm12x_blockscaled_alignment,
    _get_sm107_mxfp8_tactics,
    _rank_mm_fp4_autotune_tactics,
    _MM_MXFP8_RANK_POLICY,
    _SM107_MXFP8_RANK_POLICY,
    _rank_mm_mxfp8_autotune_tactics,
    _rank_sm107_mxfp8_autotune_tactics,
    _select_sm100_mm_fp4_cute_dsl_tactic,
    _select_sm107_mm_fp4_cute_dsl_tactic,
    _select_sm107_mm_mxfp8_cute_dsl_tactic,
)
from ..utils import (
    device_support_pdl,
    get_device_index,
    get_device_properties,
    get_device_sm_count,
    get_native_fp4_dtype,
    get_sm_budget,
    is_sm100a_supported,
    is_sm100f_supported,
    is_sm120a_supported,
    is_sm12x_supported,
    LibraryError,
    sm_budget_cache_key,
    backend_requirement,
    supported_compute_capability,
)
from ..jit.gemm import gen_gemm_sm90_module
from ..jit.gemm import gen_gemm_module
from ..jit.gemm import gen_gemm_sm100_module
from ..jit.gemm import gen_gemm_sm120_module
from ..jit.gemm import gen_gemm_sm120_module_cutlass_fp4
from ..jit.gemm import gen_gemm_sm100_module_cutlass_fp4
from ..jit.gemm import gen_gemm_sm103_module_cutlass_fp4
from ..jit.gemm import gen_gemm_sm100_module_cutlass_fp8
from ..jit.gemm import gen_gemm_sm100_module_cutlass_mxfp8
from ..jit.gemm import gen_gemm_sm120_module_cutlass_mxfp8
from ..jit.gemm import gen_gemm_sm100_module_cutlass_bf16
from ..jit.gemm import gen_blackwell_bf16_bmm_module
from ..jit.cake_program import CAPABILITY_TARGET
from ..cake_locality import tensor_homing as _cake_tensor_homing
from . import cake_bf16_lm_head_gemm as _cake_lm_head_gemm
from . import cake_fp8_e4m3_e5m2_decode_gemm as _cake_fp8_decode_gemm
from . import cake_mxfp8_decode_gemm as _cake_mxfp8_decode_gemm
from ..jit.gemm import gen_mm_bf16_cublaslt_module
from ..jit.gemm import gen_trtllm_gen_gemm_module
from ..jit.gemm import gen_tgv_gemm_sm10x_module
from ..jit.gemm import gen_deepgemm_sm100_module
from ..jit.cpp_ext import get_cuda_version
from ..jit.gemm import gen_fp8_blockscale_gemm_sm90_module
from ..tllm_enums import DtypeTrtllmGen, SfLayout
from .routergemm import get_tinygemm2_module


_MIN_B12X_CUDA_VERSION = Version("12.9")

logger = logging.getLogger(__name__)

CUDNN_AVAILABLE = False
try:
    import cudnn

    CUDNN_AVAILABLE = True
except ImportError:
    pass
except OSError as e:
    error_msg = str(e).lower()
    is_lib_missing = any(ext in error_msg for ext in [".so", ".dll"])
    if not is_lib_missing:
        raise

# Check for CuTe-DSL availability
CUTE_DSL_AVAILABLE = False
try:
    from ..cute_dsl import is_cute_dsl_available

    CUTE_DSL_AVAILABLE = is_cute_dsl_available()
except ImportError:
    pass


from ..jit.cubin_loader import setup_cubin_loader
from ..utils import (
    _configure_cudnn_compiled_cache,
    _get_stream_cache_buf,
    determine_gemm_backend,
    get_indptr,
    is_float8,
    register_custom_op,
    register_fake_op,
    get_compute_capability,
)

# cuDNN's cuBLASLt matmul engine (plan candidate 0) asks for a flat 32 MiB + 256 B
# on SM90+ for every shape, so 32 MiB grew this buffer on the very first GEMM.
DEFAULT_WORKSPACE_SIZE = 40 * 1024 * 1024


class CudnnCaptureUnsafeError(RuntimeError):
    """A cuDNN GEMM step that is unsafe under CUDA graph capture was reached.

    The runners re-raise this base type instead of retrying with tactic=-1.
    """


class CudnnWorkspaceTooSmallInCaptureError(CudnnCaptureUnsafeError):
    """The shared GEMM workspace was too small during CUDA graph capture."""


def _gemm_workspace_at_least(workspace: torch.Tensor, size: int) -> torch.Tensor:
    """Return a workspace of at least ``size`` bytes, never moving ``workspace``.

    ``workspace`` is shared process-wide, including with already-captured graphs.
    ``resize_()`` would free its storage and leave those graphs replaying against a
    recycled pointer (#4549), so hand back a call-local buffer instead.
    """
    if workspace.numel() >= size:
        return workspace

    # A call-local buffer would come from the capturing graph's private pool.
    if torch.cuda.is_current_stream_capturing():
        raise CudnnWorkspaceTooSmallInCaptureError(
            f"cuDNN needs a {size} byte GEMM workspace but the shared buffer is "
            f"only {workspace.numel()} bytes, and growing or replacing it under "
            f"CUDA graph capture is unsafe. Raise DEFAULT_WORKSPACE_SIZE above "
            f"{size} and call this shape once eagerly before capturing, or use "
            "another GEMM backend."
        )

    warnings.warn(
        f"cuDNN asked for a {size} byte GEMM workspace, larger than the shared "
        f"{workspace.numel()} byte buffer; falling back to a per-call allocation.",
        stacklevel=2,
    )
    return torch.empty(size, dtype=torch.uint8, device=workspace.device)


# sizeof(cublasLtMatmulAlgo_t) = uint64_t[8] = 64 bytes.
# Shared by cuBLAS FP8, cuBLASLt BF16, and any other cuBLASLt-based runners.
_CUBLASLT_ALGO_BYTES = 64
_CUBLASLT_MAX_ALGOS = 100
# Counts launches where cuBLASLt rejected the tuned descriptor for the actual
# problem and the heuristic default ran instead.  A non-zero count means
# "reported as tuned, executed untuned" -- benchmarks and tests read it to tell
# a real tuned hit from a rematerialization.  Keyed by descriptor.
_CUBLASLT_TACTIC_REMATERIALIZED: "Counter[tuple]" = Counter()
_CUBLASLT_REMATERIALIZE_WARNED: set = set()
_CUBLASLT_ALGO_FORMAT = "8Q"
_CUBLASLT_ALGO_CACHE_MAX = 256
_CUBLASLT_ALGO_IDENTITY_FIELDS = 10


class _CublasltAlgoCache:
    """Candidate descriptors per bucketed problem, shared by a runner class.

    The runner factories are memoized, so the cache is process-lived: it is
    bounded (a serving process walks many problems) and locked (runners are
    shared across threads; a lookup must not race an eviction). Enumeration
    itself stays outside the lock.
    """

    def __init__(self, max_entries: int = _CUBLASLT_ALGO_CACHE_MAX):
        self._entries: "OrderedDict[tuple, tuple[List[tuple], dict]]" = OrderedDict()
        self._lock = threading.Lock()
        self._max_entries = max_entries

    def get(self, key: tuple) -> Optional[tuple[List[tuple], dict]]:
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
            return cached

    def put(self, key: tuple, tactics: List[tuple], identities=None) -> None:
        with self._lock:
            # Publish descriptors and identities as one immutable snapshot.
            identity_map = identities or {}
            self._entries[key] = (tactics, identity_map)
            if len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)


def _cublaslt_device_key(device: torch.device) -> tuple:
    """Device identity for the algo cache: the index and the architecture,
    so a descriptor enumerated on one GPU is never offered on another."""
    major, minor = get_compute_capability(device)
    return (device.index, major, minor)


def _cublaslt_algos_to_tactics(algo_buf: torch.Tensor, count: int) -> List[tuple]:
    """Split ``count`` serialized ``cublasLtMatmulAlgo_t`` into tactics.

    A cuBLASLt tactic is the algorithm descriptor itself, as a tuple of its
    eight uint64 words. Unlike a position in the heuristic's list, which is
    ranked per problem, it names the same algorithm at every M and survives
    the JSON round-trip of the autotune caches.
    """
    raw = algo_buf[: count * _CUBLASLT_ALGO_BYTES].numpy().tobytes()
    return list(struct.iter_unpack(_CUBLASLT_ALGO_FORMAT, raw))


def _is_cublaslt_algo_tactic(tactic) -> bool:
    return (
        isinstance(tactic, tuple)
        and len(tactic) == 8
        and all(isinstance(word, int) and 0 <= word < 1 << 64 for word in tactic)
    )


@functools.lru_cache(maxsize=4096)
def _cublaslt_algo_tensor(tactic: tuple) -> torch.Tensor:
    """The CPU byte buffer the cuBLASLt ``run_with_descriptor`` entry points take."""
    return torch.frombuffer(
        bytearray(struct.pack(_CUBLASLT_ALGO_FORMAT, *tactic)), dtype=torch.uint8
    )


def _cublaslt_algo_arg(tactic) -> Optional[torch.Tensor]:
    """Map a cuBLASLt tactic to the descriptor argument; ``None`` runs the heuristic default."""
    if tactic == -1:
        return None
    if not _is_cublaslt_algo_tactic(tactic):
        raise ValueError(
            "cuBLASLt tactics are -1 or a cublasLtMatmulAlgo_t descriptor "
            f"(a tuple of eight uint64 words), got {tactic!r}."
        )
    return _cublaslt_algo_tensor(tactic)


def _check_cublaslt_descriptor_ran(used_descriptor: int, tactic) -> None:
    """Account for a descriptor that did not apply to the problem it was run on.

    During profiling the descriptor is disqualified: raising makes the
    autotuner record ``inf`` for it instead of timing the heuristic default
    under its name.  Outside profiling the heuristic default has already run
    (e.g. the descriptor was tuned at another M of the bucket, or persisted by
    another cuBLASLt); the launch is counted in
    ``_CUBLASLT_TACTIC_REMATERIALIZED`` and warned about once per descriptor,
    so a launch reported as tuned but executed untuned leaves a trace.

    The heuristic default itself (``tactic == -1``) is never a rejected
    descriptor: the autotuner times it as a candidate of its own (the default
    races the tuned tactics in ``autotune_v2`` contexts).
    """
    if tactic == -1 or used_descriptor:
        return
    if is_in_profile_measurement():
        raise RuntimeError(
            f"cuBLASLt algorithm {tactic!r} does not apply to the profiled problem."
        )
    _CUBLASLT_TACTIC_REMATERIALIZED[tactic] += 1
    if tactic not in _CUBLASLT_REMATERIALIZE_WARNED:
        _CUBLASLT_REMATERIALIZE_WARNED.add(tactic)
        warnings.warn(
            f"cuBLASLt rejected the tuned algorithm {tactic!r} for this problem; "
            "the heuristic default ran instead, so this launch is NOT running "
            "the tuned algorithm.  Tune this shape, or narrow the tuning buckets.",
            stacklevel=3,
        )


# Error messages
CUDNN_FP4_MXFP4_SM120_CUDNN_VERSION_ERROR = "cudnn FP4 GEMM with mxfp4 quantization is not supported on SM120/SM121 with cuDNN backend version < 9.14.0."


def _match_sm_version(device: torch.device, sm_version: list[str]):
    major, minor = get_compute_capability(device)
    device_arch = f"{major * 10 + minor}"
    return device_arch in sm_version


class _CublasltGemmRunner(TunableRunner):
    """Shared cuBLASLt descriptor identity, deduplication, and resolution logic."""

    _cublaslt_label: str = "cuBLASLt"

    @staticmethod
    def _pointer_alignment(tensor: Optional[torch.Tensor]) -> int:
        if tensor is None:
            return 0
        address = tensor.data_ptr()
        return min(address & -address, 256)

    @staticmethod
    def _deduplicate_tactics_and_identities(
        algo_buf: torch.Tensor, identity_buf: torch.Tensor, count: int
    ) -> tuple[List[tuple], dict]:
        tactics = _cublaslt_algos_to_tactics(algo_buf, count)
        identities = (
            identity_buf[: count * _CUBLASLT_ALGO_IDENTITY_FIELDS]
            .view(-1, _CUBLASLT_ALGO_IDENTITY_FIELDS)
            .tolist()
        )
        unique_tactics = []
        identity_cache = {}
        seen_identities = set()
        for descriptor, identity in zip(tactics, identities, strict=True):
            identity = tuple(identity)
            if identity in seen_identities:
                continue
            seen_identities.add(identity)
            unique_tactics.append(descriptor)
            identity_cache[descriptor] = identity
        return unique_tactics, identity_cache

    def validate_tactic(self, inputs: List[torch.Tensor], tactic) -> bool:
        return tactic == -1 or _is_cublaslt_algo_tactic(tactic)

    def _get_algos_and_identities(
        self, inputs: List[torch.Tensor], *, algo_m=None
    ) -> tuple[List[tuple], dict]:
        raise NotImplementedError

    def _get_algo_identity_status(
        self,
        algo_tensor: torch.Tensor,
        identity_buf: torch.Tensor,
        workspace_bytes: int,
    ) -> int:
        raise NotImplementedError

    def _get_algos(self, inputs: List[torch.Tensor]) -> List[tuple]:
        return self._get_algos_and_identities(inputs)[0]

    def get_tactic_identity(self, inputs, tactic, *, algo_m=None):
        if tactic == -1 or not _is_cublaslt_algo_tactic(tactic):
            return tactic
        _, identity_cache = self._get_algos_and_identities(inputs, algo_m=algo_m)
        if tactic in identity_cache:
            return ("cublasLt", identity_cache[tactic])
        return ("cublasLt", self._read_algo_identity(inputs, tactic))

    def _read_algo_identity(self, inputs, tactic):
        identity_buf = torch.empty(
            _CUBLASLT_ALGO_IDENTITY_FIELDS, dtype=torch.int64, device="cpu"
        )
        status = self._get_algo_identity_status(
            _cublaslt_algo_tensor(tactic),
            identity_buf,
            inputs[5].numel() * inputs[5].element_size(),
        )
        if status < 0:
            raise RuntimeError(
                f"cuBLASLt {self._cublaslt_label} algorithm attribute "
                f"{-status - 1001} is unavailable"
            )
        return tuple(identity_buf.tolist())

    def can_resolve_tactic(self, inputs, tactic):
        return not torch.cuda.is_current_stream_capturing()

    def resolve_tactic(self, inputs, tactic):
        return self.resolve_tactic_for_profile(inputs, tactic, None)

    def resolve_tactic_for_profile(self, inputs, tactic, profile):
        if tactic == -1:
            return tactic
        # Use one snapshot for both directions. A winner already in this
        # bucket is local, even if another thread evicts the bucket next.
        # The winner key belongs to the profile's bucket, which may differ
        # from the runtime M used by the current call.
        algo_m = profile.get_opt_shapes()[0][-2] if profile is not None else None
        _, identities = self._get_algos_and_identities(inputs, algo_m=algo_m)
        if _is_cublaslt_algo_tactic(tactic):
            if tactic in identities:
                return tactic
            identity = self._read_algo_identity(inputs, tactic)
        else:
            identity = tuple(tactic)
        for descriptor, candidate in identities.items():
            if candidate == identity:
                return descriptor
        raise ValueError(
            f"Persisted cuBLASLt {self._cublaslt_label} tactic is unavailable"
        )

    def get_valid_tactics(
        self,
        inputs: List[torch.Tensor],
        profile: OptimizationProfile,
    ) -> List[tuple]:
        return self._get_algos(inputs)


@functools.cache
def get_gemm_module():
    module = gen_gemm_module().build_and_load()

    # Shared by every CublasFp8GemmRunner instance: candidate descriptors per
    # bucketed problem.
    algo_cache = _CublasltAlgoCache()

    def cublas_fp8_gemm_runner():
        class CublasFp8GemmRunner(_CublasltGemmRunner):
            _cublaslt_label = "FP8"

            def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
                # Must be synthesis-invariant: shapes are already in the
                # autotuner's input_shapes, with M bucketed; add only dtypes and
                # the bias alignment, which the candidate algorithms depend on
                # (profiling reuses the bias tensor, so it is invariant too).
                a, b, out = inputs[0], inputs[1], inputs[4]
                bias = self._bias(inputs)
                if bias is None:
                    return (a.dtype, b.dtype, out.dtype)
                return (a.dtype, b.dtype, out.dtype, self._pointer_alignment(bias))

            @staticmethod
            def _bias(inputs: List[torch.Tensor]) -> Optional[torch.Tensor]:
                # fp8_gemm_sm100 appends the bias only when one is given.
                return inputs[6] if len(inputs) > 6 else None

            def _get_algo_identity_status(
                self,
                algo_tensor: torch.Tensor,
                identity_buf: torch.Tensor,
                workspace_bytes: int,
            ) -> int:
                return module.bmm_fp8_get_algo_identity(
                    algo_tensor, identity_buf, workspace_bytes
                )

            def _get_algos_and_identities(
                self, inputs, *, algo_m=None
            ) -> tuple[List[tuple], dict]:
                # Keep the descriptor/identity snapshot local to this lookup: a
                # runner can be shared across problems and serving threads.
                # Map either the runtime M or the winner's profile M to
                # the same bucket used to enumerate its tuned tactics.
                a, b, scale_a, scale_b, out, workspace_buffer = inputs[:6]
                bias = self._bias(inputs)
                bucket_m = AutoTuner.get().get_effective_map_to_tuning_buckets(
                    _FP8_GEMM_SM100_TUNING_CONFIG
                )(a.shape[-2] if algo_m is None else algo_m)
                key = (
                    _cublaslt_device_key(a.device),
                    a.shape[0],
                    bucket_m,
                    b.shape[-1],
                    a.shape[-1],
                    a.dtype,
                    b.dtype,
                    out.dtype,
                    workspace_buffer.numel() * workspace_buffer.element_size(),
                    self._pointer_alignment(bias),
                )
                cached = algo_cache.get(key)
                if cached is not None:
                    return cached
                identity_buf = torch.empty(
                    _CUBLASLT_MAX_ALGOS * _CUBLASLT_ALGO_IDENTITY_FIELDS,
                    dtype=torch.int64,
                    device="cpu",
                )
                algo_buf = torch.empty(
                    _CUBLASLT_MAX_ALGOS * _CUBLASLT_ALGO_BYTES,
                    dtype=torch.uint8,
                    device="cpu",
                )
                count = module.bmm_fp8_get_algos(
                    a,
                    b,
                    out,
                    scale_a,
                    scale_b,
                    workspace_buffer,
                    algo_buf,
                    identity_buf,
                    bucket_m,
                    bias,
                )
                if count < 0:
                    raise RuntimeError(
                        f"cuBLASLt FP8 algorithm attribute {-count - 1001} is unavailable"
                    )
                unique_tactics, identity_cache = (
                    self._deduplicate_tactics_and_identities(
                        algo_buf, identity_buf, count
                    )
                )
                algo_cache.put(key, unique_tactics, identity_cache)
                return unique_tactics, identity_cache

            def forward(
                self,
                inputs: List[torch.Tensor],
                tactic=-1,
                do_preparation: bool = False,
                **kwargs,
            ) -> torch.Tensor:
                a, b, scale_a, scale_b, out, workspace_buffer = inputs[:6]
                bias = self._bias(inputs)
                if tactic == -1:
                    module.bmm_fp8(a, b, out, scale_a, scale_b, workspace_buffer, bias)
                    return out
                used_descriptor = module.bmm_fp8_run_with_descriptor(
                    a,
                    b,
                    out,
                    scale_a,
                    scale_b,
                    workspace_buffer,
                    _cublaslt_algo_arg(tactic),
                    bias,
                )
                _check_cublaslt_descriptor_ran(used_descriptor, tactic)
                return out

        return CublasFp8GemmRunner()

    # torch library for cutlass_segment_gemm

    @register_custom_op("flashinfer::cutlass_segment_gemm", mutates_args=("y"))
    def cutlass_segment_gemm(
        workspace_buffer: torch.Tensor,
        all_problems: torch.Tensor,
        x_data: torch.Tensor,
        w_data: torch.Tensor,
        y_data: torch.Tensor,
        x_ld: torch.Tensor,
        w_ld: torch.Tensor,
        y_ld: torch.Tensor,
        y: torch.Tensor,
        empty_x_data: torch.Tensor,
        weight_column_major: bool,
    ) -> None:
        module.cutlass_segment_gemm(
            workspace_buffer,
            all_problems,
            x_data,
            w_data,
            y_data,
            x_ld,
            w_ld,
            y_ld,
            empty_x_data,
            weight_column_major,
        )

    @register_fake_op("flashinfer::cutlass_segment_gemm")
    def _fake_cutlass_segment_gemm(
        workspace_buffer: torch.Tensor,
        all_problems: torch.Tensor,
        x_data: torch.Tensor,
        w_data: torch.Tensor,
        y_data: torch.Tensor,
        x_ld: torch.Tensor,
        w_ld: torch.Tensor,
        y_ld: torch.Tensor,
        y: torch.Tensor,
        empty_x_data: torch.Tensor,
        weight_column_major: bool,
    ) -> None:
        pass

    # Register the module
    _gemm_module = SimpleNamespace(
        cublas_fp8_gemm_runner=functools.lru_cache(maxsize=64)(cublas_fp8_gemm_runner),
        bmm_fp8_get_algos=module.bmm_fp8_get_algos,
        cutlass_segment_gemm=cutlass_segment_gemm,
    )

    return _gemm_module


def _is_contiguous_a_column_major_b(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether A is contiguous and B is column-major (B.T contiguous): the
    layout GEMM kernels that read both operands from their base pointers need."""
    return a.is_contiguous() and b.transpose(-2, -1).is_contiguous()


def _require_contiguous_a_column_major_b(
    a: torch.Tensor, b: torch.Tensor, backend: str
) -> None:
    if not _is_contiguous_a_column_major_b(a, b):
        raise ValueError(
            f"The {backend} backend requires a contiguous A and a column-major B "
            "(B.T contiguous)."
        )


def _cutlass_bf16_is_aligned(k: int, n: int, out_dtype: torch.dtype) -> bool:
    # The kernel computes out^T, so K and N are the contiguous dimensions of its
    # TMA operands; can_implement() rejects rows that are not 16-byte aligned.
    return k % 8 == 0 and n % (16 // out_dtype.itemsize) == 0


def _require_cutlass_bf16_alignment(k: int, n: int, out_dtype: torch.dtype) -> None:
    if not _cutlass_bf16_is_aligned(k, n, out_dtype):
        raise ValueError(
            "The CUTLASS backend requires K divisible by 8 and N divisible by "
            f"{16 // out_dtype.itemsize} for {out_dtype} output, got K={k} and N={n}."
        )


def _cublaslt_bf16_compute_dtype(out_dtype: torch.dtype) -> torch.dtype:
    """cuBLASLt writes FP16 output through an FP32 buffer and casts afterward."""
    return torch.float32 if out_dtype == torch.float16 else out_dtype


def _require_cublaslt_bf16_n_alignment(n: int, out_dtype: torch.dtype) -> None:
    # cuBLASLt's heuristic can return a miscomputing algorithm when the rows of
    # the buffer it writes are not 16-byte aligned (e.g. N=12 with bf16 output).
    # FP16 output is computed into an FP32 buffer, so check that buffer's dtype.
    buffer_dtype = _cublaslt_bf16_compute_dtype(out_dtype)
    alignment = 16 // buffer_dtype.itemsize
    if n % alignment != 0:
        raise ValueError(
            "The cuBLASLt backend requires N divisible by "
            f"{alignment} for {out_dtype} output, got N={n}."
        )


@supported_compute_capability([100, 103, 107])
def _cutlass_mm_bf16_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    pdl: bool = False,
    backend: Literal[
        "cudnn", "cutlass", "tgv", "cublaslt", "tinygemm", "auto"
    ] = "cudnn",
    batch_invariant: bool = False,
    tactic: Optional[int] = None,
):
    if bias is not None:
        raise ValueError(
            "You cannot use the CUTLASS backend with a bias. Use the TGV backend instead."
        )
    if pdl and backend != "auto":
        # No PDL launch: backend="auto" keeps CUTLASS as a pdl=True candidate
        # that runs without PDL, but naming it with pdl=True is an error.
        raise ValueError(
            "The CUTLASS backend does not support PDL. Use the TGV backend instead."
        )
    _require_contiguous_a_column_major_b(a, b, "CUTLASS")

    _validate_bf16_output_dtype(out_dtype)
    _require_cutlass_bf16_alignment(
        a.shape[-1], b.shape[-1], out.dtype if out is not None else out_dtype
    )

    return True


# cuBLASLt supports BF16 GEMM on SM80+.
@supported_compute_capability([80, 86, 87, 89, 90, 100, 103, 107, 110, 120, 121])
def _cublaslt_mm_bf16_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    pdl: bool = False,
    backend: Literal["cudnn", "cutlass", "tgv", "cublaslt", "auto"] = "cudnn",
    batch_invariant: bool = False,
    tactic: Optional[int] = None,
):
    if bias is not None:
        if out_dtype != torch.bfloat16:
            raise ValueError("cuBLASLt fused bias requires bfloat16 output.")
        if bias.shape != (b.shape[1],):
            raise ValueError(
                f"cuBLASLt bias must have shape {(b.shape[1],)}, got {bias.shape}."
            )
        if bias.device != a.device:
            raise ValueError("cuBLASLt bias must be on the same CUDA device as A.")
        if not bias.is_contiguous():
            raise ValueError("cuBLASLt bias must be contiguous.")
    if pdl and backend != "auto":
        # No PDL launch: backend="auto" keeps cuBLASLt as a pdl=True candidate
        # that runs without PDL, but naming it with pdl=True is an error.
        raise ValueError(
            "The cuBLASLt backend does not support PDL. Use the TGV backend instead."
        )
    _require_contiguous_a_column_major_b(a, b, "cuBLASLt")
    _validate_bf16_output_dtype(out_dtype)
    _require_cublaslt_bf16_n_alignment(
        b.shape[1], out.dtype if out is not None else out_dtype
    )

    return True


@supported_compute_capability([80, 86, 87, 89, 90, 100, 103, 107, 110, 120, 121])
def _cudnn_mm_bf16_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    pdl: bool = False,
    backend: Literal[
        "cudnn", "cutlass", "tgv", "cublaslt", "tinygemm", "auto"
    ] = "cudnn",
    batch_invariant: bool = False,
    tactic: Optional[int] = None,
):
    _validate_bf16_output_dtype(out_dtype)
    return _cudnn_available_or_raise_for_backend(backend)


def _require_tma_bf16_k_alignment(backend: str, k: int) -> None:
    """Check for those gemm BF16 backends like TGV and TTinyGEMM
    that use TMA.
    TMA requires that stride is multiple of 16.
    Since we use BF16 then each element uses 2 bytes.
    Then K * 2 must be multiple of 16 => K must be multiple of 8.
    This is why we check here against 8.
    """
    if k % 8 != 0:
        raise ValueError(
            f"The {backend} backend requires K divisible by 8 for 16-bit operands, got K={k}."
        )


def _check_tgv_bf16_available(device: torch.device) -> None:
    """Verify the TGV CuTeDSL backend dependency and architecture support."""
    if _TGV_DEBUG_USE_CPP:
        return
    from ..cute_dsl.availability import (
        is_cute_dsl_arch_supported,
        is_cute_dsl_available,
    )

    if not is_cute_dsl_available():
        raise LibraryError(
            "TGV backend defaults to the CuTeDSL (cute_ext) implementation, "
            "which requires nvidia-cutlass-dsl. Install it with "
            "`pip install 'nvidia-cutlass-dsl[cu13]'` or flip "
            "_TGV_DEBUG_USE_CPP in flashinfer/gemm/gemm_base.py."
        )
    major, minor = get_compute_capability(device)
    if not is_cute_dsl_arch_supported(major, minor):
        raise LibraryError(
            "TGV CuTeDSL backend requires nvidia-cutlass-dsl with "
            f"SM{major * 10 + minor} support."
        )


def _validate_tgv_bf16_tactic(k: int, device: torch.device, tactic: Any) -> None:
    """Validate an explicit ``backend="tgv"`` tactic without allocating tensors."""
    _require_tma_bf16_k_alignment("TGV", k)
    _check_tgv_bf16_available(device)
    if not isinstance(tactic, int) or isinstance(tactic, bool) or tactic < 0:
        raise ValueError(f"TGV tactic {tactic!r} is not valid on {device}.")
    try:
        from .kernels.tgv_gemm_cute_ext import get_tgv_cute_ext_valid_tactics
    except ImportError as e:
        raise LibraryError(
            "TGV CuTeDSL backend requires nvidia-cutlass-dsl with cutlass.experimental."
        ) from e

    if tactic not in get_tgv_cute_ext_valid_tactics(device):
        raise ValueError(f"TGV tactic {tactic} is not valid on {device}.")


@supported_compute_capability([100, 103, 107])
def _tgv_gemm_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    pdl: bool = False,
    backend: Literal[
        "cudnn", "cutlass", "tgv", "cublaslt", "tinygemm", "auto"
    ] = "cudnn",
    batch_invariant: bool = False,
    tactic: Optional[int] = None,
):
    # FP32 output only when TGV is named, so backend="auto" keeps its candidates.
    if out_dtype != torch.bfloat16 and not (
        out_dtype == torch.float32 and backend == "tgv"
    ):
        raise ValueError(
            "The TGV backend supports bfloat16 output, and float32 output with backend='tgv'. Use the CUTLASS or cuDNN backend instead."
        )
    try:
        if tactic is not None:
            _validate_tgv_bf16_tactic(a.shape[-1], a.device, tactic)
            return True
        _require_tma_bf16_k_alignment("TGV", a.shape[-1])
        _check_tgv_bf16_available(a.device)
    except LibraryError:
        if backend == "auto":
            return False
        raise
    return True


def _cute_dsl_bf16_tactic_families(device: torch.device) -> frozenset[str]:
    """Return the low-M CuTe-DSL BF16 tactic families served on ``device``.

    Single source of truth shared by ``_cute_dsl_bf16_runners``,
    ``_cute_dsl_mm_bf16_requirement``, explicit-tactic dispatch, and
    ``is_mm_bf16_tactic_supported``.
    """
    from .. import utils as _utils
    from ..cute_dsl.availability import (
        is_cute_dsl_arch_supported,
        is_cute_dsl_available,
    )

    major, minor = _utils.get_compute_capability(device)
    if not mm_bf16.is_backend_supported("cute-dsl", major * 10 + minor):
        return frozenset()
    if not is_cute_dsl_available() or not is_cute_dsl_arch_supported(major, minor):
        return frozenset()
    if is_sm100a_supported(device):
        return frozenset({"direct", "warp_splitk", "splitk"})
    if is_sm120a_supported(device):
        # Cluster Split-K needs tcgen05, which SM120 lacks.
        return frozenset({"direct", "warp_splitk"})
    return frozenset()


def _parse_cute_dsl_bf16_tactic(tactic: Any, device: torch.device):
    """Parse an explicit ``backend="cute-dsl"`` tactic into ``(family, module, parsed)``.

    Accepts ``SplitKTactic`` (4-tuple, M <= 256), ``WarpSplitKTactic``
    (5-tuple, M <= 32), or ``DirectTactic`` (3-tuple, M <= 32), and verifies
    that ``device`` serves that tactic family.
    """
    from ..cute_dsl.availability import is_cute_dsl_available

    if not is_cute_dsl_available():
        raise LibraryError("CuTeDSL BF16 explicit tactics require nvidia-cutlass-dsl.")

    supported_families = _cute_dsl_bf16_tactic_families(device)
    if not supported_families:
        raise ValueError(
            f"CuTeDSL BF16 explicit tactics are not supported on {device}."
        )

    try:
        from .kernels import (
            dense_bf16_gemm_direct as direct,
            dense_bf16_gemm_sm100_splitk as cluster,
            dense_bf16_gemm_warp_splitk as warp,
        )
    except ImportError as exc:
        raise LibraryError(
            f"CuTeDSL BF16 explicit tactics require a compatible nvidia-cutlass-dsl: {exc}"
        ) from exc

    is_int_seq = isinstance(tactic, (tuple, list)) and all(
        isinstance(x, int) and not isinstance(x, bool) for x in tactic
    )

    families: tuple[tuple[str, int, Any, Any], ...] = (
        ("direct", 3, direct, direct.DirectTactic),
        ("splitk", 4, cluster, cluster.SplitKTactic),
        ("warp_splitk", 5, warp, warp.WarpSplitKTactic),
    )
    matched: Optional[tuple[str, Any, Any]] = None
    for name, arity, mod, tactic_cls in families:
        if isinstance(tactic, tactic_cls):
            values = tuple(getattr(tactic, f.name) for f in fields(tactic))
            if not all(isinstance(x, int) and not isinstance(x, bool) for x in values):
                raise ValueError(
                    f"CuTeDSL BF16 {tactic_cls.__name__} fields must be ints, got {tactic!r}."
                )
            matched = (name, mod, tactic)
            break
        if is_int_seq and len(tactic) == arity:
            matched = (name, mod, tactic_cls(*tactic))
            break

    if matched is None:
        raise ValueError(
            "CuTeDSL BF16 tactic must be a SplitKTactic (4-tuple), "
            f"WarpSplitKTactic (5-tuple), or DirectTactic (3-tuple), got {tactic!r}."
        )

    name, mod, parsed = matched
    if name not in supported_families:
        raise ValueError(
            f"CuTeDSL BF16 {name!r} tactics are not supported on {device}."
        )
    return name, mod, parsed


def _validate_cute_dsl_bf16_tactic(
    m: int,
    n: int,
    k: int,
    has_bias: bool,
    device: torch.device,
    tactic: Any,
) -> None:
    """Validate an explicit ``backend="cute-dsl"`` tactic without allocating tensors."""
    family, mod, parsed = _parse_cute_dsl_bf16_tactic(tactic, device)
    if family == "direct" and has_bias:
        raise ValueError("CuTeDSL direct GEMM does not support bias.")
    if family == "splitk":
        device_index = (
            torch.cuda.current_device() if device.index is None else device.index
        )
        mod.validate_tactic(
            parsed, m, n, k, smem_capacity=mod._smem_capacity_bytes(device_index)
        )
        return
    with torch.cuda.device(device):
        mod.validate_tactic(parsed, m, n, k)


def is_mm_bf16_tactic_supported(
    backend: str,
    tactic: Any,
    m: int,
    n: int,
    k: int,
    *,
    has_bias: bool = False,
    device: Optional[Union[torch.device, int, str]] = None,
) -> bool:
    """Return whether ``mm_bf16(..., backend=backend, tactic=tactic)`` is supported.

    Checks backend availability, compute capability, device-supported tactic
    families, shape alignment, and tactic validity for ``backend="tgv"`` and
    ``backend="cute-dsl"`` (accepting ``SplitKTactic``, ``WarpSplitKTactic``,
    ``DirectTactic``, or their corresponding int tuples) without allocating
    tensors or launching kernels. Intended for serving frameworks that filter
    or validate static tactic tables ahead of time (e.g. at model init).
    """
    if m <= 0 or n <= 0 or k <= 0:
        return False
    if backend not in ("tgv", "cute-dsl"):
        return False
    if not torch.cuda.is_available():
        return False
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.type != "cuda":
        return False
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())

    major, minor = get_compute_capability(dev)
    if not mm_bf16.is_backend_supported(backend, major * 10 + minor):
        return False

    if backend == "tgv":
        try:
            _validate_tgv_bf16_tactic(k, dev, tactic)
        except (ValueError, LibraryError):
            return False
        return True

    if k % 128 != 0:
        return False
    try:
        _validate_cute_dsl_bf16_tactic(m, n, k, has_bias, dev, tactic)
    except (ValueError, LibraryError):
        return False
    return True


def _run_cute_dsl_bf16_explicit_tactic(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
    pdl: bool,
    tactic: Any,
) -> torch.Tensor:
    family, mod, parsed = _parse_cute_dsl_bf16_tactic(tactic, a.device)
    if family == "splitk":
        return mod.run_splitk_dense(a, b, bias, out, pdl, parsed)
    if family == "warp_splitk":
        return mod.run_warp_splitk_dense(a, b, out, pdl, parsed, bias)
    if bias is not None:
        raise ValueError("CuTeDSL direct GEMM does not support bias.")
    return mod.run_direct_dense(a, b, out, pdl, parsed)


@supported_compute_capability([100, 103, 107, 120])
def _cute_dsl_mm_bf16_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    pdl: bool = False,
    backend: Literal[
        "cudnn", "cutlass", "tgv", "cublaslt", "tinygemm", "cute-dsl", "auto"
    ] = "cudnn",
    batch_invariant: bool = False,
    tactic: Optional[Any] = None,
):
    if out_dtype != torch.bfloat16:
        raise ValueError("The CuTeDSL low-M backend requires bfloat16 output.")
    if out is not None and out.dtype != torch.bfloat16:
        raise ValueError("The CuTeDSL low-M backend requires a bfloat16 out tensor.")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("The CuTeDSL low-M backend requires 2D inputs.")
    if not a.is_contiguous():
        raise ValueError("The CuTeDSL low-M backend requires row-major A.")
    if not b.T.is_contiguous():
        raise ValueError("The CuTeDSL low-M backend requires column-major B.")
    if b.shape[0] != a.shape[1]:
        raise ValueError(
            f"Incompatible shapes: A is {tuple(a.shape)}, B is {tuple(b.shape)}."
        )
    if b.device != a.device:
        raise ValueError("A and B must be on the same CUDA device.")
    if out is not None and not out.is_contiguous():
        raise ValueError("The CuTeDSL low-M backend requires row-major output.")
    if bias is not None and (
        bias.device != a.device
        or bias.shape != (b.shape[1],)
        or not bias.is_contiguous()
    ):
        raise ValueError(
            f"Bias must be contiguous on A's device with shape {(b.shape[1],)}."
        )
    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    if not is_cute_dsl_available():
        raise LibraryError("The CuTeDSL low-M backend requires nvidia-cutlass-dsl.")
    if not _cute_dsl_bf16_tactic_families(a.device):
        raise ValueError(
            "The CuTeDSL low-M backend requires SM100/SM103/SM107 or SM120 with "
            "CUDA 12.8+ and a compatible nvidia-cutlass-dsl."
        )

    if tactic is not None:
        # Explicit tactics are validated in _run_cute_dsl_bf16_explicit_tactic
        # (which also runs under skip_check=True).
        return True

    if a.shape[0] > _CUTE_DSL_BF16_MAX_M:
        if backend == "cute-dsl":
            _check_cute_dsl_sm107_persistent_bf16(a, b, bias, pdl, out)
        # backend="auto": keep the low-M runners so a large-M autotune call
        # still tunes their buckets (M <= 32 for direct/warp, M <= 256 for
        # cluster Split-K); they offer no tactics above their respective caps.
        return True

    if a.shape[1] <= 0 or a.shape[1] % 128:
        raise ValueError(
            "The CuTeDSL low-M backend requires K to be a positive multiple of "
            f"128 for M <= {_CUTE_DSL_BF16_MAX_M}, got K={a.shape[1]}."
        )

    if not is_sm120a_supported(a.device):
        from .kernels.dense_bf16_gemm_sm100_splitk import default_tactic

        with torch.cuda.device(a.device):
            default_tactic(a.shape[0], b.shape[1], a.shape[1])
        return True
    _check_cute_dsl_bf16_sm120_shape(a, b, out, bias)
    return True


def _check_cute_dsl_sm107_persistent_bf16(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor],
    pdl: bool,
    out: Optional[torch.Tensor],
) -> None:
    """Reject inputs that explicit ``backend="cute-dsl"`` cannot run at M > 32.

    Only the SM107 persistent kernel serves that range, and there is no
    fallback backend behind it.
    """
    m, k = a.shape
    n = b.shape[1]
    unsupported = f"The CuTeDSL backend at M > {_CUTE_DSL_BF16_MAX_M} (got M={m})"
    if get_compute_capability(a.device) != (10, 7):
        raise ValueError(
            f"{unsupported} runs only on SM107; use backend='auto' or 'cublaslt'."
        )
    from flashinfer.cute_dsl.availability import is_rubin_cute_dsl_available

    if not is_rubin_cute_dsl_available():
        raise LibraryError(
            f"{unsupported} needs an nvidia-cutlass-dsl with SM107 support."
        )
    if bias is not None:
        raise ValueError(f"{unsupported} does not support bias.")
    if pdl:
        raise ValueError(f"{unsupported} has no PDL launch; pass pdl=False.")
    if k % 8 or n % 8:
        raise ValueError(f"{unsupported} requires N and K to be multiples of 8.")

    from .kernels.dense_bf16_gemm_sm107 import default_tactic, validate_inputs

    if out is not None:
        validate_inputs(a, b, out)
    # Raises when no tactic implements the shape.
    default_tactic(m, n, k, a.device)


def _check_cute_dsl_bf16_sm120_shape(a, b, out, bias) -> None:
    """SM120 has no cluster Split-K (it needs tcgen05): warp Split-K or direct
    must serve the problem."""
    from ..cute_dsl.availability import is_cute_dsl_experimental_available

    if any(t is not None and t.data_ptr() % 32 for t in (a, b, out)):
        raise ValueError(
            "The CuTeDSL low-M backend on SM120 needs 32-byte aligned A, B and out."
        )
    m, k = a.shape
    n = b.shape[1]
    if is_cute_dsl_experimental_available():
        from .kernels.dense_bf16_gemm_warp_splitk import (
            default_tactic as warp_default_tactic,
        )

        try:
            with torch.cuda.device(a.device):
                warp_default_tactic(m, n, k)
            return
        except ValueError:
            pass
    if bias is None:
        from .kernels.dense_bf16_gemm_direct import (
            default_tactic as direct_default_tactic,
            is_direct_bf16_gemm_candidate_sm100,
        )

        # The same region the direct runner accepts in supports_inputs.
        if is_direct_bf16_gemm_candidate_sm100(m, n):
            try:
                direct_default_tactic(m, n, k)
                return
            except ValueError:
                pass
    raise ValueError(
        "The CuTeDSL low-M backend on SM120 needs N % 16 == 0 and K <= 16384 "
        "(warp Split-K, CuTe DSL >= 4.7), or no bias with M <= 3 or M * N <= 4096 "
        f"(direct); got M={m}, N={n}, K={k}."
    )


@supported_compute_capability([90, 100, 103, 107, 110, 120, 121])
def _cutile_mm_bf16_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    pdl: bool = False,
    backend: Literal[
        "cudnn", "cutlass", "tgv", "cublaslt", "tinygemm", "cutile", "auto"
    ] = "cudnn",
    batch_invariant: bool = False,
    tactic: Optional[int] = None,
):
    if out_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(
            "The cuTile backend supports bfloat16 / float16 / float32 output only; "
            f"got {out_dtype}."
        )
    if bias is not None:
        raise ValueError(
            "The cuTile backend ignores `bias`; pass bias=None or use the TGV / cuDNN backend."
        )
    if pdl:
        raise ValueError(
            "The cuTile backend ignores `pdl`; pass pdl=False or use the TGV / cuDNN backend."
        )
    return True


@supported_compute_capability([90, 100, 103, 107, 110, 120, 121])
def _tinygemm_mm_bf16_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    pdl: bool = False,
    backend: Literal["cudnn", "cutlass", "tgv", "tinygemm", "auto"] = "cudnn",
    batch_invariant: bool = False,
    tactic: Optional[int] = None,
):
    if out_dtype != torch.bfloat16:
        raise ValueError("The TinyGEMM backend only supports bfloat16 output.")
    if a.dim() != 2:
        raise ValueError("The TinyGEMM backend requires a 2D input tensor.")
    if b.dim() != 2:
        raise ValueError("The TinyGEMM backend requires a 2D weight tensor.")
    if not a.is_contiguous():
        raise ValueError("The TinyGEMM backend requires a contiguous input tensor.")
    if not b.transpose(-2, -1).is_contiguous():
        raise ValueError(
            "The TinyGEMM backend requires b.T to be contiguous. "
            "Pass b as the transpose of a contiguous row-major weight tensor."
        )
    if b.shape[1] % 16 != 0:
        raise ValueError(
            "The TinyGEMM backend requires the output feature dimension to be a multiple of 16."
        )
    _require_tma_bf16_k_alignment("TinyGEMM", a.shape[-1])
    if out is not None and not out.is_contiguous():
        raise ValueError("The TinyGEMM backend requires a contiguous output tensor.")
    if bias is not None and not bias.is_contiguous():
        raise ValueError("The TinyGEMM backend requires a contiguous bias tensor.")
    return True


def _check_mm_bf16_problem_size(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    pdl: bool = False,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    backend: Literal[
        "cudnn", "cutlass", "tgv", "cublaslt", "tinygemm", "cute-dsl", "auto"
    ] = "cudnn",
    batch_invariant: bool = False,
    tactic: Optional[Any] = None,
):
    if tactic is not None and backend not in ("tgv", "cute-dsl"):
        raise ValueError("tactic applies to backend='tgv' or backend='cute-dsl' only.")
    if a.dtype != torch.bfloat16:
        raise ValueError(
            f"First tensor has unsupported dtype {a.dtype}. Only bfloat16 is supported."
        )
    if b.dtype != torch.bfloat16:
        raise ValueError(
            f"Second tensor has unsupported dtype {b.dtype}. Only bfloat16 is supported."
        )

    if bias is not None and bias.dtype != torch.bfloat16:
        raise ValueError(
            f"Bias tensor has unsupported dtype {bias.dtype}. Only bfloat16 is supported."
        )

    if out is not None:
        if out.shape != (a.shape[0], b.shape[1]):
            raise ValueError(
                f"Output shape mismatch. Expected {(a.shape[0], b.shape[1])}, got {out.shape}."
            )
        if out.device != a.device:
            raise ValueError(
                f"Output device mismatch. Expected {a.device}, got {out.device}."
            )
        if out.dtype != out_dtype:
            raise ValueError(
                f"Output dtype mismatch. Expected {out_dtype}, got {out.dtype}."
            )
        if not out.is_contiguous():
            raise ValueError(
                f"mm_bf16 with backend={backend!r} requires contiguous out."
            )

    if bias is not None and not bias.is_contiguous():
        raise ValueError(f"mm_bf16 with backend={backend!r} requires contiguous bias.")

    # A contiguous view can still start at a misaligned storage offset.
    for name, tensor in (("a", a), ("b", b), ("out", out), ("bias", bias)):
        if tensor is not None and tensor.data_ptr() % 16:
            raise ValueError(
                f"mm_bf16 with backend={backend!r} requires 16-byte aligned {name}."
            )

    return True


def _heuristic_func_mm_bf16(
    suitable_backends: List[str],
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    pdl: bool = False,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    backend: Literal[
        "cudnn", "cutlass", "tgv", "cublaslt", "tinygemm", "auto"
    ] = "cudnn",
    batch_invariant: bool = False,
    tactic: Optional[int] = None,
):
    # pdl does not narrow the candidates: cuDNN, cuBLASLt and CUTLASS have no
    # PDL launch and run without it here (CUTLASS and cuBLASLt reject
    # pdl=True only when named explicitly).
    heuristic_backends = []
    if bias is not None:
        # CUTLASS has no bias epilogue.
        if "tgv" in suitable_backends:
            heuristic_backends.append("tgv")
        if "cudnn" in suitable_backends:
            heuristic_backends.append("cudnn")
        if "cublaslt" in suitable_backends:
            heuristic_backends.append("cublaslt")
    else:
        if "cutlass" in suitable_backends:
            heuristic_backends.append("cutlass")
        if "tgv" in suitable_backends:
            heuristic_backends.append("tgv")
        if "cudnn" in suitable_backends:
            heuristic_backends.append("cudnn")
        if "cublaslt" in suitable_backends:
            heuristic_backends.append("cublaslt")

    if "cute-dsl" in suitable_backends:
        heuristic_backends.append("cute-dsl")

    if "tinygemm" in suitable_backends and out_dtype == torch.bfloat16:
        heuristic_backends.append("tinygemm")

    # On SM100/SM103 CUTLASS and TinyGEMM won no (shape, M bucket) cell of a
    # full-search sweep against the other auto backends, so auto stops timing
    # them; FLASHINFER_AUTOTUNE_MAX_CANDIDATES=0 keeps them.
    if (
        backend == "auto"
        and get_compute_capability(a.device) in ((10, 0), (10, 3))
        and autotune_max_candidates() is not None
    ):
        heuristic_backends = [
            x for x in heuristic_backends if x not in ("cutlass", "tinygemm")
        ]
    return heuristic_backends


# The generated sm_107a BF16 lm_head program (flashinfer/gemm/cake_bf16_lm_head_gemm.py):
# explicit backend="cake" is served in mm_bf16 (raises NotImplementedError when it
# cannot serve the call, including a weight not homed as mm_bf16's docstring
# describes), and backend="auto" runs it on its measured cells of such a homed
# weight. The checker reads only ``backend``: it admits explicit "cake" and returns
# False under "auto" (it runs on every auto call of every architecture), so "cake"
# is never an auto or autotune candidate.
@supported_compute_capability([107])
def _cake_mm_bf16_requirement(
    a: torch.Tensor, b: torch.Tensor, backend: str = "cudnn", **_
):
    return backend == "cake"


def _batch_invariant_requested(*args, **kwargs) -> bool:
    # ``batch_invariant`` is keyword-only in every GEMM API that has it. The batch-invariant class replaces the backends
    # (it never runs one) and validates every input itself with typed errors, so the backend checks and the auto
    # heuristic are skipped for it.
    return bool(kwargs.get("batch_invariant", False))


@backend_requirement(
    {
        "cudnn": _cudnn_mm_bf16_requirement,
        "cutlass": _cutlass_mm_bf16_requirement,
        "tgv": _tgv_gemm_requirement,
        "cublaslt": _cublaslt_mm_bf16_requirement,
        "tinygemm": _tinygemm_mm_bf16_requirement,
        "cutile": _cutile_mm_bf16_requirement,
        "cute-dsl": _cute_dsl_mm_bf16_requirement,
        "cake": _cake_mm_bf16_requirement,
    },
    common_check=_check_mm_bf16_problem_size,
    heuristic_func=_heuristic_func_mm_bf16,
    bypass=_batch_invariant_requested,
)
@flashinfer_api(trace=mm_bf16_trace, pdl_static=("b",))
def mm_bf16(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = False,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    backend: Literal[
        "cudnn",
        "cutlass",
        "tgv",
        "cublaslt",
        "tinygemm",
        "cutile",
        "cute-dsl",
        "cake",
        "auto",
    ] = "cudnn",
    *,
    batch_invariant: bool = False,
    tactic: Optional[Any] = None,
) -> torch.Tensor:
    r"""MM BF16

    Parameters
    ----------
    a: torch.Tensor
        Input tensor, shape (m, k), bf16 in row-major layout.

    b: torch.Tensor
        Weight tensor, shape (k, n), bf16 in column-major layout.

    bias: Optional[torch.Tensor]
        Optional bias tensor, shape (n,). Enabled for cuDNN, TGV, TinyGEMM,
        and CuTeDSL backends; cuBLASLt supports bias with BF16 output.
        Must be contiguous. Defaults to ``None``.

    pdl: Optional[bool]
        Whether to use Programmatic Dependent Launch. TGV, TinyGEMM, and
        CuTeDSL launch with PDL. The other backends have no PDL launch: naming
        CUTLASS, cuBLASLt, or cuTile with ``pdl=True`` raises ``ValueError``,
        and cuDNN runs without PDL. ``backend="auto"`` keeps the same
        candidates under ``pdl=True``: TGV, TinyGEMM, and CuTeDSL launch with
        PDL, while cuDNN, cuBLASLt, and CUTLASS compete without it. Tuning
        entries for ``pdl=True`` use the op name ``"bf16_gemm_pdl"``, while
        ``skip_ops={"bf16_gemm"}`` still skips such calls. PDL kernels may read
        ``b`` before waiting for the preceding kernel, so pass ``pdl=False`` if
        a kernel that may still be running writes it. Defaults to ``False``.
        ``None`` is accepted as ``False`` for backward compatibility with
        0.7.4rc1.

    out: Optional[torch.Tensor]
        Out tensor, shape (m, n), bf16, fp16, or fp32. FP16 and FP32 output are enabled
        for CUTLASS and cuDNN backends, FP32 output also for TGV; TinyGEMM and
        CuTeDSL require bf16 output. Must be contiguous, with no padding
        between rows.

    out_dtype: torch.dtype
        Output dtype, bf16, fp16, or fp32. Enabled for CUTLASS, cuDNN, and cuBLASLt backends;
        TGV supports ``torch.bfloat16`` and ``torch.float32``.
        TinyGEMM and CuTeDSL require ``torch.bfloat16``. Defaults to
        ``torch.bfloat16``.

    backend: Literal["cudnn", "cutlass", "tgv", "cublaslt", "tinygemm", "cutile", "cute-dsl", "cake", "auto"]
        The backend to use for the operation. Defaults to ``"cudnn"``.
        All backends require 16-byte aligned tensor addresses.
        ``"cudnn"`` uses the cuDNN backend.
        ``"cutlass"`` uses the CUTLASS backend.
        ``"tgv"`` uses the TGV backend.
        ``"cublaslt"`` uses the cuBLASLt backend with heuristic algorithm
        search and an optional fused BF16 bias epilogue for BF16 output.
        ``"tinygemm"`` uses the TinyGEMM backend for small-M BF16 GEMM.
        ``"cutile"`` uses the cuTile (cuda.tile Python) backend. Pure-Python
            persistent-scheduled GEMM with per-shape exhaustive autotune; rejects
            ``bias`` and ``pdl=True``. Requires SM >= 90.
        ``"cute-dsl"`` uses standalone Blackwell low-M kernels (direct,
        cluster Split-K and warp Split-K) for M <= 32. Above 32, untuned calls
        run only on SM107 with a persistent kernel (normal or swap-AB
        orientation, optional direct split-K, no bias), while autotuned calls
        on SM107 also include cluster Split-K as a candidate up to M <= 256
        (when K % 128 == 0); explicit ``tactic=`` calls accept cluster Split-K
        tactics up to M <= 256 (with optional bias and PDL) on
        SM100/SM103/SM107. Elsewhere use ``"auto"`` or ``"cublaslt"`` for
        larger M. Split-K sums its K slices in a non-deterministic order; the
        SM107 kernel's untuned default uses at most two slices, which give the
        same result every run, and only autotuning picks more. Without
        autotuning, the direct kernel runs where its shape heuristic applies,
        otherwise the warp Split-K kernel whenever it is eligible (N % 16 == 0,
        K % 128 == 0 with at most 64 K tiles; requires CuTe DSL >= 4.7), and
        cluster Split-K otherwise. SM120 has no cluster Split-K (it needs
        tcgen05), so there it serves only the shapes direct or warp Split-K
        accept, and needs 32-byte aligned A, B and out; shapes that only
        direct serves (M <= 3 or M * N <= 4096) take no bias. With autotuning,
        one call profiles direct and warp Split-K on M <= 32 buckets and
        cluster Split-K on M <= 256 buckets (where supported); under ``"auto"``
        a single large-M warm-up also tunes these buckets. The direct kernel is
        profiled only for M <= 3 or M * N <= 4096, and never with bias. The
        SM107 persistent kernel is profiled only under explicit ``"cute-dsl"``,
        not under ``"auto"``.
        Direct and warp Split-K reuse compiled kernels across M for matching
        tactics, while each M bucket still tunes independently.
        M <= 32 (and explicit cluster Split-K tactics up to M <= 256) requires
        K to be a positive multiple of 128.
        ``"auto"`` allows selecting the best tactic from all available backends when autotune is enabled.
        ``"cake"`` runs the generated sm_107a BF16 lm_head program
        (``flashinfer.gemm.cake_bf16_lm_head_gemm``), one launch over both
        dies of the device. It is only for a caller that homed the
        ``(20480, 7168)`` weight ``W`` on the two dies exactly as below. A
        caller that did not must not pass ``backend="cake"``: on any other
        ``W`` it raises ``NotImplementedError`` naming this requirement, and
        ``"auto"`` keeps the usual backends. It also needs ``b = W.t()`` of
        the homed ``W``, 1-16 tokens, no bias, ``pdl=False``, bfloat16
        output, a 212-SM sm_107a device with an SM table and a CUDA 13.5+
        toolkit. Home ``W`` once at load time, outside CUDA graph capture, and
        keep ``w_homed`` alive as long as a CUDA graph that reads it (an
        ``nn.Parameter`` over it keeps the homing)::

            from flashinfer import cake_locality

            dev = w.device  # w: the contiguous (20480, 7168) bfloat16 weight
            ok = cake_locality.sm_table(dev) is not None
            if ok and cake_locality.memory_at_full_clock(dev):
                w_homed = cake_locality.split_empty(w.shape, w.dtype, 146800640, dev)
                w_homed.copy_(w)
                cake_locality.reserve_launch_counters(2, dev)
                w = w_homed  # pass w.t() as b

        The cut must be exactly 146800640 bytes (rows ``[0, 10240)`` in die
        0's memory); any other placement, and any copy of ``w_homed``, is not
        homed. On a homed ``W``, ``"auto"`` runs the program at 1, 2, 4, 8 and
        16 tokens when the device's memory runs at its full clock and no
        autotuning context is active; the default ``"cudnn"`` backend never
        runs it. Cost of homing: every other call on ``w_homed`` (17 or more
        tokens, a bias, ``pdl=True``, another output dtype, an explicit other
        backend) reads it from both dies' memory, measured 1.39-1.65x its time
        on an ordinary ``W`` at 17-64 tokens for cuDNN, untuned ``"auto"``,
        cuBLASLt and ``torch.mm`` (1.10-1.15x at 8 tokens; CUTLASS 1.14-1.58x
        at 16-64 tokens), 1.03-1.05x for autotuned ``"auto"`` at 17-32 tokens
        (up to 1.59x at 64 tokens on one of four devices) and 1.01-1.11x at
        128 tokens. A call at 1-16 tokens that does not take the route (a
        bias, ``pdl=True``, the kill switch) pays it too: autotuned ``"auto"``
        is 1.44-1.48x at 1 token and 1.02-1.06x at 16 tokens. Keep an ordinary
        copy of ``W`` for prefill and autotuned calls when those matter. The
        first call builds the program with FlashInfer's JIT.
        ``FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES=1`` (read
        at call time) turns the ``"auto"`` route off.

    batch_invariant: bool
        ``True`` runs the batch-invariant bf16 GEMM class in place of the
        backends (requires ``backend="auto"`` and bf16 output): a
        row of the output is bit-identical whatever the number of rows, the
        row's position in the batch or the configuration chosen, and the
        result is deterministic. This mode requires a cuDNN Frontend with
        the ``BATCH_INVARIANT`` numerical note. cuDNN selects the execution plan, including
        inside ``flashinfer.autotune()``. ``b`` may be the row-major ``(k, n)``
        tensor or the transpose of a row-major ``(n, k)`` weight. A bf16
        ``bias`` of shape ``(n,)`` is added once, in fp32, to the fully reduced
        accumulator before the single rounding to bf16. Unsupported inputs raise
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`
        instead of falling back. See ``flashinfer/batch_invariant/README.md``.
        Defaults to ``False``.

    tactic: Optional[Any]
        Explicit tactic (requires ``backend="tgv"`` or ``backend="cute-dsl"``):
        run this tactic directly and skip the default and the autotuner, also
        inside ``autotune()``. For ``backend="tgv"``, pass an int id
        (``0 .. 28`` on SM100/SM103, ``0 .. 46`` on SM107). For
        ``backend="cute-dsl"``, pass a tactic dataclass (re-exported from
        ``flashinfer.gemm``) or its corresponding stable int tuple:
        ``SplitKTactic`` / 4-tuple ``(mma_m, mma_n, split_k, ab_stages)``
        (M <= 256, SM100/SM103/SM107),
        ``WarpSplitKTactic`` / 5-tuple
        ``(output_tile, token_tile, k_tile, stages, b_loader_warps)``
        (M <= 32), or ``DirectTactic`` / 3-tuple
        ``(block_size, outputs_per_block, rows_per_block)`` (M <= 32, no bias).
        Use :func:`flashinfer.gemm.is_mm_bf16_tactic_supported` to validate
        tactics for a shape and device without allocating tensors. Defaults to
        ``None``.

    Returns
    -------
    torch.Tensor
        Out tensor, shape (m, n), bf16, fp16, or fp32 in row-major layout.

    Examples
    --------
    >>> import torch
    >>> import flashinfer
    >>> # Using the TGV backend
    >>> a = torch.randn([48, 64], device="cuda", dtype=torch.bfloat16)
    >>> b = torch.randn([80, 64], device="cuda", dtype=torch.bfloat16).transpose(-2, -1)
    >>> bias = torch.randn([80], device="cuda", dtype=torch.bfloat16)
    >>> out = flashinfer.mm_bf16(a, b, bias=bias, pdl=True, backend="tgv")
    >>> out.shape
    torch.Size([48, 80])
    >>> out.dtype
    torch.bfloat16
    >>> # Using the CUTLASS backend
    >>> fp16_out = torch.empty([48, 80], device="cuda", dtype=torch.float16)
    >>> out = flashinfer.mm_bf16(a, b, out=fp16_out, out_dtype=torch.float16, backend="cutlass")
    >>> out.shape
    torch.Size([48, 80])
    >>> out.dtype
    torch.float16
    >>> # Using the cuDNN backend
    >>> out = flashinfer.mm_bf16(a, b, backend="cudnn")
    >>> out.shape
    torch.Size([48, 80])
    >>> out.dtype
    torch.bfloat16
    >>> # Using the cuBLASLt backend
    >>> out = flashinfer.mm_bf16(a, b, backend="cublaslt")
    >>> out.shape
    torch.Size([48, 80])
    >>> out.dtype
    torch.bfloat16
    """

    # None (accepted since #8032, shipped in 0.7.4rc1) behaves as False. The
    # requirement checkers already ran and treat None as falsy, like False.
    pdl = bool(pdl)

    if batch_invariant:
        if tactic is not None:
            raise ValueError("tactic does not apply to batch_invariant=True.")
        from .batch_invariant.tuning import mm_bf16_batch_invariant_auto

        return mm_bf16_batch_invariant_auto(a, b, bias, pdl, out, out_dtype, backend)

    if out is None:
        out = torch.empty(
            (a.shape[0], b.shape[1]),
            device=a.device,
            dtype=out_dtype,
        )

    if tactic is not None:
        # Also guards skip_check=True calls, which bypass the requirement checks.
        if backend == "tgv":
            if not isinstance(tactic, int) or isinstance(tactic, bool) or tactic < 0:
                raise ValueError(f"tactic={tactic} needs backend='tgv' and a valid id.")
            _require_tma_bf16_k_alignment("TGV", a.shape[-1])
            from .kernels.tgv_gemm_cute_ext import run_tgv_cute_ext

            return run_tgv_cute_ext(a, b, bias, out, pdl, tactic)
        if backend == "cute-dsl":
            return _run_cute_dsl_bf16_explicit_tactic(a, b, bias, out, pdl, tactic)
        raise ValueError(f"tactic={tactic} needs backend='tgv' or backend='cute-dsl'.")

    # The generated sm_107a lm_head program: explicit backend="cake" (raises when it
    # cannot serve the call), and backend="auto" on its measured cells only, a
    # weight homed as the docstring describes (flashinfer/gemm/cake_bf16_lm_head_gemm.py);
    # every other call runs the code below unchanged.
    if (
        backend == "cake"
        or (
            backend == "auto"
            and out.shape in _cake_lm_head_gemm.CELL_OUTPUTS
            and _cake_tensor_homing(b) is not None
        )
    ) and _cake_lm_head_gemm.dispatch(
        a, b, bias, pdl, out, out_dtype, explicit=backend == "cake"
    ):
        return out

    # cuTile backend: pure cuda.tile Python kernel, no shared C++ dispatcher.
    # Handled before the SM100 dispatch table because it does not consume
    # `workspace_buffer`; its checker rejects `bias` and `pdl=True`.
    if backend == "cutile":
        from .kernels.cutile.mm_bf16_cutile import mm_bf16_cutile

        # out_dtype validation already handled by ``_cutile_mm_bf16_requirement``
        # via the ``@backend_requirement`` decorator (accepts bf16 / fp16 / fp32).
        return mm_bf16_cutile(a, b, out)

    workspace_buffer = _get_stream_cache_buf(
        "mm_bf16_workspace", DEFAULT_WORKSPACE_SIZE, a.device
    )
    if backend == "auto":
        backends = mm_bf16.suitable_auto_backends
    elif backend == "cudnn":
        backends = _heuristic_func_mm_bf16(
            ["cudnn"], a, b, None, False, out, out_dtype, backend
        )
    elif backend == "cutlass":
        backends = _heuristic_func_mm_bf16(
            ["cutlass"], a, b, None, False, out, out_dtype, backend
        )
    elif backend == "tgv":
        backends = _heuristic_func_mm_bf16(
            ["tgv"], a, b, bias, pdl, out, out_dtype, backend
        )
    elif backend == "cublaslt":
        backends = _heuristic_func_mm_bf16(
            ["cublaslt"], a, b, bias, pdl, out, out_dtype, backend
        )
    elif backend == "tinygemm":
        backends = _heuristic_func_mm_bf16(
            ["tinygemm"], a, b, bias, pdl, out, out_dtype, backend
        )
    else:
        backends = [backend]

    bf16_gemm_sm100(
        a, b, bias, pdl, out, workspace_buffer, backends, auto=backend == "auto"
    )
    return out


@supported_compute_capability([100, 103, 107])
def _cute_dsl_mm_tf32_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    pdl: bool = False,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cute-dsl", "cublas", "auto"] = "auto",
    tactic: Optional[Tuple[int, int, int, int, int]] = None,
):
    if not is_sm100a_supported(a.device):
        raise ValueError("The CuTeDSL TF32 backend requires SM10x with CUDA 12.8+.")
    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    if not is_cute_dsl_available():
        # A ValueError lets "auto" fall back to cuBLAS.
        error = LibraryError if backend == "cute-dsl" else ValueError
        raise error("The CuTeDSL TF32 backend requires nvidia-cutlass-dsl.")
    from .kernels.dense_tf32_gemm_sm100_splitk import default_tactic

    # An explicit tactic is validated in the common check.
    if tactic is None:
        with torch.cuda.device(a.device):
            default_tactic(a.shape[0], b.shape[1], a.shape[1])
    return True


@supported_compute_capability([80, 86, 87, 89, 90, 100, 103, 107, 110, 120, 121])
def _cublas_mm_tf32_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    pdl: bool = False,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cute-dsl", "cublas", "auto"] = "auto",
    tactic: Optional[Tuple[int, int, int, int, int]] = None,
):
    if pdl and backend == "cublas":
        raise ValueError("The cuBLAS TF32 backend has no PDL launch; pass pdl=False.")
    if tactic is not None:
        raise ValueError("tactic applies to the cute-dsl backend only.")
    if not torch.backends.cuda.matmul.allow_tf32:
        raise ValueError(
            "The cuBLAS TF32 backend runs torch.matmul, which uses TF32 only when "
            "torch.backends.cuda.matmul.allow_tf32 is set."
        )
    return True


def _check_mm_tf32_problem_size(
    a: torch.Tensor,
    b: torch.Tensor,
    pdl: bool = False,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cute-dsl", "cublas", "auto"] = "auto",
    tactic: Optional[Tuple[int, int, int, int, int]] = None,
):
    from .kernels.utils import validate_tf32_gemm_inputs

    validate_tf32_gemm_inputs(a, b, out)
    if tactic is not None:
        # Here rather than in the CuTeDSL check, so a bad tactic raises under
        # "auto" too instead of leaving no backend.
        from flashinfer.cute_dsl.availability import is_cute_dsl_available

        if is_cute_dsl_available():
            from .kernels.dense_tf32_gemm_sm100_splitk import (
                Tf32SplitKTactic,
                validate_tactic,
            )

            with torch.cuda.device(a.device):
                validate_tactic(
                    Tf32SplitKTactic(*tactic), a.shape[0], b.shape[1], a.shape[1]
                )
    return True


def _heuristic_func_mm_tf32(
    suitable_backends: List[str],
    a: torch.Tensor,
    b: torch.Tensor,
    pdl: bool = False,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cute-dsl", "cublas", "auto"] = "auto",
    tactic: Optional[Tuple[int, int, int, int, int]] = None,
):
    # The cluster split-K kernel wins while its 64 x 64 output tiles fit in half
    # the SMs (its splits fill the rest); beyond that cuBLAS's large tiles win.
    tiles = -(-a.shape[0] // 64) * -(-b.shape[1] // 64)
    sm_count = torch.cuda.get_device_properties(a.device).multi_processor_count
    order = ["cute-dsl", "cublas"]
    if 2 * tiles > sm_count:
        order.reverse()
    return [x for x in order if x in suitable_backends]


_TF32_GEMM_TUNING_CONFIG = TuningConfig(
    use_cuda_graph=True,
    use_cold_l2_graph_replay=True,
    use_cold_l2_cache=True,
    cold_chain_launches=8,
    profile_arena_input_indices=(1,),  # b
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            (0,),  # a_tensor_index
            (-2,),
            get_hybrid_num_tokens_buckets,
            map_to_hybrid_bucket_uncapped,
        ),
    ),
    constraint_specs=(
        ConstraintSpec(
            3,  # out_tensor_index
            -2,
            lambda shapes: shapes[0][-2],
        ),
    ),
)


@functools.cache
def _cute_dsl_tf32_splitk_gemm_runner(compute_capability: int):
    from .kernels.dense_tf32_gemm_sm100_splitk import (
        Tf32SplitKTactic,
        autotune_tactics,
        default_tactic,
        run_tf32_splitk_dense,
        validate_tactic,
    )

    class CuteDSLTf32SplitKRunner(TunableRunner):
        def get_valid_tactics(
            self, inputs: List[torch.Tensor], profile: OptimizationProfile
        ) -> list[tuple[int, int, int, int, int]]:
            a, b, *_ = inputs
            # Pruning reads the SM count and cluster capacity of the device.
            with torch.cuda.device(a.device):
                try:
                    tactics = autotune_tactics(a.shape[0], b.shape[1], a.shape[1])
                except ValueError:
                    return []
            return [astuple(t) for t in tactics]

        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            return (bool(inputs[2]), compute_capability)

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=-1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            a, b, pdl, out = inputs
            m, k = a.shape
            n = b.shape[1]
            with torch.cuda.device(a.device):
                if tactic != -1:
                    try:
                        tactic = Tf32SplitKTactic(*tactic)
                        validate_tactic(tactic, m, n, k)
                    except (TypeError, ValueError):
                        # A cached entry can come from another shape.
                        tactic = -1
                if tactic == -1:
                    tactic = default_tactic(m, n, k)
                return run_tf32_splitk_dense(a, b, out, bool(pdl), tactic)

    return CuteDSLTf32SplitKRunner()


@functools.cache
def _cublas_tf32_gemm_runner():
    class CublasTf32Runner(TunableRunner):
        def get_valid_tactics(
            self, inputs: List[torch.Tensor], profile: OptimizationProfile
        ) -> List[int]:
            return [0]

        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            return (bool(inputs[2]),)

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic: int = -1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            a, b, _, out = inputs
            return torch.matmul(a, b, out=out)

    return CublasTf32Runner()


@backend_requirement(
    {
        "cute-dsl": _cute_dsl_mm_tf32_requirement,
        "cublas": _cublas_mm_tf32_requirement,
    },
    common_check=_check_mm_tf32_problem_size,
    heuristic_func=_heuristic_func_mm_tf32,
)
@flashinfer_api(trace=mm_tf32_trace)
def mm_tf32(
    a: torch.Tensor,
    b: torch.Tensor,
    pdl: bool = False,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cute-dsl", "cublas", "auto"] = "auto",
    *,
    tactic: Optional[Tuple[int, int, int, int, int]] = None,
) -> torch.Tensor:
    r"""MM TF32: ``out = a @ b`` with FP32 inputs, TF32 MMAs and FP32 output.

    Both operands are rounded to TF32 and the products are accumulated in
    FP32, as in ``torch.matmul`` with ``torch.backends.cuda.matmul.allow_tf32``
    set.

    Parameters
    ----------
    a: torch.Tensor
        Input tensor, shape (m, k), fp32 in row-major layout.

    b: torch.Tensor
        Weight tensor, shape (k, n), fp32 in column-major layout (the transpose
        of a row-major ``(n, k)`` weight).

    pdl: bool
        Whether to use Programmatic Dependent Launch. The CuTeDSL kernel may
        read ``b`` before waiting for the preceding kernel, so pass
        ``pdl=False`` if a kernel that may still be running writes it. Naming
        cuBLAS with ``pdl=True`` raises ``ValueError``; under ``"auto"`` cuBLAS
        competes without PDL. Defaults to ``False``.

    out: Optional[torch.Tensor]
        Out tensor, shape (m, n), fp32 in row-major layout. Allocated if None.

    backend: Literal["cute-dsl", "cublas", "auto"]
        The backend to use for the operation. Defaults to ``"auto"``.
        ``"cute-dsl"``: a low-M SM100/SM103/SM107 kernel that splits K over a
        thread-block cluster and reduces the partial sums in distributed
        shared memory in the same launch, in a fixed order (deterministic);
        requires N % 2 == 0 and K % 64 == 0. Under autotuning the tile, cluster
        size and K tile are tuned per M bucket.
        ``"cublas"``: ``torch.matmul``; requires
        ``torch.backends.cuda.matmul.allow_tf32`` (it does not change it).
        ``"auto"``: CuTeDSL first while its output tiles fit in half the
        SMs (low M), cuBLAS first above; with autotuning, the faster of the
        two per M bucket.

    tactic: Optional[Tuple[int, int, int, int, int]]
        CuTeDSL only: run this ``(mma_m, mma_n, split_k, ab_stages, cta_k)``
        (``Tf32SplitKTactic`` field order) and skip the default and the
        autotuner, also inside ``autotune()``. For callers that tune the kernel where it runs, e.g.
        beside a concurrent kernel on another stream, where a smaller grid
        that co-resides with it can finish first. Defaults to ``None``.

    Returns
    -------
    torch.Tensor
        Out tensor, shape (m, n), fp32 in row-major layout.

    Examples
    --------
    >>> import torch
    >>> import flashinfer
    >>> a = torch.randn([16, 4096], device="cuda")
    >>> b = torch.randn([256, 4096], device="cuda").transpose(-2, -1)
    >>> out = flashinfer.mm_tf32(a, b)
    >>> out.shape
    torch.Size([16, 256])
    >>> out.dtype
    torch.float32
    """
    pdl = bool(pdl)
    if out is None:
        out = torch.empty(
            (a.shape[0], b.shape[1]), device=a.device, dtype=torch.float32
        )
    if tactic is not None:
        from .kernels.dense_tf32_gemm_sm100_splitk import (
            Tf32SplitKTactic,
            run_tf32_splitk_dense,
        )

        return run_tf32_splitk_dense(a, b, out, pdl, Tf32SplitKTactic(*tactic))
    backends = mm_tf32.suitable_auto_backends if backend == "auto" else [backend]
    major, minor = torch.cuda.get_device_capability(a.device)
    runners = [
        _cute_dsl_tf32_splitk_gemm_runner(major * 10 + minor)
        if name == "cute-dsl"
        else _cublas_tf32_gemm_runner()
        for name in backends
    ]
    assert runners, "No suitable runners found"
    inputs = [a, b, pdl, out]
    # Both runners key their cache entries on pdl, so one op serves both.
    runner, tactic = AutoTuner.get().choose_one(
        "tf32_gemm", runners, _TF32_GEMM_TUNING_CONFIG, inputs
    )
    runner(inputs=inputs, tactic=tactic)
    return out


@supported_compute_capability([100, 103, 107])
def _cutlass_bmm_bf16_requirement(
    A: torch.Tensor,
    B: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    backend: Literal["cudnn", "cutlass", "cutile", "tgv", "auto"] = "cudnn",
):
    _validate_bf16_output_dtype(out_dtype)
    _require_cutlass_bf16_alignment(
        A.shape[-1], B.shape[-1], out.dtype if out is not None else out_dtype
    )

    return True


@supported_compute_capability([80, 86, 87, 89, 90, 100, 103, 107, 110, 120, 121])
def _cudnn_bmm_bf16_requirement(
    A: torch.Tensor,
    B: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    backend: Literal["cudnn", "cutlass", "cutile", "tgv", "auto"] = "cudnn",
):
    _validate_bf16_output_dtype(out_dtype)
    return _cudnn_available_or_raise_for_backend(backend)


@supported_compute_capability([90, 100, 103, 107, 110, 120, 121])
def _cutile_bmm_bf16_requirement(
    A: torch.Tensor,
    B: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    backend: Literal["cudnn", "cutlass", "cutile", "tgv", "auto"] = "cudnn",
):
    # The cuTile ragged-BMM kernel's epilogue uses ``ct.astype(dot_acc, c.dtype)``,
    # so the store dtype is whatever the caller passes in. We accept the three
    # standard output dtypes used by upstream FlashInfer.
    if out_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(
            "The cuTile backend supports bfloat16 / float16 / float32 output only "
            f"for bmm_bf16; got {out_dtype}."
        )
    return True


@supported_compute_capability([100, 103, 107])
def _tgv_bmm_bf16_requirement(
    A: torch.Tensor,
    B: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    backend: Literal["cudnn", "cutlass", "cutile", "tgv", "auto"] = "cudnn",
):
    if out_dtype != torch.bfloat16:
        raise ValueError("The TGV backend for bmm_bf16 only supports bfloat16 output.")
    _require_tma_bf16_k_alignment("TGV", A.shape[-1])
    # The C++ TGV kernel is 2D-only, so bmm_bf16 always dispatches to the
    # cute_ext implementation regardless of ``_TGV_DEBUG_USE_CPP``.
    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    if not is_cute_dsl_available():
        raise LibraryError(
            "TGV backend for bmm_bf16 requires nvidia-cutlass-dsl. "
            "Install it with `pip install 'nvidia-cutlass-dsl[cu13]'`."
        )
    return True


@supported_compute_capability([100, 103])
def _cake_bmm_bf16_requirement(
    A: torch.Tensor,
    B: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    backend: Literal["cudnn", "cutlass", "cutile", "tgv", "cake", "auto"] = "cudnn",
):
    _validate_bf16_output_dtype(out_dtype)
    if A.ndim != 3 or B.ndim != 3:
        raise ValueError("The CAKE backend requires 3D A and B tensors.")
    batch_size, m, k = A.shape
    if B.shape[0] != batch_size or B.shape[1] != k:
        raise ValueError(
            "The CAKE backend requires A [B,M,K] and B [B,K,N] "
            "with matching batch and K dimensions."
        )
    n = B.shape[2]
    if min(batch_size, m, n, k) <= 0:
        raise ValueError("The CAKE backend requires positive B, M, N, and K.")
    if n % 8 != 0:
        raise ValueError("The CAKE backend requires N to be divisible by 8.")
    if k not in (64, 256, 1024):
        raise ValueError("The CAKE backend requires K to be 64, 256, or 1024.")
    if not A.is_cuda or not B.is_cuda or A.device != B.device:
        raise ValueError("The CAKE backend requires A and B on the same CUDA device.")
    if not A.is_contiguous():
        raise ValueError("The CAKE backend requires exact row-major A storage.")
    expected_b_stride = (k * n, 1, k)
    if B.stride() != expected_b_stride:
        raise ValueError(
            "The CAKE backend requires B to be the exact column-major/"
            f"transposed [B,K,N] view with stride {expected_b_stride}; "
            f"got {B.stride()}."
        )
    if out is not None and not out.is_contiguous():
        raise ValueError("The CAKE backend requires contiguous row-major output.")
    return True


def _check_bmm_bf16_problem_size(
    A: torch.Tensor,
    B: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    backend: Literal["cudnn", "cutlass", "cutile", "tgv", "cake", "auto"] = "cudnn",
):
    if A.dtype != torch.bfloat16:
        raise ValueError(
            f"First tensor has unsupported dtype {A.dtype}. Only bfloat16 is supported."
        )
    if B.dtype != torch.bfloat16:
        raise ValueError(
            f"Second tensor has unsupported dtype {B.dtype}. Only bfloat16 is supported."
        )

    if out is not None:
        expected_shape = (A.shape[0], A.shape[1], B.shape[2])
        if out.shape != expected_shape:
            raise ValueError(
                f"Output shape mismatch. Expected {expected_shape}, got {out.shape}."
            )
        if out.device != A.device:
            raise ValueError(
                f"Output device mismatch. Expected {A.device}, got {out.device}."
            )
        if out.dtype != out_dtype:
            raise ValueError(
                f"Output dtype mismatch. Expected {out_dtype}, got {out.dtype}."
            )

    if out is not None and not out.is_contiguous():
        raise ValueError(f"bmm_bf16 with backend={backend!r} requires contiguous out.")
    # Contiguity does not guarantee alignment for offset views.
    for name, tensor in (("A", A), ("B", B), ("out", out)):
        if tensor is not None and tensor.data_ptr() % 16:
            raise ValueError(
                f"bmm_bf16 with backend={backend!r} requires 16-byte aligned {name}."
            )

    return True


def _heuristic_func_bmm_bf16(
    suitable_backends: List[str],
    A: torch.Tensor,
    B: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    backend: Literal["cudnn", "cutlass", "cutile", "tgv", "cake", "auto"] = "cudnn",
):
    heuristic_backends = []
    if "cudnn" in suitable_backends:
        heuristic_backends.append("cudnn")
    if "cutlass" in suitable_backends:
        heuristic_backends.append("cutlass")
    if "tgv" in suitable_backends:
        heuristic_backends.append("tgv")
    # CAKE joins as the last candidate only: the untuned call keeps the first
    # backend, and a tuned call picks CAKE only when it measures faster.
    if (
        heuristic_backends
        and "cake" in suitable_backends
        and _cake_auto_candidate_open(_CAKE_BF16_BMM_RUNNER)
    ):
        heuristic_backends.append("cake")
    return heuristic_backends


# Class names of the automatic Cake runners, which key their tuner entries.
_CAKE_BF16_BMM_RUNNER = "CakeBf16BmmRunner"
_CAKE_FP4_GEMM_RUNNER = "CakeFp4GemmRunner"


# The shared gate (FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES, autotune process
# group, AutoTuner.may_select_runner_class); see cake_auto_candidate_open.
_cake_auto_candidate_open = cake_auto_candidate_open


@backend_requirement(
    {
        "cutlass": _cutlass_bmm_bf16_requirement,
        "cudnn": _cudnn_bmm_bf16_requirement,
        "cutile": _cutile_bmm_bf16_requirement,
        "tgv": _tgv_bmm_bf16_requirement,
        "cake": _cake_bmm_bf16_requirement,
    },
    common_check=_check_bmm_bf16_problem_size,
    heuristic_func=_heuristic_func_bmm_bf16,
)
@flashinfer_api(trace=bmm_bf16_trace)
def bmm_bf16(
    A: torch.Tensor,
    B: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    backend: Literal["cudnn", "cutlass", "cutile", "tgv", "cake", "auto"] = "cudnn",
) -> torch.Tensor:
    r"""BMM BF16

    Parameters
    ----------
    A: torch.Tensor
        Input tensor, shape (b, m, k), bf16 in row-major layout.

    B: torch.Tensor
        Weight tensor, shape (b, k, n), bf16 in column-major layout.

    out: Optional[torch.Tensor]
        Out tensor, shape (b, m, n), bf16, fp16, or fp32, defaults to ``None``.
        Must be contiguous for all backends, including row strides without padding.

    out_dtype: torch.dtype
        Output dtype, bf16 (default), fp16, or fp32.

    backend: Literal["cudnn", "cutlass", "cutile", "tgv", "cake", "auto"]
        Backend to use, defaults to "cudnn". All backends
        require 16-byte aligned addresses for A, B, and out.
        ``"cake"`` selects the frozen
        SM100a/SM103a CAKE-generated dispatcher for contiguous A/output, exact
        transposed column-major B, 16-byte-aligned tensor data, N divisible by
        8, and K in {64, 256, 1024}. The output must not overlap either input.
        On a few decode shapes with K 1024 it runs generated tcgen05 programs
        (``flashinfer.jit.cake_bf16_bmm_swap_ab``) instead; set
        ``FLASHINFER_DISABLE_CAKE_BF16_BMM_SWAP_AB=1`` to keep the dispatcher
        on every shape.
        ``"auto"`` lists ``"cake"`` as the last candidate when the call meets
        the ``"cake"`` requirements above and at least one other backend is
        listed and ``"cake"`` serves every M of the tuning bucket of M with
        one program. The default buckets put each swap-AB row above together
        with M that run the dispatcher, so ``"auto"`` lists ``"cake"`` for
        such a row only when the effective tuning buckets give the row a
        bucket of its own.
        Without tuning, ``"auto"`` runs the first candidate as before, and
        lists ``"cake"`` only while the autotuner holds a ``"cake"`` result
        (see ``AutoTuner.may_select_runner_class``).
        Under
        ``flashinfer.autotune()``, ``"cake"`` is measured with the other
        candidates and runs only when it is the fastest; tuning under
        ``flashinfer.autotuner.set_autotune_process_group`` does not list it.
        ``FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES=1`` removes it from
        ``"auto"``; ``backend="cake"`` is not affected.

    Returns
    -------
    torch.Tensor
        Out tensor, shape (b, m, n), bf16, fp16, or fp32 in row-major layout.

    Examples
    --------
    >>> import torch
    >>> import flashinfer
    >>> # Using the CUTLASS backend
    >>> input = torch.randn([16, 48, 64], device="cuda", dtype=torch.bfloat16)
    >>> weight = torch.randn([16, 80, 64], device="cuda", dtype=torch.bfloat16).transpose(-2, -1)
    >>> fp16_out = torch.empty([16, 48, 80], device="cuda", dtype=torch.float16)
    >>> out = flashinfer.bmm_bf16(input, weight, out=fp16_out, out_dtype=torch.float16, backend="cutlass")
    >>> out.shape
    torch.Size([16, 48, 80])
    >>> out.dtype
    torch.float16
    >>> # using the cuDNN backend
    >>> out = flashinfer.bmm_bf16(input, weight, backend="cudnn")
    >>> out.shape
    torch.Size([16, 48, 80])
    >>> out.dtype
    torch.bfloat16
    >>> # using the TGV (cute_ext) backend
    >>> out = flashinfer.bmm_bf16(input, weight, backend="tgv")
    >>> out.shape
    torch.Size([16, 48, 80])
    """

    expected_shape = (A.shape[0], A.shape[1], B.shape[2])
    if out is None:
        out = torch.empty(
            expected_shape,
            device=A.device,
            dtype=out_dtype,
        )

    # cuTile backend: pure cuda.tile Python kernel, no shared C++ dispatcher.
    # Handled before the SM100 dispatch table because it does not consume
    # `workspace_buffer`.
    if backend == "cutile":
        from .kernels.cutile.bmm_bf16_cutile import bmm_bf16_cutile

        # out_dtype validation already handled by ``_cutile_bmm_bf16_requirement``
        # via the ``@backend_requirement`` decorator (accepts bf16 / fp16 / fp32).
        return bmm_bf16_cutile(A, B, out)

    if backend == "cake":
        _run_cake_bf16_bmm(A, B, out)
        return out

    workspace_buffer = _get_stream_cache_buf(
        "bmm_bf16_workspace", DEFAULT_WORKSPACE_SIZE, A.device
    )

    if backend == "auto":
        backends = bmm_bf16.suitable_auto_backends
    else:
        backends = [backend]

    bf16_gemm_sm100(A, B, None, False, out, workspace_buffer, backends)
    return out


@supported_compute_capability([90, 100, 103, 110, 120, 121])
def _cutile_masked_bmm_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    masked_m: torch.Tensor,
    transpose_a: bool = False,
    transpose_b: bool = False,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cutile"] = "cutile",
):
    """Validate shapes, dtypes and backend support for the cuTile masked_bmm path."""
    if a.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            "The masked_bmm cuTile backend supports float16 / bfloat16 inputs only; "
            f"got {a.dtype}."
        )
    if a.dtype != b.dtype:
        raise ValueError(
            f"masked_bmm requires `a` and `b` to share a dtype; got {a.dtype} and {b.dtype}."
        )
    return True


@backend_requirement(
    {
        "cutile": _cutile_masked_bmm_requirement,
    },
)
@flashinfer_api
def masked_bmm(
    a: torch.Tensor,
    b: torch.Tensor,
    masked_m: torch.Tensor,
    transpose_a: bool = False,
    transpose_b: bool = False,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cutile"] = "cutile",
) -> torch.Tensor:
    r"""Masked batched matrix multiplication ``C = A @ B`` with a per-batch M mask.

    Computes a batched GEMM where each batch ``q`` only produces the first
    ``masked_m[q]`` rows of the output; rows beyond the mask are left
    unspecified (callers typically zero them). This is the grouped/masked GEMM
    used by MoE-style expert routing.

    Parameters
    ----------
    a : torch.Tensor
        Batched input, shape ``(Q, M, K)`` (or ``(Q, K, M)`` if ``transpose_a``),
        float16 or bfloat16, contiguous.
    b : torch.Tensor
        Batched input, shape ``(Q, K, N)`` (or ``(Q, N, K)`` if ``transpose_b``),
        same dtype as ``a``, contiguous.
    masked_m : torch.Tensor
        Per-batch row count, shape ``(Q,)``, int32.
    transpose_a, transpose_b : bool
        Whether ``a`` / ``b`` are stored transposed (see shapes above).
    out : Optional[torch.Tensor]
        Optional output tensor, shape ``(Q, M, N)``. Allocated if omitted.
    backend : str
        Implementation backend. Currently only ``"cutile"`` (the cuda.tile
        Python backend) is supported.

    Returns
    -------
    torch.Tensor
        The output tensor ``C`` of shape ``(Q, M, N)``.
    """
    if backend == "cutile":
        from .kernels.cutile.masked_bmm_cutile import masked_bmm as _masked_bmm_cutile

        c = _masked_bmm_cutile(a, b, masked_m, transpose_a, transpose_b)
        if out is not None:
            out.copy_(c)
            return out
        return c

    raise ValueError(f"Unsupported backend for masked_bmm: {backend!r}")


@supported_compute_capability([90, 100, 103, 110, 120, 121])
def _cutile_gemm_alpha_beta_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    trans_a: bool = False,
    trans_b: bool = True,
    alpha: float = 1.0,
    beta: float = 0.0,
    num_sms: Optional[int] = None,
    backend: Literal["cutile"] = "cutile",
):
    """Validate shapes, dtypes and backend support for the cuTile gemm_alpha_beta path."""
    if a.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float8_e4m3fn,
    ):
        raise ValueError(
            "The gemm_alpha_beta cuTile backend supports float16 / bfloat16 / "
            f"float32 / float8_e4m3fn inputs only; got {a.dtype}."
        )
    return True


@backend_requirement(
    {
        "cutile": _cutile_gemm_alpha_beta_requirement,
    },
)
@flashinfer_api
def gemm_alpha_beta(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    trans_a: bool = False,
    trans_b: bool = True,
    alpha: float = 1.0,
    beta: float = 0.0,
    num_sms: Optional[int] = None,
    backend: Literal["cutile"] = "cutile",
) -> torch.Tensor:
    r"""GEMM with alpha/beta scaling: ``C = alpha * (A @ B) + beta * C``.

    Parameters
    ----------
    a : torch.Tensor
        Input, shape ``(M, K)`` (or ``(K, M)`` if ``trans_a``).
    b : torch.Tensor
        Input, shape ``(K, N)`` (or ``(N, K)`` if ``trans_b``; default ``trans_b=True``).
    c : torch.Tensor
        Accumulator / output tensor, shape ``(M, N)``. Read when ``beta != 0`` and
        written in place.
    trans_a, trans_b : bool
        Whether ``a`` / ``b`` are stored transposed.
    alpha, beta : float
        Scaling factors.
    num_sms : Optional[int]
        Optional override for the number of SMs used by the grid.
    backend : str
        Implementation backend. Currently only ``"cutile"`` is supported.

    Returns
    -------
    torch.Tensor
        The output tensor ``C``.
    """
    if backend == "cutile":
        from .kernels.cutile.gemm_alpha_beta_cutile import (
            gemm_alpha_beta as _gemm_alpha_beta_cutile,
        )

        return _gemm_alpha_beta_cutile(a, b, c, trans_a, trans_b, alpha, beta, num_sms)

    raise ValueError(f"Unsupported backend for gemm_alpha_beta: {backend!r}")


@supported_compute_capability([90, 100, 103, 110, 120, 121])
def _cutile_ragged_bmm_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    m_indptr: torch.Tensor,
    max_m: int,
    max_m_device: Optional[torch.Tensor] = None,
    transpose_a: bool = False,
    transpose_b: bool = True,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["cutile"] = "cutile",
):
    """Validate shapes, dtypes and backend support for the cuTile ragged_bmm path."""
    if a.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            "The ragged_bmm cuTile backend supports float16 / bfloat16 inputs only; "
            f"got {a.dtype}."
        )
    return True


@backend_requirement(
    {
        "cutile": _cutile_ragged_bmm_requirement,
    },
)
@flashinfer_api
def ragged_bmm(
    a: torch.Tensor,
    b: torch.Tensor,
    m_indptr: torch.Tensor,
    max_m: int,
    max_m_device: Optional[torch.Tensor] = None,
    transpose_a: bool = False,
    transpose_b: bool = True,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["cutile"] = "cutile",
) -> torch.Tensor:
    r"""Ragged batched matrix multiplication with non-even M segments.

    Matrix ``A`` is flattened along its M dimension with ``m_indptr`` defining
    the per-group segment boundaries (grouped/variable-length GEMM).

    Parameters
    ----------
    a : torch.Tensor
        Flattened batched input; the M dimension is segmented by ``m_indptr``.
    b : torch.Tensor
        Batched weights, shape ``(Q, K, N)`` (or transposed per ``transpose_b``).
    m_indptr : torch.Tensor
        Segment offsets, shape ``(Q + 1,)``, int32.
    max_m : int
        Maximum segment length (host int, used for grid sizing).
    max_m_device : Optional[torch.Tensor]
        Optional device-side copy of ``max_m``.
    transpose_a, transpose_b : bool
        Whether ``a`` / ``b`` are stored transposed.
    out_dtype : Optional[torch.dtype]
        Output dtype; defaults to ``a.dtype``.
    backend : str
        Implementation backend. Currently only ``"cutile"`` is supported.

    Returns
    -------
    torch.Tensor
        The ragged output tensor.
    """
    if backend == "cutile":
        from .kernels.cutile.ragged_bmm_cutile import ragged_bmm as _ragged_bmm_cutile

        return _ragged_bmm_cutile(
            a,
            b,
            m_indptr,
            max_m,
            max_m_device,
            transpose_a,
            transpose_b,
            out_dtype,
        )

    raise ValueError(f"Unsupported backend for ragged_bmm: {backend!r}")


@supported_compute_capability([80, 86, 87, 89, 100, 103, 110, 120, 121])
def _cutile_ragged_block_scaled_bmm_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    max_m: int,
    max_m_device: Optional[torch.Tensor] = None,
    transpose_a: bool = False,
    transpose_b: bool = True,
    out_dtype: Optional[torch.dtype] = None,
    segment_alignment: int = 128,
    backend: Literal["cutile"] = "cutile",
):
    """Validate shapes, dtypes and backend support for the cuTile ragged_block_scaled_bmm path."""
    # Only NT layout (a row-major, b transposed) is implemented; a transposed
    # input would otherwise trip an assert deep in the kernel.
    if transpose_a or not transpose_b:
        raise ValueError(
            "ragged_block_scaled_bmm cuTile backend only supports NT layout "
            f"(transpose_a=False, transpose_b=True); got transpose_a={transpose_a}, "
            f"transpose_b={transpose_b}."
        )
    # This is the block-scaled FP8 path: FP8 inputs dequantized by fp32 scales.
    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)
    if a.dtype not in fp8_dtypes or b.dtype not in fp8_dtypes:
        raise ValueError(
            "ragged_block_scaled_bmm cuTile backend expects FP8 (float8_e4m3fn / "
            f"float8_e5m2) inputs; got a.dtype={a.dtype}, b.dtype={b.dtype}."
        )
    if b_scale.dtype != torch.float32 or (
        a_scale is not None and a_scale.dtype != torch.float32
    ):
        raise ValueError(
            "ragged_block_scaled_bmm cuTile backend expects float32 block scales; "
            f"got a_scale.dtype={None if a_scale is None else a_scale.dtype}, "
            f"b_scale.dtype={b_scale.dtype}."
        )
    return True


@backend_requirement(
    {
        "cutile": _cutile_ragged_block_scaled_bmm_requirement,
    },
)
@flashinfer_api
def ragged_block_scaled_bmm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    max_m: int,
    max_m_device: Optional[torch.Tensor] = None,
    transpose_a: bool = False,
    transpose_b: bool = True,
    out_dtype: Optional[torch.dtype] = None,
    segment_alignment: int = 128,
    backend: Literal["cutile"] = "cutile",
) -> torch.Tensor:
    r"""Ragged block-scaled batched matrix multiplication (FP8 block-scaled).

    Like :func:`ragged_bmm` but with per-block scale tensors applied to ``a``
    and ``b`` (block-scaled FP8 inputs dequantized to ``out_dtype``).

    Parameters
    ----------
    a, b : torch.Tensor
        Block-scaled (FP8) batched inputs; ``a``'s M dimension is segmented by
        ``m_indptr``.
    a_scale, b_scale : torch.Tensor
        Per-block scale tensors for ``a`` and ``b``.
    m_indptr : torch.Tensor
        Segment offsets, shape ``(Q + 1,)``, int32.
    max_m : int
        Maximum segment length (host int, used for grid sizing).
    max_m_device : Optional[torch.Tensor]
        Optional device-side copy of ``max_m``.
    transpose_a, transpose_b : bool
        Whether ``a`` / ``b`` are stored transposed.
    out_dtype : Optional[torch.dtype]
        Output dtype (e.g. ``torch.bfloat16``).
    segment_alignment : int
        Row alignment the caller guarantees for every ``m_indptr`` segment offset
        (default 128). Bounds the largest internal tile (``BLOCK_M`` must divide it);
        pass 256, with 256-aligned segments, to enable the large-M fast path. It is a
        caller contract — it cannot be checked at runtime without a host sync that
        would break CUDA-graph capture.
    backend : str
        Implementation backend. Currently only ``"cutile"`` is supported.

    Returns
    -------
    torch.Tensor
        The ragged block-scaled output tensor.
    """
    if get_compute_capability(a.device)[0] == 8:  # SM8x runs it on its dense GEMM
        from .fp8_gemm_sm8x import sm8x_ragged_block_scaled_bmm

        return sm8x_ragged_block_scaled_bmm(
            a, b, a_scale, b_scale, m_indptr, max_m_device, out_dtype, segment_alignment
        )
    if backend == "cutile":
        from .kernels.cutile.ragged_block_scaled_bmm_cutile import (
            ragged_block_scaled_bmm as _ragged_block_scaled_bmm_cutile,
        )

        return _ragged_block_scaled_bmm_cutile(
            a,
            b,
            a_scale,
            b_scale,
            m_indptr,
            max_m,
            max_m_device,
            transpose_a,
            transpose_b,
            out_dtype,
            segment_alignment=segment_alignment,
        )

    raise ValueError(f"Unsupported backend for ragged_block_scaled_bmm: {backend!r}")


@supported_compute_capability([80, 86, 87, 89, 100, 103, 110, 120, 121])
def _cutile_masked_scaled_bmm_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    masked_m: torch.Tensor,
    block_scale_type: str,
    max_m_device: Optional[torch.Tensor] = None,
    transpose_a: bool = False,
    transpose_b: bool = True,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["cutile"] = "cutile",
):
    """Validate backend support for the cuTile masked_scaled_bmm path (Blackwell-only)."""
    if block_scale_type not in ("nvfp4", "mxfp4", "mxfp8", "mixed"):
        raise ValueError(
            "masked_scaled_bmm supports block_scale_type in "
            f"('nvfp4', 'mxfp4', 'mxfp8', 'mixed'); got {block_scale_type!r}."
        )
    return True


@backend_requirement(
    {
        "cutile": _cutile_masked_scaled_bmm_requirement,
    },
)
@flashinfer_api
def masked_scaled_bmm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    masked_m: torch.Tensor,
    block_scale_type: str,
    max_m_device: Optional[torch.Tensor] = None,
    transpose_a: bool = False,
    transpose_b: bool = True,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["cutile"] = "cutile",
) -> torch.Tensor:
    r"""Masked block-scaled batched matrix multiplication (FP8/FP4 block-scaled).

    Like :func:`masked_bmm` but with per-block scale tensors applied to ``a`` and
    ``b`` (block-scaled FP8/FP4 inputs). Each batch ``q`` only produces the first
    ``masked_m[q]`` rows of the output. Blackwell-only (uses ``mma_scaled``).

    Parameters
    ----------
    a : torch.Tensor
        Block-scaled batched input (FP8/FP4), shape ``(Q, M, K_A)``.
    b : torch.Tensor
        Block-scaled batched weights (FP8/FP4), shape ``(Q, N, K_B)``.
    a_scale, b_scale : torch.Tensor
        MX-swizzled per-block scale tensors for ``a`` and ``b``.
    masked_m : torch.Tensor
        Per-batch row count, shape ``(Q,)``, int32.
    block_scale_type : str
        One of ``"nvfp4"``, ``"mxfp4"``, ``"mxfp8"``, ``"mixed"``.
    max_m_device : Optional[torch.Tensor]
        Optional device-side scalar with ``max(masked_m)``; computed on device
        when omitted (avoids a host sync).
    transpose_a, transpose_b : bool
        Whether ``a`` / ``b`` are stored transposed (only NT is supported).
    out_dtype : Optional[torch.dtype]
        Output dtype; defaults to ``torch.bfloat16``.
    backend : str
        Implementation backend. Currently only ``"cutile"`` is supported.

    Returns
    -------
    torch.Tensor
        The output tensor ``C`` of shape ``(Q, M, N)``.
    """
    if get_compute_capability(a.device)[0] == 8:  # SM8x runs it on its dense GEMM
        from .fp8_gemm_sm8x import sm8x_masked_scaled_bmm

        return sm8x_masked_scaled_bmm(
            a, b, a_scale, b_scale, masked_m, block_scale_type, max_m_device,
            transpose_a, transpose_b, out_dtype,
        )  # fmt: skip
    if backend == "cutile":
        from .kernels.cutile.masked_scaled_bmm_cutile import (
            masked_scaled_bmm as _masked_scaled_bmm_cutile,
        )

        return _masked_scaled_bmm_cutile(
            a,
            b,
            a_scale,
            b_scale,
            masked_m,
            block_scale_type,
            max_m_device,
            transpose_a,
            transpose_b,
            out_dtype,
        )

    raise ValueError(f"Unsupported backend for masked_scaled_bmm: {backend!r}")


@supported_compute_capability([80, 86, 87, 89, 100, 103, 110, 120, 121])
def _cutile_ragged_scaled_bmm_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    max_m: int,
    block_scale_type: str,
    transpose_a: bool = False,
    transpose_b: bool = True,
    static_persistent: bool = True,
    swizzled_layout_a: bool = True,
    a_global_scale: Optional[torch.Tensor] = None,
    b_global_scale: Optional[torch.Tensor] = None,
    backend: Literal["cutile"] = "cutile",
):
    """Validate backend support for the cuTile ragged_scaled_bmm path (Blackwell-only)."""
    if block_scale_type not in ("nvfp4", "mxfp4", "mxfp8", "mixed"):
        raise ValueError(
            "ragged_scaled_bmm supports block_scale_type in "
            f"('nvfp4', 'mxfp4', 'mxfp8', 'mixed'); got {block_scale_type!r}."
        )
    return True


@backend_requirement(
    {
        "cutile": _cutile_ragged_scaled_bmm_requirement,
    },
)
@flashinfer_api
def ragged_scaled_bmm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    max_m: int,
    block_scale_type: str,
    transpose_a: bool = False,
    transpose_b: bool = True,
    static_persistent: bool = True,
    swizzled_layout_a: bool = True,
    a_global_scale: Optional[torch.Tensor] = None,
    b_global_scale: Optional[torch.Tensor] = None,
    backend: Literal["cutile"] = "cutile",
) -> torch.Tensor:
    r"""Ragged block-scaled batched matrix multiplication (FP8/FP4 block-scaled).

    Like :func:`ragged_block_scaled_bmm` but block-scaled with ``mma_scaled``
    (Blackwell-only) and supporting NVFP4/MXFP4/MXFP8/mixed plus optional global
    scales. Matrix ``A`` is a ragged stack ``(total_m, K_A)`` partitioned by
    ``m_indptr``; ``B`` is batched ``(Q, N, K_B)``. Output is ``(total_m, N)``
    (float32).

    Parameters
    ----------
    a : torch.Tensor
        Ragged block-scaled input (FP8/FP4), shape ``(total_m, K_A)``, segmented
        by ``m_indptr``.
    b : torch.Tensor
        Batched block-scaled weights (FP8/FP4), shape ``(Q, N, K_B)``.
    a_scale, b_scale : torch.Tensor
        MX-swizzled per-block scale tensors for ``a`` and ``b``.
    m_indptr : torch.Tensor
        Segment offsets, shape ``(Q + 1,)``; each entry must be a multiple of 128.
    max_m : int
        Upper bound on any single segment length (host int, used for grid sizing).
    block_scale_type : str
        One of ``"nvfp4"``, ``"mxfp4"``, ``"mxfp8"``, ``"mixed"``.
    transpose_a, transpose_b : bool
        Whether ``a`` / ``b`` are stored transposed (only NT is supported).
    static_persistent : bool
        Kept for API compatibility with the ocean signature.
    swizzled_layout_a : bool
        Whether ``a_scale`` uses the swizzled layout (only ``True`` is supported).
    a_global_scale : Optional[torch.Tensor]
        Optional scalar global scale for ``a``.
    b_global_scale : Optional[torch.Tensor]
        Optional per-batch ``(Q,)`` global scale for ``b``.
    backend : str
        Implementation backend. Currently only ``"cutile"`` is supported.

    Returns
    -------
    torch.Tensor
        The ragged block-scaled output tensor ``C`` of shape ``(total_m, N)``.
    """
    if get_compute_capability(a.device)[0] == 8:  # SM8x runs it on its dense GEMM
        from .fp8_gemm_sm8x import sm8x_ragged_scaled_bmm

        return sm8x_ragged_scaled_bmm(
            a, b, a_scale, b_scale, m_indptr, block_scale_type, transpose_a,
            transpose_b, swizzled_layout_a, a_global_scale, b_global_scale,
        )  # fmt: skip
    if backend == "cutile":
        from .kernels.cutile.ragged_scaled_bmm_cutile import (
            ragged_scaled_bmm as _ragged_scaled_bmm_cutile,
        )

        return _ragged_scaled_bmm_cutile(
            a,
            b,
            a_scale,
            b_scale,
            m_indptr,
            max_m,
            block_scale_type,
            transpose_a,
            transpose_b,
            static_persistent,
            swizzled_layout_a,
            a_global_scale,
            b_global_scale,
        )

    raise ValueError(f"Unsupported backend for ragged_scaled_bmm: {backend!r}")


@functools.cache
def _get_blackwell_bf16_bmm_module(target: Literal["sm100a", "sm103a"]):
    return gen_blackwell_bf16_bmm_module(target).build_and_load()


def get_blackwell_bf16_bmm_module(
    device: Optional[torch.device] = None,
    *,
    backend: Literal["cake"] = "cake",
):
    if device is None:
        device = torch.device("cuda")
    compute_capability = get_compute_capability(device)
    target_by_backend_and_compute_capability: dict[
        tuple[str, int, int], Literal["sm100a", "sm103a"]
    ] = {
        ("cake", 10, 0): "sm100a",
        ("cake", 10, 3): "sm103a",
    }
    target = target_by_backend_and_compute_capability.get(
        (backend, *compute_capability)
    )
    if target is None:
        raise ValueError(
            "CAKE BF16 BMM requires SM100 or SM103; "
            f"got compute capability {compute_capability}"
        )
    return _get_blackwell_bf16_bmm_module(target)


# bmm_bf16(backend="cake") on decode shapes: generated tcgen05 programs
# (flashinfer.jit.cake_bf16_bmm_swap_ab) that put the weight rows (N) in the MMA's
# M and the tokens (M) in its N, so a few tokens still fill one MMA.  A program
# serves exactly the (batch, M, N, K, output dtype) rows listed for its target,
# where it measured faster than the dispatcher above; every other row keeps the
# dispatcher.  FLASHINFER_DISABLE_CAKE_BF16_BMM_SWAP_AB=1 keeps it on every row.
class _SwapAB(NamedTuple):
    """A generated swap-AB program and the CTA tile of its grid."""

    program: str  # the constant of flashinfer.jit.cake_bf16_bmm_swap_ab
    tile_w: int  # weight rows (N) per CTA
    tile_t: int  # tokens (M) per CTA
    split_k: int  # CTAs of one cluster sharing an output tile, each a K share


_BF16, _F16, _F32 = torch.bfloat16, torch.float16, torch.float32
_CAKE_BF16_BMM_SWAP_AB_ROUTES: dict[
    str, dict[tuple[int, int, int, int, torch.dtype], _SwapAB]
] = {
    "sm_100a": {
        (1, 8, 40, 1024, _F32): _SwapAB("W64_T8_S2_SK8_PF_F32", 64, 8, 8),
        (2, 33, 1032, 1024, _BF16): _SwapAB("W64_T16_S8_SK2_PF_BF16", 64, 16, 2),
        (1, 16, 64, 1024, _F16): _SwapAB("W64_T8_S2_SK8_CP_F16", 64, 8, 8),
        (2, 8, 1024, 1024, _F16): _SwapAB("W64_T8_S4_SK4_PF_F16", 64, 8, 4),
        (2, 8, 1024, 1024, _F32): _SwapAB("W64_T8_S4_SK4_PF_F32", 64, 8, 4),
        (2, 8, 1024, 1024, _BF16): _SwapAB("W64_T8_S4_SK4_PF_BF16", 64, 8, 4),
        (4, 16, 1024, 1024, _F16): _SwapAB("W64_T16_S8_SK2_PF_L2_F16", 64, 16, 2),
        (4, 16, 1024, 1024, _F32): _SwapAB("W64_T16_S8_SK2_PF_F32", 64, 16, 2),
        (4, 16, 1024, 1024, _BF16): _SwapAB("W64_T16_S8_SK2_PF_L2_BF16", 64, 16, 2),
    },
    "sm_103a": {
        (1, 8, 40, 1024, _F32): _SwapAB("W64_T8_S2_SK8_CP_F32", 64, 8, 8),
        (2, 33, 1032, 1024, _BF16): _SwapAB("W64_T32_S8_SK2_PF_BF16", 64, 32, 2),
        (1, 16, 64, 1024, _F16): _SwapAB("W64_T8_S2_SK8_CP_F16", 64, 8, 8),
        (2, 8, 1024, 1024, _F16): _SwapAB("W64_T8_S4_SK4_PF_F16", 64, 8, 4),
        (2, 8, 1024, 1024, _F32): _SwapAB("W64_T8_S4_SK4_PF_F32", 64, 8, 4),
        (2, 8, 1024, 1024, _BF16): _SwapAB("W64_T8_S4_SK4_PF_L2_BF16", 64, 8, 4),
        (4, 16, 1024, 1024, _F16): _SwapAB("W64_T16_S8_SK2_PF_F16", 64, 16, 2),
        (4, 16, 1024, 1024, _F32): _SwapAB("W64_T16_S8_SK2_PF_F32", 64, 16, 2),
        (4, 16, 1024, 1024, _BF16): _SwapAB("W64_T16_S8_SK2_PF_BF16", 64, 16, 2),
    },
}
# The generated bindings' arguments: the weights [batch, N, K], the tokens
# [batch, M, K], the output bytes, M, N, K, the batch, then the grid.
_CAKE_BF16_BMM_SWAP_AB_ARGS = (
    "W",
    "A",
    "out",
    "M",
    "N",
    "K",
    "B",
    "grid_x",
    "grid_y",
    "grid_z",
)


# Every row some target routes: a call off this set keeps the dispatcher before
# any other test, so the shapes that keep it pay one set lookup.
_CAKE_BF16_BMM_SWAP_AB_ROWS = frozenset(
    row for routes in _CAKE_BF16_BMM_SWAP_AB_ROUTES.values() for row in routes
)


def _cake_bf16_bmm_swap_ab_row_route(
    device: torch.device, row: tuple[int, int, int, int, torch.dtype]
) -> Optional[Tuple[str, _SwapAB]]:
    """The target and the generated swap-AB program routed for the
    ``(batch, M, N, K, output dtype)`` row on ``device``, or ``None``; the
    operand checks of :func:`_cake_bf16_bmm_swap_ab_route` are not applied."""
    if row not in _CAKE_BF16_BMM_SWAP_AB_ROWS:
        return None
    if os.environ.get("FLASHINFER_DISABLE_CAKE_BF16_BMM_SWAP_AB", "0") == "1":
        return None
    target = CAPABILITY_TARGET.get(get_compute_capability(device))
    route = _CAKE_BF16_BMM_SWAP_AB_ROUTES.get(target, {}).get(row)
    if route is None:
        return None
    return target, route


def _cake_bf16_bmm_swap_ab_route(
    A: torch.Tensor, B: torch.Tensor, out: torch.Tensor
) -> Optional[Tuple[str, _SwapAB]]:
    """The target and the generated swap-AB program serving the call, or ``None``."""
    if A.dim() != 3 or B.dim() != 3:
        return None
    batch, m, k = A.shape
    n = B.shape[2]
    routed = _cake_bf16_bmm_swap_ab_row_route(A.device, (batch, m, n, k, out.dtype))
    if routed is None:
        return None
    target, route = routed
    # The dispatcher's binding rejects dtypes, shapes and strides other than
    # these, a data pointer off 16 bytes and an output overlapping an input, also
    # under skip_check=True; such a call keeps the dispatcher, which raises its
    # usual error.
    if (
        A.dtype != torch.bfloat16
        or B.dtype != torch.bfloat16
        or B.shape != (batch, k, n)
        or out.shape != (batch, m, n)
        or A.stride() != (m * k, k, 1)
        or B.stride() != (k * n, 1, k)
        or out.stride() != (m * n, n, 1)
    ):
        return None
    a, b, o = A.data_ptr(), B.data_ptr(), out.data_ptr()
    if a % 16 != 0 or b % 16 != 0 or o % 16 != 0:
        return None
    a_end = a + A.numel() * A.element_size()
    b_end = b + B.numel() * B.element_size()
    o_end = o + out.numel() * out.element_size()
    if (o < a_end and a < o_end) or (o < b_end and b < o_end):
        return None
    return target, route


@functools.cache
def _get_cake_bf16_bmm_swap_ab_entry(program: str, target: str) -> Callable:
    """The binding of the generated swap-AB ``program`` on ``target``, built and
    loaded once."""
    from ..jit import cake_bf16_bmm_swap_ab as programs

    record = getattr(programs, program)
    if record.args != _CAKE_BF16_BMM_SWAP_AB_ARGS:
        raise RuntimeError(
            f"the generated {record.name} binding takes {list(record.args)}; "
            f"the host passes {list(_CAKE_BF16_BMM_SWAP_AB_ARGS)}"
        )
    return record.entry(target)


def _cake_bf16_bmm_swap_ab_grid(
    route: _SwapAB, m: int, n: int, batch: int
) -> Tuple[int, int, int]:
    """The grid of ``route`` on a [batch, m, n] output: one CTA per output tile
    and K share, the split_k CTAs of a tile consecutive along x (one cluster)."""
    return (
        (n + route.tile_w - 1) // route.tile_w * route.split_k,
        (m + route.tile_t - 1) // route.tile_t,
        batch,
    )


def _run_cake_bf16_bmm_swap_ab(
    target: str,
    route: _SwapAB,
    A: torch.Tensor,
    B: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``out[b] = A[b] @ B[b]`` by the generated swap-AB program of ``route``."""
    batch, m, k = A.shape
    n = B.shape[2]
    entry = _get_cake_bf16_bmm_swap_ab_entry(route.program, target)
    grid_x, grid_y, grid_z = _cake_bf16_bmm_swap_ab_grid(route, m, n, batch)
    with torch.cuda.device(A.device), tvm_ffi.use_torch_stream():
        entry(
            B.transpose(1, 2),
            A,
            out.view(torch.uint8),
            m,
            n,
            k,
            batch,
            grid_x,
            grid_y,
            grid_z,
        )


def _run_cake_bf16_bmm(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    """``out[b] = A[b] @ B[b]`` by ``bmm_bf16(backend="cake")``: the generated
    swap-AB program of the row when one serves it, else the dispatcher."""
    swap_ab = _cake_bf16_bmm_swap_ab_route(A, B, out)
    if swap_ab is not None:
        _run_cake_bf16_bmm_swap_ab(*swap_ab, A, B, out)
    else:
        get_blackwell_bf16_bmm_module(A.device, backend="cake").run(A, B, out)


_INT32_MAX = 2**31 - 1


@functools.lru_cache(maxsize=4096)
def _cake_bf16_bmm_layout_serves(
    a_shape: Tuple[int, ...],
    a_stride: Tuple[int, ...],
    a_dtype: torch.dtype,
    b_shape: Tuple[int, ...],
    b_stride: Tuple[int, ...],
    b_dtype: torch.dtype,
    out_shape: Tuple[int, ...],
    out_stride: Tuple[int, ...],
    out_dtype: torch.dtype,
    a_device: torch.device,
    b_device: torch.device,
    out_device: torch.device,
) -> bool:
    """The checks of :func:`_cake_bf16_bmm_serves` that read no data pointer,
    on the shapes, strides, dtypes and devices of 3D ``A``, ``B`` and ``out``;
    memoized, since a model calls few distinct layouts."""
    if not (a_device.type == "cuda" and a_device == b_device == out_device):
        return False
    if get_compute_capability(a_device) not in ((10, 0), (10, 3)):
        return False
    if a_dtype != torch.bfloat16 or b_dtype != torch.bfloat16:
        return False
    if out_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    batch, m, k = a_shape
    n = b_shape[2]
    if min(batch, m, n, k) <= 0 or batch > 65535 or (n + 31) // 32 > 65535:
        return False
    if n % 8 != 0 or k not in (64, 256, 1024):
        return False
    if tuple(b_shape) != (batch, k, n) or tuple(out_shape) != (batch, m, n):
        return False
    if (
        a_stride != (m * k, k, 1)
        or b_stride != (k * n, 1, k)
        or out_stride != (m * n, n, 1)
    ):
        return False
    return (
        batch * m * k <= _INT32_MAX
        and batch * k * n <= _INT32_MAX
        and batch * m * n * out_dtype.itemsize <= _INT32_MAX
    )


def _cake_bf16_bmm_serves(
    A: torch.Tensor,
    B: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
) -> bool:
    """Whether :func:`_run_cake_bf16_bmm` runs these operands without raising.

    The checks of ``_cake_bmm_bf16_requirement`` plus those the dispatcher's
    binding adds (exact strides, grid and int32 limits, 16-byte data pointers,
    no output overlap), as a bool. The automatic CAKE candidate of
    ``bmm_bf16`` is offered only where this holds, so a cached CAKE winner never
    meets operands it rejects. A bias (``mm_bf16``) or 2D operands never qualify.
    """
    if bias is not None or A.dim() != 3 or B.dim() != 3 or out.dim() != 3:
        return False
    if not _cake_bf16_bmm_layout_serves(
        A.shape,
        A.stride(),
        A.dtype,
        B.shape,
        B.stride(),
        B.dtype,
        out.shape,
        out.stride(),
        out.dtype,
        A.device,
        B.device,
        out.device,
    ):
        return False
    a, b, o = A.data_ptr(), B.data_ptr(), out.data_ptr()
    if a % 16 != 0 or b % 16 != 0 or o % 16 != 0:
        return False
    a_bytes, b_bytes, o_bytes = A.nbytes, B.nbytes, out.nbytes
    if (o < a + a_bytes and a < o + o_bytes) or (o < b + b_bytes and b < o + o_bytes):
        return False
    return True


@functools.lru_cache(maxsize=4096)
def _cake_bf16_bmm_bucket_verdict(
    mapper: Callable[[int], int],
    key: int,
    target: Optional[str],
    batch: int,
    n: int,
    k: int,
    out_dtype: torch.dtype,
    out_size: int,
) -> bool:
    """Whether :func:`_run_cake_bf16_bmm` serves every M >= 1 that ``mapper``
    sends to the bucket ``key``, all with one program, given that
    :func:`_cake_bf16_bmm_serves` accepts the operands of one such M.

    ``target`` is the swap-AB target of the device, ``None`` when no swap-AB
    program can run. The checks of :func:`_cake_bf16_bmm_serves` that depend
    on M are the int32 limits, which grow with M, and the swap-AB rows, which
    each name one exact M. ``mapper`` is non-decreasing, so the bucket is the
    interval [low, high] of M.
    """
    # The int32 limits hold for the whole bucket iff no M beyond the largest
    # M they allow maps to the bucket (or above it).
    m_max = min(_INT32_MAX // (batch * k), _INT32_MAX // (batch * n * out_size))
    if mapper(m_max + 1) <= key:
        return False
    if target is None:
        return True
    # Only the swap-AB rows of these (batch, N, K, dtype) change the program.
    rows = {
        row[1]: route
        for row, route in _CAKE_BF16_BMM_SWAP_AB_ROUTES.get(target, {}).items()
        if (row[0], row[2], row[3], row[4]) == (batch, n, k, out_dtype)
        and mapper(row[1]) == key
    }
    if not rows:
        return True
    # low: the smallest M of the bucket.
    low, high = 1, min(rows)
    while low < high:
        mid = (low + high) // 2
        if mapper(mid) < key:
            low = mid + 1
        else:
            high = mid
    # The bucket holds an M off the rows (one that runs the dispatcher) iff
    # one of its first len(rows) + 1 values is not a row.
    programs: set = set(rows.values())
    for m in range(low, low + len(rows) + 1):
        if mapper(m) != key:
            break
        if m not in rows:
            programs.add(None)
    return len(programs) == 1


def _cake_bf16_bmm_serves_bucket(
    A: torch.Tensor, B: torch.Tensor, out: torch.Tensor
) -> bool:
    """Whether :func:`_run_cake_bf16_bmm` serves, with one program, every M of
    the tuning bucket of these operands' M (for operands
    :func:`_cake_bf16_bmm_serves` accepts).

    The autotuner keys its result by the bucket of M and keeps one entry per
    runner. A CAKE winner of a bucket is found only by calls that list the CAKE
    runner, so the runner list must be the same for every M of the bucket: a
    call that left CAKE out would miss the entry and run the untuned default.
    A swap-AB program also serves its exact row only, so the timed program must
    be the one that runs at every M of the bucket. Under the default buckets
    every swap-AB row shares its bucket with M that run the dispatcher (M=8
    with M=5..7), so a swap-AB row is an automatic candidate only where the
    effective buckets give it a bucket of its own (the mapper of
    ``autotune(round_up=True)`` maps each M to itself).
    """
    batch, m, k = A.shape
    n = B.shape[2]
    mapper = AutoTuner.get().get_effective_map_to_tuning_buckets(
        _BF16_GEMM_SM100_TUNING_CONFIG
    )
    target = None
    if os.environ.get("FLASHINFER_DISABLE_CAKE_BF16_BMM_SWAP_AB", "0") != "1":
        target = CAPABILITY_TARGET.get(get_compute_capability(A.device))
    return _cake_bf16_bmm_bucket_verdict(
        mapper, mapper(m), target, batch, n, k, out.dtype, out.element_size()
    )


def _cake_bf16_bmm_offered(
    A: torch.Tensor,
    B: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
) -> bool:
    """Whether the automatic CAKE candidate of ``bf16_gemm`` is offered for
    these operands: :func:`_cake_bf16_bmm_serves` and
    :func:`_cake_bf16_bmm_serves_bucket`."""
    return _cake_bf16_bmm_serves(A, B, bias, out) and _cake_bf16_bmm_serves_bucket(
        A, B, out
    )


@functools.cache
def _cake_bf16_bmm_runner():
    """The CAKE BF16 BMM as a ``bf16_gemm`` candidate: one configuration (the
    dispatcher routes internally by shape), valid only for the operands
    :func:`_cake_bf16_bmm_offered` accepts."""

    class CakeBf16BmmRunner(TunableRunner):
        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            # inputs layout: a, b, bias, pdl, out, workspace_buffer.  The
            # swap-AB rows are keyed by output dtype, so tune each dtype apart.
            return (str(inputs[4].dtype),)

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> List[int]:
            # The same bucket-wide check as the call site: a profiled bucket
            # where some M leaves CAKE out never times it.
            a, b, bias, _, out, _ = inputs
            return [-1] if _cake_bf16_bmm_offered(a, b, bias, out) else []

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic: int = -1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            a, b, _, _, out, _ = inputs
            _run_cake_bf16_bmm(a, b, out)
            return out

    return CakeBf16BmmRunner()


@functools.cache
def get_gemm_sm100_module():
    module = gen_gemm_sm100_module().build_and_load()
    return module


@functools.cache
def get_gemm_sm120_module():
    module = gen_gemm_sm120_module().build_and_load()
    return module


@functools.cache
def get_gemm_sm120_module_cutlass_fp8():
    """Get CUTLASS FP8 runner for SM120/SM121 using the groupwise scaling kernel."""
    module = get_gemm_sm120_module()

    @functools.cache
    def _decode_for_device(device: torch.device):
        # Older AOT providers may lack fp8_decode. A mixed-GPU wrapper can
        # expose it for a different GPU, so resolve the input's provider first.
        resolve = getattr(module, "_resolve_for_current_device", None)
        if resolve is None:
            return getattr(module, "fp8_decode", None)
        with torch.cuda.device(device):
            return getattr(resolve(), "fp8_decode", None)

    def cutlass_fp8_gemm_runner():
        class CutlassFp8GemmRunner(TunableRunner):
            def _decode_kernel(self, inputs: List[torch.Tensor]):
                a, b, _, _, out, _ = inputs
                if a.ndim != 3 or b.ndim != 3:
                    return None
                batch, m, k = a.shape
                n = b.shape[-1]
                if not (
                    batch == 1
                    and 0 < m <= 8
                    and 0 < n < 2**31
                    and n % 8 == 0
                    and 0 < k < 2**31
                    and k % 16 == 0
                    and b.shape == (1, k, n)
                    and out.shape == (1, m, n)
                    and a.dtype == b.dtype == torch.float8_e4m3fn
                    and out.dtype in (torch.float16, torch.bfloat16)
                    and a.is_contiguous()
                    and b.mT.is_contiguous()
                    and out.is_contiguous()
                    and a.data_ptr() % 4 == 0
                    and b.data_ptr() % 16 == 0
                ):
                    return None
                return _decode_for_device(a.device)

            def validate_tactic(self, inputs: List[torch.Tensor], tactic: int) -> bool:
                return tactic == -1 or (
                    tactic == 0 and self._decode_kernel(inputs) is not None
                )

            def get_valid_tactics(
                self,
                inputs: List[torch.Tensor],
                profile: OptimizationProfile,
            ) -> List[int]:
                return [-1, 0] if self.validate_tactic(inputs, 0) else [-1]

            def forward(
                self,
                inputs: List[torch.Tensor],
                tactic: int = -1,
                do_preparation: bool = False,
                **kwargs,
            ) -> torch.Tensor:
                a, b, scale_a, scale_b, out, workspace_buffer = inputs
                _validate_bmm_fp8_scales(a, b, scale_a, scale_b)

                # A profile can cover other row counts or storage offsets. The
                # default groupwise path remains valid for the whole bucket.
                decode = self._decode_kernel(inputs) if tactic == 0 else None
                if decode is not None:
                    decode(a, b.mT, scale_a, scale_b, out)
                    return out

                # Handle both 2D (MM) and 3D (BMM) cases
                # SM120/SM121 kernel now supports batch operations natively
                if a.dim() == 2:
                    # 2D case: simple matrix multiplication
                    # Make B column-major for the kernel
                    b_col_major = b.transpose(-2, -1)
                else:
                    # 3D case: batch matrix multiplication
                    # B is already in the right format [batch, k, n] (column-major)
                    b_col_major = b

                # Determine dimensions first to know scale granularity
                if a.dim() == 2:
                    n_dim = b_col_major.shape[0]
                    m_dim = a.shape[0]
                    k_dim = a.shape[1]
                    batch_size = 1
                else:
                    n_dim = b_col_major.shape[2]  # BMM case: [batch, k, n]
                    m_dim = a.shape[1]
                    k_dim = a.shape[2]
                    batch_size = a.shape[0]

                scale_gran_m = 1
                scale_gran_n = 128
                scale_gran_k = 128

                # round up to the next multiple
                def _pad_to_multiple(x, multiple):
                    return ((x + multiple - 1) // multiple) * multiple

                # SM120/SM121 CUTLASS blockwise scaling requires:
                # - N % 128 == 0 (ScaleGranularityN)
                # - K % 128 == 0 (TileK)
                # If not aligned, we pad and then slice the result
                n_padded = _pad_to_multiple(n_dim, scale_gran_n)
                k_padded = _pad_to_multiple(k_dim, scale_gran_k)
                needs_n_padding = n_padded != n_dim
                needs_k_padding = k_padded != k_dim

                if not needs_k_padding and not needs_n_padding:
                    # No padding needed
                    a_padded = a
                    b_col_major_padded = b_col_major
                else:
                    # Padding needed
                    if a.dim() == 2:
                        a_padded = a
                        if needs_k_padding:
                            a_padded = torch.nn.functional.pad(
                                a_padded.contiguous(), (0, k_padded - k_dim)
                            )
                        b_col_major_padded = torch.zeros(
                            (n_padded, k_padded),
                            dtype=b_col_major.dtype,
                            device=b_col_major.device,
                        )
                        b_col_major_padded[:n_dim, :k_dim].copy_(b_col_major)
                    else:
                        a_padded = a
                        if needs_k_padding:
                            a_padded = torch.nn.functional.pad(
                                a_padded.contiguous(), (0, k_padded - k_dim)
                            )

                        b_underlying_padded = torch.zeros(
                            (batch_size, n_padded, k_padded),
                            dtype=b_col_major.dtype,
                            device=b_col_major.device,
                        )
                        b_col_major_padded = b_underlying_padded.transpose(-2, -1)
                        b_col_major_padded[:, :k_dim, :n_dim].copy_(b_col_major)

                # Create padded output if needed
                if needs_n_padding:
                    if a.dim() == 2:
                        out_padded = torch.empty(
                            (m_dim, n_padded), device=out.device, dtype=out.dtype
                        )
                    else:
                        out_padded = torch.empty(
                            (batch_size, m_dim, n_padded),
                            device=out.device,
                            dtype=out.dtype,
                        )
                else:
                    out_padded = out

                # For scalar scales, create compatible shapes for SM120/SM121
                if scale_a.numel() == 1:
                    scale_m_count = (
                        batch_size * m_dim + scale_gran_m - 1
                    ) // scale_gran_m
                    scale_k_count = (k_padded + scale_gran_k - 1) // scale_gran_k
                    scale_a_expanded = (
                        scale_a.view(1, 1)
                        .expand(scale_m_count, scale_k_count)
                        .contiguous()
                    )
                else:
                    scale_a_expanded = scale_a

                if scale_b.numel() == 1:
                    scale_n_count = (
                        batch_size * n_padded + scale_gran_n - 1
                    ) // scale_gran_n
                    scale_k_count = (k_padded + scale_gran_k - 1) // scale_gran_k
                    scale_b_expanded = (
                        scale_b.view(1, 1)
                        .expand(scale_n_count, scale_k_count)
                        .contiguous()
                    )
                else:
                    scale_b_expanded = scale_b

                # Call SM120/SM121 gemm_fp8_nt_groupwise (now handles both 2D and 3D)
                module.gemm_fp8_nt_groupwise(
                    workspace_buffer,
                    a_padded,
                    b_col_major_padded,
                    scale_a_expanded,
                    scale_b_expanded,
                    out_padded,
                    scale_gran_m,  # scale_granularity_m
                    scale_gran_n,  # scale_granularity_n
                    scale_gran_k,  # scale_granularity_k (adjusted for small k)
                    "MN",  # scale_major_mode
                )

                # Slice the result if we padded
                if needs_n_padding:
                    if a.dim() == 2:
                        out.copy_(out_padded[:, :n_dim])
                    else:
                        out.copy_(out_padded[:, :, :n_dim])

                return out

        return CutlassFp8GemmRunner()

    # Register the module
    return SimpleNamespace(
        cutlass_fp8_gemm_runner=functools.lru_cache(maxsize=64)(
            cutlass_fp8_gemm_runner
        ),
    )


@functools.cache
def get_gemm_sm100_module_cutlass_fp8():
    module = gen_gemm_sm100_module_cutlass_fp8().build_and_load()

    def cutlass_fp8_gemm_runner():
        class CutlassFp8GemmRunner(TunableRunner):
            def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
                # inputs: a, b, scale_a, scale_b, out, workspace
                return (inputs[4].dtype,)

            def get_valid_tactics(
                self,
                inputs: List[torch.Tensor],
                profile: OptimizationProfile,
            ) -> List[int]:
                return list(range(module.fp8_gemm_tactic_num()))

            def forward(
                self,
                inputs: List[torch.Tensor],
                tactic: int = -1,
                do_preparation: bool = False,
                **kwargs,
            ) -> torch.Tensor:
                a, b, scale_a, scale_b, out, workspace_buffer = inputs
                module.fp8_gemm(
                    a,
                    b.transpose(-2, -1),
                    scale_a,
                    scale_b,
                    out,
                    workspace_buffer,
                    tactic,
                )
                return out

        return CutlassFp8GemmRunner()

    # Register the module
    return SimpleNamespace(
        cutlass_fp8_gemm_runner=functools.lru_cache(maxsize=64)(
            cutlass_fp8_gemm_runner
        ),
    )


_FP8_GEMM_SM100_TUNING_CONFIG = TuningConfig(
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            (0,),  # a_tensor_index
            (-2,),
            get_hybrid_num_tokens_buckets,
            map_to_hybrid_bucket_uncapped,
        ),
    ),
    constraint_specs=(
        ConstraintSpec(
            4,  # out_tensor_index
            -2,
            lambda shapes: shapes[0][-2],
        ),
        ConstraintSpec(
            5,  # workspace_buffer index: scratch buffer that a backend may
            0,  # resize during profiling. Wildcard its size out of the cache
            lambda shapes: shapes[5][0],  # key so a mid-tune resize never
        ),  # changes the key (would otherwise cause a silent cache miss).
    ),
)


@functools.cache
def get_gemm_sm100_module_cutlass_bf16():
    module = gen_gemm_sm100_module_cutlass_bf16().build_and_load()

    def cutlass_bf16_gemm_runner():
        class CutlassBf16GemmRunner(TunableRunner):
            def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
                # inputs: a, b, bias, pdl, out, workspace
                return (inputs[4].dtype,)

            def get_valid_tactics(
                self,
                inputs: List[torch.Tensor],
                profile: OptimizationProfile,
            ) -> List[int]:
                a, b, _, _, out, _ = inputs
                if not _cutlass_bf16_is_aligned(a.shape[-1], b.shape[-1], out.dtype):
                    return []
                return list(range(module.bf16_gemm_tactic_num()))

            def forward(
                self,
                inputs: List[torch.Tensor],
                tactic: int = -1,
                do_preparation: bool = False,
                **kwargs,
            ) -> torch.Tensor:
                a, b, _, _, out, workspace_buffer = inputs
                module.bf16_gemm(
                    a,
                    b.transpose(-2, -1),
                    out,
                    workspace_buffer,
                    tactic,
                )
                return out

        return CutlassBf16GemmRunner()

    return SimpleNamespace(
        cutlass_bf16_gemm_runner=functools.lru_cache(maxsize=64)(
            cutlass_bf16_gemm_runner
        ),
    )


@functools.cache
def get_mm_bf16_cublaslt_module():
    module = gen_mm_bf16_cublaslt_module().build_and_load()

    # Shared by every CublasltBf16GemmRunner instance: candidate descriptors
    # per bucketed problem.
    algo_cache = _CublasltAlgoCache()

    def cublaslt_bf16_gemm_runner():
        class CublasltBf16GemmRunner(_CublasltGemmRunner):
            _cublaslt_label = "BF16"

            def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
                # Semantic key: synthesis-invariant.  M/N/K already live in the
                # AutoTuner's input_shapes with M bucketed; repeating the raw
                # (dynamic) M here made a bucket-tuned entry unreachable at
                # runtime M, silently discarding the tuning.  Layout is part of
                # the semantics because a different stride class is a different
                # problem, and so is the bias alignment class.
                a, b, bias, _, out, _ = inputs
                return (
                    a.dtype,
                    b.dtype,
                    self._compute_dtype(out.dtype),
                    a.stride(-1) == 1,
                    b.stride(-2) == 1,
                    self._pointer_alignment(bias),
                )

            @staticmethod
            def _compute_dtype(out_dtype):
                # cuBLASLt with BF16 inputs supports BF16 or FP32 output natively.
                # FP16 output is achieved via FP32 compute + cast (FP32→FP16
                # preserves more precision than BF16→FP16).
                return _cublaslt_bf16_compute_dtype(out_dtype)

            def _get_algo_identity_status(
                self,
                algo_tensor: torch.Tensor,
                identity_buf: torch.Tensor,
                workspace_bytes: int,
            ) -> int:
                return module.mm_bf16_cublaslt_get_algo_identity(
                    algo_tensor, identity_buf, workspace_bytes
                )

            def _get_algos_and_identities(
                self, inputs, *, algo_m=None
            ) -> tuple[List[tuple], dict]:
                # Keep the descriptor/identity snapshot local to this lookup: a
                # runner can be shared across problems and serving threads.
                # Map either the runtime M or the winner's profile M to
                # the same bucket used to enumerate its tuned tactics.
                a, b, bias, _, out, workspace_buffer = inputs
                compute_dt = self._compute_dtype(out.dtype)
                bucket_m = AutoTuner.get().get_effective_map_to_tuning_buckets(
                    _BF16_GEMM_SM100_TUNING_CONFIG
                )(a.shape[0] if algo_m is None else algo_m)
                key = (
                    _cublaslt_device_key(a.device),
                    bucket_m,
                    b.shape[1],
                    a.shape[1],
                    compute_dt,
                    self._pointer_alignment(bias),
                    workspace_buffer.numel() * workspace_buffer.element_size(),
                )
                cached = algo_cache.get(key)
                if cached is not None:
                    return cached
                identity_buf = torch.empty(
                    _CUBLASLT_MAX_ALGOS * _CUBLASLT_ALGO_IDENTITY_FIELDS,
                    dtype=torch.int64,
                    device="cpu",
                )
                algo_buf = torch.empty(
                    _CUBLASLT_MAX_ALGOS * _CUBLASLT_ALGO_BYTES,
                    dtype=torch.uint8,
                    device="cpu",
                )
                with torch.cuda.device(a.device):
                    cublas_handle = torch.cuda.current_blas_handle()
                proxy_out = (
                    out
                    if out.dtype == compute_dt
                    else torch.empty_like(out, dtype=compute_dt)
                )
                count = module.mm_bf16_cublaslt_get_algos(
                    a,
                    b.transpose(-2, -1),
                    bias,
                    proxy_out,
                    workspace_buffer,
                    cublas_handle,
                    algo_buf,
                    identity_buf,
                    bucket_m,
                )
                if count < 0:
                    raise RuntimeError(
                        f"cuBLASLt BF16 algorithm attribute {-count - 1001} is unavailable"
                    )
                unique_tactics, identity_cache = (
                    self._deduplicate_tactics_and_identities(
                        algo_buf, identity_buf, count
                    )
                )
                algo_cache.put(key, unique_tactics, identity_cache)
                return unique_tactics, identity_cache

            def forward(
                self,
                inputs: List[torch.Tensor],
                tactic=-1,
                do_preparation: bool = False,
                **kwargs,
            ) -> torch.Tensor:
                a, b, bias, _, out, workspace_buffer = inputs
                algo_desc = _cublaslt_algo_arg(tactic)
                with torch.cuda.device(a.device):
                    cublas_handle = torch.cuda.current_blas_handle()
                b_t = b.transpose(-2, -1)

                compute_dt = self._compute_dtype(out.dtype)
                need_cast = out.dtype != compute_dt
                if need_cast:
                    compute_out = torch.empty_like(out, dtype=compute_dt)
                else:
                    compute_out = out

                used_descriptor = module.mm_bf16_cublaslt_run_with_descriptor(
                    a,
                    b_t,
                    bias,
                    compute_out,
                    workspace_buffer,
                    cublas_handle,
                    algo_desc,
                )
                _check_cublaslt_descriptor_ran(used_descriptor, tactic)
                if need_cast:
                    out.copy_(compute_out)
                return out

        return CublasltBf16GemmRunner()

    return SimpleNamespace(
        cublaslt_bf16_gemm_runner=functools.lru_cache(maxsize=64)(
            cublaslt_bf16_gemm_runner
        ),
        mm_bf16_cublaslt_get_algos=module.mm_bf16_cublaslt_get_algos,
        mm_bf16_cublaslt_get_algo_identity=module.mm_bf16_cublaslt_get_algo_identity,
    )


# M bound of the CuTe-DSL low-M runners in backend="auto" / untuned dispatch.
_CUTE_DSL_BF16_MAX_M = 32


_BF16_GEMM_SM100_TUNING_CONFIG = TuningConfig(
    use_cuda_graph=True,
    use_cold_l2_graph_replay=True,
    use_cold_l2_cache=True,
    cold_chain_launches=8,
    profile_arena_input_indices=(1,),  # b
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            (0,),  # a_tensor_index
            (-2,),
            get_hybrid_num_tokens_buckets,
            map_to_hybrid_bucket_uncapped,
        ),
    ),
    constraint_specs=(
        ConstraintSpec(
            4,  # out_tensor_index
            -2,
            lambda shapes: shapes[0][-2],
        ),
        ConstraintSpec(
            5,  # workspace_buffer index
            0,
            # Scratch buffer a backend may resize mid-profile.  Its current
            # allocation size is not a semantic property of the problem, so pin it
            # out of the key; otherwise a resize during tuning publishes entries
            # under a key no later lookup reproduces (#3868).  The workspace
            # *budget* is a policy the prepared launch must satisfy, which is a
            # separate concern from this allocation history.
            lambda shapes: shapes[5][0],
        ),
    ),
)


@functools.lru_cache(maxsize=64)
def _tinygemm_bf16_gemm_runner():
    module = get_tinygemm2_module()

    class TinyGemmBf16GemmRunner(TunableRunner):
        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            # inputs layout: a, b, bias, pdl, out, workspace_buffer
            _, _, bias, pdl, _, _ = inputs
            return (bias is not None, bool(pdl))

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> List[int]:
            if inputs[0].shape[-1] % 8 != 0:
                return []
            return [0]

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic: int = -1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            a, b, bias, pdl, out, _ = inputs
            # Same as TGVRunner.forward(): this must hold even if the
            # requirement checks and get_valid_tactics() were bypassed.
            _require_tma_bf16_k_alignment("TinyGEMM", a.shape[-1])
            weight = b.transpose(-2, -1)
            if bias is None:
                module.tinygemm2_nobias_op(a, weight, out, bool(pdl))
            else:
                module.tinygemm2_op(a, weight, bias, out, bool(pdl))
            return out

    return TinyGemmBf16GemmRunner()


# DEBUG-ONLY toggle (not a public knob): set True to force the legacy C++
# TGV kernel instead of the default CuTeDSL (cute_ext) impl, for local
# comparison/benchmarking. Edit here in source; keep the default False for
# normal use. The C++ kernel is 2D-only, so batched (3D) inputs always fall
# back to cute_ext even when this is True.
_TGV_DEBUG_USE_CPP: bool = False


@functools.cache
def _tgv_gemm_runner(dtype: torch.dtype, use_sm_100f: bool, auto: bool = False):
    """Unified TGV runner: internally dispatches to either the CuTeDSL
    (``cute_ext``) implementation or the legacy C++ kernel based on
    ``_TGV_DEBUG_USE_CPP``. The 11 tactic ids match across both backends (see
    ``_TGV_CUTE_EXT_TACTIC_CONFIGS`` in ``kernels/tgv_gemm_cute_ext.py``
    and ``SUPPORTED_TGV_GEMM_CONFIGS`` in ``csrc/tgv_gemm.cu``), so a
    tactic selected by the autotuner under one impl is meaningful under
    the other.

    Both implementation modules are imported / built lazily on first use,
    so flipping ``_TGV_DEBUG_USE_CPP`` doesn't penalize the unused side.
    """
    cpp_runner: List[TunableRunner] = []  # box for lazy init

    def _get_cpp_runner() -> TunableRunner:
        if not cpp_runner:
            cpp_runner.append(
                get_tgv_gemm_sm10x_module(dtype, use_sm_100f).tgv_gemm_runner()
            )
        return cpp_runner[0]

    class TGVRunner(TunableRunner):
        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> List[int]:
            if inputs[0].shape[-1] % 8 != 0:
                return []
            # forward() routes 2D inputs to the C++ kernel under the debug
            # toggle, which has its own (smaller) tactic table.
            if _TGV_DEBUG_USE_CPP and inputs[0].dim() == 2:
                return _get_cpp_runner().get_valid_tactics(inputs, profile)
            from .kernels.tgv_gemm_cute_ext import (
                get_tgv_cute_ext_auto_tactics,
                get_tgv_cute_ext_valid_tactics,
            )

            if auto and autotune_max_candidates() is not None:
                return get_tgv_cute_ext_auto_tactics(inputs[0].device)
            return get_tgv_cute_ext_valid_tactics(inputs[0].device)

        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            # The valid tactic ids depend on the arch (SM107-only ids), so a
            # tuned tactic must not be reused on another arch. FP32 output is
            # tuned apart; BF16 keeps its existing key so saved entries match.
            cap = torch.cuda.get_device_capability(inputs[0].device)
            if inputs[4].dtype == torch.bfloat16:
                return (cap,)
            return (cap, str(inputs[4].dtype))

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic: int = -1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            a, b, bias, pdl, out, *_ = inputs
            # skip_check=True and the default tactic -1 reach forward() without
            # going through the requirement checks or get_valid_tactics().
            _require_tma_bf16_k_alignment("TGV", a.shape[-1])
            # The C++ TGV kernel is 2D-only — always fall back to cute_ext
            # for batched inputs regardless of the toggle.
            if _TGV_DEBUG_USE_CPP and a.dim() == 2:
                return _get_cpp_runner().forward(
                    inputs, tactic=tactic, do_preparation=do_preparation, **kwargs
                )
            from .kernels.tgv_gemm_cute_ext import (
                get_tgv_cute_ext_default_tactic,
                run_tgv_cute_ext,
            )

            if tactic < 0:
                tactic = get_tgv_cute_ext_default_tactic()
            return run_tgv_cute_ext(a, b, bias, out, bool(pdl), tactic)

    return TGVRunner()


def _bf16_cute_dsl_full_tactics() -> bool:
    """``FLASHINFER_MM_BF16_CUTE_DSL_FULL_TACTICS=1`` profiles every pipeline depth."""
    return os.environ.get("FLASHINFER_MM_BF16_CUTE_DSL_FULL_TACTICS", "0") == "1"


def _deepest_stage_per_config(tactics: list, stage_index: int) -> list:
    """Keep ``tactics[0]`` (the default) and the deepest stage count of every
    config that differs only in it, in first-seen order.

    In a B300 sweep of every tactic (21 shapes, M = 1..32) the deepest stage
    left after the runners' own pruning was within 2.2% of the best stage.
    """
    if not tactics or _bf16_cute_dsl_full_tactics():
        return tactics
    deepest: dict = {}
    for tactic in tactics:
        config = tactic[:stage_index] + tactic[stage_index + 1 :]
        if config not in deepest or tactic[stage_index] > deepest[config][stage_index]:
            deepest[config] = tactic
    return list(dict.fromkeys((tactics[0], *deepest.values())))


class _CuteDSLBf16Runner(TunableRunner):
    """Base of the runners behind ``backend="cute-dsl"``.

    ``_cute_dsl_bf16_runners`` lists every runner of the backend so that one
    autotune call profiles each of them on the buckets it owns; a runner
    returns no tactics for a profile whose M it does not serve. The defaults
    here describe the CuTe-DSL kernels (M <= ``_CUTE_DSL_BF16_MAX_M``, one
    cache-key layout). After autotuner selection, ``supports_inputs`` and
    ``is_tactic_compatible`` are re-checked against the real inputs because a
    cached entry can come from a bucket on the other side of
    ``_CUTE_DSL_BF16_MAX_M`` or from another M.
    """

    def __init__(self, compute_capability: int) -> None:
        self.compute_capability = compute_capability

    def supports_inputs(self, inputs: List[torch.Tensor]) -> bool:
        a, *_ = inputs
        return 1 <= a.shape[0] <= _CUTE_DSL_BF16_MAX_M

    def is_tactic_compatible(self, inputs: List[torch.Tensor], tactic: object) -> bool:
        return True

    def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
        a, _, bias, pdl, out, *_ = inputs
        return (
            str(a.dtype),
            str(out.dtype),
            bias is not None,
            bool(pdl),
            self.compute_capability,
        )

    def get_tactic_cache_key(self, inputs: List[torch.Tensor]) -> tuple | None:
        # Only the opt-in full list reports a pool, so entries tuned before the
        # stage pruning keep serving and the full list retunes.
        return ("full_tactics", True) if _bf16_cute_dsl_full_tactics() else None

    def _compile_requests(self, inputs: List[torch.Tensor], tactics: list) -> list:
        """``(family, params)`` of the kernels the default tactic and
        ``tactics`` compile for ``inputs`` (see
        ``precompile_bf16_cute_dsl_tactics``)."""
        return []

    def precompile_tactics(
        self,
        inputs: List[torch.Tensor],
        tactics: List[Any],
        profile: OptimizationProfile,
        **kwargs,
    ) -> bool:
        try:
            requests = self._compile_requests(
                inputs, [tactic for tactic in tactics if tactic != -1]
            )
            if requests:
                precompile_bf16_cute_dsl_tactics(requests, inputs[0].device)
        except Exception as exc:
            logger.warning(
                "BF16 CuTe-DSL precompilation failed; compiling on demand: %s", exc
            )
        # The autotuner's preparation call still runs the default tactic.
        return False

    def schedule_precompile(
        self,
        inputs: List[torch.Tensor],
        profiles: List[OptimizationProfile],
        tactic_filter,
    ) -> None:
        """Queue the kernels every runner of the backend will compile for
        ``profiles``, profile by profile, so the workers compile while earlier
        profiles are profiled. The runners share the workers; the first one
        called in an autotune context queues for all of them."""
        signature = (
            tuple(
                (tuple(t.shape), t.stride(), t.dtype) if torch.is_tensor(t) else t
                for t in inputs[:5]
            ),
            tuple(p.get_opt_shapes() for p in profiles),
        )
        scheduled = bf16_cute_dsl_scheduled(inputs[0].device)
        if scheduled is None or signature in scheduled:
            return
        scheduled.add(signature)
        try:
            runners = _cute_dsl_bf16_runners(inputs)
            requests = []
            for profile in profiles:
                tensors = _profile_shaped_inputs(inputs, profile)
                for runner in runners:
                    tactics = tactic_filter(
                        runner, runner.get_valid_tactics(tensors, profile)
                    )
                    if tactics:
                        requests += runner._compile_requests(
                            tensors, [tactic for tactic in tactics if tactic != -1]
                        )
            if requests:
                precompile_bf16_cute_dsl_tactics(requests, inputs[0].device, wait=False)
        except Exception as exc:
            scheduled.discard(signature)  # a later call may try again
            logger.warning(
                "BF16 CuTe-DSL precompile scheduling failed; compiling on demand: %s",
                exc,
            )


def _profile_shaped_inputs(
    inputs: List[torch.Tensor], profile: OptimizationProfile
) -> List[torch.Tensor]:
    """Uninitialized stand-ins for the tensors the autotuner synthesizes for
    ``profile`` (contiguous, at the profile's shapes); other inputs as given."""
    tensors = []
    for tensor, dims, shape in zip(
        inputs, profile.shapes, profile.get_opt_shapes(), strict=True
    ):
        if (
            torch.is_tensor(tensor)
            and any(isinstance(dim, DynamicDim) for dim in dims)
            and (tuple(tensor.shape) != shape or not tensor.is_contiguous())
        ):
            tensor = torch.empty(shape, dtype=tensor.dtype, device=tensor.device)
        tensors.append(tensor)
    return tensors


@functools.cache
def _cute_dsl_splitk_bf16_gemm_runner(
    compute_capability: int,
):
    from .kernels.dense_bf16_gemm_sm100_splitk import (
        _CTA_K,
        _MAX_M,
        SplitKTactic,
        _arch,
        _leading_dims,
        autotune_tactics,
        default_tactic,
        run_splitk_dense,
    )

    # Serves M <= 256 (with pruned autotune tactics for M > 32) whenever K is a
    # positive multiple of CTA_K=128 and operands satisfy the 32-byte alignment
    # required by the split-K kernel.
    class CuteDSLSplitKBf16Runner(_CuteDSLBf16Runner):
        def supports_inputs(self, inputs: List[torch.Tensor]) -> bool:
            a, b, _, _, out, *_ = inputs
            return (
                1 <= a.shape[0] <= _MAX_M
                and a.shape[1] > 0
                and a.shape[1] % _CTA_K == 0
                and a.data_ptr() % 32 == 0
                and b.data_ptr() % 32 == 0
                and (out is None or out.data_ptr() % 32 == 0)
            )

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> list[tuple[int, int, int, int]]:
            if not self.supports_inputs(inputs):
                return []
            a, b, *_ = inputs
            m, k = a.shape
            n = b.shape[1]
            # Default selection and pruning read the SM count, cluster capacity,
            # and SMEM capacity of the current device.
            with torch.cuda.device(a.device):
                try:
                    default = default_tactic(m, n, k)
                except ValueError:
                    return []
                tactics = autotune_tactics(m, n, k)
            return _deepest_stage_per_config(
                list(dict.fromkeys(astuple(config) for config in (default, *tactics))),
                stage_index=3,  # (mma_m, mma_n, split_k, ab_stages)
            )

        def _compile_requests(self, inputs: List[torch.Tensor], tactics: list) -> list:
            if not self.supports_inputs(inputs):
                return []
            a, b, bias, pdl, out, *_ = inputs
            configs = [tuple(tactic) for tactic in tactics]
            try:
                m, k = a.shape
                with torch.cuda.device(a.device):
                    configs.append(astuple(default_tactic(m, b.shape[1], k)))
            except ValueError:
                pass
            leading_dims = _leading_dims(a, b, out)
            arch = _arch(a.get_device())
            return [
                (
                    "splitk",
                    dict(
                        dtype=str(a.dtype),
                        tactic=config,
                        use_pdl=bool(pdl),
                        has_bias=bias is not None,
                        leading_dims=leading_dims,
                        arch=arch,
                    ),
                )
                for config in configs
            ]

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=-1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            a, b, bias, pdl, out, *_ = inputs
            if tactic == -1:
                with torch.cuda.device(a.device):
                    tactic = default_tactic(a.shape[0], b.shape[1], a.shape[1])
            else:
                try:
                    tactic = SplitKTactic(*tactic)
                except TypeError as error:
                    raise ValueError(
                        "CuTeDSL split-K tactics must be "
                        "(mma_m, mma_n, split_k, ab_stages)."
                    ) from error
            return run_splitk_dense(a, b, bias, out, bool(pdl), tactic)

    return CuteDSLSplitKBf16Runner(compute_capability)


@functools.cache
def _cute_dsl_warp_splitk_bf16_gemm_runner(compute_capability: int):
    from .kernels.dense_bf16_gemm_warp_splitk import (
        WarpSplitKTactic,
        autotune_tactics,
        default_tactic,
        run_warp_splitk_dense,
        validate_inputs,
        validate_tactic,
    )

    class CuteDSLWarpSplitKBf16Runner(_CuteDSLBf16Runner):
        def supports_inputs(self, inputs: List[torch.Tensor]) -> bool:
            a, b, bias, _, out, *_ = inputs
            if out.dtype != torch.bfloat16:
                return False
            try:
                validate_inputs(a, b, out, bias)
            except ValueError:
                return False
            return super().supports_inputs(inputs)

        def is_tactic_compatible(
            self, inputs: List[torch.Tensor], tactic: object
        ) -> bool:
            if tactic == -1:
                return True
            if not isinstance(tactic, (tuple, list)):
                return False
            a, b, *_ = inputs
            try:
                # The SMEM bound is the device's.
                with torch.cuda.device(a.device):
                    validate_tactic(
                        WarpSplitKTactic(*tactic), a.shape[0], b.shape[1], a.shape[1]
                    )
            except (TypeError, ValueError):
                return False
            return True

        def get_valid_tactics(
            self, inputs: List[torch.Tensor], profile: OptimizationProfile
        ) -> list[tuple[int, int, int, int, int]]:
            if not self.supports_inputs(inputs):
                return []
            a, b, *_ = inputs
            with torch.cuda.device(a.device):
                tactics = [
                    astuple(config)
                    for config in autotune_tactics(a.shape[0], b.shape[1], a.shape[1])
                ]
            # (output_tile, token_tile, k_tile, stages, b_loader_warps)
            return _deepest_stage_per_config(tactics, stage_index=3)

        def _compile_requests(self, inputs: List[torch.Tensor], tactics: list) -> list:
            if not self.supports_inputs(inputs):
                return []
            a, b, bias, pdl, *_ = inputs
            m, k = a.shape
            n = b.shape[1]
            with torch.cuda.device(a.device):
                default = astuple(default_tactic(m, n, k))
            return [
                (
                    "warp_splitk",
                    dict(
                        dtype=str(a.dtype),
                        k=k,
                        tactic=tuple(config),
                        use_pdl=bool(pdl),
                        has_bias=bias is not None,
                    ),
                )
                for config in (*tactics, default)
            ]

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=-1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            a, b, bias, pdl, out, *_ = inputs
            with torch.cuda.device(a.device):
                if tactic == -1:
                    tactic = default_tactic(a.shape[0], b.shape[1], a.shape[1])
                else:
                    try:
                        tactic = WarpSplitKTactic(*tactic)
                    except TypeError as error:
                        raise ValueError(
                            "CuTeDSL warp split-K tactics must be "
                            "(output_tile, token_tile, k_tile, stages, "
                            "b_loader_warps)."
                        ) from error
                return run_warp_splitk_dense(a, b, out, bool(pdl), tactic, bias)

    return CuteDSLWarpSplitKBf16Runner(compute_capability)


@functools.cache
def _cute_dsl_direct_bf16_gemm_runner(
    compute_capability: int,
):
    from .kernels.dense_bf16_gemm_direct import (
        DirectTactic,
        autotune_tactics,
        default_tactic,
        is_direct_bf16_gemm_candidate_sm100,
        run_direct_dense,
        validate_tactic,
    )

    class CuteDSLDirectBf16Runner(_CuteDSLBf16Runner):
        def supports_inputs(self, inputs: List[torch.Tensor]) -> bool:
            a, b, bias, *_ = inputs
            if bias is not None:  # the Direct kernel has no bias epilogue
                return False
            # Outside this M x N region warp / cluster Split-K matched or beat
            # direct (cold-L2 B200/B300 sweep), so its tactics would only add
            # autotune compiles.
            if not is_direct_bf16_gemm_candidate_sm100(a.shape[0], b.shape[1]):
                return False
            try:
                default_tactic(a.shape[0], b.shape[1], a.shape[1])
            except ValueError:
                return False
            return True

        def is_tactic_compatible(
            self, inputs: List[torch.Tensor], tactic: object
        ) -> bool:
            if tactic == -1:
                return True
            a, b, *_ = inputs
            try:
                if not isinstance(tactic, (DirectTactic, tuple, list)):
                    return False
                tactic = (
                    tactic
                    if isinstance(tactic, DirectTactic)
                    else DirectTactic(*tactic)
                )
                validate_tactic(tactic, a.shape[0], b.shape[1], a.shape[1])
            except (TypeError, ValueError):
                return False
            return True

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> list[tuple[int, int, int]]:
            if not self.supports_inputs(inputs):
                return []
            a, b, *_ = inputs
            return [
                astuple(config)
                for config in autotune_tactics(a.shape[0], b.shape[1], a.shape[1])
            ]

        def _compile_requests(self, inputs: List[torch.Tensor], tactics: list) -> list:
            if not self.supports_inputs(inputs):
                return []
            a, b, _, pdl, *_ = inputs
            m, k = a.shape
            n = b.shape[1]
            default = astuple(default_tactic(m, n, k))
            return [
                (
                    "direct",
                    dict(
                        dtype=str(a.dtype),
                        k=k,
                        tactic=tuple(config),
                        use_pdl=bool(pdl),
                    ),
                )
                for config in (*tactics, default)
            ]

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=-1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            a, b, bias, pdl, out, *_ = inputs
            if bias is not None:
                raise ValueError("CuTeDSL direct GEMM does not support bias.")
            if tactic == -1:
                tactic = default_tactic(a.shape[0], b.shape[1], a.shape[1])
            else:
                try:
                    tactic = DirectTactic(*tactic)
                except TypeError as error:
                    raise ValueError(
                        "CuTeDSL direct tactics must be "
                        "(block_size, outputs_per_block, rows_per_block)."
                    ) from error
            return run_direct_dense(a, b, out, bool(pdl), tactic)

    return CuteDSLDirectBf16Runner(compute_capability)


@functools.cache
def _cute_dsl_sm107_persistent_bf16_gemm_runner(compute_capability: int):
    from .kernels.dense_bf16_gemm_sm107 import (
        Sm107Bf16Tactic,
        autotune_tactics,
        default_tactic,
        run_persistent_dense,
        validate_inputs,
        validate_tactic,
    )

    class CuteDSLSm107PersistentBf16Runner(_CuteDSLBf16Runner):
        """SM107 persistent BF16 GEMM (ported from TensorRT-LLM) for M > 32.

        Tactics: normal or swap-AB orientation x MMA tile/cluster x direct
        split-K. Without autotuning, ``default_tactic`` picks one from the
        shape.
        """

        def supports_inputs(self, inputs: List[torch.Tensor]) -> bool:
            a, b, bias, _, out, *_ = inputs
            if a.shape[0] <= _CUTE_DSL_BF16_MAX_M or bias is not None:
                return False
            try:
                validate_inputs(a, b, out)
            except ValueError:
                return False
            return True

        def is_tactic_compatible(
            self, inputs: List[torch.Tensor], tactic: object
        ) -> bool:
            if tactic == -1:
                return True
            if not isinstance(tactic, (tuple, list)):
                return False
            a, b, *_ = inputs
            try:
                validate_tactic(
                    Sm107Bf16Tactic(*tactic), a.shape[0], b.shape[1], a.shape[1]
                )
            except (TypeError, ValueError):
                return False
            return True

        def get_valid_tactics(
            self, inputs: List[torch.Tensor], profile: OptimizationProfile
        ) -> list[tuple[bool, bool, int, int, int, int, int]]:
            if not self.supports_inputs(inputs):
                return []
            a, b, *_ = inputs
            return [
                astuple(config)
                for config in autotune_tactics(a.shape[0], b.shape[1], a.shape[1])
            ]

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=-1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            # pdl is ignored: the kernel does not use programmatic launch.
            a, b, _, _, out, *_ = inputs
            if tactic == -1:
                tactic = default_tactic(a.shape[0], b.shape[1], a.shape[1], a.device)
            else:
                tactic = Sm107Bf16Tactic(*tactic)
            return run_persistent_dense(a, b, out, tactic)

    return CuteDSLSm107PersistentBf16Runner(compute_capability)


def _cute_dsl_bf16_runners(
    inputs: List[torch.Tensor], include_sm107_persistent: bool = False
) -> List[_CuteDSLBf16Runner]:
    """Return the runners of ``backend="cute-dsl"`` for ``inputs``, best first.

    Keep every available runner for synthesized buckets: direct and warp Split-K
    serve M <= 32, cluster Split-K serves M <= 256, and with
    ``include_sm107_persistent`` the SM107 persistent kernel serves M > 32.
    Runtime-supported runners come first, so ``[0]`` is a valid no-autotune
    default. Within that group, prefer direct where its shape heuristic
    applies, then warp, then cluster Split-K.
    """
    from ..cute_dsl.availability import (
        is_cute_dsl_experimental_available,
        is_rubin_cute_dsl_available,
    )
    from .kernels.dense_bf16_gemm_direct import prefer_direct_bf16_gemm_sm100

    a, b, *_ = inputs
    m, k = a.shape
    n = b.shape[1]
    major, minor = torch.cuda.get_device_capability(a.device)
    compute_capability = major * 10 + minor
    families = _cute_dsl_bf16_tactic_families(a.device)
    direct = (
        _cute_dsl_direct_bf16_gemm_runner(compute_capability)
        if "direct" in families
        else None
    )
    warp_splitk = (
        _cute_dsl_warp_splitk_bf16_gemm_runner(compute_capability)
        if "warp_splitk" in families and is_cute_dsl_experimental_available()
        else None
    )
    cluster_splitk = (
        _cute_dsl_splitk_bf16_gemm_runner(compute_capability)
        if "splitk" in families
        else None
    )
    sm107_persistent = (
        _cute_dsl_sm107_persistent_bf16_gemm_runner(compute_capability)
        if include_sm107_persistent
        and compute_capability == 107
        and is_rubin_cute_dsl_available()
        else None
    )

    prefer_direct = (
        direct is not None
        and direct.supports_inputs(inputs)
        and prefer_direct_bf16_gemm_sm100(m, n, k)
    )
    if m > _CUTE_DSL_BF16_MAX_M:
        ordered = (sm107_persistent, cluster_splitk, warp_splitk, direct)
    elif prefer_direct:
        ordered = (direct, warp_splitk, cluster_splitk, sm107_persistent)
    else:
        ordered = (warp_splitk, cluster_splitk, direct, sm107_persistent)
    return sorted(
        (runner for runner in ordered if runner is not None),
        key=lambda runner: not runner.supports_inputs(inputs),
    )


def bf16_gemm_sm100(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor,
    pdl: bool,
    out: torch.Tensor,
    workspace_buffer: torch.Tensor,
    runner_names: List[str],
    auto: bool = False,
) -> None:
    use_sm_100f = is_sm100f_supported(a.device)

    tuner = AutoTuner.get()
    # Capture the real tensors' stride layout so the cuDNN graph built
    # for autotune profiling (where ``a`` is a torch.rand-synthesized
    # contiguous tensor) matches the graph used at runtime.
    is_a_k_major = a.stride(-1) == 1
    is_b_k_major = b.stride(-2) == 1

    inputs = [a, b, bias, pdl, out, workspace_buffer]
    runners = []
    if "cudnn" in runner_names:
        runners.append(
            _cudnn_gemm_bf16_runner(
                is_a_k_major=is_a_k_major,
                is_b_k_major=is_b_k_major,
            )
        )
    if "cublaslt" in runner_names:
        runners.append(get_mm_bf16_cublaslt_module().cublaslt_bf16_gemm_runner())
    if "cutlass" in runner_names:
        runners.append(get_gemm_sm100_module_cutlass_bf16().cutlass_bf16_gemm_runner())
    if "tgv" in runner_names:
        # Single TGV runner; dispatches to cute_ext or C++ internally
        # based on ``_TGV_DEBUG_USE_CPP`` (see ``_tgv_gemm_runner``).
        runners.append(_tgv_gemm_runner(a.dtype, use_sm_100f, auto=auto))
    if "tinygemm" in runner_names:
        runners.append(_tinygemm_bf16_gemm_runner())
    if "cute-dsl" in runner_names:
        # The SM107 persistent kernel's tactics only join explicit "cute-dsl"
        # calls, so the "auto" sweep does not grow by them.
        runners.extend(
            _cute_dsl_bf16_runners(
                inputs, include_sm107_persistent=runner_names == ["cute-dsl"]
            )
        )
    # bmm_bf16(backend="auto") lists "cake" after other backends, and only
    # while the tuner may select it (_cake_auto_candidate_open, evaluated once
    # per call by _heuristic_func_bmm_bf16). It is
    # appended last, so it never becomes the untuned default runners[0]; only
    # for operands it serves (3D, no bias), so a cached CAKE winner never meets
    # operands it rejects; and only where it serves every M of the tuning
    # bucket of M with one program, so every call of a bucket lists the same
    # runners (a CAKE winner is never a cache miss for another M).
    if "cake" in runner_names and runners and _cake_bf16_bmm_offered(a, b, bias, out):
        runners.append(_cake_bf16_bmm_runner())
    assert runners, "No suitable runners found"

    # cuDNN, cuBLASLt and CUTLASS keys do not record pdl, so a pdl=False winner
    # would answer pdl=True lookups (and vice versa): tune pdl=True under its
    # own op. Skipping "bf16_gemm" keeps skipping these calls.
    custom_op = "bf16_gemm"
    if pdl and custom_op not in tuner._effective_skip_ops:
        custom_op = "bf16_gemm_pdl"

    runner, tactic = tuner.choose_one(
        custom_op,
        runners,
        _BF16_GEMM_SM100_TUNING_CONFIG,
        inputs,
    )

    # A cached cute-dsl entry can come from a bucket on the other side of M=32
    # (custom tuning buckets, rounding) or carry a tactic illegal for this M
    # (e.g. a Direct rows_per_block that does not divide M); fall back to the
    # default runner and tactic, as the autotuner itself does.
    if isinstance(runner, _CuteDSLBf16Runner) and not (
        runner.supports_inputs(inputs) and runner.is_tactic_compatible(inputs, tactic)
    ):
        runner, tactic = runners[0], -1

    runner(inputs=inputs, tactic=tactic)


def _cute_dsl_fp8_gemm_runner():
    """Create a TunableRunner for CuTe-DSL FP8 GEMM on SM107 (Rubin).

    Each tactic corresponds to an index into SM107_AUTOTUNE_CONFIGS.

    :return: A TunableRunner instance
    """
    from .kernels.bmm_fp8_wrapper import (
        get_valid_sm107_configs as get_valid_configs,
    )
    from .kernels.bmm_fp8_wrapper import SM107_AUTOTUNE_CONFIGS as AUTOTUNE_CONFIGS

    class CuteDslFp8GemmRunner(TunableRunner):
        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> List[int]:
            """Return valid tactic indices for the given problem size.

            Each tactic index corresponds to a configuration in AUTOTUNE_CONFIGS.
            """
            from ..cute_dsl.utils import torch_dtype_to_cutlass

            a, b, scale_a, scale_b, out, workspace_buffer = inputs
            batch, m, k = a.shape
            _, _, n = out.shape

            # Map torch dtype to cutlass dtype for validation
            try:
                ab_dtype = torch_dtype_to_cutlass(a.dtype)
                c_dtype = torch_dtype_to_cutlass(out.dtype)
            except TypeError:
                # Skip this runner if dtype not recognized
                return []

            # Detect memory layout
            def detect_major(tensor, dim_names):
                strides = tensor.stride()
                if strides[1] == 1:
                    return dim_names[0]
                elif strides[2] == 1:
                    return dim_names[1]
                else:
                    return dim_names[1] if strides[1] >= strides[2] else dim_names[0]

            a_major = detect_major(a, ("m", "k"))
            b_major = detect_major(b, ("k", "n"))
            c_major = "n"

            valid_indices = get_valid_configs(
                m, n, k, batch, ab_dtype, c_dtype, a_major, b_major, c_major
            )

            # Return valid tactics or empty list if none valid
            # Returning [] tells autotuner to skip this runner for this problem size
            # DO NOT return [0] as fallback - this causes kernel to run with invalid config
            return list(valid_indices) if valid_indices else []

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic: int = -1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            """Execute the kernel with the specified tactic (config index)."""
            from .kernels.bmm_fp8_wrapper import bmm_fp8_cute_dsl
            from ..cute_dsl.utils import torch_dtype_to_cutlass

            a, b, scale_a, scale_b, out, workspace_buffer = inputs

            # When the autotuner has no cached pick (non-tuning mode), pick a
            # config index analytically
            if tactic < 0 or tactic >= len(AUTOTUNE_CONFIGS):
                batch, m, k = a.shape
                _, _, n = out.shape
                try:
                    ab_dtype = torch_dtype_to_cutlass(a.dtype)
                    c_dtype = torch_dtype_to_cutlass(out.dtype)
                except TypeError:
                    tactic = 0
                else:
                    a_strides = a.stride()
                    if a_strides[1] == 1:
                        a_major = "m"
                    elif a_strides[2] == 1:
                        a_major = "k"
                    else:
                        a_major = "k" if a_strides[1] >= a_strides[2] else "m"
                    b_strides = b.stride()
                    if b_strides[1] == 1:
                        b_major = "k"
                    elif b_strides[2] == 1:
                        b_major = "n"
                    else:
                        b_major = "n" if b_strides[1] >= b_strides[2] else "k"
                    c_major = "n"
                    # Never hardcode a config index here. SM107 config 0 is a
                    # 2-CTA 256x256 tile ("best for large problems"); on a small
                    # problem _can_implement_config_sm107 rejects it, and running
                    # an invalid 2-CTA config is an illegal instruction (the
                    # mma_tiler M>=256 constraint in bmm_fp8_wrapper). This is the
                    # same reason get_valid_tactics returns [] rather than [0].
                    valid_indices = get_valid_configs(
                        m,
                        n,
                        k,
                        batch,
                        ab_dtype,
                        c_dtype,
                        a_major,
                        b_major,
                        c_major,
                    )
                    if not valid_indices:
                        raise ValueError(
                            "No valid cute-dsl SM107 bmm_fp8 config for problem "
                            f"(batch={batch}, m={m}, n={n}, k={k}, "
                            f"ab_dtype={ab_dtype}, c_dtype={c_dtype}). "
                            "Run autotuning or select a different backend."
                        )
                    tactic = valid_indices[0]

            # CuTe-DSL kernel handles the computation with scale fused into epilogue.
            # The kernel natively supports Float16, BFloat16, and Float32 output.
            # Scale is applied in Float32 precision inside the kernel's epilogue
            # before the final dtype conversion.
            bmm_fp8_cute_dsl(
                a, b, scale_a, scale_b, out.dtype, out, config_index=tactic
            )
            return out

    return CuteDslFp8GemmRunner()


def _cute_dsl_fp8_gemm_runner_sm107():
    """Create a TunableRunner for CuTe-DSL FP8 GEMM on SM107 (Rubin)."""
    return _cute_dsl_fp8_gemm_runner()


def fp8_gemm_sm100(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out: torch.Tensor,
    workspace_buffer: torch.Tensor,
    runner_names: List[str],
    bias: Optional[torch.Tensor] = None,
) -> None:
    if bias is not None and runner_names != ["cublas"]:
        # The backend checks refuse this too, but skip_check=True skips them.
        raise ValueError("bmm_fp8 supports a bias only with the cublas backend.")
    tuner = AutoTuner.get()

    # Keep the caller's order: untuned, the autotuner runs runners[0].
    runner_factories = {
        "cutlass_sm10x": lambda: (
            get_gemm_sm100_module_cutlass_fp8().cutlass_fp8_gemm_runner()
        ),
        "cutlass_sm12x": lambda: (
            get_gemm_sm120_module_cutlass_fp8().cutlass_fp8_gemm_runner()
        ),
        "cublas": lambda: get_gemm_module().cublas_fp8_gemm_runner(),
        "cudnn": lambda: _cudnn_gemm_fp8_runner(),
        "cute-dsl_sm107": _cute_dsl_fp8_gemm_runner_sm107,
    }
    major, minor = get_compute_capability(a.device)
    # SM8x has no FP8 MMA: every backend runs the SM8x dense GEMM, but SM89 keeps
    # its native cuBLAS / cuDNN runners
    if major == 8 and (minor != 9 or not {"cublas", "cudnn"} & set(runner_names)):
        from .fp8_gemm_sm8x import Sm8xFp8Runner

        runners = [Sm8xFp8Runner(runner_names)]
    else:
        runners = [
            runner_factories[name]()
            for name in runner_names
            if name in runner_factories
        ]
    assert runners, "No suitable runners found"

    inputs = [a, b, scale_a, scale_b, out, workspace_buffer]
    if bias is not None:
        # Only the cuBLAS runner takes a bias. It is appended only when given,
        # so unbiased calls keep their tuning cache keys.
        inputs.append(bias)
    runner, tactic = tuner.choose_one(
        "fp8_gemm",
        runners,
        _FP8_GEMM_SM100_TUNING_CONFIG,
        inputs,
    )

    runner(inputs=inputs, tactic=tactic)


def _fp4_gemm_stream_k_flag_set() -> bool:
    """Whether FLASHINFER_FP4_GEMM_DISABLE_STREAM_K is "1"; the value is not cached."""
    return os.environ.get("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", "0") == "1"


@functools.cache
def _warn_fp4_flag_no_effect() -> None:
    """Warn that FLASHINFER_FP4_GEMM_DISABLE_STREAM_K did not narrow auto.

    functools.cache runs the body on the first call. Threads whose first
    calls overlap can each run it, so the warning can then appear more than
    once.
    """
    logger.warning(
        "FLASHINFER_FP4_GEMM_DISABLE_STREAM_K=1 does not narrow backend='auto' "
        "to CUTLASS for an mm_fp4 call on SM12x that CUTLASS cannot run; auto "
        "then chooses its backends as it does without the flag. Logged on the "
        "first such call."
    )


def _log_fp4_flag_no_effect_once(candidates: List[str]) -> None:
    """Log on the first such call that FLASHINFER_FP4_GEMM_DISABLE_STREAM_K did not narrow auto.

    Called on SM12x with the flag set when auto is not narrowed to CUTLASS,
    because CUTLASS cannot run the call. ``candidates`` is the list auto
    returns, the same as without the flag. Nothing is logged when it is empty,
    because auto then has no backend to run, so such a call does not use up the log.
    """
    if not candidates:
        return
    _warn_fp4_flag_no_effect()


def _create_cutlass_fp4_gemm_module(
    module: Any,
    op_name: str,
    tuner_name: str,
    is_stream_k_tactic: Optional[Callable[[int], bool]] = None,
):
    """Helper function to create cutlass FP4 GEMM module.

    Args:
        is_stream_k_tactic: Tells whether a tactic index is a stream-K config. When
            given, FLASHINFER_FP4_GEMM_DISABLE_STREAM_K=1 leaves those tactics out
            of tuning and rejects them when read back from an autotune cache.
    """

    def _stream_k_disabled() -> bool:
        # A stream-K tactic sums a tile's K range in more than one CTA, so its result
        # can differ in the last bits from the data-parallel tactics. When the
        # autotuner picks by timing, the output then depends on which tactic won;
        # this option limits the choice to data-parallel tactics.
        return is_stream_k_tactic is not None and _fp4_gemm_stream_k_flag_set()

    def cutlass_fp4_gemm_runner():
        class CutlassFp4GemmRunner(TunableRunner):
            def can_batch_cache_lookups(self) -> bool:
                # Filtering may lazily populate the stream-K tactic set.
                return not _stream_k_disabled()

            def __init__(self):
                self._fp4_gemm_runner = module.fp4_gemm
                # validate_tactic runs on every cache hit; count the configs once.
                self._tactic_num = module.fp4_gemm_tactic_num()
                # The name ends in _cache, so TunableRunner.__hash__ skips it. The hash
                # keys the in-process autotune cache and stays the same when the set
                # is filled later.
                self._stream_k_tactics_cache: Optional[FrozenSet[int]] = None

            def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
                # The binding dispatches the epilogue on out.dtype, even though
                # FP16 and BF16 share the same tactic indices.
                return (inputs[6].dtype,)

            def _stream_k(self) -> FrozenSet[int]:
                # Builds the set of stream-K tactics on the first call and caches it.
                # Without is_stream_k_tactic it returns an empty set and caches nothing.
                if is_stream_k_tactic is None:
                    return frozenset()
                if self._stream_k_tactics_cache is None:
                    self._stream_k_tactics_cache = frozenset(
                        t for t in range(self._tactic_num) if is_stream_k_tactic(t)
                    )
                return self._stream_k_tactics_cache

            def get_valid_tactics(
                self,
                inputs: List[torch.Tensor],
                profile: OptimizationProfile,
            ) -> List[int]:
                tactics = list(range(self._tactic_num))
                if _stream_k_disabled():
                    stream_k = self._stream_k()
                    tactics = [t for t in tactics if t not in stream_k]
                return tactics

            def get_tactic_cache_key(
                self, inputs: List[torch.Tensor]
            ) -> tuple[str, bool] | None:
                if is_stream_k_tactic is None:
                    return None
                # The full pool also needs a signature to detect expansion from
                # a restricted winner, even in a single-runner call.
                return ("disable_stream_k", _stream_k_disabled())

            def validate_tactic(self, inputs: List[torch.Tensor], tactic: int) -> bool:
                # Checks a tactic read back from a saved autotune cache: it must be
                # one of this module's configs, and not stream-K when that is off.
                if tactic == -1:
                    return True
                if not 0 <= tactic < self._tactic_num:
                    return False
                return not (_stream_k_disabled() and tactic in self._stream_k())

            def forward(
                self,
                inputs: List[torch.Tensor],
                tactic: int = -1,
                do_preparation: bool = False,
                **kwargs,
            ):
                (
                    a,
                    b,
                    a_descale,
                    b_descale,
                    alpha,
                    _,
                    out,
                    _,
                    _,
                    workspace_buffer,
                ) = inputs
                if a.dtype == torch.uint8 and a_descale.dtype == torch.float8_e4m3fn:
                    a_descale = a_descale.view(torch.uint8)
                if b.dtype == torch.uint8 and b_descale.dtype == torch.float8_e4m3fn:
                    b_descale = b_descale.view(torch.uint8)
                # alpha is optional in mm_fp4, but the C++ op needs a float32
                # tensor of shape [1] on a's device. A host or 0-dim alpha is
                # moved and reshaped here, as the b12x runner does.
                alpha = _prepare_alpha_for_launch(alpha, a.device)
                module.fp4_gemm(
                    a, b.T, a_descale, b_descale.T, alpha, out, workspace_buffer, tactic
                )
                return out

        return CutlassFp4GemmRunner()

    return SimpleNamespace(
        cutlass_fp4_gemm_runner=functools.lru_cache(maxsize=64)(
            cutlass_fp4_gemm_runner
        ),
    )


@functools.cache
def get_gemm_sm100_module_cutlass_fp4():
    """Get the SM100/103/107/110 FP4 GEMM module."""
    module = gen_gemm_sm100_module_cutlass_fp4().build_and_load()
    return _create_cutlass_fp4_gemm_module(
        module, "flashinfer::cutlass_fp4_gemm", "cutlass_fp4_gemm"
    )


@functools.cache
def get_gemm_sm103_module_cutlass_fp4():
    """Get the SM103 FP4 GEMM module."""
    module = gen_gemm_sm103_module_cutlass_fp4().build_and_load()
    return _create_cutlass_fp4_gemm_module(
        module, "flashinfer::cutlass_fp4_gemm", "cutlass_fp4_gemm"
    )


@functools.cache
def get_gemm_sm120_module_cutlass_fp4():
    """Get the SM120/121 FP4 GEMM module."""
    module = gen_gemm_sm120_module_cutlass_fp4().build_and_load()
    is_stream_k_tactic = getattr(module, "fp4_gemm_tactic_is_stream_k", None)
    if is_stream_k_tactic is None:
        # A module built by an older FlashInfer lacks fp4_gemm_tactic_is_stream_k but
        # still runs every tactic. The runner calls _missing_stream_k_export only when
        # FLASHINFER_FP4_GEMM_DISABLE_STREAM_K=1, and that call raises a RuntimeError.
        # When it is raised while revalidating a cached tactic, the autotuner
        # treats it as a cache miss.
        def _missing_stream_k_export(tactic: int) -> bool:
            raise RuntimeError(
                "FLASHINFER_FP4_GEMM_DISABLE_STREAM_K=1 needs "
                "fp4_gemm_tactic_is_stream_k, which this SM120 FP4 GEMM module "
                "does not export; it was built from an older FlashInfer. Rebuild "
                "the module or unset the variable."
            )

        is_stream_k_tactic = _missing_stream_k_export

    gemm_module = _create_cutlass_fp4_gemm_module(
        module,
        "flashinfer::cutlass_fp4_gemm_sm120",
        "cutlass_fp4_gemm_sm120",
        is_stream_k_tactic=is_stream_k_tactic,
    )
    gemm_module.fp4_gemm_128x128x128_dp_tactic = lambda: (
        module.fp4_gemm_128x128x128_dp_tactic()
    )
    return gemm_module


def get_cutlass_fp4_gemm_module(
    sm_major: int,
    sm_minor: int,
):
    if sm_major in [10, 11]:
        if sm_minor == 3:
            return get_gemm_sm103_module_cutlass_fp4()
        else:
            return get_gemm_sm100_module_cutlass_fp4()
    elif sm_major == 12:
        return get_gemm_sm120_module_cutlass_fp4()
    else:
        raise ValueError(f"Unsupported SM major version: {sm_major}")


@functools.cache
def get_tgv_gemm_sm10x_module(
    dtype: torch.dtype = torch.bfloat16, use_sm_100f: bool = False
):
    """
    Get and build the TGV GEMM module for the specified dtype.

    Args:
        dtype: Data type for the GEMM operation (torch.bfloat16 or torch.float16)
        use_sm_100f: Whether to compile with SM100f flags (default: False), which makes the compiled kernel
            compatible with both B200 and B300 GPUs. However, it's only available with CUDA 12.9+.

    Returns:
        SimpleNamespace with the runner function
    """
    module = gen_tgv_gemm_sm10x_module(dtype, use_sm_100f).build_and_load()

    def tgv_gemm_runner():
        class TGVGemmRunner(TunableRunner):
            def get_valid_tactics(
                self,
                inputs: List[torch.Tensor],
                profile: OptimizationProfile,
            ) -> List[int]:
                # Return all available TGV configurations
                # Based on the configurations in tgv_gemm_configs.h
                tactic_fn = module.tgv_gemm_tactic_num
                return list(range(tactic_fn()))

            def forward(
                self,
                inputs: List[torch.Tensor],
                tactic: int = -1,
                do_preparation: bool = False,
                **kwargs,
            ) -> torch.Tensor:
                a, b, bias, pdl, out, *_ = inputs

                # swap gemm m and n by swapping b and a
                # tgv_gemm takes mat1 as weights and mat2 as input tensor
                # from [m,k]x[k,n]+[n,] to [n,k]x[k,m]+[n,]
                gemm_fn = module.tgv_gemm
                gemm_fn(b.t(), a.t(), bias, tactic, out, pdl)
                return out

        return TGVGemmRunner()

    # Register the module
    return SimpleNamespace(
        tgv_gemm_runner=tgv_gemm_runner,
    )


def _check_cutedsl_low_latency_scale_alignment(
    op_name: str,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    *,
    align: int = 16,
    return_false: bool = False,
) -> bool:
    """Validate pointer alignment for cutedsl_low_latency block-scale tensors.

    The kernel loads block scales via TMA from raw pointers declared with
    ``assumed_align=align``. Under normal Python, ``make_ptr`` raises an
    uncaught ``AssertionError`` on misaligned addresses (breaking ``"auto"``
    fallback); with assertions disabled (``python -O``), TMA rounds the
    address down to 16 bytes and silently returns wrong outputs.
    """
    a_rem = a_descale.data_ptr() % align
    b_rem = b_descale.data_ptr() % align
    if a_rem or b_rem:
        if return_false:
            return False
        raise ValueError(
            f"{op_name} requires {align}-byte aligned a_descale and b_descale, "
            f"got data_ptr() % {align} = {a_rem} and {b_rem}."
        )
    return True


@supported_compute_capability([100, 103, 107])
def _cutedsl_low_latency_blockscaled_tgv_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor,
    a_descale: Optional[torch.Tensor],
    b_descale: Optional[torch.Tensor],
    out: Optional[torch.Tensor] = None,
):
    if a_descale is None or b_descale is None:
        raise ValueError("Block-scaled TGV inputs require a_descale and b_descale")

    fp4_dtype = get_native_fp4_dtype()
    quantized_dtypes = (fp4_dtype, torch.float8_e4m3fn, torch.float8_e5m2)
    if (
        a.dtype not in quantized_dtypes
        or b.dtype not in quantized_dtypes
        or a_descale.dtype != b_descale.dtype
    ):
        raise ValueError(
            "Block-scaled TGV requires FP4/FP8 operands and matching scale dtypes"
        )
    if a_descale.dtype == torch.float8_e4m3fn:
        if a.dtype != fp4_dtype or b.dtype != fp4_dtype:
            raise ValueError("E4M3 scale factors are only supported for NVFP4 x NVFP4")
    elif a_descale.dtype != torch.float8_e8m0fnu:
        raise ValueError("Block-scaled TGV scales must be E4M3 or E8M0")
    if bias.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Block-scaled TGV bias must be BF16 or FP16")

    if (
        a.ndim != 2
        or b.ndim != 2
        or not a.is_contiguous()
        or b.stride() != (1, b.shape[0])
    ):
        raise ValueError(
            "Block-scaled TGV requires a contiguous (M, K) tensor and a "
            "column-major (K, N) tensor"
        )

    m, a_k = a.shape
    b_k, n = b.shape
    logical_k = a_k * (2 if a.dtype == fp4_dtype else 1)
    b_logical_k = b_k * (2 if b.dtype == fp4_dtype else 1)
    if min(m, n, logical_k) <= 0:
        raise ValueError("Block-scaled TGV requires positive M, N, and K")
    if logical_k != b_logical_k:
        raise ValueError("Input tensors must have the same logical K dimension")

    is_nvfp4 = a_descale.dtype == torch.float8_e4m3fn
    k_alignment = 64 if is_nvfp4 else 128
    if m > 8 or logical_k % k_alignment:
        raise ValueError(
            f"Block-scaled TGV requires M <= 8 and K divisible by {k_alignment}"
        )
    if bias.shape != (n,) or not bias.is_contiguous():
        raise ValueError(f"Block-scaled TGV bias must be contiguous with shape ({n},)")
    if out is not None and out.shape != (m, n):
        raise ValueError(f"Block-scaled TGV output must have shape ({m}, {n})")

    sf_vec_size = 16 if is_nvfp4 else 32
    sf_columns = ((logical_k // sf_vec_size + 3) // 4) * 4
    expected_scale_sizes = (
        ((m + 127) // 128) * 128 * sf_columns,
        ((n + 127) // 128) * 128 * sf_columns,
    )
    for name, scale, expected_size in zip(
        ("a_descale", "b_descale"),
        (a_descale, b_descale),
        expected_scale_sizes,
        strict=True,
    ):
        if not scale.is_contiguous() or scale.numel() != expected_size:
            raise ValueError(
                f"{name} must be a contiguous 128x4 scale buffer with "
                f"{expected_size} elements"
            )

    if any(
        tensor.device != a.device
        for tensor in (b, bias, a_descale, b_descale, out)
        if tensor is not None
    ):
        raise ValueError("Block-scaled TGV tensors must be on the same device")

    _check_cutedsl_low_latency_scale_alignment("Block-scaled TGV", a_descale, b_descale)

    _check_cute_dsl_availability()
    return True


@flashinfer_api(trace=tgv_gemm_sm100_trace, pdl_static=("b", "b_descale"))
def tgv_gemm_sm100(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor,
    pdl: bool = False,
    out: Optional[torch.Tensor] = None,
    a_descale: Optional[torch.Tensor] = None,
    b_descale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Perform TGV GEMM on SM100 architecture with automatic dtype detection.

    Computes ``out = a @ b + bias``.  Dense inputs must share the same
    floating-point dtype (``torch.bfloat16`` or ``torch.float16``).
    Block-scaled FP4 and FP8 inputs are also supported when scale factors are
    provided.

    Parameters
    ----------
    a : torch.Tensor
        First input tensor of shape ``(M, K)`` in row-major layout.
    b : torch.Tensor
        Second input tensor of shape ``(K, N)`` in column-major layout
        (transposed from the typical PyTorch row-major convention).
    bias : torch.Tensor
        Bias tensor of shape ``(N,)`` to add to each row of ``a @ b``.
    pdl : bool
        Whether to use PDL (Programmatic Dependent Launch).  Defaults to ``False``.
    out : Optional[torch.Tensor]
        Pre-allocated output tensor of shape ``(M, N)``.  If ``None``, a new
        tensor is allocated.
    a_descale : Optional[torch.Tensor]
        Scale factors for ``a``. Required for block-scaled FP4/FP8 inputs.
    b_descale : Optional[torch.Tensor]
        Scale factors for ``b``. Required for block-scaled FP4/FP8 inputs.

    Returns
    -------
    torch.Tensor
        Output tensor of shape ``(M, N)`` in row-major layout.

    Supported operand dtypes:
        - torch.bfloat16
        - torch.float16
        - torch.float4_e2m1fn_x2
        - torch.float8_e4m3fn
        - torch.float8_e5m2

    Note:
        - Requires SM100, SM103 or SM107 architecture.
        - Dense inputs must have the same dtype and do not use scale factors.
        - Tensor b is expected to be in column-major layout (transposed from typical PyTorch row-major).
        - Block-scaled inputs require ``M <= 8`` and flattened 128x4 scale-factor layouts.
        - Block-scaled ``a_descale`` and ``b_descale`` must start at a 16-byte aligned address.
        - NVFP4 requires two FP4 operands, FP8 E4M3 scales, and ``K`` divisible by 64.
        - MX scaling accepts FP4 or FP8 operands, including mixed operands, with FP8 E8M0 scales and ``K`` divisible by 128.
        - FP4 packs two values per byte, so its physical K dimension is ``K // 2``.
        - For block-scaled inputs, ``bias`` and the output must be BF16 or FP16 and share the same dtype.
    """
    if not _match_sm_version(a.device, ["100", "103", "107"]):
        raise ValueError("TGV GEMM requires SM100, SM103, SM107 architecture")

    fp4_dtype = get_native_fp4_dtype()
    quantized_dtypes = (fp4_dtype, torch.float8_e4m3fn, torch.float8_e5m2)
    is_blockscaled = a.dtype in quantized_dtypes
    if is_blockscaled:
        _cutedsl_low_latency_blockscaled_tgv_requirement(
            a, b, bias, a_descale, b_descale, out
        )
        # cast: mypy doesn't know that a_descale and b_descale are not None
        a_descale = cast(torch.Tensor, a_descale)
        b_descale = cast(torch.Tensor, b_descale)
        out_dtype = bias.dtype
    else:
        if a_descale is not None or b_descale is not None:
            raise ValueError("Scale factors require block-scaled FP4/FP8 inputs")
        if a.dtype not in [torch.bfloat16, torch.float16]:
            raise ValueError(
                f"Unsupported dtype {a.dtype}. Only bfloat16 and float16 are supported."
            )
        if a.dtype != b.dtype:
            raise ValueError(
                f"Input tensors must have the same dtype. Got {a.dtype} and {b.dtype}."
            )
        out_dtype = a.dtype

    if out is None:
        out = torch.empty(
            (a.shape[0], b.shape[1]),
            device=a.device,
            dtype=out_dtype,
        )
    else:
        if out.shape != (a.shape[0], b.shape[1]):
            raise ValueError(
                f"Output shape mismatch. Expected {(a.shape[0], b.shape[1])}, got {out.shape}."
            )
        if out.device != a.device:
            raise ValueError(
                f"Output device mismatch. Expected {a.device}, got {out.device}."
            )
        if out.dtype != out_dtype:
            raise ValueError(
                f"Output dtype mismatch. Expected {out_dtype}, got {out.dtype}."
            )

    if is_blockscaled:
        runner = _cutedsl_low_latency_blockscaled_gemm_runner(
            get_compute_capability(a.device)[0] * 10
            + get_compute_capability(a.device)[1],
            pdl,
        )
        logical_k = a.shape[1] * (2 if a.dtype == fp4_dtype else 1)
        inputs = [
            b.T,
            a,
            b_descale,
            a_descale,
            out.T,
            _get_stream_cache_buf(
                "tgv_gemm_sm100_blockscaled_workspace",
                DEFAULT_WORKSPACE_SIZE,
                a.device,
            ),
            (b.shape[1], a.shape[0], logical_k, 1),
            None,
            bias,
        ]
        runners = [runner]
        tuning_config = _CUTEDSL_LOW_LATENCY_TUNING_CONFIG
        dtype_str = f"{a.dtype}_{b.dtype}_{a_descale.dtype}"
    else:
        _require_tma_bf16_k_alignment("TGV", a.shape[1])

        runners = [
            get_tgv_gemm_sm10x_module(
                a.dtype, is_sm100f_supported(a.device)
            ).tgv_gemm_runner()
        ]
        inputs = [a, b, bias, pdl, out]
        tuning_config = TuningConfig(
            dynamic_tensor_specs=(
                DynamicTensorSpec(
                    (0,),
                    (-2,),
                    get_hybrid_num_tokens_buckets,
                    map_to_hybrid_bucket_uncapped,
                ),
            ),
            constraint_specs=(ConstraintSpec(4, -2, lambda shapes: shapes[0][-2]),),
        )
        dtype_str = "bf16" if a.dtype == torch.bfloat16 else "fp16"

    tuner = AutoTuner.get()
    runner, tactic = tuner.choose_one(
        f"{dtype_str}_tgv_gemm",
        runners,
        tuning_config,
        inputs,
    )

    result = runner(inputs=inputs, tactic=tactic)
    return out if is_blockscaled else result


@functools.cache
def get_gemm_sm90_module():
    module = gen_gemm_sm90_module().build_and_load()

    # torch library for cutlass_segment_gemm_sm90

    @register_custom_op(
        "flashinfer::cutlass_segment_gemm_sm90",
        mutates_args=("workspace_buffer", "y"),
    )
    def cutlass_segment_gemm_sm90(
        workspace_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
        all_problems: torch.Tensor,
        x_data: torch.Tensor,
        w_data: torch.Tensor,
        y_data: torch.Tensor,
        x_stride: torch.Tensor,
        w_stride: torch.Tensor,
        y_stride: torch.Tensor,
        y: torch.Tensor,
        empty_x_data: torch.Tensor,
        empty_y_data: torch.Tensor,
        weight_column_major: bool,
    ) -> None:
        module.cutlass_segment_gemm_sm90(
            workspace_buffer,
            int_workspace_buffer,
            all_problems,
            x_data,
            w_data,
            y_data,
            x_stride,
            w_stride,
            y_stride,
            empty_x_data,
            empty_y_data,
            weight_column_major,
        )

    @register_fake_op("flashinfer::cutlass_segment_gemm_sm90")
    def _fake_cutlass_segment_gemm_sm90(
        workspace_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
        all_problems: torch.Tensor,
        x_data: torch.Tensor,
        w_data: torch.Tensor,
        y_data: torch.Tensor,
        x_stride: torch.Tensor,
        w_stride: torch.Tensor,
        y_stride: torch.Tensor,
        y: torch.Tensor,
        empty_x_data: torch.Tensor,
        empty_y_data: torch.Tensor,
        weight_column_major: bool,
    ) -> None:
        pass

    # Register the module
    return SimpleNamespace(
        cutlass_segment_gemm_sm90=cutlass_segment_gemm_sm90,
    )


def launch_compute_sm80_group_gemm_args(
    x: torch.Tensor,
    weights: torch.Tensor,
    y: torch.Tensor,
    w_column_major: bool,
    batch_size: int,
    seg_indptr: torch.Tensor,
    weight_indices: Optional[torch.Tensor] = None,
):
    device = x.device
    prob_type = torch.int32  # problem sizes -> int
    ptr_type = torch.int64  # pointers -> int64_t
    ld_type = torch.int64  # strides -> int64_t

    seg_indptr = seg_indptr.to(ptr_type)
    if weight_indices is not None:
        weight_indices = weight_indices.to(ptr_type)

    d_out = weights.size(1) if w_column_major else weights.size(2)
    d_in = weights.size(2) if w_column_major else weights.size(1)

    all_problems = torch.empty((batch_size, 3), dtype=prob_type, device=device)

    x_data = torch.empty(batch_size, dtype=ptr_type, device=device)
    w_data = torch.empty(batch_size, dtype=ptr_type, device=device)
    y_data = torch.empty(batch_size, dtype=ptr_type, device=device)

    x_stride_data = torch.empty(batch_size, dtype=ld_type, device=device)
    w_stride_data = torch.empty(batch_size, dtype=ld_type, device=device)
    y_stride_data = torch.empty(batch_size, dtype=ld_type, device=device)

    from ..triton.gemm import compute_sm80_group_gemm_args

    compute_sm80_group_gemm_args[(batch_size,)](
        all_problems,
        x_data,
        w_data,
        y_data,
        x_stride_data,
        w_stride_data,
        y_stride_data,
        x,
        weights,
        y,
        seg_indptr,
        weight_indices,
        d_in,
        d_out,
        w_column_major,
    )

    return (
        all_problems,
        x_data,
        w_data,
        y_data,
        x_stride_data,
        w_stride_data,
        y_stride_data,
    )


def launch_compute_sm90_group_gemm_args(
    x: torch.Tensor,
    weights: torch.Tensor,
    y: torch.Tensor,
    w_column_major: bool,
    batch_size: int,
    seg_indptr: torch.Tensor,
    weight_indices: Optional[torch.Tensor] = None,
):
    device = x.device
    prob_type = torch.int32  # problem sizes -> int
    ptr_type = torch.int64  # pointers -> int64_t
    stride_type = torch.int64  # strides -> int64_t

    seg_indptr = seg_indptr.to(ptr_type)
    if weight_indices is not None:
        weight_indices = weight_indices.to(ptr_type)

    d_out = weights.size(1) if w_column_major else weights.size(2)
    d_in = weights.size(2) if w_column_major else weights.size(1)

    all_problems = torch.empty((batch_size, 3), dtype=prob_type, device=device)

    x_data = torch.empty(batch_size, dtype=ptr_type, device=device)
    w_data = torch.empty(batch_size, dtype=ptr_type, device=device)
    y_data = torch.empty(batch_size, dtype=ptr_type, device=device)

    x_stride_data = torch.empty(batch_size, dtype=stride_type, device=device)
    w_stride_data = torch.empty(batch_size, dtype=stride_type, device=device)
    y_stride_data = torch.empty(batch_size, dtype=stride_type, device=device)

    from ..triton.gemm import compute_sm90_group_gemm_args

    compute_sm90_group_gemm_args[(batch_size,)](
        all_problems,
        x_data,
        w_data,
        y_data,
        x_stride_data,
        w_stride_data,
        y_stride_data,
        x,
        weights,
        y,
        seg_indptr,
        weight_indices,
        d_in,
        d_out,
        w_column_major,
    )

    return (
        all_problems,
        x_data,
        w_data,
        y_data,
        x_stride_data,
        w_stride_data,
        y_stride_data,
    )


class SegmentGEMMWrapper:
    r"""Wrapper for segment GEMM kernels.

    Example
    -------
    >>> import torch
    >>> from flashinfer import SegmentGEMMWrapper
    >>> # create a 1MB workspace buffer
    >>> workspace_buffer = torch.empty(128 * 1024 * 1024, dtype=torch.int8, device="cuda")
    >>> segment_gemm = SegmentGEMMWrapper(workspace_buffer)
    >>> seq_lens = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device="cuda")
    >>> # create packed input tensor (10 = 1 + 2 + 3 + 4)
    >>> x = torch.randn(10, 128, device="cuda", dtype=torch.float16)
    >>> # create weight tensor with 4 weights, each with 128 input and 256 output channels, column major
    >>> weights = torch.randn(4, 256, 128, device="cuda", dtype=torch.float16)
    >>> # compute the segment GEMM
    >>> y = segment_gemm.run(x, weights, 4, True, seg_lens=seq_lens)
    >>> y.shape
    torch.Size([10, 256])
    >>> y_ref_0 = torch.matmul(x[:1], weights[0].t())
    >>> torch.allclose(y[:1], y_ref_0)
    True
    >>> y_ref_1 = torch.matmul(x[1:3], weights[1].t())
    >>> torch.allclose(y[1:3], y_ref_1)
    True
    >>> y_ref_2 = torch.matmul(x[3:6], weights[2].t())
    >>> torch.allclose(y[3:6], y_ref_2)
    True
    >>> y_ref_3 = torch.matmul(x[6:], weights[3].t())
    >>> torch.allclose(y[6:], y_ref_3)
    True
    >>>
    >>> # another example with weight indices
    >>> weight_indices = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device="cuda")
    >>> y = segment_gemm.run(x, weights, 4, True, seg_lens=seq_lens, weight_indices=weight_indices)
    >>> y.shape
    torch.Size([10, 256])
    >>> y_ref_0 = torch.matmul(x[:1], weights[0].t())
    >>> torch.allclose(y[:1], y_ref_0)
    True
    >>> y_ref_1 = torch.matmul(x[1:3], weights[1].t())
    >>> torch.allclose(y[1:3], y_ref_1)
    True
    >>> y_ref_2 = torch.matmul(x[3:6], weights[0].t())
    >>> torch.allclose(y[3:6], y_ref_2)
    True
    >>> y_ref_3 = torch.matmul(x[6:], weights[1].t())
    >>> torch.allclose(y[6:], y_ref_3)
    True
    """

    @flashinfer_api
    def __init__(
        self, float_workspace_buffer: torch.Tensor, backend: str = "auto"
    ) -> None:
        r"""Initialize the wrapper.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor
            The workspace buffer is used to store intermediate results in
            CUTLASS segment GEMM kernels. The recommended size is 128 MiB.
        backend : str
            Backend selector.  ``"auto"`` (default) lets the runtime pick the best
            available implementation (CUTLASS Hopper if available, otherwise the
            Ampere-compatible kernel).  Explicit values are ``"sm80"`` for the
            SM80/Ampere CUTLASS path and ``"sm90"`` for the SM90 Hopper
            specialization (see :func:`run` dispatch in
            ``flashinfer/gemm/gemm_base.py``).
        """
        self._int_workspace_buffer = torch.empty(
            (1024 * 1024,), dtype=torch.int8, device=float_workspace_buffer.device
        )
        self._float_workspace_buffer = float_workspace_buffer
        self.backend = backend

    def reset_workspace_buffer(
        self, float_workspace_buffer: torch.Tensor, int_workspace_buffer: torch.Tensor
    ) -> None:
        r"""Reset the workspace buffer.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor
            The new float workspace buffer for the kernels.
        int_workspace_buffer : torch.Tensor
            The new int workspace buffer for the kernels.
        """
        self._float_workspace_buffer = float_workspace_buffer
        self._int_workspace_buffer = int_workspace_buffer

    @staticmethod
    def _check_operands(
        x: torch.Tensor, weights: torch.Tensor, out: torch.Tensor, backend: str
    ) -> None:
        """Reject operands that the kernels would misread.

        The kernels get only the dtype of ``x``, the sizes and the data pointers, so
        other dtypes and strides give wrong results without an error.
        """
        if weights.dtype != x.dtype:
            raise ValueError(
                f"weights must have the dtype of x ({x.dtype}), got {weights.dtype}"
            )
        out_dtypes = (torch.bfloat16, torch.float16) if is_float8(x) else (x.dtype,)
        if out.dtype not in out_dtypes:
            raise ValueError(
                f"out must have dtype {' or '.join(map(str, out_dtypes))} for {x.dtype} inputs, got {out.dtype}"
            )
        for name, tensor in (("x", x), ("weights", weights), ("out", out)):
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
            # The SM90 epilogue stores single elements, every other access is 16 bytes wide.
            if name == "out" and backend == "sm90":
                continue
            row_bytes = tensor.size(-1) * tensor.element_size()
            if row_bytes % 16 != 0 or tensor.data_ptr() % 16 != 0:
                raise ValueError(
                    f"the {backend} backend needs every row of {name} to start on a 16-byte "
                    f"boundary, got rows of {row_bytes} bytes at address {tensor.data_ptr():#x}"
                )

    @flashinfer_api(trace=segment_gemm_run_trace)
    def run(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        batch_size: int,
        weight_column_major: bool,
        out: Optional[torch.Tensor] = None,
        seg_lens: Optional[torch.Tensor] = None,
        seg_indptr: Optional[torch.Tensor] = None,
        weight_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""Run the segment GEMM kernel.

        Compute the matrix multiplication between a batch of input tensors (with a variable number of rows but a fixed
        number of columns) and a batch of weight tensors with fixed numbers of rows and columns:

        .. math::

            y[i] = x[i] \times W[i]

        if :attr:`weight_indices` is provided, we will select the weight tensor based on the indices in the
        :attr:`weight_indices` tensor:

        .. math::

            y[i] = x[i] \times W[\text{weight_indices}[i]]

        We use Ragged Tensor to represent the input tensor :attr:`x` and the output tensor :attr:`y`, and each x[i]
        is a segment of the concatenated tensor. Please see :ref:`Ragged Tensor tutorial <kv-layout>` for more details.
        We use a ``seg_lens`` or ``seg_indptr`` tensor (either would work) to indicate the start and end of each segment,
        where the ``seg_indptr`` is the cumulative sum of the ``seg_lens`` tensor (with an additional 0 at the beginning):

        .. math::

            \text{seg_indptr}[i] = \sum_{j=0}^{i-1} \text{seg_lens}[j], \quad \text{seg_indptr}[0] = 0

        - If ``seg_lens`` is provided, then :attr:`x` has shape ``(sum(seg_lens), d_in)`` and :attr:`y` has shape
            ``(sum(seg_lens), d_out)``, where ``d_in`` is the number of columns of the input tensor and ``d_out`` is the
            number of columns of the output tensor.
        - If ``seg_indptr`` is provided, then :attr:`x` has shape ``(seg_indptr[-1], d_in)`` and :attr:`y` has shape
            ``(seg_indptr[-1], d_out)``.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor with shape ``(sum(seg_lens), d_in)``. ``x``, :attr:`weights` and :attr:`out` must
            be contiguous. The kernels access memory in units of 16 bytes, so ``d_in`` must be a multiple of
            16 bytes (8 elements for fp16 and bf16). ``d_out`` must be one too, except on the SM90 backend
            with column-major weights.
        weights : torch.Tensor
            The 3D weight tensor with shape ``(num_weights, d_in, d_out)`` if :attr:`weight_column_major` is ``False``,
            or ``(num_weights, d_out, d_in)`` if :attr:`weight_column_major` is ``True``. It must have the
            dtype of :attr:`x`.
        batch_size : int
            The number of segments.
        weight_column_major : bool
            Whether the weight tensor is column major.
        out : Optional[torch.Tensor]
            The output tensor, with shape ``(sum(seg_lens), d_out)``.
            If not provided, a new tensor will be created internally. Otherwise its content is overwritten,
            and it must have the dtype of :attr:`x`, or bf16 or fp16 for FP8 inputs.
        seg_lens : Optional[torch.Tensor]
            The length of each segment, with shape ``(batch_size,)``, expects a 1D tensor of dtype ``torch.int64``.
        seg_indptr : Optional[torch.Tensor]
            The indptr of the segments, with shape ``(batch_size + 1,)``, expects a 1D tensor of dtype ``torch.int64``.
            If this is provided, then :attr:`seg_lens` will be ignored, otherwise ``seg_indptr`` will be computed
            internally from :attr:`seg_lens`.
        weight_indices : Optional[torch.Tensor]
            The indices of the weight tensor to be selected for each segment, with shape ``(batch_size,)``.
            Expects a 1D tensor of dtype ``torch.int64``.
            If this is provided, then the weight tensor will be selected based on the indices in this tensor.

        Returns
        -------
        torch.Tensor
            The output tensor with shape ``(sum(seg_lens), d_out)``.
        """
        if seg_lens is None and seg_indptr is None:
            raise ValueError("Either seg_lens or seg_indptr should be provided.")
        if seg_indptr is None:
            seg_indptr = get_indptr(seg_lens.to(device=x.device))
        if weight_indices is None:
            # create an empty CPU tensor as placeholder
            weight_indices = torch.empty(0, dtype=torch.int64)
        cumulative_batch_size = x.size(0)
        d_out = weights.size(1) if weight_column_major else weights.size(2)
        if out is None:
            if is_float8(x):
                out_dtype = torch.bfloat16
            else:
                out_dtype = x.dtype
            out = torch.zeros(
                (cumulative_batch_size, d_out), dtype=out_dtype, device=x.device
            )
        else:
            if out.shape != (cumulative_batch_size, d_out):
                raise ValueError(
                    f"Output tensor shape mismatch, expected {cumulative_batch_size, d_out}, got {out.shape}"
                )
        if self.backend == "auto":
            backend = determine_gemm_backend(x.device)
        else:
            backend = self.backend
        self._check_operands(x, weights, out, backend)

        empty_x_data = torch.empty(0, dtype=x.dtype, device=x.device)
        empty_y_data = torch.empty(0, dtype=out.dtype, device=out.device)

        if backend == "sm90":
            (
                all_problems,
                x_data,
                w_data,
                y_data,
                x_stride_data,
                w_stride_data,
                y_stride_data,
            ) = launch_compute_sm90_group_gemm_args(
                x,
                weights,
                out,
                weight_column_major,
                batch_size,
                seg_indptr,
                weight_indices,
            )
            get_gemm_sm90_module().cutlass_segment_gemm_sm90(
                self._float_workspace_buffer,
                self._int_workspace_buffer,
                all_problems,
                x_data,
                w_data,
                y_data,
                x_stride_data,
                w_stride_data,
                y_stride_data,
                out,  # for torch compile mutates_args
                empty_x_data,  # for kernel type dispatch
                empty_y_data,
                weight_column_major,
            )
        elif backend == "sm80":
            (
                all_problems,
                x_data,
                w_data,
                y_data,
                x_ld_data,
                w_ld_data,
                y_ld_data,
            ) = launch_compute_sm80_group_gemm_args(
                x,
                weights,
                out,
                weight_column_major,
                batch_size,
                seg_indptr,
                weight_indices,
            )
            get_gemm_module().cutlass_segment_gemm(
                self._int_workspace_buffer,
                all_problems,
                x_data,
                w_data,
                y_data,
                x_ld_data,
                w_ld_data,
                y_ld_data,
                out,
                empty_x_data,
                weight_column_major,
            )
        else:
            raise ValueError(f"Unsupported gemm backend: {backend}")
        return out

    forward = run


class UIDs(Enum):
    """UIDs for CUDNN graph tensors"""

    A_UID = 0
    B_UID = 1
    ALPHA_UID = 2
    BLOCK_DESCALE_A_UID = 3
    BLOCK_DESCALE_B_UID = 4
    A_SCALE_UID = 5
    B_SCALE_UID = 6
    BIAS_UID = 7
    O_UID = 8


def _check_cudnn_availability():
    """Check if cuDNN is available and raise exception if not."""
    if not CUDNN_AVAILABLE:
        raise RuntimeError(
            "cuDNN is not available. Please install cuDNN to use FP8 GEMM functions. "
            "You can install it with: pip install nvidia-cudnn-cu12 nvidia-cudnn-frontend"
        )


def _check_cudnn_fp4_availability():
    """Check if cuDNN FP4 support is available and raise exception if not."""
    _check_cudnn_availability()

    # Check cuDNN backend version for FP4 support (requires >= 91002)
    try:
        backend_version = cudnn.backend_version()
        if backend_version < 91002:
            raise RuntimeError(
                f"cuDNN FP4 requires backend version >= 91002, found {backend_version}. "
                f"Please upgrade cuDNN backend."
            )
    except (AttributeError, TypeError) as e:
        raise RuntimeError(
            "Unable to determine cuDNN backend version. FP4 requires backend >= 91002."
        ) from e


def _cudnn_available_or_raise_for_backend(backend):
    # When cudnn is not available:
    # Return False for auto backend or raise error for explicit cuDNN backend.
    if CUDNN_AVAILABLE:
        return True
    if backend == "cudnn":
        _check_cudnn_availability()
    return False


def _is_cublas_fp4_available_in_cudnn():
    """Check if cuBLAS backend for FP4 GEMM is available in cuDNN."""
    backend_version = cudnn.backend_version()
    CUDNN_VERSION_9_11_1 = 91101
    CUDNN_VERSION_9_13_0 = 91300
    return (
        backend_version == CUDNN_VERSION_9_11_1
        or backend_version >= CUDNN_VERSION_9_13_0
    )


def _check_cudnn_override_shape_availability():
    """Raise if the installed cuDNN backend does not support is_override_shape_enabled."""
    _check_cudnn_availability()
    backend_version = cudnn.backend_version()
    if backend_version < 92301:
        raise RuntimeError(
            f"cuDNN override-shape GEMM requires backend version >= 92301 (9.23.1), "
            f"found {backend_version}. "
            f"Please upgrade cuDNN: pip install --upgrade nvidia-cudnn-cu12 nvidia-cudnn-frontend"
        )


def _is_cudnn_override_shape_available() -> bool:
    """Return True if the installed cuDNN backend supports is_override_shape_enabled."""
    if not CUDNN_AVAILABLE:
        return False
    try:
        return cudnn.backend_version() >= 92301
    except (AttributeError, RuntimeError, TypeError):
        return False


# cuDNN frees a plan's runtime-compiled kernels together with the last Python
# reference to its graph.  CUDA graph replay bypasses Python, so the lru_caches
# on the build_cudnn_gemm_* helpers never see a captured graph being used and
# may evict it (e.g. after 2048 other shapes) while a captured CUDA graph still
# launches its kernels -> use-after-free (segfault in cuGraphLaunch, hangs).
# Keep every cuDNN graph that is executed during stream capture alive for the
# life of the process.  This only grows while capturing, so it is bounded by
# the shapes that are captured (tens in practice), and it is a no-op otherwise.
_CUDNN_GRAPHS_USED_BY_CUDA_GRAPHS: dict = {}


def _retain_cudnn_graph_if_capturing(graph) -> None:
    if torch.cuda.is_current_stream_capturing():
        _CUDNN_GRAPHS_USED_BY_CUDA_GRAPHS.setdefault(id(graph), graph)


def _get_cudnn_workspace_size(graph, plan_index: int) -> int:
    if plan_index < 0:
        return graph.get_workspace_size()
    return graph.get_workspace_size_plan_at_index(plan_index)


def _get_cudnn_override_shape_workspace_size(
    graph,
    plan_index: int,
    cudnn_handle,
    override_uids,
    override_shapes,
    override_strides,
) -> int:
    if plan_index < 0:
        return graph.get_workspace_size(
            cudnn_handle, override_uids, override_shapes, override_strides
        )
    return graph.get_workspace_size_plan_at_index(
        plan_index, cudnn_handle, override_uids, override_shapes, override_strides
    )


def _cudnn_graph_engine_knob_tactics(graph) -> List[tuple]:
    tactics: List[tuple] = []
    for plan_idx in range(graph.get_execution_plan_count()):
        try:
            engine_id, knobs = graph.get_engine_and_knobs_at_index(plan_idx)
        except (AttributeError, RuntimeError) as exc:
            logger.debug(
                "Skipping plan index %d in cuDNN engine/knob tactic enumeration: %s",
                plan_idx,
                exc,
            )
            continue
        knob_items = tuple(
            sorted(
                (int(knob_type), int(value))
                for knob_type, value in (knobs or {}).items()
            )
        )
        tactics.append((int(engine_id), knob_items))
    return tactics


def _is_cudnn_engine_knob_tactic(tactic) -> bool:
    return isinstance(tactic, tuple) and len(tactic) == 2


def _is_valid_cudnn_engine_knob_tactic(tactic: Any) -> bool:
    if not _is_cudnn_engine_knob_tactic(tactic):
        return False
    engine_id, knob_items = tactic
    if isinstance(engine_id, bool) or not isinstance(engine_id, int) or engine_id < 0:
        return False
    if not isinstance(knob_items, tuple):
        return False
    prev_knob_id: int | None = None
    for item in knob_items:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or isinstance(item[0], bool)
            or not isinstance(item[0], int)
            or isinstance(item[1], bool)
            or not isinstance(item[1], int)
        ):
            return False
        # Require strictly sorted unique knob IDs matching _cudnn_graph_engine_knob_tactics
        # so TacticsBlocklist lookup and cuDNN plan dispatch use the same canonical identity.
        if prev_knob_id is not None and item[0] <= prev_knob_id:
            return False
        prev_knob_id = item[0]
        if CUDNN_AVAILABLE:
            try:
                kt = cudnn.knob_type(item[0])
            except (ValueError, TypeError, AttributeError):
                return False
            if getattr(kt, "name", None) is None:
                return False
    return True


_cudnn_override_all_plans: weakref.WeakValueDictionary[tuple, Any] = (
    weakref.WeakValueDictionary()
)


def _get_cudnn_override_graph(builder, tactic, **kwargs):
    """Reuse an existing search graph, or build only a persisted winner.

    The builder's LRU owns the graph lifetime. Weak references let profiling
    and immediate CUDA Graph capture reuse its all-plans graph without retaining
    graphs after eviction. A fresh process with a saved tactic builds just that
    engine and knob combination.
    """
    key = (builder, tuple(sorted(kwargs.items())))
    if _is_cudnn_engine_knob_tactic(tactic):
        graph = _cudnn_override_all_plans.get(key)
        if graph is not None:
            return graph
        return builder(tactic=tactic, **kwargs)
    graph = builder(tactic=0 if tactic >= 0 else -1, **kwargs)
    if tactic >= 0:
        _cudnn_override_all_plans[key] = graph
    return graph


def _cudnn_knob_items_to_dict(knob_items) -> dict:
    return {
        cudnn.knob_type(int(knob_type)): int(value) for knob_type, value in knob_items
    }


def _get_cudnn_plan_index_for_tactic(graph, tactic) -> int:
    if _is_cudnn_engine_knob_tactic(tactic):
        target_engine_id, target_knob_items = tactic
        target_tactic = (
            int(target_engine_id),
            tuple(
                sorted(
                    (int(knob_type), int(value))
                    for knob_type, value in target_knob_items
                )
            ),
        )
        plan_index = -1
        for candidate_plan_index in range(graph.get_execution_plan_count()):
            try:
                engine_id, knobs = graph.get_engine_and_knobs_at_index(
                    candidate_plan_index
                )
            except (AttributeError, RuntimeError):
                continue
            candidate_tactic = (
                int(engine_id),
                tuple(
                    sorted(
                        (int(knob_type), int(value))
                        for knob_type, value in (knobs or {}).items()
                    )
                ),
            )
            if candidate_tactic == target_tactic:
                plan_index = candidate_plan_index
                break
        if plan_index < 0:
            # During autotuner profiling a requested tactic that resolves to
            # no built plan must be reported as FAILED, not silently timed as
            # tactic=-1 (raised in #3707 review; else the default's timing is
            # attributed to the requested tactic and a tactic that never ran
            # can win).  Serving keeps the warn+fallback for robustness.
            if is_in_profile_measurement():
                raise RuntimeError(
                    "cuDNN GEMM engine/knob tactic matched no built execution "
                    "plan during profiling; reporting as unsupported instead "
                    "of silently using tactic=-1."
                )
            warnings.warn(
                "cuDNN GEMM engine/knob tactic did not match any built execution "
                "plan; falling back to default tactic=-1.",
                stacklevel=3,
            )
    else:
        plan_index = tactic

    if plan_index >= graph.get_execution_plan_count():
        if is_in_profile_measurement():
            raise RuntimeError(
                f"cuDNN GEMM plan index {plan_index} is out of range "
                f"({graph.get_execution_plan_count()} plans) during profiling; "
                f"reporting as unsupported instead of silently using tactic=-1."
            )
        warnings.warn(
            f"cuDNN GEMM plan index {plan_index} is out of range "
            f"(execution plan count: {graph.get_execution_plan_count()}); "
            "falling back to default tactic=-1.",
            stacklevel=3,
        )
        plan_index = -1
    return plan_index


_ALLOW_CUDNN_PLAN_BUILD_IN_CAPTURE = (
    os.environ.get("FLASHINFER_ALLOW_CUDNN_PLAN_BUILD_IN_CAPTURE", "0") == "1"
)


class CudnnPlanBuildInCaptureError(CudnnCaptureUnsafeError):
    """A cuDNN execution plan was about to be built during CUDA graph capture."""


def _check_cudnn_plan_build_not_capturing(what: str) -> None:
    """Refuse to build a cuDNN execution plan while capturing a CUDA graph."""
    if not torch.cuda.is_current_stream_capturing():
        return

    message = (
        f"Building a cuDNN {what} execution plan while the current stream is "
        "capturing a CUDA graph. cuDNN does its one-time host-side setup here "
        "(kernel module load, NVRTC compilation, the first cublasLtCreate()), "
        "which cuDNN itself documents as unsafe under capture. Run this shape "
        "once outside the capture region to warm it up first; FlashInfer caches "
        "the plan per shape, so the captured call will then reuse it. Set "
        "FLASHINFER_ALLOW_CUDNN_PLAN_BUILD_IN_CAPTURE=1 to downgrade this to a "
        "warning."
    )
    if _ALLOW_CUDNN_PLAN_BUILD_IN_CAPTURE:
        warnings.warn(message, stacklevel=3)
        return
    raise CudnnPlanBuildInCaptureError(message)


def _finalize_cudnn_graph_for_tactic(
    graph,
    tactic,
    heur_modes,
    deselect_eng0: bool = False,
    plans_to_deselect: Optional[Callable[[Any], Sequence[str]]] = None,
) -> None:
    _check_cudnn_plan_build_not_capturing("GEMM")
    graph.validate()
    graph.build_operation_graph()

    if _is_cudnn_engine_knob_tactic(tactic):
        engine_id, knob_items = tactic
        graph.create_execution_plan(
            int(engine_id), _cudnn_knob_items_to_dict(knob_items)
        )
        policy = None
    else:
        graph.create_execution_plans(heur_modes)
        policy = (
            cudnn.build_plan_policy.HEURISTICS_CHOICE
            if tactic < 0
            else cudnn.build_plan_policy.ALL
        )
        if deselect_eng0:
            graph.deselect_engines(["eng0"])

    graph.check_support()
    if policy is not None and tactic < 0 and plans_to_deselect is not None:
        to_deselect = plans_to_deselect(graph)
        if to_deselect:
            graph.deselect_engines(list(to_deselect))
    if policy is None:
        graph.build_plans()
    else:
        graph.build_plans(policy)


def clear_cudnn_graph_cache() -> None:
    """Invalidate all process-local cuDNN GEMM graph caches **and** the
    AutoTuner profiling cache.

    .. note::
        **Internal / debug-only helper** -- not part of FlashInfer's
        public API.  Production callers should never need this:
        every ``build_cudnn_gemm_*`` helper is wrapped with
        ``functools.lru_cache(maxsize=2048)``, which auto-evicts cold
        shapes and keeps hot shapes resident, capping GPU memory
        growth on its own.

        This function exists for the few cases LRU cannot handle.  In
        every one of them, **the AutoTuner cache must also be cleared**
        because tactic indices (``execute_plan_at_index(..., N)``) are
        offsets into the cuDNN ``policy=ALL`` plan list of a *specific
        graph* -- if we throw the graph away and let it rebuild, the
        rebuilt plan list may enumerate engines differently and the
        stored ``N`` would silently point to a different kernel.  We
        therefore clear both stores atomically so plan indices and the
        graphs they were profiled against stay in lockstep:

            * **Hot-patching during development** -- after editing a
              ``build_*`` helper in-place, LRU will not evict the
              now-stale graph because the dev workload rarely reaches
              1024 distinct shapes; reach for this to invalidate
              without restarting Python.
            * **Deliberate cuDNN library version swap** in the same
              process -- the rebuilt graphs may expose different
              engines, so old tactic indices are no longer valid.
            * **Test fixtures** that want a clean slate per testcase.
            * **Manual GPU memory release** -- safe even if the build
              code is unchanged (the next call will simply re-tune
              from cold and pick equivalent tactics again).

        The function is intentionally *not* re-exported from
        :mod:`flashinfer.gemm` (i.e. not in its ``__all__``) and has
        no API stability guarantee.  Import it directly from this
        module if you really need it::

            from flashinfer.gemm.gemm_base import clear_cudnn_graph_cache

    This does **not** clear:

        * cuDNN graphs that were executed during CUDA graph capture
          (``_CUDNN_GRAPHS_USED_BY_CUDA_GRAPHS``) -- captured CUDA graphs
          may still launch their kernels.
        * cuDNN handles (``_cudnn_handles``) -- those are cheap to
          re-set the stream on and expensive to recreate.
        * The autotuner's ``_find_nearest_profile`` LRU cache -- it is
          shape-keyed, not graph-keyed, and stays correct across
          rebuilds.
    """
    from .gemm_bf16_fp4_cudnn import (
        build_cudnn_bf16_fp4_graph,
        build_cudnn_bf16_fp4_graph_override_shape,
    )

    from .batch_invariant.cudnn_gemm import clear_bf16_layouts

    clear_bf16_layouts()
    _cudnn_override_all_plans.clear()
    cached_builders = (
        build_cudnn_bf16_fp4_graph,
        build_cudnn_bf16_fp4_graph_override_shape,
        build_cudnn_gemm_fp4_graph,
        build_cudnn_gemm_fp4_graph_override_shape,
        build_cudnn_gemm_mxfp8_graph,
        build_cudnn_gemm_mxfp8_graph_override_shape,
        build_cudnn_gemm_fp8_graph,
        build_cudnn_gemm_fp8_graph_override_shape,
        build_cudnn_gemm_bf16_graph,
        build_cudnn_gemm_bf16_graph_override_shape,
    )
    for fn in cached_builders:
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()

    # Plan indices stored in AutoTuner.profiling_cache are offsets into
    # the cuDNN plan list of the graph that was profiled.  Once we
    # discard the graph LRU, those indices may no longer refer to the
    # same engine after the rebuilt graph re-enumerates plans, so we
    # clear the autotuner cache too.  See the docstring for details.
    AutoTuner.get().clear_cache()


# One cudnn handle per each GPU
_cudnn_handles: dict[int, int] = {}


def _get_cudnn_handle(device, stream: torch.cuda.Stream):
    """Create and return a cached cuDNN handle bound to ``stream``."""
    global _cudnn_handles
    device_id = device.index

    if _cudnn_handles.get(device_id) is None:
        _check_cudnn_availability()
        _configure_cudnn_compiled_cache()
        _cudnn_handles[device_id] = cudnn.create_handle()
        logger.debug("created cuDNN handle for device_id %s", device_id)
    handle = _cudnn_handles[device_id]
    # Deliberately unconditional.  Skipping this when the stream looks unchanged
    # would need an ownership contract covering the whole bind-to-execute window,
    # which a per-device shared handle does not have; the right fix is per-thread
    # handle ownership, not a shadow table.  Costs ~2.4 us/call of green-context
    # and stream-priority driver queries (cudnn-frontend GH #611 addresses it, but
    # that half is unmerged on both main and develop as of 2026-08-21).
    cudnn.set_stream(handle, stream.cuda_stream)

    return handle


def _validate_fp8_output_dtype(dtype: torch.dtype):
    """Validate that the output dtype is either bf16 or fp16."""
    if dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"Unsupported output dtype: {dtype}. "
            f"Only torch.bfloat16 and torch.float16 are supported for FP8 GEMM operations."
        )


def _validate_bf16_output_dtype(dtype: torch.dtype):
    """Validate that the output dtype is bf16, fp16, or fp32."""
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(
            f"Unsupported output dtype: {dtype}. "
            f"Only torch.bfloat16, torch.float16, and torch.float32 are supported for BF16 GEMM operations."
        )


# cuDNN's heuristic plan list depends on cache_m: small-M kernels are only
# offered by graphs built at a small cache_m (MXFP8 at M <= 64 on B200).
_CUDNN_SHARED_CACHE_M_TIERS = (8, 64)


def _cudnn_override_cache_m(tuning_config, actual_m: int, shared: bool) -> int:
    """cache_m of a cuDNN override-shape graph.

    Tuning enumerates and times (engine, knobs) tactics on a few all-plans
    graphs per problem, one per M tier (``shared``), instead of one per M
    bucket; serving builds only the tuned tactic at the bucket's ``cache_m``.
    """
    cache_m = _effective_cache_m(tuning_config, actual_m)
    if shared:
        return next(
            (t for t in _CUDNN_SHARED_CACHE_M_TIERS if cache_m <= t),
            _OVERRIDE_SHAPE_CACHE_M,
        )
    return cache_m


def _times_on_shared_cudnn_graph(tactic) -> bool:
    return is_in_profile_measurement() and _is_cudnn_engine_knob_tactic(tactic)


def _effective_cache_m(tuning_config, actual_m: int, spec_idx: int = 0) -> int:
    """Bucket ``actual_m`` with the *currently effective* tuning buckets.

    Resolved per call rather than captured when the runner is built: the mapper
    reflects the active ``autotune(tuning_buckets=..., round_up=...)`` override,
    so a runner constructed under one context must not keep serving another
    context's buckets.  Capturing it at construction is also what makes the
    runner factories unsafe to memoize -- the graph's ``cache_m`` would freeze at
    whatever was effective on the first call and silently stop matching the key
    the AutoTuner looks the tactic up under.
    """
    return AutoTuner.get().get_effective_map_to_tuning_buckets(
        tuning_config, spec_idx=spec_idx
    )(actual_m)


@functools.lru_cache(maxsize=2048)
def build_cudnn_gemm_fp4_graph(
    a_shape,
    a_stride,
    b_shape,
    b_stride,
    a_descale_shape,
    a_descale_stride,
    b_descale_shape,
    b_descale_stride,
    ab_type,
    o_type,
    block_size,
    device,
    alpha_is_not_none,
    use_nvfp4,
    tactic=-1,
    *,
    b_type=None,
    batch_invariant: bool = False,
    enable_pdl: bool = False,
):
    _check_cudnn_availability()

    with cudnn.graph(_cudnn_graph_handle(device, batch_invariant)) as (graph, _):
        scale_type = cudnn.data_type.FP8_E4M3 if use_nvfp4 else cudnn.data_type.FP8_E8M0

        a_cudnn_tensor = graph.tensor(
            name="a", dim=a_shape, stride=a_stride, data_type=ab_type
        )
        b_cudnn_tensor = graph.tensor(
            name="b",
            dim=b_shape,
            stride=b_stride,
            data_type=ab_type if b_type is None else b_type,
        )
        block_descale_a_cudnn_tensor = graph.tensor(
            name="block_descale_a",
            dim=a_descale_shape,
            stride=a_descale_stride,
            data_type=scale_type,
            reordering_type=cudnn.tensor_reordering.F8_128x4,
        )
        block_descale_b_cudnn_tensor = graph.tensor(
            name="block_descale_b",
            dim=b_descale_shape,
            stride=b_descale_stride,
            data_type=scale_type,
            reordering_type=cudnn.tensor_reordering.F8_128x4,
        )

        dequant_a_tensor = graph.block_scale_dequantize(
            a_cudnn_tensor,
            block_descale_a_cudnn_tensor,
            block_size=[1, block_size],
            name="dequant_a",
        )
        dequant_a_tensor.set_data_type(cudnn.data_type.FLOAT)
        dequant_b_tensor = graph.block_scale_dequantize(
            b_cudnn_tensor,
            block_descale_b_cudnn_tensor,
            block_size=[block_size, 1],
            name="dequant_b",
        )
        dequant_b_tensor.set_data_type(cudnn.data_type.FLOAT)
        c_tensor = graph.matmul(
            dequant_a_tensor,
            dequant_b_tensor,
            compute_data_type=cudnn.data_type.FLOAT,
            name="gemm",
            **({"enable_pdl": True} if enable_pdl else {}),
        )
        c_tensor.set_data_type(cudnn.data_type.FLOAT)

        c_final_cudnn_tensor = c_tensor

        if alpha_is_not_none:
            global_scale_cudnn_tensor = graph.tensor(
                name="global_scale",
                dim=(1, 1, 1),
                stride=(1, 1, 1),
                data_type=cudnn.data_type.FLOAT,
            )
            c_final_cudnn_tensor = graph.mul(
                name="scale_mul",
                a=c_tensor,
                b=global_scale_cudnn_tensor,
                compute_data_type=cudnn.data_type.FLOAT,
            )
            global_scale_cudnn_tensor.set_uid(UIDs.ALPHA_UID.value)

        c_final_cudnn_tensor.set_name("c_final").set_output(True).set_data_type(o_type)

        a_cudnn_tensor.set_uid(UIDs.A_UID.value)
        b_cudnn_tensor.set_uid(UIDs.B_UID.value)
        block_descale_a_cudnn_tensor.set_uid(UIDs.BLOCK_DESCALE_A_UID.value)
        block_descale_b_cudnn_tensor.set_uid(UIDs.BLOCK_DESCALE_B_UID.value)
        c_final_cudnn_tensor.set_uid(UIDs.O_UID.value)

        if batch_invariant:
            _finalize_batch_invariant_graph(graph)
            return graph
        _finalize_cudnn_graph_for_tactic(
            graph,
            tactic,
            [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK],
            deselect_eng0=alpha_is_not_none and not _is_cublas_fp4_available_in_cudnn(),
        )

        return graph


def execute_cudnn_gemm_fp4_graph(
    graph,
    a,
    b,
    a_descale,
    b_descale,
    alpha,
    c_final,
    workspace_buffer,
    tactic=-1,
):
    _retain_cudnn_graph_if_capturing(graph)
    variant_pack = {
        UIDs.A_UID.value: a.view(get_native_fp4_dtype()),
        UIDs.B_UID.value: b.view(get_native_fp4_dtype()),
        UIDs.BLOCK_DESCALE_A_UID.value: a_descale,
        UIDs.BLOCK_DESCALE_B_UID.value: b_descale,
        UIDs.O_UID.value: c_final,
    }

    if alpha is not None:
        variant_pack[UIDs.ALPHA_UID.value] = alpha.view(torch.float)

    plan_index = _get_cudnn_plan_index_for_tactic(graph, tactic)

    workspace_size = _get_cudnn_workspace_size(graph, plan_index)
    workspace_buffer = _gemm_workspace_at_least(workspace_buffer, workspace_size)

    stream = torch.cuda.current_stream(a.device)

    if plan_index < 0:
        graph.execute(
            variant_pack, workspace_buffer, handle=_get_cudnn_handle(a.device, stream)
        )
    else:
        graph.execute_plan_at_index(
            variant_pack,
            workspace_buffer,
            plan_index,
            handle=_get_cudnn_handle(a.device, stream),
        )


# ---------------------------------------------------------------------------
# override_shape shared constant
# ---------------------------------------------------------------------------

# Sentinel value used as "cache M" when building override-shape graphs.
# Any M value will work in general.
# 8192 covers typical LLM inference shapes and set as default value.
_OVERRIDE_SHAPE_CACHE_M = 8192


@functools.lru_cache(maxsize=2048)
def build_cudnn_gemm_fp4_graph_override_shape(
    batch,
    n,
    k,
    ab_type,
    o_type,
    block_size,
    device,
    alpha_is_not_none,
    use_nvfp4,
    cache_m: int = _OVERRIDE_SHAPE_CACHE_M,
    tactic=-1,
):
    """Build a cuDNN FP4 GEMM graph with override-shape support.

    The graph is compiled once using ``cache_m`` as the M dimension.  Block
    scale dimensions are derived from ``cache_m`` at compile time; at execution
    time the real M (and corresponding scale dims) are passed via
    ``override_shapes`` / ``override_strides``.

    Caching key contains ``(batch, n, k, ...)`` but **not** M.
    """

    _check_cudnn_override_shape_availability()

    scale_type = cudnn.data_type.FP8_E4M3 if use_nvfp4 else cudnn.data_type.FP8_E8M0

    # Build shapes / strides using cache_m
    block_scale_dim_m, block_scale_dim_n, block_scale_dim_k = (
        _calculate_block_scale_dims(cache_m, n, k, block_size)
    )

    a_shape = [batch, cache_m, k]
    a_stride = [cache_m * k, k, 1]

    b_shape = [batch, k, n]
    b_stride = [k * n, 1, k]

    a_descale_shape = [batch, block_scale_dim_m, block_scale_dim_k]
    a_descale_stride = [block_scale_dim_m * block_scale_dim_k, block_scale_dim_k, 1]
    b_descale_shape = [batch, block_scale_dim_k, block_scale_dim_n]
    b_descale_stride = [block_scale_dim_n * block_scale_dim_k, 1, block_scale_dim_k]

    stream = torch.cuda.current_stream(device)
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.FLOAT,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=_get_cudnn_handle(device, stream),
        is_override_shape_enabled=True,
    )

    a_cudnn_tensor = graph.tensor(
        name="a", dim=a_shape, stride=a_stride, data_type=ab_type
    )
    b_cudnn_tensor = graph.tensor(
        name="b", dim=b_shape, stride=b_stride, data_type=ab_type
    )
    block_descale_a_cudnn_tensor = graph.tensor(
        name="block_descale_a",
        dim=a_descale_shape,
        stride=a_descale_stride,
        data_type=scale_type,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
    )
    block_descale_b_cudnn_tensor = graph.tensor(
        name="block_descale_b",
        dim=b_descale_shape,
        stride=b_descale_stride,
        data_type=scale_type,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
    )

    dequant_a_tensor = graph.block_scale_dequantize(
        a_cudnn_tensor,
        block_descale_a_cudnn_tensor,
        block_size=[1, block_size],
        name="dequant_a",
    )
    dequant_a_tensor.set_data_type(cudnn.data_type.FLOAT)
    dequant_b_tensor = graph.block_scale_dequantize(
        b_cudnn_tensor,
        block_descale_b_cudnn_tensor,
        block_size=[block_size, 1],
        name="dequant_b",
    )
    dequant_b_tensor.set_data_type(cudnn.data_type.FLOAT)
    c_tensor = graph.matmul(
        dequant_a_tensor,
        dequant_b_tensor,
        compute_data_type=cudnn.data_type.FLOAT,
        name="gemm",
    )
    c_tensor.set_data_type(cudnn.data_type.FLOAT)

    c_final_cudnn_tensor = c_tensor

    if alpha_is_not_none:
        global_scale_cudnn_tensor = graph.tensor(
            name="global_scale",
            dim=[1, 1, 1],
            stride=[1, 1, 1],
            data_type=cudnn.data_type.FLOAT,
        )
        c_final_cudnn_tensor = graph.mul(
            name="scale_mul",
            a=c_tensor,
            b=global_scale_cudnn_tensor,
            compute_data_type=cudnn.data_type.FLOAT,
        )
        global_scale_cudnn_tensor.set_uid(UIDs.ALPHA_UID.value)

    c_final_cudnn_tensor.set_name("c_final").set_output(True).set_data_type(o_type)

    a_cudnn_tensor.set_uid(UIDs.A_UID.value)
    b_cudnn_tensor.set_uid(UIDs.B_UID.value)
    block_descale_a_cudnn_tensor.set_uid(UIDs.BLOCK_DESCALE_A_UID.value)
    block_descale_b_cudnn_tensor.set_uid(UIDs.BLOCK_DESCALE_B_UID.value)
    c_final_cudnn_tensor.set_uid(UIDs.O_UID.value)

    _finalize_cudnn_graph_for_tactic(
        graph, tactic, [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK]
    )

    return graph


# Internal helper called from mm_fp4; the user-facing mm_fp4 is already
# decorated, so decorating here would double-log the same invocation.
def execute_cudnn_gemm_fp4_graph_override_shape(
    graph,
    a,
    b,
    a_descale,
    b_descale,
    alpha,
    c_final,
    workspace,
    tactic=-1,
):
    """Execute FP4 GEMM cuDNN graph with dynamic-shape overrides."""
    _retain_cudnn_graph_if_capturing(graph)

    real_a_shape, real_a_stride = _get_real_fp4_shape_from_packed_uint8(
        a, packed_dim=-1
    )
    real_b_shape, real_b_stride = _get_real_fp4_shape_from_packed_uint8(
        b, packed_dim=-2
    )
    batch = real_a_shape[0]
    expanded_a_descale_shape, expanded_a_descale_stride = (
        _expand_block_scale_tensor_shape(a_descale, batch)
    )
    expanded_b_descale_shape, expanded_b_descale_stride = (
        _expand_block_scale_tensor_shape(b_descale, batch)
    )

    c_shape, c_stride = _get_bf16_3d_shape_stride(c_final)

    if real_a_stride[-1] != 1 or real_b_stride[-2] != 1:
        raise ValueError(
            f"a and b must be k-major (contiguous along the K dimension), "
            f"got a stride={tuple(real_a_stride)}, b stride={tuple(real_b_stride)}"
        )

    variant_pack = {
        UIDs.A_UID.value: a,
        UIDs.B_UID.value: b,
        UIDs.BLOCK_DESCALE_A_UID.value: a_descale,
        UIDs.BLOCK_DESCALE_B_UID.value: b_descale,
        UIDs.O_UID.value: c_final,
    }

    if alpha is not None:
        variant_pack[UIDs.ALPHA_UID.value] = alpha.view(torch.float)

    override_uids = [
        UIDs.A_UID.value,
        UIDs.B_UID.value,
        UIDs.BLOCK_DESCALE_A_UID.value,
        UIDs.BLOCK_DESCALE_B_UID.value,
        UIDs.O_UID.value,
    ]
    override_shapes = [
        real_a_shape,
        real_b_shape,
        expanded_a_descale_shape,
        expanded_b_descale_shape,
        c_shape,
    ]
    override_strides = [
        real_a_stride,
        real_b_stride,
        expanded_a_descale_stride,
        expanded_b_descale_stride,
        c_stride,
    ]

    stream = torch.cuda.current_stream(a.device)
    cudnn_handle = _get_cudnn_handle(a.device, stream)

    plan_index = _get_cudnn_plan_index_for_tactic(graph, tactic)

    workspace_size = _get_cudnn_override_shape_workspace_size(
        graph,
        plan_index,
        cudnn_handle,
        override_uids,
        override_shapes,
        override_strides,
    )
    workspace = _gemm_workspace_at_least(workspace, workspace_size)

    if plan_index < 0:
        graph.execute(
            variant_pack,
            workspace,
            handle=cudnn_handle,
            override_uids=override_uids,
            override_shapes=override_shapes,
            override_strides=override_strides,
        )
    else:
        graph.execute_plan_at_index(
            variant_pack,
            workspace,
            plan_index,
            handle=cudnn_handle,
            override_uids=override_uids,
            override_shapes=override_shapes,
            override_strides=override_strides,
        )


def _check_mxfp8_gemm_strides(a: torch.Tensor, b: torch.Tensor, backend: str) -> None:
    if a.stride(-1) != 1:
        raise ValueError(
            f"{backend} mxfp8 GEMM expects A to be row-major [batch, m, k] "
            f"(K contiguous); got a.stride()={tuple(a.stride())}."
        )
    if b.stride(-2) != 1:
        raise ValueError(
            f"{backend} mxfp8 GEMM expects B to be column-major [batch, k, n] "
            f"(K contiguous); got b.stride()={tuple(b.stride())}. Quantize the "
            "contiguous [b, n, k] weight and pass the transpose of the "
            "quantized tensor, e.g. B = mxfp8_quantize(weight)[0].transpose(-2, -1)."
        )


def _check_cudnn_bmm_mxfp8_scale_len(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
) -> None:
    scale_specs = (
        ("A_scale", a_scale, a.numel() // a.shape[-1], a.shape[-1]),
        ("B_scale", b_scale, b.shape[0] * b.shape[-1], b.shape[-2]),
    )
    for name, scale, rows, k in scale_specs:
        expected_len = _mxfp8_swizzled_scale_len(rows, k, SfLayout.layout_128x4)
        if scale.numel() != expected_len:
            raise ValueError(
                f"cuDNN bmm_mxfp8 expects {name} to contain {expected_len} "
                "elements in the F8_128x4 swizzled layout for the operand "
                f"shape, but got {scale.numel()}. Quantize with "
                "mxfp8_quantize(..., is_sf_swizzled_layout=True)."
            )


def execute_cudnn_gemm_mxfp8_graph(
    graph,
    a,
    b,
    a_descale,
    b_descale,
    c_final,
    workspace_buffer,
    tactic=-1,
):
    _retain_cudnn_graph_if_capturing(graph)
    _check_mxfp8_gemm_strides(a, b, "cuDNN")

    variant_pack = {
        UIDs.A_UID.value: a,
        UIDs.B_UID.value: b,
        UIDs.BLOCK_DESCALE_A_UID.value: a_descale,
        UIDs.BLOCK_DESCALE_B_UID.value: b_descale,
        UIDs.O_UID.value: c_final,
    }

    plan_index = _get_cudnn_plan_index_for_tactic(graph, tactic)

    workspace_size = _get_cudnn_workspace_size(graph, plan_index)

    workspace_buffer = _gemm_workspace_at_least(workspace_buffer, workspace_size)

    stream = torch.cuda.current_stream(a.device)

    if plan_index < 0:
        graph.execute(
            variant_pack, workspace_buffer, handle=_get_cudnn_handle(a.device, stream)
        )
    else:
        graph.execute_plan_at_index(
            variant_pack,
            workspace_buffer,
            plan_index,
            handle=_get_cudnn_handle(a.device, stream),
        )


@functools.lru_cache(maxsize=2048)
def build_cudnn_gemm_mxfp8_graph_override_shape(
    batch,
    n,
    k,
    a_type,
    b_type,
    o_type,
    block_size,
    device,
    cache_m: int = _OVERRIDE_SHAPE_CACHE_M,
    tactic=-1,
):
    """Build a cuDNN MXFP8 GEMM graph with override-shape support.

    Compiled once using ``cache_m`` as M; at execution time the actual M is
    provided through ``override_shapes`` / ``override_strides``.
    """
    _check_cudnn_override_shape_availability()

    if a_type not in [cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2]:
        raise ValueError(f"A type must be FP8_E4M3 or FP8_E5M2, got {a_type}")
    if b_type not in [cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2]:
        raise ValueError(f"B type must be FP8_E4M3 or FP8_E5M2, got {b_type}")
    if o_type not in [cudnn.data_type.BFLOAT16, cudnn.data_type.HALF]:
        raise ValueError(f"Output type must be BF16 or FP16, got {o_type}")

    block_scale_dim_m, block_scale_dim_n, block_scale_dim_k = (
        _calculate_block_scale_dims(cache_m, n, k, block_size)
    )

    scale_type = cudnn.data_type.FP8_E8M0

    a_shape = [batch, cache_m, k]
    a_stride = [cache_m * k, k, 1]
    b_shape = [batch, k, n]
    b_stride = [k * n, 1, k]
    a_descale_shape = [batch, block_scale_dim_m, block_scale_dim_k]
    a_descale_stride = [block_scale_dim_m * block_scale_dim_k, block_scale_dim_k, 1]
    b_descale_shape = [batch, block_scale_dim_k, block_scale_dim_n]
    b_descale_stride = [block_scale_dim_n * block_scale_dim_k, 1, block_scale_dim_k]

    stream = torch.cuda.current_stream(device)
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.FLOAT,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=_get_cudnn_handle(device, stream),
        is_override_shape_enabled=True,
    )

    a_cudnn_tensor = graph.tensor(
        name="a", dim=a_shape, stride=a_stride, data_type=a_type
    )
    b_cudnn_tensor = graph.tensor(
        name="b", dim=b_shape, stride=b_stride, data_type=b_type
    )
    block_descale_a_cudnn_tensor = graph.tensor(
        name="block_descale_a",
        dim=a_descale_shape,
        stride=a_descale_stride,
        data_type=scale_type,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
    )
    block_descale_b_cudnn_tensor = graph.tensor(
        name="block_descale_b",
        dim=b_descale_shape,
        stride=b_descale_stride,
        data_type=scale_type,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
    )

    dequant_a_tensor = graph.block_scale_dequantize(
        a_cudnn_tensor,
        block_descale_a_cudnn_tensor,
        block_size=[1, block_size],
        name="dequant_a",
    )
    dequant_a_tensor.set_data_type(cudnn.data_type.FLOAT)
    dequant_b_tensor = graph.block_scale_dequantize(
        b_cudnn_tensor,
        block_descale_b_cudnn_tensor,
        block_size=[block_size, 1],
        name="dequant_b",
    )
    dequant_b_tensor.set_data_type(cudnn.data_type.FLOAT)

    c_tensor = graph.matmul(
        dequant_a_tensor,
        dequant_b_tensor,
        compute_data_type=cudnn.data_type.FLOAT,
        name="gemm",
    )
    c_tensor.set_data_type(cudnn.data_type.FLOAT)
    c_tensor.set_output(True).set_data_type(o_type)

    a_cudnn_tensor.set_uid(UIDs.A_UID.value)
    b_cudnn_tensor.set_uid(UIDs.B_UID.value)
    block_descale_a_cudnn_tensor.set_uid(UIDs.BLOCK_DESCALE_A_UID.value)
    block_descale_b_cudnn_tensor.set_uid(UIDs.BLOCK_DESCALE_B_UID.value)
    c_tensor.set_uid(UIDs.O_UID.value)

    _finalize_cudnn_graph_for_tactic(
        graph, tactic, [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK]
    )

    return graph


# Internal helper called from mm_mxfp8; the user-facing mm_mxfp8 is already
# decorated, so decorating here would double-log the same invocation.
def execute_cudnn_gemm_mxfp8_graph_override_shape(
    graph,
    a,
    b,
    a_descale,
    b_descale,
    c_final,
    workspace,
    tactic=-1,
):
    """Execute MXFP8 GEMM cuDNN graph with dynamic-shape overrides."""
    _retain_cudnn_graph_if_capturing(graph)
    # Override-shape graphs require the runtime strides to match the profiled layout.
    if a.stride(-1) != 1:
        raise ValueError(
            "cuDNN mxfp8 GEMM requires A to be row-major [batch, m, k] "
            "(stride [m*k, k, 1], i.e. the K dimension contiguous); got "
            f"a.shape={tuple(a.shape)}, a.stride()={tuple(a.stride())}."
        )
    if b.stride(-2) != 1:
        raise ValueError(
            "cuDNN mxfp8 GEMM requires B to be column-major [batch, k, n] "
            "(stride [k*n, 1, k], i.e. the K dimension contiguous); got "
            f"b.shape={tuple(b.shape)}, b.stride()={tuple(b.stride())}. "
            "Quantize the contiguous [b, n, k] weight and pass the transpose of "
            "the quantized tensor, e.g. B = mxfp8_quantize(weight)[0].transpose(-2, -1) "
            "(do NOT call .contiguous() on the transpose)."
        )

    variant_pack = {
        UIDs.A_UID.value: a,
        UIDs.B_UID.value: b,
        UIDs.BLOCK_DESCALE_A_UID.value: a_descale,
        UIDs.BLOCK_DESCALE_B_UID.value: b_descale,
        UIDs.O_UID.value: c_final,
    }

    # The block-scale tensors are declared 3D ([batch, dim_m, dim_k], F8_128x4
    # reordered) in the graph, so the override must use the same 3D shape/stride
    # recomputed for the actual runtime M -- NOT the flat 1D scale buffer shape.
    # Passing the flat shape makes cuDNN >= 9.21 reject the call with
    # CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE (see PR #3455).
    batch, actual_m, k = a.shape[0], a.shape[1], a.shape[2]
    n = b.shape[2]
    block_scale_dim_m, block_scale_dim_n, block_scale_dim_k = (
        _calculate_block_scale_dims(actual_m, n, k, 32)
    )
    a_descale_override_shape = [batch, block_scale_dim_m, block_scale_dim_k]
    a_descale_override_stride = [
        block_scale_dim_m * block_scale_dim_k,
        block_scale_dim_k,
        1,
    ]
    b_descale_override_shape = [batch, block_scale_dim_k, block_scale_dim_n]
    b_descale_override_stride = [
        block_scale_dim_n * block_scale_dim_k,
        1,
        block_scale_dim_k,
    ]

    override_uids = [
        UIDs.A_UID.value,
        UIDs.B_UID.value,
        UIDs.BLOCK_DESCALE_A_UID.value,
        UIDs.BLOCK_DESCALE_B_UID.value,
        UIDs.O_UID.value,
    ]
    override_shapes = [
        list(a.shape),
        list(b.shape),
        a_descale_override_shape,
        b_descale_override_shape,
        list(c_final.shape),
    ]
    override_strides = [
        list(a.stride()),
        list(b.stride()),
        a_descale_override_stride,
        b_descale_override_stride,
        list(c_final.stride()),
    ]

    stream = torch.cuda.current_stream(a.device)
    cudnn_handle = _get_cudnn_handle(a.device, stream)

    plan_index = _get_cudnn_plan_index_for_tactic(graph, tactic)

    workspace_size = _get_cudnn_override_shape_workspace_size(
        graph,
        plan_index,
        cudnn_handle,
        override_uids,
        override_shapes,
        override_strides,
    )
    workspace = _gemm_workspace_at_least(workspace, workspace_size)

    if plan_index < 0:
        graph.execute(
            variant_pack,
            workspace,
            handle=cudnn_handle,
            override_uids=override_uids,
            override_shapes=override_shapes,
            override_strides=override_strides,
        )
    else:
        graph.execute_plan_at_index(
            variant_pack,
            workspace,
            plan_index,
            handle=cudnn_handle,
            override_uids=override_uids,
            override_shapes=override_shapes,
            override_strides=override_strides,
        )


@functools.lru_cache(maxsize=2048)
def build_cudnn_gemm_fp8_graph(
    a_shape,
    a_stride,
    b_shape,
    b_stride,
    a_type,
    b_type,
    o_type,
    device,
    tactic=-1,
    *,
    batch_invariant: bool = False,
    out_stride=None,
):
    _check_cudnn_availability()

    with cudnn.graph(_cudnn_graph_handle(device, batch_invariant)) as (graph, _):
        a_cudnn_tensor = graph.tensor(
            name="a", dim=a_shape, stride=a_stride, data_type=a_type
        )
        b_cudnn_tensor = graph.tensor(
            name="b", dim=b_shape, stride=b_stride, data_type=b_type
        )
        a_scale_cudnn_tensor = graph.tensor(
            name="a_scale",
            dim=(1, 1, 1),
            stride=(1, 1, 1),
            data_type=cudnn.data_type.FLOAT,
        )
        b_scale_cudnn_tensor = graph.tensor(
            name="b_scale",
            dim=(1, 1, 1),
            stride=(1, 1, 1),
            data_type=cudnn.data_type.FLOAT,
        )
        c_cudnn_tensor = graph.matmul(
            name="matmul",
            A=a_cudnn_tensor,
            B=b_cudnn_tensor,
            compute_data_type=cudnn.data_type.FLOAT,
        )
        c_cudnn_tensor.set_name("c").set_data_type(cudnn.data_type.FLOAT)
        if batch_invariant:
            # The batch-invariant class forms A_scale * B_scale once, then
            # applies it to the accumulator: (A @ B) * (sa * sb).
            scale_cudnn_tensor = graph.mul(
                name="scale_product",
                a=a_scale_cudnn_tensor,
                b=b_scale_cudnn_tensor,
                compute_data_type=cudnn.data_type.FLOAT,
            )
            scale_cudnn_tensor.set_data_type(cudnn.data_type.FLOAT)
            c_after_scale_b_cudnn_tensor = graph.mul(
                name="scale_mul",
                a=c_cudnn_tensor,
                b=scale_cudnn_tensor,
                compute_data_type=cudnn.data_type.FLOAT,
            )
        else:
            c_after_scale_a_cudnn_tensor = graph.mul(
                name="scale_mul_a",
                a=c_cudnn_tensor,
                b=a_scale_cudnn_tensor,
                compute_data_type=cudnn.data_type.FLOAT,
            )
            c_after_scale_b_cudnn_tensor = graph.mul(
                name="scale_mul_b",
                a=c_after_scale_a_cudnn_tensor,
                b=b_scale_cudnn_tensor,
                compute_data_type=cudnn.data_type.FLOAT,
            )

        c_after_scale_b_cudnn_tensor.set_name("c_final").set_output(True).set_data_type(
            o_type
        )
        if out_stride is not None:
            c_after_scale_b_cudnn_tensor.set_stride(out_stride)

        a_cudnn_tensor.set_uid(UIDs.A_UID.value)
        b_cudnn_tensor.set_uid(UIDs.B_UID.value)
        a_scale_cudnn_tensor.set_uid(UIDs.A_SCALE_UID.value)
        b_scale_cudnn_tensor.set_uid(UIDs.B_SCALE_UID.value)
        c_after_scale_b_cudnn_tensor.set_uid(UIDs.O_UID.value)

        if batch_invariant:
            _finalize_batch_invariant_graph(graph)
            return graph
        _finalize_cudnn_graph_for_tactic(
            graph, tactic, [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK]
        )

        return graph


def execute_cudnn_gemm_fp8_graph(
    graph,
    a,
    b,
    a_scale,
    b_scale,
    c_final,
    workspace,
    tactic=-1,
):
    _retain_cudnn_graph_if_capturing(graph)
    variant_pack = {
        UIDs.A_UID.value: a,
        UIDs.B_UID.value: b,
        UIDs.A_SCALE_UID.value: a_scale,
        UIDs.B_SCALE_UID.value: b_scale,
        UIDs.O_UID.value: c_final,
    }

    stream = torch.cuda.current_stream(a.device)
    cudnn_handle = _get_cudnn_handle(a.device, stream)

    plan_index = _get_cudnn_plan_index_for_tactic(graph, tactic)

    workspace_size = _get_cudnn_workspace_size(graph, plan_index)
    workspace = _gemm_workspace_at_least(workspace, workspace_size)

    if plan_index < 0:
        graph.execute(variant_pack, workspace, handle=cudnn_handle)
    else:
        graph.execute_plan_at_index(
            variant_pack, workspace, plan_index, handle=cudnn_handle
        )


# ---------------------------------------------------------------------------
# FP8 per-tensor GEMM with override_shape (dynamic M dimension)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=2048)
def build_cudnn_gemm_fp8_graph_override_shape(
    batch,
    n,
    k,
    a_type,
    b_type,
    o_type,
    device,
    cache_m: int = _OVERRIDE_SHAPE_CACHE_M,
    tactic=-1,
):
    _check_cudnn_override_shape_availability()

    a_shape = [batch, cache_m, k]
    a_stride = [cache_m * k, k, 1]
    b_shape = [batch, k, n]
    b_stride = [k * n, 1, k]

    stream = torch.cuda.current_stream(device)
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.FLOAT,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=_get_cudnn_handle(device, stream),
        is_override_shape_enabled=True,
    )

    a_cudnn_tensor = graph.tensor(
        name="a", dim=a_shape, stride=a_stride, data_type=a_type
    )
    b_cudnn_tensor = graph.tensor(
        name="b", dim=b_shape, stride=b_stride, data_type=b_type
    )
    a_scale_cudnn_tensor = graph.tensor(
        name="a_scale",
        dim=[1, 1, 1],
        stride=[1, 1, 1],
        data_type=cudnn.data_type.FLOAT,
    )
    b_scale_cudnn_tensor = graph.tensor(
        name="b_scale",
        dim=[1, 1, 1],
        stride=[1, 1, 1],
        data_type=cudnn.data_type.FLOAT,
    )
    c_cudnn_tensor = graph.matmul(
        name="matmul",
        A=a_cudnn_tensor,
        B=b_cudnn_tensor,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    c_cudnn_tensor.set_name("c").set_data_type(cudnn.data_type.FLOAT)
    c_after_scale_a = graph.mul(
        name="scale_mul_a",
        a=c_cudnn_tensor,
        b=a_scale_cudnn_tensor,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    c_after_scale_b = graph.mul(
        name="scale_mul_b",
        a=c_after_scale_a,
        b=b_scale_cudnn_tensor,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    c_after_scale_b.set_name("c_final").set_output(True).set_data_type(o_type)

    a_cudnn_tensor.set_uid(UIDs.A_UID.value)
    b_cudnn_tensor.set_uid(UIDs.B_UID.value)
    a_scale_cudnn_tensor.set_uid(UIDs.A_SCALE_UID.value)
    b_scale_cudnn_tensor.set_uid(UIDs.B_SCALE_UID.value)
    c_after_scale_b.set_uid(UIDs.O_UID.value)

    _finalize_cudnn_graph_for_tactic(
        graph, tactic, [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK]
    )

    return graph


def execute_cudnn_gemm_fp8_graph_override_shape(
    graph, a, b, a_scale, b_scale, c_final, workspace, tactic=-1
):
    """Execute FP8 per-tensor GEMM graph with dynamic-shape overrides."""
    _retain_cudnn_graph_if_capturing(graph)
    # Override-shape graphs require the runtime strides to match the profiled layout.
    if a.stride(-1) != 1:
        raise ValueError(
            "cuDNN fp8 GEMM requires A to be row-major [batch, m, k] "
            "(stride [m*k, k, 1], i.e. the K dimension contiguous); got "
            f"a.shape={tuple(a.shape)}, a.stride()={tuple(a.stride())}."
        )
    if b.stride(-2) != 1:
        raise ValueError(
            "cuDNN fp8 GEMM requires B to be column-major [batch, k, n] "
            "(stride [k*n, 1, k], i.e. the K dimension contiguous); got "
            f"b.shape={tuple(b.shape)}, b.stride()={tuple(b.stride())}."
        )

    variant_pack = {
        UIDs.A_UID.value: a,
        UIDs.B_UID.value: b,
        UIDs.A_SCALE_UID.value: a_scale,
        UIDs.B_SCALE_UID.value: b_scale,
        UIDs.O_UID.value: c_final,
    }

    override_uids = [UIDs.A_UID.value, UIDs.B_UID.value, UIDs.O_UID.value]
    override_shapes = [list(a.shape), list(b.shape), list(c_final.shape)]
    override_strides = [list(a.stride()), list(b.stride()), list(c_final.stride())]

    stream = torch.cuda.current_stream(a.device)
    cudnn_handle = _get_cudnn_handle(a.device, stream)

    plan_index = _get_cudnn_plan_index_for_tactic(graph, tactic)

    workspace_size = _get_cudnn_override_shape_workspace_size(
        graph,
        plan_index,
        cudnn_handle,
        override_uids,
        override_shapes,
        override_strides,
    )
    workspace = _gemm_workspace_at_least(workspace, workspace_size)

    if plan_index < 0:
        graph.execute(
            variant_pack,
            workspace,
            handle=cudnn_handle,
            override_uids=override_uids,
            override_shapes=override_shapes,
            override_strides=override_strides,
        )
    else:
        graph.execute_plan_at_index(
            variant_pack,
            workspace,
            plan_index,
            handle=cudnn_handle,
            override_uids=override_uids,
            override_shapes=override_shapes,
            override_strides=override_strides,
        )


def _torch_data_type_to_cudnn_data_type(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return cudnn.data_type.BFLOAT16
    elif dtype == torch.float16:
        return cudnn.data_type.HALF
    elif dtype == torch.float32:
        return cudnn.data_type.FLOAT
    elif dtype == torch.float8_e4m3fn:
        return cudnn.data_type.FP8_E4M3
    elif dtype == torch.float8_e5m2:
        return cudnn.data_type.FP8_E5M2
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def _cudnn_gemm_fp8(
    workspace: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out: Optional[torch.Tensor],
    torch_out_dtype: torch.dtype,
    tactic=-1,
):
    _check_cudnn_availability()

    graph = build_cudnn_gemm_fp8_graph(
        a.shape,
        a.stride(),
        b.shape,
        b.stride(),
        _torch_data_type_to_cudnn_data_type(a.dtype),
        _torch_data_type_to_cudnn_data_type(b.dtype),
        _torch_data_type_to_cudnn_data_type(torch_out_dtype),
        a.device,
        tactic=tactic,
    )

    execute_cudnn_gemm_fp8_graph(
        graph,
        a,
        b,
        a_scale,
        b_scale,
        out,
        workspace,
        tactic=tactic,
    )
    return out


@functools.lru_cache(maxsize=64)
def _cudnn_gemm_fp8_runner():
    class CudnnFp8GemmRunner(TunableRunner):
        def __init__(self):
            super().__init__()
            self._tuning_config = _FP8_GEMM_SM100_TUNING_CONFIG
            self._use_override_shape = _is_cudnn_override_shape_available()

        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            a, b, _, _, out, _ = inputs
            return (a.dtype, b.dtype, out.dtype)

        def _get_override_graph(self, a, b, out, tactic=-1, shared=False):
            batch = a.shape[0]
            actual_m = a.shape[-2]
            k = a.shape[-1]
            n = b.shape[-1]
            cache_m = _cudnn_override_cache_m(self._tuning_config, actual_m, shared)
            if shared:
                tactic = 0

            return _get_cudnn_override_graph(
                build_cudnn_gemm_fp8_graph_override_shape,
                tactic,
                batch=batch,
                n=n,
                k=k,
                a_type=_torch_data_type_to_cudnn_data_type(a.dtype),
                b_type=_torch_data_type_to_cudnn_data_type(b.dtype),
                o_type=_torch_data_type_to_cudnn_data_type(out.dtype),
                device=a.device,
                cache_m=cache_m,
            )

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> List[tuple]:
            a, b, _, _, out, _ = inputs
            if self._use_override_shape:
                graph = self._get_override_graph(a, b, out, shared=True)
            else:
                graph = build_cudnn_gemm_fp8_graph(
                    a_shape=a.shape,
                    a_stride=a.stride(),
                    b_shape=b.shape,
                    b_stride=b.stride(),
                    a_type=_torch_data_type_to_cudnn_data_type(a.dtype),
                    b_type=_torch_data_type_to_cudnn_data_type(b.dtype),
                    o_type=_torch_data_type_to_cudnn_data_type(out.dtype),
                    device=a.device,
                    tactic=0,
                )
            return _cudnn_graph_engine_knob_tactics(graph)

        def validate_tactic(self, inputs: List[torch.Tensor], tactic) -> bool:
            return (
                type(tactic) is int and tactic == -1
            ) or _is_valid_cudnn_engine_knob_tactic(tactic)

        def rank_tactics_heuristic(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
            tactics: List[Any],
        ) -> List[Any]:
            # cuDNN heur_mode.A plans are already enumerated best-first.
            return list(tactics)

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=-1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            a, b, scale_a, scale_b, out, workspace_buffer = inputs
            try:
                if self._use_override_shape:
                    graph = self._get_override_graph(
                        a,
                        b,
                        out,
                        tactic=tactic,
                        shared=_times_on_shared_cudnn_graph(tactic),
                    )
                    execute_cudnn_gemm_fp8_graph_override_shape(
                        graph,
                        a,
                        b,
                        scale_a,
                        scale_b,
                        out,
                        workspace_buffer,
                        tactic=tactic,
                    )
                else:
                    _cudnn_gemm_fp8(
                        workspace_buffer,
                        a,
                        b,
                        scale_a,
                        scale_b,
                        out,
                        out.dtype,
                        tactic=tactic,
                    )
            except CudnnCaptureUnsafeError:
                raise
            except Exception as exc:
                # During autotuner profiling, report the failed tactic as
                # unsupported (the autotuner marks it inf and disqualifies it)
                # instead of silently timing tactic=-1 -- otherwise the
                # fallback's time is attributed to the requested tactic and a
                # tactic that never ran can win (raised in #3707 review).
                # Serving keeps the warn+fallback for robustness.
                if is_in_profile_measurement():
                    raise
                warnings.warn(
                    "cuDNN fp8 GEMM tactic failed; falling back to default "
                    f"tactic=-1. ({exc})",
                    stacklevel=2,
                )
                _cudnn_gemm_fp8(
                    workspace_buffer,
                    a,
                    b,
                    scale_a,
                    scale_b,
                    out,
                    out.dtype,
                    tactic=-1,
                )
            return out

    return CudnnFp8GemmRunner()


def _get_3d_shape_stride_from_vector(vector: torch.Tensor, dim: int = 0):
    """Expand 1d vector to 3d tensor for cuDNN"""
    if vector.dim() != 1:
        raise ValueError(f"Expected 1D vector, got {vector.dim()}D tensor")
    n = vector.shape[0]
    p = vector.stride(0)
    shape = [1, 1, 1]
    stride = [1, 1, 1]
    shape[dim] = n
    stride[dim] = p
    return (tuple(shape), tuple(stride))


def _get_bf16_3d_shape_stride(tensor: torch.Tensor):
    """Expand 2d tensor to 3d tensor for cuDNN"""
    if tensor.dim() != 2 and tensor.dim() != 3:
        raise ValueError(f"Expected 2D or 3D tensor, got {tensor.dim()}D tensor")
    shape = list(tensor.shape)
    stride = list(tensor.stride())

    if len(shape) == 2:
        shape.insert(0, 1)
        stride.insert(0, tensor.numel())

    return (tuple(shape), tuple(stride))


@functools.lru_cache(maxsize=2048)
def build_cudnn_gemm_bf16_graph(
    a_shape,
    a_stride,
    b_shape,
    b_stride,
    o_type,
    device,
    bias_is_not_none,
    bias_shape,
    bias_stride,
    tactic=-1,
    *,
    batch_invariant: bool = False,
):
    _check_cudnn_availability()

    with cudnn.graph(_cudnn_graph_handle(device, batch_invariant)) as (graph, _):
        a_cudnn_tensor = graph.tensor(
            name="a", dim=a_shape, stride=a_stride, data_type=cudnn.data_type.BFLOAT16
        )
        b_cudnn_tensor = graph.tensor(
            name="b", dim=b_shape, stride=b_stride, data_type=cudnn.data_type.BFLOAT16
        )
        c_cudnn_tensor = graph.matmul(
            name="matmul",
            A=a_cudnn_tensor,
            B=b_cudnn_tensor,
            compute_data_type=cudnn.data_type.FLOAT,
        )
        c_cudnn_tensor.set_data_type(cudnn.data_type.FLOAT)

        if bias_is_not_none:
            bias_cudnn_tensor = graph.tensor(
                name="bias",
                dim=bias_shape,
                stride=bias_stride,
                data_type=cudnn.data_type.BFLOAT16,
            )
            c_final_cudnn_tensor = graph.add(
                name="bias_add",
                a=c_cudnn_tensor,
                b=bias_cudnn_tensor,
            )
            bias_cudnn_tensor.set_uid(UIDs.BIAS_UID.value)
        else:
            c_final_cudnn_tensor = c_cudnn_tensor

        c_final_cudnn_tensor.set_name("c_final").set_output(True).set_data_type(o_type)

        a_cudnn_tensor.set_uid(UIDs.A_UID.value)
        b_cudnn_tensor.set_uid(UIDs.B_UID.value)
        c_final_cudnn_tensor.set_uid(UIDs.O_UID.value)

        if batch_invariant:
            _finalize_batch_invariant_graph(graph)
            return graph
        _finalize_cudnn_graph_for_tactic(
            graph, tactic, [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK]
        )
        return graph


def _cudnn_graph_handle(device, batch_invariant):
    # The batch-invariant engine runs on the caller's current stream on its build
    # device. A handle-less graph avoids sharing a mutable handle across callers.
    if batch_invariant:
        # This path bypasses the cache setup in _get_cudnn_handle.
        _configure_cudnn_compiled_cache()
        return None
    return _get_cudnn_handle(device, torch.cuda.current_stream(device))


def _finalize_batch_invariant_graph(graph):
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    _finalize_cudnn_graph_for_tactic(
        graph, -1, [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK]
    )
    graph._fi_bi_workspace_size = graph.get_workspace_size()


def _batch_invariant_plan_error(cls, reason):
    from ..batch_invariant.support import BatchInvariantUnsupportedError

    return BatchInvariantUnsupportedError(
        f"batch_invariant=True for {cls} requires a supported cuDNN batch-invariant GEMM plan: {reason}"
    )


def _require_cudnn_batch_invariant(cls):
    if not CUDNN_AVAILABLE or not hasattr(
        getattr(cudnn, "numerical_note", None), "BATCH_INVARIANT"
    ):
        raise _batch_invariant_plan_error(
            cls, "the installed cuDNN Frontend lacks the BATCH_INVARIANT numerical note"
        )


def _batch_invariant_device(device):
    return (
        nullcontext()
        if device.index == torch.cuda.current_device()
        else torch.cuda.device(device)
    )


def _used_workspace(workspace, graph):
    # The plan writes only this prefix; the caller may keep reads in the tail.
    n = -(-graph._fi_bi_workspace_size // workspace.element_size())
    return workspace.reshape(-1)[:n]


def _refuse_negative_views(cls, buffers, uids):
    """Raise for a bound tensor with the negative bit set. Its layout and its storage are those of the tensor it negates,
    and the plan reads the storage, so the call would compute with the wrong sign."""
    from ..batch_invariant.support import unsupported

    names = {
        UIDs.A_UID.value: "A",
        UIDs.B_UID.value: "B",
        UIDs.A_SCALE_UID.value: "A's scale",
        UIDs.B_SCALE_UID.value: "B's scale",
        UIDs.BLOCK_DESCALE_A_UID.value: "A's scales",
        UIDs.BLOCK_DESCALE_B_UID.value: "B's scales",
        UIDs.ALPHA_UID.value: "alpha",
        UIDs.BIAS_UID.value: "bias",
        UIDs.O_UID.value: "the output",
    }
    negated = [names[uid] for uid, t in zip(uids, buffers, strict=True) if t.is_neg()]
    raise unsupported(
        cls,
        f"{' and '.join(negated)} with the negative bit set (a lazy negative view)",
        "tensors without the negative bit: call .resolve_neg() first",
    )


def _execute_cudnn_batch_invariant(
    graph, buffers, uids, out, workspace, cls, original_a=None, *, extra_reads=()
):
    # On every call: the negative bit is not part of the layout a cached graph covers.
    if any(t.is_neg() for t in buffers):
        _refuse_negative_views(cls, buffers, uids)
    # Each capture owns its scratch, including when two captures later
    # replay concurrently. Ordinary allocations use the current stream.
    size = graph._fi_bi_workspace_size
    if size and workspace is None:
        workspace = torch.empty(size, dtype=torch.uint8, device=out.device)
    elif size:
        if (
            not isinstance(workspace, torch.Tensor)
            or workspace.device != out.device
            or workspace.dtype != torch.float32
            or not workspace.is_contiguous()
            or workspace.nbytes < size
            or workspace.data_ptr() % 16
        ):
            from ..batch_invariant.support import unsupported

            raise unsupported(
                cls,
                "the given workspace",
                f"a contiguous, 16-byte-aligned fp32 tensor on A's device of at least {size // 4} elements",
            )
    else:
        workspace = None
    if original_a is not None or extra_reads:
        # The plan sees materialized A rows and the declared prefix of each
        # swizzled scale. Include the original buffers in the alias check.
        from .batch_invariant.api import _require_disjoint

        writes = [(out, "the output")]
        if workspace is not None:
            writes.append((_used_workspace(workspace, graph), "the workspace"))
        if original_a is not None:
            extra_reads = (*extra_reads, (original_a, "A"))
        _require_disjoint(cls, writes, extra_reads)
    _retain_cudnn_graph_if_capturing(graph)
    graph.execute(buffers, workspace, tensor_uids=uids)
    return out


def execute_cudnn_gemm_bf16_graph(graph, a, b, bias, c_final, workspace, tactic=-1):
    _retain_cudnn_graph_if_capturing(graph)
    if bias is not None:
        variant_pack = {
            UIDs.A_UID.value: a,
            UIDs.B_UID.value: b,
            UIDs.BIAS_UID.value: bias,
            UIDs.O_UID.value: c_final,
        }
    else:
        variant_pack = {
            UIDs.A_UID.value: a,
            UIDs.B_UID.value: b,
            UIDs.O_UID.value: c_final,
        }

    stream = torch.cuda.current_stream(a.device)
    cudnn_handle = _get_cudnn_handle(a.device, stream)

    plan_index = _get_cudnn_plan_index_for_tactic(graph, tactic)

    workspace_size = _get_cudnn_workspace_size(graph, plan_index)
    workspace = _gemm_workspace_at_least(workspace, workspace_size)

    if plan_index < 0:
        graph.execute(variant_pack, workspace, handle=cudnn_handle)
    else:
        graph.execute_plan_at_index(
            variant_pack, workspace, plan_index, handle=cudnn_handle
        )


# ---------------------------------------------------------------------------
# BF16 GEMM with override_shape (dynamic M dimension)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=2048)
def build_cudnn_gemm_bf16_graph_override_shape(
    batch,
    n,
    k,
    o_type,
    device,
    bias_is_not_none,
    cache_m: int = _OVERRIDE_SHAPE_CACHE_M,
    is_a_k_major: bool = True,
    is_b_k_major: bool = True,
    tactic=-1,
):
    """Build a cuDNN BF16 GEMM graph with override-shape support.

    Caching key is ``(batch, n, k, o_type, device, cache_m)`` — M is **not**
    part of the key.

    Args:
        is_a_k_major: If True, A has shape (batch, M, K) with row-major strides
            (K is the contiguous dimension).  If False, A has shape (batch, M, K)
            with column-major strides (M is the contiguous dimension).
        is_b_k_major: If True, B has shape (batch, K, N) where K is the leading
            dimension (stride along N is 1, i.e. N-contiguous within each K row).
            If False, B is row-major with K-contiguous layout (stride along K is 1).
    """
    _check_cudnn_override_shape_availability()

    a_shape = (batch, cache_m, k)
    a_stride = (cache_m * k, k, 1) if is_a_k_major else (cache_m * k, 1, cache_m)
    b_shape = (batch, k, n)
    b_stride = (k * n, 1, k) if is_b_k_major else (k * n, n, 1)
    bias_shape = (1, 1, n)
    bias_stride = (n, n, 1)

    stream = torch.cuda.current_stream(device)
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=_get_cudnn_handle(device, stream),
        is_override_shape_enabled=True,
    )

    a_cudnn_tensor = graph.tensor(
        name="a",
        dim=list(a_shape),
        stride=list(a_stride),
        data_type=cudnn.data_type.BFLOAT16,
    )
    b_cudnn_tensor = graph.tensor(
        name="b",
        dim=list(b_shape),
        stride=list(b_stride),
        data_type=cudnn.data_type.BFLOAT16,
    )
    c_cudnn_tensor = graph.matmul(
        name="matmul",
        A=a_cudnn_tensor,
        B=b_cudnn_tensor,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    c_cudnn_tensor.set_data_type(cudnn.data_type.FLOAT)

    if bias_is_not_none:
        bias_cudnn_tensor = graph.tensor(
            name="bias",
            dim=bias_shape,
            stride=bias_stride,
            data_type=cudnn.data_type.BFLOAT16,
        )
        c_final_cudnn_tensor = graph.add(
            name="bias_add",
            a=c_cudnn_tensor,
            b=bias_cudnn_tensor,
        )
        bias_cudnn_tensor.set_uid(UIDs.BIAS_UID.value)
    else:
        c_final_cudnn_tensor = c_cudnn_tensor

    c_final_cudnn_tensor.set_name("c_final").set_output(True).set_data_type(o_type)

    a_cudnn_tensor.set_uid(UIDs.A_UID.value)
    b_cudnn_tensor.set_uid(UIDs.B_UID.value)
    c_final_cudnn_tensor.set_uid(UIDs.O_UID.value)

    _finalize_cudnn_graph_for_tactic(
        graph, tactic, [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK]
    )

    return graph


# Internal helper called from mm_bf16; the user-facing mm_bf16 is already
# decorated, so decorating here would double-log the same invocation.
def execute_cudnn_gemm_bf16_graph_override_shape(
    graph, a, b, bias, c_final, workspace, tactic=-1
):
    """Execute a BF16 GEMM cuDNN graph built with override-shape enabled.

    Passes the actual shapes/strides of *a*, *b*, and *c_final* as
    ``override_shapes`` / ``override_strides`` so a single compiled plan
    handles any M dimension without rebuilding.
    """
    _retain_cudnn_graph_if_capturing(graph)
    a_shape, a_stride = _get_bf16_3d_shape_stride(a)
    b_shape, b_stride = _get_bf16_3d_shape_stride(b)
    c_shape, c_stride = _get_bf16_3d_shape_stride(c_final)

    if bias is not None:
        variant_pack = {
            UIDs.A_UID.value: a,
            UIDs.B_UID.value: b,
            UIDs.BIAS_UID.value: bias,
            UIDs.O_UID.value: c_final,
        }

        bias_shape, bias_stride = _get_3d_shape_stride_from_vector(bias, 2)

        override_uids = [
            UIDs.A_UID.value,
            UIDs.B_UID.value,
            UIDs.BIAS_UID.value,
            UIDs.O_UID.value,
        ]
        override_shapes = [
            list(a_shape),
            list(b_shape),
            list(bias_shape),
            list(c_shape),
        ]
        override_strides = [
            list(a_stride),
            list(b_stride),
            list(bias_stride),
            list(c_stride),
        ]
    else:
        variant_pack = {
            UIDs.A_UID.value: a,
            UIDs.B_UID.value: b,
            UIDs.O_UID.value: c_final,
        }

        override_uids = [UIDs.A_UID.value, UIDs.B_UID.value, UIDs.O_UID.value]
        override_shapes = [list(a_shape), list(b_shape), list(c_shape)]
        override_strides = [list(a_stride), list(b_stride), list(c_stride)]

    stream = torch.cuda.current_stream(a.device)
    cudnn_handle = _get_cudnn_handle(a.device, stream)

    plan_index = _get_cudnn_plan_index_for_tactic(graph, tactic)

    workspace_size = _get_cudnn_override_shape_workspace_size(
        graph,
        plan_index,
        cudnn_handle,
        override_uids,
        override_shapes,
        override_strides,
    )
    workspace = _gemm_workspace_at_least(workspace, workspace_size)

    if plan_index < 0:
        graph.execute(
            variant_pack,
            workspace,
            handle=cudnn_handle,
            override_uids=override_uids,
            override_shapes=override_shapes,
            override_strides=override_strides,
        )
    else:
        graph.execute_plan_at_index(
            variant_pack,
            workspace,
            plan_index,
            handle=cudnn_handle,
            override_uids=override_uids,
            override_shapes=override_shapes,
            override_strides=override_strides,
        )


def _cudnn_gemm_bf16(
    workspace: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
    tactic=-1,
):
    _check_cudnn_availability()

    # This allows the same graph to work for both mm (2D) and bmm (3D)
    a_shape, a_stride = _get_bf16_3d_shape_stride(a)
    b_shape, b_stride = _get_bf16_3d_shape_stride(b)

    if bias is not None:
        bias_shape, bias_stride = _get_3d_shape_stride_from_vector(bias, 2)
    else:
        bias_shape = (1, 1, 1)
        bias_stride = (1, 1, 1)

    graph = build_cudnn_gemm_bf16_graph(
        a_shape,
        a_stride,
        b_shape,
        b_stride,
        _torch_data_type_to_cudnn_data_type(out.dtype),
        a.device,
        bias is not None,
        bias_shape,
        bias_stride,
        tactic=tactic,
    )

    execute_cudnn_gemm_bf16_graph(graph, a, b, bias, out, workspace, tactic=tactic)
    return out


@functools.lru_cache(maxsize=64)
def _cudnn_gemm_bf16_runner(
    is_a_k_major: Optional[bool] = None,
    is_b_k_major: Optional[bool] = None,
):
    """Build a CudnnBf16GemmRunner.

    See :func:`_cudnn_gemm_fp4_runner` for the ``m_bucket_mapper``
    rationale; this is the BF16 GEMM analog using the effective mapper
    from ``AutoTuner.get_effective_map_to_tuning_buckets`` so active
    ``with autotune(tuning_buckets=..., round_up=...)`` overrides are
    reflected in the override-shape ``cache_m``.

    ``is_a_k_major`` / ``is_b_k_major`` describe the stride layout of
    the real ``a`` and ``b`` tensors at the call site.  These are baked
    into the cuDNN graph at build time (see
    :func:`build_cudnn_gemm_bf16_graph_override_shape`), so they are
    part of the graph cache key.  The autotuner's profile path
    synthesizes ``a`` via ``torch.rand`` which is always contiguous
    (k-major); if the real tensor is *not* k-major we would otherwise
    profile under one stride flag and execute under another, picking
    a tactic from the wrong graph.  Capturing the flags here at runner
    construction (using the real tensors from the caller) keeps the
    flag identical across profile and runtime paths.

    Callers (``bf16_gemm_sm100``) pass the real
    ``a.stride()[-1] == 1`` / ``b.stride()[-2] == 1``.
    """

    class CudnnBf16GemmRunner(TunableRunner):
        def __init__(
            self,
            is_a_k_major: Optional[bool],
            is_b_k_major: Optional[bool],
        ):
            super().__init__()
            self._tuning_config = _BF16_GEMM_SM100_TUNING_CONFIG
            # Default to k-major (the convention torch.rand-synthesized
            # profile tensors use) when caller didn't specify.
            self._is_a_k_major = True if is_a_k_major is None else is_a_k_major
            self._is_b_k_major = True if is_b_k_major is None else is_b_k_major
            self._use_override_shape = _is_cudnn_override_shape_available()

        def _get_override_graph(self, a, b, bias, out, tactic=-1, shared=False):
            a_shape, _ = _get_bf16_3d_shape_stride(a)
            b_shape, _ = _get_bf16_3d_shape_stride(b)

            batch = a_shape[0]
            actual_m = a_shape[-2]
            k = a_shape[-1]
            n = b_shape[-1]
            o_type = _torch_data_type_to_cudnn_data_type(out.dtype)

            # is_a_k_major / is_b_k_major are taken from ``self`` (captured
            # from the real input tensors at runner construction) instead of
            # from the local ``a``/``b`` here: in autotuner.profile mode ``a``
            # is a torch.rand-synthesized contiguous tensor regardless of the
            # real layout, so reading its stride would build a different
            # graph than the runtime call.
            cache_m = _cudnn_override_cache_m(self._tuning_config, actual_m, shared)
            if shared:
                tactic = 0

            graph = _get_cudnn_override_graph(
                build_cudnn_gemm_bf16_graph_override_shape,
                tactic,
                batch=batch,
                n=n,
                k=k,
                o_type=o_type,
                device=a.device,
                bias_is_not_none=bias is not None,
                cache_m=cache_m,
                is_a_k_major=self._is_a_k_major,
                is_b_k_major=self._is_b_k_major,
            )
            return graph

        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            # inputs layout: a, b, bias, pdl, out, workspace_buffer
            # out.dtype distinguishes bfloat16 / float16 / float32 output graphs
            _, _, bias, _, out, _ = inputs
            return (
                out.dtype,
                bias is not None,
                self._is_a_k_major,
                self._is_b_k_major,
            )

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> List[tuple]:
            a, b, bias, _, out, _ = inputs

            if self._use_override_shape:
                graph = self._get_override_graph(a, b, bias, out, shared=True)
            else:
                a_shape, a_stride = _get_bf16_3d_shape_stride(a)
                b_shape, b_stride = _get_bf16_3d_shape_stride(b)

                if bias is not None:
                    bias_shape, bias_stride = _get_3d_shape_stride_from_vector(bias, 2)
                else:
                    bias_shape = (1, 1, 1)
                    bias_stride = (1, 1, 1)

                graph = build_cudnn_gemm_bf16_graph(
                    a_shape,
                    a_stride,
                    b_shape,
                    b_stride,
                    _torch_data_type_to_cudnn_data_type(out.dtype),
                    a.device,
                    bias is not None,
                    bias_shape,
                    bias_stride,
                    tactic=0,
                )

            return _cudnn_graph_engine_knob_tactics(graph)

        def validate_tactic(self, inputs: List[torch.Tensor], tactic) -> bool:
            return (
                type(tactic) is int and tactic == -1
            ) or _is_valid_cudnn_engine_knob_tactic(tactic)

        def rank_tactics_heuristic(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
            tactics: List[Any],
        ) -> List[Any]:
            # cuDNN heur_mode.A plans are already enumerated best-first.
            return list(tactics)

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=-1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            a, b, bias, _, out, workspace_buffer = inputs

            try:
                if self._use_override_shape:
                    graph = self._get_override_graph(
                        a,
                        b,
                        bias,
                        out,
                        tactic=tactic,
                        shared=_times_on_shared_cudnn_graph(tactic),
                    )
                    execute_cudnn_gemm_bf16_graph_override_shape(
                        graph,
                        a,
                        b,
                        bias,
                        out,
                        workspace_buffer,
                        tactic=tactic,
                    )
                else:
                    _cudnn_gemm_bf16(workspace_buffer, a, b, bias, out, tactic=tactic)
            except CudnnCaptureUnsafeError:
                raise
            except Exception as exc:
                # During autotuner profiling, report the failed tactic as
                # unsupported (the autotuner marks it inf and disqualifies it)
                # instead of silently timing tactic=-1 -- otherwise the
                # fallback's time is attributed to the requested tactic and a
                # tactic that never ran can win (raised in #3707 review).
                # Serving keeps the warn+fallback for robustness.
                if is_in_profile_measurement():
                    raise
                warnings.warn(
                    "cuDNN bf16 GEMM tactic failed; falling back to default "
                    f"tactic=-1. ({exc})",
                    stacklevel=2,
                )
                _cudnn_gemm_bf16(workspace_buffer, a, b, bias, out, tactic=-1)

            return out

    return CudnnBf16GemmRunner(is_a_k_major, is_b_k_major)


def _get_real_fp4_shape_from_packed_uint8(
    packed_fp4_tensor, *, packed_dim: Optional[int] = None
):
    return _real_fp4_shape_stride(
        tuple(packed_fp4_tensor.shape), tuple(packed_fp4_tensor.stride()), packed_dim
    )


@functools.lru_cache(maxsize=1024)
def _real_fp4_shape_stride(
    shape: tuple, stride: tuple, packed_dim: Optional[int] = None
):
    if len(shape) < 2 or len(stride) != len(shape):
        raise ValueError(
            "Packed FP4 tensors require at least two dimensions and matching "
            f"shape and stride lengths, got {shape=}, {stride=}."
        )

    if packed_dim is not None:
        if packed_dim not in (-1, -2):
            raise ValueError(f"packed_dim must be -1 or -2, got {packed_dim}.")
        if stride[packed_dim] != 1:
            raise ValueError(
                "Packed FP4 operands cannot be strided along their packed K dimension, "
                f"got {packed_dim=}, {shape=}, {stride=}."
            )
        is_column_major = packed_dim == -2
    else:
        if stride[-2] != 1 and stride[-1] != 1:
            raise ValueError(
                "A packed FP4 tensor must have stride 1 along its packed dimension "
                f"(dim -1 or dim -2), got {shape=}, {stride=}."
            )
        # A single row can have unit stride in both dimensions.
        is_column_major = stride[-2] == 1 and not (
            stride[-1] == 1 and shape[-2] == 1 and shape[-1] > 1
        )

    real_shape = list(shape)
    real_stride = list(stride)

    # this function will be used for both mm and bmm, so we need to insert batch dimension if the tensor is 2d
    if len(real_shape) == 2:
        real_shape.insert(0, 1)
        real_stride.insert(0, shape[0] * shape[1])

    # each packed uint8 contains 2 fp4 elements
    real_shape[-2 if is_column_major else -1] *= 2
    if is_column_major:
        real_stride[-1] *= 2
        for i in range(len(real_stride) - 2):
            real_stride[i] *= 2
    else:
        for i in range(len(real_stride) - 1):
            real_stride[i] *= 2

    return (tuple(real_shape), tuple(real_stride))


def _expand_block_scale_tensor_shape(block_scale_tensor, batch_size):
    # This function will be shared for both mm and bmm, when 2d block scale tensor is provided, we need unfold the batch dimension. the unfoled dim and stride is returned.
    block_scale_shape = list(block_scale_tensor.shape)
    block_scale_stride = list(block_scale_tensor.stride())

    if len(block_scale_shape) == 2:
        # expand to 3d
        block_scale_shape.insert(0, batch_size)
        block_scale_stride.insert(0, 1)

        # update the stride and shape for the expanded dimension
        is_column_major = block_scale_tensor.stride(-2) == 1
        expand_dim = 2 if is_column_major else 1

        assert block_scale_shape[expand_dim] % batch_size == 0
        block_scale_shape[expand_dim] = block_scale_shape[expand_dim] // batch_size
        block_scale_stride[0] = (
            block_scale_stride[expand_dim] * block_scale_shape[expand_dim]
        )
    elif len(block_scale_shape) == 3:
        pass
    else:
        raise ValueError(
            f"Unsupported block scale tensor shape: {block_scale_shape}, expected 2d or 3d."
        )

    return (tuple(block_scale_shape), tuple(block_scale_stride))


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
def _trtllm_low_latency_gemm_fp8_requirement(a: torch.Tensor, b: torch.Tensor, **_):
    if b.ndim != 3:
        raise ValueError(
            "trtllm_low_latency mm_fp8 requires the weight prepared by "
            "prepare_low_latency_gemm_weights, shape (k // 128, n, 128)"
        )
    return True


def _check_mm_fp8_unprocessed_weight(a: torch.Tensor, b: torch.Tensor) -> None:
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
        or not a.is_contiguous()
        or not b.is_contiguous()
    ):
        raise ValueError(
            "cublas / cudnn / cutlass mm_fp8 require contiguous (m, k) and unprocessed "
            "(n, k) inputs"
        )
    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)
    if a.dtype not in fp8_dtypes or b.dtype not in fp8_dtypes:
        raise ValueError("mm_fp8 requires FP8 operands")


@supported_compute_capability([80, 86, 87, 89, 90, 100, 103, 107, 110, 120, 121])
def _cublas_mm_fp8_requirement(a: torch.Tensor, b: torch.Tensor, **_):
    _check_mm_fp8_unprocessed_weight(a, b)
    return True


@supported_compute_capability([80, 86, 87, 89, 90, 100, 103, 107, 110, 120, 121])
def _cudnn_mm_fp8_requirement(
    a: torch.Tensor, b: torch.Tensor, backend: str = "auto", **_
):
    _check_mm_fp8_unprocessed_weight(a, b)
    return _cudnn_available_or_raise_for_backend(backend)


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 110, 120, 121])
def _cutlass_mm_fp8_requirement(a: torch.Tensor, b: torch.Tensor, **_):
    _check_mm_fp8_unprocessed_weight(a, b)
    if a.dtype == torch.float8_e5m2 or b.dtype == torch.float8_e5m2:
        raise ValueError("e5m2 is not supported for mm_fp8 with cutlass backend")
    return True


def _heuristic_func_mm_fp8(
    suitable_backends: List[str],
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    backend: str = "auto",
):
    # The prepared 3-D weight only fits trtllm_low_latency; the unprocessed (n, k)
    # weight goes to the bmm_fp8 runners.
    if b.ndim == 3:
        return [x for x in ("trtllm_low_latency",) if x in suitable_backends]
    return _heuristic_func_bmm_fp8(
        [x for x in ("cutlass", "cublas", "cudnn") if x in suitable_backends],
        a.unsqueeze(0),
        b.t().unsqueeze(0),
        None,
        None,
        out_dtype,
    )


def _fp8_unit_scale(device: torch.device) -> torch.Tensor:
    # Device-resident 1.0 for the per-tensor FP8 runners' second scale, from
    # _prepare_alpha_for_launch. Callers must not write it, and call it on the
    # stream the runners launch on.
    return _prepare_alpha_for_launch(None, device)


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
def _cutedsl_low_latency_blockscaled_gemm_fp8_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    **_,
):
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
        or not a.is_contiguous()
        or not b.is_contiguous()
    ):
        raise ValueError(
            "cutedsl_low_latency mm_fp8 requires contiguous (M, K) and (N, K) inputs"
        )
    if a.shape[0] > 8 or a.shape[1] % 128:
        raise ValueError(
            "cutedsl_low_latency mm_fp8 requires M <= 8 and K divisible by 128"
        )
    if a.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2) or b.dtype not in (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ):
        raise ValueError("cutedsl_low_latency mm_fp8 requires FP8 operands")
    _check_cute_dsl_availability()
    return True


# The generated sm_107a FP8 decode programs
# (flashinfer/gemm/cake_fp8_e4m3_e5m2_decode_gemm.py): explicit backend="cake" is
# served in mm_fp8 (raises NotImplementedError when it cannot serve the call),
# and backend="auto" runs them on their measured cells before the other backends.
# The checker reads only ``backend``: it admits explicit "cake" and returns False
# under "auto" (it runs on every auto call of every architecture), so "cake" is
# never an auto or autotune candidate.
@supported_compute_capability([107])
def _cake_mm_fp8_requirement(
    a: torch.Tensor, b: torch.Tensor, backend: str = "trtllm_low_latency", **_
):
    return backend == "cake"


@backend_requirement(
    {
        "trtllm_low_latency": _trtllm_low_latency_gemm_fp8_requirement,
        "cutedsl_low_latency": _cutedsl_low_latency_blockscaled_gemm_fp8_requirement,
        "cublas": _cublas_mm_fp8_requirement,
        "cudnn": _cudnn_mm_fp8_requirement,
        "cutlass": _cutlass_mm_fp8_requirement,
        "cake": _cake_mm_fp8_requirement,
    },
    heuristic_func=_heuristic_func_mm_fp8,
)
@flashinfer_api(trace=mm_fp8_trace)
def mm_fp8(
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    backend: Literal[
        "trtllm_low_latency",
        "cutedsl_low_latency",
        "cublas",
        "cudnn",
        "cutlass",
        "cake",
        "auto",
    ] = "trtllm_low_latency",
):
    r"""FP8 matrix multiplication.

    Parameters
    ----------
    a: torch.Tensor
        Input tensor, shape (m, k), fp8 e4m3, or e5m2 with the
        "cutedsl_low_latency" backend.

    b: torch.Tensor
        - When using "trtllm_low_latency" backend,
          Weight tensor, shape (k // block_size, n, block_size), fp8 e4m3
          B needs to be pre-processed using `prepare_low_latency_gemm_weights`.
          block_size is 128 for e4m3.
        - When using "cutedsl_low_latency", "cublas", "cudnn" or "cutlass", an
          unprocessed contiguous weight tensor of shape (n, k), fp8 e4m3 or e5m2
          (e4m3 only for "cutlass").
        - With "auto", either layout: the prepared 3-D weight runs
          "trtllm_low_latency", the unprocessed 2-D weight runs the per-tensor FP8
          GEMMs.

    alpha: Optional[torch.Tensor]
        Scale tensor for the output, float. If None, defaults to 1.0 for no scaling.

    out_dtype: torch.dtype
        Output tensor data type. Default is torch.bfloat16.

    out: Optional[torch.Tensor]
        Output tensor, shape (m, n). If None, a new tensor will be allocated.

    backend: Literal["trtllm_low_latency", "cutedsl_low_latency", "cublas", "cudnn", "cutlass", "cake", "auto"]
        Backend to use for computation. Default is "trtllm_low_latency".
        - "trtllm_low_latency": optimized for small M dimension.
        - "cutedsl_low_latency": requires SM100/SM103, m <= 8, and k divisible by 128.
        - "cublas" / "cudnn" / "cutlass": the per-tensor-scaled FP8 GEMMs of
          :func:`bmm_fp8` (batch 1) on the unprocessed weight.
        - "auto": picks by weight layout. The prepared weight runs
          "trtllm_low_latency". The unprocessed weight runs cuBLAS / CUTLASS / cuDNN,
          autotuned over the three when autotuning is on; untuned it uses the same
          architecture- and shape-dependent preference order as ``bmm_fp8(backend="auto")``.
        - "cake": the generated sm_107a FP8 decode programs
          (``flashinfer.gemm.cake_fp8_e4m3_e5m2_decode_gemm``): ``a`` e4m3 and the
          unprocessed ``b`` e5m2, both contiguous, ``alpha=None`` (no scale),
          ``out_dtype=torch.float16``, a 212-SM sm_107a device and a CUDA 13.5+
          toolkit; ``(n, k)`` of ``(7168, 7168)`` with ``m <= 16`` or
          ``(2048, 7168)`` with ``m <= 64``. A call it cannot serve raises
          ``NotImplementedError``. Unlike the other Cake backends of FlashInfer,
          ``"auto"`` also runs these programs on their measured cells (exact
          ``(m, n, k)``, ``alpha=None``, float16 output, which the other backends
          do not write) when the device's memory runs at its full clock and no
          autotuning context is active. The first call of a program builds it
          with FlashInfer's JIT. ``FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES=1``
          (read at call time) turns the ``"auto"`` route off.

    Returns
    -------
    torch.Tensor
        Output tensor of shape (m, n) with dtype `out_dtype`.

    Examples
    --------
    >>> import torch
    >>> from flashinfer import mm_fp8, prepare_low_latency_gemm_weights
    >>> m = 16
    >>> n = 2560
    >>> k = 32768
    >>> a = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    >>> a_fp8, a_inv_s = to_float8(a, dtype=torch.float8_e4m3fn)
    >>> b = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    >>> b_fp8, b_inv_s = to_float8(b, dtype=torch.float8_e4m3fn)
    >>> prepared_b = prepare_low_latency_gemm_weights(b_fp8)
    >>> alpha = a_inv_s * b_inv_s
    >>> out = mm_fp8(a_fp8, prepared_b, alpha)
    >>> out.shape
    torch.Size([16, 2560])
    """

    # The generated sm_107a decode programs: explicit backend="cake" (raises when
    # it cannot serve the call), and backend="auto" on their measured float16
    # cells only (flashinfer/gemm/cake_fp8_e4m3_e5m2_decode_gemm.py); every other
    # call runs the code below unchanged.
    if backend == "cake" or (
        backend == "auto" and alpha is None and out_dtype == torch.float16
    ):
        routed = _cake_fp8_decode_gemm.dispatch(
            a, b, alpha, out_dtype, out, explicit=backend == "cake"
        )
        if routed is not None:
            return routed

    supported_out_dtypes = (torch.bfloat16,)
    supported_backends = (
        "trtllm_low_latency",
        "cutedsl_low_latency",
        "cublas",
        "cudnn",
        "cutlass",
        "auto",
    )

    runner_names: List[str] = []
    if backend == "auto":
        runner_names = mm_fp8.suitable_auto_backends
        if runner_names == ["trtllm_low_latency"]:
            backend = "trtllm_low_latency"
    elif backend in ("cublas", "cudnn"):
        runner_names = [backend]
    elif backend == "cutlass":
        runner_names = _heuristic_func_mm_fp8(["cutlass"], a, b, alpha, out_dtype)

    if backend == "trtllm_low_latency":
        m = a.shape[0]
        n = b.shape[1]
    elif backend in supported_backends:
        m, n = a.shape[0], b.shape[0]
    else:
        raise ValueError(
            f"Unsupported backend: {backend}. "
            f"Only {supported_backends} are supported for FP8 GEMM operations."
        )

    # allocate the output tensor if not provided
    if out is None:
        if out_dtype not in supported_out_dtypes:
            raise ValueError(
                f"Unsupported output dtype: {out_dtype}. "
                f"Only {supported_out_dtypes} are supported for FP8 GEMM operations."
            )
        out = torch.empty(
            (m, n),
            device=a.device,
            dtype=out_dtype,
        )
    else:
        if out.dtype not in supported_out_dtypes:
            raise ValueError(
                f"Unsupported output dtype: {out.dtype}. "
                f"Only {supported_out_dtypes} are supported for FP8 GEMM operations."
            )
        if out.shape != (m, n):
            raise ValueError(
                f"Output shape mismatch. Expected {(m, n)}, got {out.shape}."
            )
        if out.device != a.device:
            raise ValueError(
                f"Output device mismatch. Expected {a.device}, got {out.device}."
            )
        if out_dtype is not None and out.dtype != out_dtype:
            raise ValueError(
                f"Output dtype mismatch. Expected {out_dtype}, got {out.dtype}."
            )

    sm8x = get_compute_capability(a.device)[0] == 8  # every backend runs fp8_gemm_sm100
    if backend == "trtllm_low_latency" and not sm8x:
        trtllm_low_latency_gemm(a, b, alpha, out)
    elif backend == "cutedsl_low_latency" and not sm8x:
        k = a.shape[1]
        scale_sizes = [((rows + 127) // 128) * (k // 128) * 512 for rows in (n, m)]
        workspace = _get_stream_cache_buf(
            "mm_fp8_low_latency_workspace",
            DEFAULT_WORKSPACE_SIZE + sum(scale_sizes),
            a.device,
        )
        neutral_scales = (
            workspace[: sum(scale_sizes)].fill_(127).view(torch.float8_e8m0fnu)
        )
        b_descale, a_descale = neutral_scales.split(scale_sizes)
        runner = _cutedsl_low_latency_blockscaled_gemm_runner(
            get_compute_capability(a.device)[0] * 10
            + get_compute_capability(a.device)[1],
            True,
        )
        inputs = [
            b,
            a,
            b_descale,
            a_descale,
            out.T,
            # Fixed length keeps the tuner cache key stable.
            workspace[sum(scale_sizes) : sum(scale_sizes) + DEFAULT_WORKSPACE_SIZE],
            (n, m, k, 1),
            alpha,
            None,
        ]
        runner, tactic = AutoTuner.get().choose_one(
            "mm_fp8_cutedsl_low_latency",
            [runner],
            _CUTEDSL_LOW_LATENCY_TUNING_CONFIG,
            inputs,
        )
        runner(inputs=inputs, tactic=tactic)
    elif runner_names or sm8x:
        # bmm_fp8 runners with batch 1; (n, k) row-major is bmm_fp8's column-major B.
        unit_scale = _fp8_unit_scale(a.device)
        workspace_buffer = _get_stream_cache_buf(
            "bmm_fp8_workspace", DEFAULT_WORKSPACE_SIZE, a.device
        )
        fp8_gemm_sm100(
            a.unsqueeze(0),
            b if b.ndim == 3 else b.t().unsqueeze(0),
            alpha if alpha is not None else unit_scale,
            unit_scale,
            out.unsqueeze(0),
            workspace_buffer,
            runner_names or [backend],
        )
    else:
        raise ValueError(
            f"Unsupported backend: {backend}. "
            f"Only {supported_backends} are supported for FP8 GEMM operations."
        )
    return out


def _create_cutlass_mxfp8_gemm_module(module, op_name: str, tuner_name: str):
    """Helper function to create cutlass MXFP8 GEMM module."""

    def cutlass_mxfp8_gemm_runner():
        class CutlassMxfp8GemmRunner(TunableRunner):
            def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
                # inputs: a, b, a_descale, b_descale, out_dtype, out, workspace
                return (inputs[5].dtype,)

            def get_valid_tactics(
                self,
                inputs: List[torch.Tensor],
                profile: OptimizationProfile,
            ) -> List[int]:
                return list(range(module.mxfp8_gemm_tactic_num()))

            def forward(
                self,
                inputs: List[torch.Tensor],
                tactic: int = -1,
                do_preparation: bool = False,
                **kwargs,
            ):
                (
                    a,
                    b,
                    a_descale,
                    b_descale,
                    _,
                    out,
                    workspace_buffer,
                ) = inputs

                # CUTLASS expects b_descale in (N, K/32).
                # 2D input is (K/32, N) and must be transposed; 1D swizzled is pass-through.
                if b_descale.ndim == 2:
                    # Input is (K/32, N), transpose to (N, K/32) for CUTLASS
                    b_descale_processed = b_descale.T
                    if not b_descale_processed.is_contiguous():
                        b_descale_processed = b_descale_processed.contiguous()
                else:
                    # 1D swizzled format - pass as-is, just ensure contiguous
                    b_descale_processed = b_descale
                    if not b_descale_processed.is_contiguous():
                        b_descale_processed = b_descale_processed.contiguous()

                module.mxfp8_gemm(
                    a,
                    b.T,
                    a_descale,
                    b_descale_processed,
                    out,
                    workspace_buffer,
                    tactic,
                )
                return out

        return CutlassMxfp8GemmRunner()

    return SimpleNamespace(
        cutlass_mxfp8_gemm_runner=functools.lru_cache(maxsize=64)(
            cutlass_mxfp8_gemm_runner
        ),
    )


@functools.cache
def get_gemm_sm100_module_cutlass_mxfp8():
    """Get the SM100/103/110 MXFP8 GEMM module."""
    module = gen_gemm_sm100_module_cutlass_mxfp8().build_and_load()
    return _create_cutlass_mxfp8_gemm_module(
        module, "flashinfer::cutlass_mxfp8_gemm", "cutlass_mxfp8_gemm"
    )


@functools.cache
def _load_gemm_sm120_mxfp8_module():
    """Load the raw TVM-FFI SM120 MXFP8 module (cached)."""
    return gen_gemm_sm120_module_cutlass_mxfp8().build_and_load()


@functools.cache
def get_gemm_sm120_module_cutlass_mxfp8():
    """Get the SM120/121 MXFP8 GEMM module."""
    return _create_cutlass_mxfp8_gemm_module(
        _load_gemm_sm120_mxfp8_module(),
        "flashinfer::cutlass_mxfp8_gemm",
        "cutlass_mxfp8_gemm",
    )


def get_cutlass_mxfp8_gemm_module(
    sm_major: int,
):
    if sm_major in [10, 11]:
        return get_gemm_sm100_module_cutlass_mxfp8()
    elif sm_major in [12]:
        return get_gemm_sm120_module_cutlass_mxfp8()
    else:
        raise ValueError(f"Unsupported SM major version: {sm_major}")


def _check_mm_mxfp8_tensor_devices(a, b, a_descale, b_descale, out):
    device = a.device
    if device.type != "cuda":
        raise ValueError(f"a must be a CUDA tensor, got {device}.")
    for name, tensor in (
        ("b", b),
        ("a_descale", a_descale),
        ("b_descale", b_descale),
    ):
        if tensor.device != device:
            raise ValueError(
                f"{name} must be on the same CUDA device as a ({device}), got {tensor.device}."
            )
    if out is not None and out.device != device:
        raise ValueError(
            f"Output device mismatch. Expected {device}, got {out.device}."
        )


def _check_mm_mxfp8_problem_size(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    use_8x4_sf_layout: bool = True,
    backend: Literal["cutlass", "cute-dsl", "trtllm", "auto"] = "auto",  # unused
    batch_invariant: bool = False,
) -> bool:
    _check_mm_mxfp8_tensor_devices(a, b, a_descale, b_descale, out)
    ## pre-check the input tensors and block scale tensors
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"mm_mxfp8 accepts 2d tensors, got {a.shape=} and {b.shape=}")

    # b is passed transposed (shape [k, n]), so verify K matches.
    if a.shape[1] != b.shape[0]:
        raise ValueError(
            f"K dimension mismatch in mm_mxfp8. got {a.shape[1]=}, {b.shape[0]=}"
        )

    # The output may contain NaN/Inf if the dimensions are too small
    min_n = 128
    min_k = 128
    if b.shape[1] < min_n or a.shape[1] < min_k:
        raise ValueError(
            f"MXFP8 requires n >= {min_n} and k >= {min_k} for CUTLASS MXFP8. "
            f"got m={a.shape[0]}, n={b.shape[1]}, k={a.shape[1]}."
        )

    # Input dtype as returned by mxfp8_quantize_sm100
    if a.dtype != torch.float8_e4m3fn:
        raise ValueError(f"a must be a float8_e4m3fn tensor, got {a.dtype=}")

    if b.dtype != torch.float8_e4m3fn:
        raise ValueError(f"b must be a float8_e4m3fn tensor, got {b.dtype=}")

    # Scale dtype as returned by mxfp8_quantize_sm100
    if a_descale.dtype != torch.uint8:
        raise ValueError(f"a_descale must be a uint8 tensor, got {a_descale.dtype=}")

    if b_descale.dtype != torch.uint8:
        raise ValueError(f"b_descale must be a uint8 tensor, got {b_descale.dtype=}")

    # MXFP8 block size
    sf_vec_size = 32
    if a_descale.ndim == 2:
        sf_layout = SfLayout.layout_linear
    else:
        sf_layout = SfLayout.layout_8x4 if use_8x4_sf_layout else SfLayout.layout_128x4

    if a_descale.ndim == 1:
        expected_len = _mxfp8_swizzled_scale_len(a.shape[0], a.shape[1], sf_layout)
        if a_descale.shape[0] != expected_len:
            raise ValueError(
                "a_descale shape mismatch for swizzled layout. "
                f"Expected {(expected_len,)}, got {a_descale.shape}."
            )
    elif a_descale.ndim == 2:
        if a.shape[1] % sf_vec_size != 0:
            raise ValueError(
                "a_descale shape mismatch for non-swizzled layout. "
                f"a.shape[1] must be divisible by {sf_vec_size}, got {a.shape[1]}."
            )
        expected_shape = (a.shape[0], a.shape[1] // sf_vec_size)
        if a_descale.shape != expected_shape:
            raise ValueError(
                "a_descale shape mismatch for non-swizzled layout. "
                f"Expected {expected_shape}, got {a_descale.shape}."
            )
    else:
        raise ValueError(
            f"a_descale must be 1D (swizzled) or 2D (non-swizzled), got {a_descale.shape}."
        )

    if b_descale.ndim == 1:
        # the 8x4 layout is A's only on SM8x, where B's scales stay 128x4; with A in
        # 128x4 the answer is the same on every arch, so the device is not queried
        b_layout = sf_layout
        if (
            sf_layout != SfLayout.layout_128x4
            and get_compute_capability(a.device)[0] == 8
        ):
            b_layout = SfLayout.layout_128x4
        expected_len = _mxfp8_swizzled_scale_len(b.shape[1], b.shape[0], b_layout)
        if b_descale.shape[0] != expected_len:
            raise ValueError(
                "b_descale shape mismatch for swizzled layout. "
                f"Expected {(expected_len,)}, got {b_descale.shape}."
            )
    elif b_descale.ndim == 2:
        if b.shape[0] % sf_vec_size != 0:
            raise ValueError(
                "b_descale shape mismatch for non-swizzled layout. "
                f"b.shape[0] must be divisible by {sf_vec_size}, got {b.shape[0]}."
            )
        expected_shape = (b.shape[0] // sf_vec_size, b.shape[1])
        if b_descale.shape != expected_shape:
            raise ValueError(
                "b_descale shape mismatch for non-swizzled layout. "
                f"Expected {expected_shape}, got {b_descale.shape}."
            )
    else:
        raise ValueError(
            f"b_descale must be 1D (swizzled) or 2D (non-swizzled), got {b_descale.shape}."
        )

    if out is not None:
        expected_shape = (a.shape[0], b.shape[1])
        if out.shape != expected_shape:
            raise ValueError(
                f"Output shape mismatch. Expected {expected_shape}, got {out.shape}."
            )
        if out.dtype != out_dtype:
            raise ValueError(
                f"Output dtype mismatch. Expected {out_dtype}, got {out.dtype}."
            )

    _validate_mxfp8_output_dtype(out_dtype)
    return True


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 110, 120, 121])
def _cutlass_gemm_mxfp8_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    use_8x4_sf_layout: bool = True,
    backend: Literal["cutlass", "cute-dsl", "trtllm", "auto"] = "auto",
    batch_invariant: bool = False,
):
    # CUTLASS reads scales as 1D 128x4-swizzled atoms only; all other layouts raise ValueError.
    if is_sm12x_supported(a.device):
        # SM120/121 CUTLASS MXFP8 only supports 1D swizzled scales (SfLayout.layout_128x4).
        if use_8x4_sf_layout:
            return False
        if a_descale.ndim != 1 or b_descale.ndim != 1:
            return False
        # K and N must be multiples of 32.
        if a.shape[1] % 32 != 0 or b.shape[1] % 32 != 0:
            return False
        _check_sm12x_blockscaled_alignment("cutlass", a, b, a_descale, b_descale, out)
    elif use_8x4_sf_layout or a_descale.ndim != 1 or b_descale.ndim != 1:
        raise ValueError(
            "cutlass mm_mxfp8 requires 1D 128x4-swizzled block scales; the "
            "provided scale layout (8x4 or 2D linear) is not supported. "
            "Use mxfp8_quantize(..., is_sf_swizzled_layout=True)."
        )
    return True


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
def _trtllm_gemm_mxfp8_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    use_8x4_sf_layout: bool = True,
    backend: Literal["trtllm", "auto"] = "auto",
    batch_invariant: bool = False,
):
    if out_dtype != torch.bfloat16:
        return False
    if a.ndim != 2 or b.ndim != 2:  # currently don't support BlockMajorK layout
        return False
    # trtllm-gen cubins read both scales as swizzled 1D, never linear.
    if a_descale.ndim != 1 or b_descale.ndim != 1:
        raise ValueError(
            "trtllm mm_mxfp8 requires a_descale and b_descale to be 1D swizzled "
            "buffers; 2D linear scales are not supported. "
            "Use mxfp8_quantize(..., is_sf_swizzled_layout=True)."
        )
    k, n = b.shape
    if k % 256 != 0:
        return False
    return True


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
def _cute_dsl_gemm_mxfp8_requirement(
    a: torch.Tensor,  # unused
    b: torch.Tensor,  # unused
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: Optional[torch.Tensor] = None,  # unused
    out_dtype: torch.dtype = torch.bfloat16,  # unused
    use_8x4_sf_layout: bool = True,  # unused
    backend: Literal["cutlass", "cute-dsl", "auto"] = "auto",  # unused
    batch_invariant: bool = False,
):
    # CuTe DSL MXFP8 path currently expects swizzled 1D block scales
    # in F8_128x4 layout for both A and B.
    if a_descale.ndim != 1 or b_descale.ndim != 1:
        raise ValueError(
            "cute_dsl mm_mxfp8 requires swizzled 1D scale tensors for a_descale and b_descale."
        )
    _check_cute_dsl_availability()
    if get_compute_capability(a.device)[0] != 8:  # SM8x generates no CuTe-DSL code
        _check_cute_dsl_arch(a.device)
    return True


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
def _cutedsl_low_latency_gemm_mxfp8_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: Optional[torch.Tensor] = None,  # unused
    out_dtype: torch.dtype = torch.bfloat16,  # unused
    use_8x4_sf_layout: bool = False,
    backend: Literal["cutedsl_low_latency", "auto"] = "auto",
    batch_invariant: bool = False,
):
    if use_8x4_sf_layout or a_descale.ndim != 1 or b_descale.ndim != 1:
        if backend != "cutedsl_low_latency":
            return False
        raise ValueError("cutedsl_low_latency mm_mxfp8 requires 1D 128x4 scale tensors")
    if not a.is_contiguous() or b.stride() != (1, b.shape[0]):
        if backend != "cutedsl_low_latency":
            return False
        raise ValueError(
            "cutedsl_low_latency mm_mxfp8 requires a contiguous (M, K) "
            "tensor and a column-major (K, N) tensor"
        )
    if a.shape[0] > 8 or a.shape[1] % 128 != 0:
        if backend != "cutedsl_low_latency":
            return False
        raise ValueError(
            "cutedsl_low_latency mm_mxfp8 requires M <= 8 and K divisible by 128"
        )
    if not _check_cutedsl_low_latency_scale_alignment(
        "cutedsl_low_latency mm_mxfp8",
        a_descale,
        b_descale,
        return_false=(backend != "cutedsl_low_latency"),
    ):
        return False
    return True


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 110, 120, 121])
def _cudnn_mm_mxfp8_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    use_8x4_sf_layout: bool = True,
    backend: Literal["cudnn", "auto"] = "cudnn",
    batch_invariant: bool = False,
):
    # The cuDNN MXFP8 GEMM graph consumes block scales reordered in the
    # F8_128x4 swizzled layout, so it requires 1D swizzled (128x4) scales and
    # does not support 8x4 swizzled or 2D linear scales.
    if use_8x4_sf_layout:
        return False
    if a_descale.ndim != 1 or b_descale.ndim != 1:
        return False
    if _match_sm_version(a.device, ["120", "121"]):
        _check_sm12x_blockscaled_alignment("cudnn", a, b, a_descale, b_descale, out)
    return _cudnn_available_or_raise_for_backend(backend)


# Shared helpers for CuTe DSL block-scaled GEMM runners (mxfp8 & mxfp4/nvfp4)
_SM100_DEFAULT_MMA_TILER_MN = (128, 128)
_SM100_DEFAULT_CLUSTER_SHAPE_MN = (1, 1)

# Max distinct configs the autotuner profiles mm_fp4(backend='cute-dsl')
_MM_FP4_CUTE_DSL_MAX_TUNING_CONFIGS = 32


def _get_approximate_cta_nums(m, n, tile_mn, cluster_shape_mn):
    tile_m, tile_n = tile_mn
    cluster_m, cluster_n = cluster_shape_mn
    ctas_m = ((m + tile_m - 1) // tile_m + cluster_m - 1) // cluster_m * cluster_m
    ctas_n = ((n + tile_n - 1) // tile_n + cluster_n - 1) // cluster_n * cluster_n
    return ctas_m * ctas_n


def _get_sm100_block_scaled_tactics(
    m,
    n,
    real_k,
    ab_dtype,
    sf_dtype,
    sf_vec_size,
    c_cutlass_dtype,
    device,
):
    """Enumerate valid SM100 block-scaled GEMM tactics for autotuning.

    Returns list of (mma_tiler_mn, cluster_shape_mn, swap_ab, use_prefetch)
    tuples.  Shared by both the mxfp8 and fp4 cute-dsl runners.
    """
    from .kernels.dense_blockscaled_gemm_sm100 import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )

    batch_size = 1
    n_aligned = n % 8 == 0

    valid_tactics = []
    for mma_tiler_mn in _SM100_MMA_TILER_MN_CANDIDATES:
        for cluster_shape_mn in _CLUSTER_SHAPE_MN_CANDIDATES:
            for swap_ab in (False, True):
                if not n_aligned:
                    continue

                if swap_ab:
                    c_major = "m"
                    kernel_m, kernel_n = n, m
                else:
                    c_major = "n"
                    kernel_m, kernel_n = m, n

                if not Sm100BlockScaledPersistentDenseGemmKernel.can_implement(
                    ab_dtype,
                    sf_dtype,
                    sf_vec_size,
                    c_cutlass_dtype,
                    mma_tiler_mn,
                    cluster_shape_mn,
                    kernel_m,
                    kernel_n,
                    real_k,
                    batch_size,
                    "k",
                    "k",
                    c_major,
                ):
                    continue

                for use_prefetch in (False, True):
                    if use_prefetch:
                        cta_nums = _get_approximate_cta_nums(
                            kernel_m, kernel_n, mma_tiler_mn, cluster_shape_mn
                        )
                        sm_count = torch.cuda.get_device_properties(
                            device
                        ).multi_processor_count
                        cta_wave_ratio = cta_nums / sm_count
                        if not (0.5 < cta_wave_ratio < 1.0 or real_k >= 8192):
                            continue

                    valid_tactics.append(
                        (mma_tiler_mn, cluster_shape_mn, swap_ab, use_prefetch)
                    )
    return valid_tactics


# Compute capabilities on which mm_fp4 serves a per-token alpha. Only the
# SM100 CuTe-DSL kernel has the per-row alpha epilogue, and SM103 runs that
# same kernel. The SM103 3xFP4 and SM107 kernels have no such epilogue, and the
# SM100 kernel has not been validated with it on SM107, so SM107 is not
# claimed. _cute_dsl_gemm_fp4_requirement is the single place that enforces
# this; the other FP4 backends never see a per-token alpha because
# _heuristic_func_mm_fp4 drops them and _check_mm_fp4_problem_size rejects them
# when requested explicitly.
# SM8x runs every backend on its dense GEMM, which has the per-row alpha.
_CUTE_DSL_PER_TOKEN_ALPHA_CCS = (80, 86, 87, 89, 100, 103)


def _is_per_token_alpha(alpha_tensor) -> bool:
    """True when ``alpha_tensor`` holds one dequant scale per output row."""
    return alpha_tensor is not None and alpha_tensor.numel() > 1


_CUTE_DSL_MM_MXFP8_KERNEL_CACHE: dict[tuple, tuple] = {}


def _check_cute_dsl_arch(device: torch.device) -> None:
    """Reject the CuTe-DSL backend when the installed DSL cannot emit for ``device``.

    Availability, not capability: the kernels exist for sm_107, so the static
    ``@supported_compute_capability`` list rightly still contains it. What
    varies is whether the installed DSL can generate code for that arch. Same
    axis as ``CUDNN_AVAILABLE`` / ``_is_cudnn_override_shape_available``.

    Delegates to :func:`require_cute_dsl_arch`, which owns the predicate and the
    message (including the exact ``CUTE_DSL_ARCH`` value to export). Only the
    exception type is adapted: ``suitable_auto_backends`` treats ``ValueError``
    as "backend not suitable" and keeps searching, whereas the
    ``NotImplementedError`` it raises would propagate and fail the call.
    """
    try:
        from flashinfer.cute_dsl.utils import require_cute_dsl_arch
    except Exception:
        # Probe unavailable; never deselect an otherwise working backend.
        return
    try:
        require_cute_dsl_arch(device)
    except NotImplementedError as err:
        raise ValueError(str(err)) from err


def _check_cute_dsl_availability():
    try:
        from flashinfer.cute_dsl.availability import is_cute_dsl_available
    except ImportError as err:
        raise ValueError("CuTe DSL is not available.") from err

    if not is_cute_dsl_available():
        raise ValueError("CuTe DSL is not available.")


def _sm107_low_m_split_k(
    m: int, n: int, real_k: int, ab_dtype, split_k_kernel_cls, sm_count: int
) -> int:
    """Most split-K slices that fill <= 3/4 of the SMs with >= 8 K blocks per slice.

    A split that nearly fills the GPU (e.g. 4-way at N=6144) is slower than a 2-way one.
    """
    tile_k = (
        split_k_kernel_cls.MMA_INST_BITS_K * split_k_kernel_cls.MMA_INST_TILE_K
    ) // ab_dtype.width
    n_tiles = (n + 127) // 128
    for slices in sorted(split_k_kernel_cls.SUPPORTED_SPLIT_K_SLICES, reverse=True):
        if (
            split_k_kernel_cls.is_valid_tactic(m, real_k, ab_dtype, slices)
            and real_k // (tile_k * slices) >= 8
            and n_tiles * slices <= (3 * sm_count) // 4
        ):
            return slices
    return 1


def _split_k_fits_sm_budget(m: int, n: int, mma_tiler_mn, split_k_slices: int) -> bool:
    """Whether an MXFP8 split-K launch stays within :func:`flashinfer.sm_budget`.

    The split-K kernel is not persistent: it launches one cluster of
    ``split_k_slices`` blocks per output tile, so its grid cannot be capped.
    It runs swapped (kernel M = n, kernel N = m) with one-CTA MMA tiles.
    """
    budget = get_sm_budget()
    if budget is None or split_k_slices == 1:
        return True
    tiles = -(-n // mma_tiler_mn[0]) * -(-m // mma_tiler_mn[1])
    return tiles * split_k_slices <= budget


# Default per-bucket candidate count of the mm_mxfp8 cute-dsl autotune shortlist
# (see _rank_mm_mxfp8_autotune_tactics), and of the SM107 kernel's
# (see _rank_sm107_mxfp8_autotune_tactics).
_MM_MXFP8_CUTE_DSL_DEFAULT_MAX_TACTICS = 12
_MM_MXFP8_SM107_DEFAULT_MAX_TACTICS = 16


def _mm_mxfp8_cute_dsl_max_tactics(
    default: int = _MM_MXFP8_CUTE_DSL_DEFAULT_MAX_TACTICS,
) -> int:
    """``FLASHINFER_MM_MXFP8_CUTE_DSL_MAX_TACTICS``; 0 is full search."""
    budget = int(
        os.environ.get("FLASHINFER_MM_MXFP8_CUTE_DSL_MAX_TACTICS", str(default))
    )
    if budget < 0:
        raise ValueError("MXFP8 tactic budget must be nonnegative")
    return budget


@functools.lru_cache(maxsize=64)
def _cute_dsl_gemm_mxfp8_runner(
    sm_major: int,
    sm_minor: int,
    enable_pdl: bool,
    out_dtype: torch.dtype,
    warp_splitk_supports: Optional[Callable[[List[torch.Tensor]], bool]] = None,
    low_m_only: bool = False,
):
    """``low_m_only``: only the M <= 32 narrow-tile / split-K tactics (SM107)."""
    import cutlass

    from .kernels.dense_blockscaled_gemm_sm100 import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )
    from .kernels.dense_blockscaled_gemm_sm100_splitk import (
        Sm100BlockScaledSplitKGemmKernel,
    )

    split_k_kernel_cls = Sm100BlockScaledSplitKGemmKernel

    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"cute_dsl mm_mxfp8 does not support output dtype {out_dtype}. "
            "Supported: torch.bfloat16, torch.float16."
        )

    from ..cute_dsl.utils import torch_to_cutlass_dtype

    c_cutlass_dtype = torch_to_cutlass_dtype(out_dtype)
    _ = sm_major, sm_minor

    class CuteDSLMxfp8GemmRunner(TunableRunner):
        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            _, _, _, _, _, out, _ = inputs
            extras: tuple = (str(out.dtype), enable_pdl)
            if low_m_only:
                extras = (*extras, "low_m_only")
            return (*extras, *sm_budget_cache_key())

        def get_tactic_cache_key(self, inputs: List[torch.Tensor]) -> tuple:
            # The tactic budget trims get_valid_tactics() but is not part of the
            # runner's identity. Without this, a winner tuned under a budget is
            # reused after the budget changes, e.g. when returning to the full
            # search. The default 0 is reported too: a lone runner returning None
            # opts out of coverage checks, so its budgeted winner would be reused.
            budget = _mm_mxfp8_cute_dsl_max_tactics()
            if budget == 0:
                return ("max_tactics", 0)
            return ("max_tactics", budget, "rank", _MM_MXFP8_RANK_POLICY)

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> list:
            (a, b, a_descale, b_descale, _, out, _) = inputs
            m = a.shape[0]
            n = b.shape[1]
            real_k = a.shape[1]
            if low_m_only and not split_k_kernel_cls.supports_m(m):
                return []  # wide tiles are the SM107 kernel's job
            warp_serves = warp_splitk_supports is not None and warp_splitk_supports(
                inputs
            )
            if warp_serves and m <= 8:
                # Keep the default tactic as the fallback if every warp split-K
                # tactic fails to profile.
                return [
                    (split_k_kernel_cls.mma_tiler_mn_for_m(m), (1, 1), True, False, 1)
                ]
            ab_dtype = cutlass.Float8E4M3FN
            base_tactics = _get_sm100_block_scaled_tactics(
                m=m,
                n=n,
                real_k=real_k,
                ab_dtype=ab_dtype,
                sf_dtype=cutlass.Float8E8M0FNU,
                sf_vec_size=32,
                c_cutlass_dtype=c_cutlass_dtype,
                device=a.device,
            )
            valid_tactics = [(*tactic, 1) for tactic in base_tactics]
            if low_m_only:
                valid_tactics = [
                    t
                    for t in valid_tactics
                    if t[2] and split_k_kernel_cls.supports_mma_tiler_for_m(t[0], m)
                ]
            if not out.is_contiguous():
                return self._rank_tactics(valid_tactics, a, n, real_k)

            for split_k_slices in split_k_kernel_cls.SUPPORTED_SPLIT_K_SLICES:
                if warp_serves and real_k < 4096:
                    continue
                if split_k_kernel_cls.is_valid_tactic(
                    m,
                    real_k,
                    ab_dtype,
                    split_k_slices,
                ) and _split_k_fits_sm_budget(
                    m, n, split_k_kernel_cls.mma_tiler_mn_for_m(m), split_k_slices
                ):
                    valid_tactics.append(
                        (
                            split_k_kernel_cls.mma_tiler_mn_for_m(m),
                            (1, 1),
                            True,
                            False,
                            split_k_slices,
                        )
                    )
            return self._rank_tactics(valid_tactics, a, n, real_k)

        def _rank_tactics(self, tactics, a, n, real_k):
            budget = _mm_mxfp8_cute_dsl_max_tactics()
            if budget == 0:
                return tactics
            return _rank_mm_mxfp8_autotune_tactics(
                tactics, a.shape[0], n, real_k, get_device_sm_count(a.device), budget
            )

        def precompile_tactics(self, inputs, tactics, profile, **kwargs) -> bool:
            a, b = inputs[:2]
            try:
                precompile_mm_mxfp8_tactics(
                    [tactic for tactic in tactics if tactic != -1],
                    a.shape[0],
                    b.shape[1],
                    a.shape[1],
                    enable_pdl,
                    out_dtype,
                    _CUTE_DSL_MM_MXFP8_KERNEL_CACHE,
                    a.device,
                )
            except Exception as exc:
                logger.warning(
                    "MXFP8 precompilation failed; compiling on demand: %s", exc
                )
            return True

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=None,
            do_preparation: bool = False,
            **kwargs,
        ):
            (a, b, a_descale, b_descale, _, out, _) = inputs
            m = a.shape[0]
            real_k = a.shape[1]
            n = b.shape[1]

            if do_preparation:
                return out

            sf_vec_size = 32
            sf_dtype = cutlass.Float8E8M0FNU
            batch_size = 1

            if split_k_kernel_cls.supports_m(m) and out.is_contiguous():
                # Untuned low-M execution uses the corresponding base tactic.
                fallback_split = (
                    _sm107_low_m_split_k(
                        m,
                        n,
                        real_k,
                        cutlass.Float8E4M3FN,
                        split_k_kernel_cls,
                        get_device_sm_count(a.device),
                    )
                    if low_m_only
                    else 1
                )
                if not _split_k_fits_sm_budget(
                    m, n, split_k_kernel_cls.mma_tiler_mn_for_m(m), fallback_split
                ):
                    fallback_split = 1
                fallback_tactic = (
                    split_k_kernel_cls.mma_tiler_mn_for_m(m),
                    (1, 1),
                    True,
                    False,
                    fallback_split,
                )
            else:
                fallback_tactic = (
                    _SM100_DEFAULT_MMA_TILER_MN,
                    _SM100_DEFAULT_CLUSTER_SHAPE_MN,
                    False,
                    False,
                    1,
                )

            if tactic is None or tactic == -1:
                tactic = fallback_tactic

            (
                mma_tiler_mn,
                cluster_shape_mn,
                swap_ab,
                use_prefetch,
                split_k_slices,
            ) = tactic
            if split_k_slices < 1:
                raise ValueError(f"Invalid MXFP8 split-K tactic: {tactic}")
            is_split_k = split_k_slices > 1

            if is_split_k:
                structurally_invalid = (
                    cluster_shape_mn != (1, 1) or not swap_ab or use_prefetch
                )
                if structurally_invalid:
                    raise ValueError(f"Invalid MXFP8 split-K tactic: {tactic}")

                shape_valid = (
                    out.is_contiguous()
                    and split_k_kernel_cls.is_valid_tactic(
                        m,
                        real_k,
                        cutlass.Float8E4M3FN,
                        split_k_slices,
                    )
                    and mma_tiler_mn == split_k_kernel_cls.mma_tiler_mn_for_m(m)
                    # A tactic chosen explicitly can still exceed the budget.
                    and _split_k_fits_sm_budget(m, n, mma_tiler_mn, split_k_slices)
                )
                if not shape_valid:
                    # Autotune cache entries are bucketed by M. A tactic selected
                    # for a low-M bucket can therefore be reused by a runtime shape
                    # that the split-K kernel cannot implement. Keep the runner's
                    # fallback contract instead of turning a stale optimization
                    # into a serving failure.
                    tactic = fallback_tactic
                    (
                        mma_tiler_mn,
                        cluster_shape_mn,
                        swap_ab,
                        use_prefetch,
                        split_k_slices,
                    ) = tactic
                    is_split_k = False

            # Re-check whatever is about to launch against the narrow-tile
            # envelope (Sm100BlockScaledPersistentDenseGemmKernel.narrow_tile_ok):
            # a swap-AB tactic tuned for a low-M bucket and replayed at a larger
            # runtime M (floor mapping, clamp above the top bucket, stale cache)
            # faults with cudaErrorMisalignedAddress. fallback_tactic always
            # passes: its narrow tile covers M <= 32, otherwise it is 128x128.
            if not Sm100BlockScaledPersistentDenseGemmKernel.narrow_tile_ok(
                mma_tiler_mn[1], m if swap_ab else n
            ):
                tactic = fallback_tactic
                (
                    mma_tiler_mn,
                    cluster_shape_mn,
                    swap_ab,
                    use_prefetch,
                    split_k_slices,
                ) = tactic
                is_split_k = False

            if swap_ab:
                kernel_m, kernel_n = n, m
                # Swap A/B: kernel expects both mA and mB with shape (*, K).
                # b is (k, n) col-major → b.T is (n, k) row-major.
                # a is already (m, k) row-major — no transpose needed.
                kernel_a, kernel_b = b.T, a
                kernel_a_sf, kernel_b_sf = b_descale, a_descale
            else:
                kernel_m, kernel_n = m, n
                kernel_a, kernel_b = a, b.T
                kernel_a_sf, kernel_b_sf = a_descale, b_descale

            sf_m = (kernel_m + 127) // 128
            sf_n = (kernel_n + 127) // 128
            sf_k = (real_k // sf_vec_size + 3) // 4

            from ..cute_dsl.utils import get_max_active_clusters

            use_clc_scheduler = _mm_mxfp8_use_clc_scheduler(
                mma_tiler_mn,
                cluster_shape_mn,
                kernel_m,
                kernel_n,
                split_k_slices if is_split_k else 1,
                get_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1]),
            )
            cache_key = _mm_mxfp8_cache_key(
                sf_vec_size,
                mma_tiler_mn,
                cluster_shape_mn,
                swap_ab,
                use_prefetch,
                enable_pdl,
                out_dtype,
                split_k_slices,
                use_clc_scheduler,
            )

            make_kernel: Callable[[], object]
            kernel_cache = _CUTE_DSL_MM_MXFP8_KERNEL_CACHE
            if is_split_k:
                make_kernel = lambda: split_k_kernel_cls(
                    sf_vec_size,
                    mma_tiler_mn,
                    split_k_slices,
                    enable_pdl,
                )
            else:
                make_kernel = lambda: Sm100BlockScaledPersistentDenseGemmKernel(
                    sf_vec_size,
                    mma_tiler_mn,
                    cluster_shape_mn,
                    use_prefetch,
                    enable_pdl,
                    use_clc_scheduler=use_clc_scheduler,
                )

            compiled_gemm, max_active_clusters = _compile_block_scaled_gemm(
                kernel_cache,
                cache_key,
                make_kernel,
                ab_cutlass_dtype=cutlass.Float8E4M3FN,
                sf_dtype=sf_dtype,
                c_cutlass_dtype=c_cutlass_dtype,
                ab_assumed_align=16,
                cluster_shape_mn=cluster_shape_mn,
                swap_ab=swap_ab,
                sf_m=sf_m,
                sf_n=sf_n,
                sf_k=sf_k,
                batch_size=batch_size,
                cluster_shape_k=split_k_slices,
                cache_module_name="mm_mxfp8",
                device_index=get_device_index(a.device),
                disk_kernel_name_fn=_mxfp8_blockscaled_kernel_disk_name,
                cache_key_files_fn=_blockscaled_mxfp8_gemm_cache_key_files,
                dynamic_max_active_clusters=True,
            )

            alpha_for_launch = _prepare_alpha_for_launch(None, a.device)

            launch_out = (
                out.as_strided(out.shape, (1, out.shape[0])) if swap_ab else out
            )

            compiled_gemm(
                kernel_a,
                kernel_b,
                launch_out,
                sf_m,
                sf_n,
                sf_k,
                kernel_a_sf.data_ptr(),
                kernel_b_sf.data_ptr(),
                alpha_for_launch,
                max_active_clusters,
            )
            return out

    return CuteDSLMxfp8GemmRunner()


@functools.cache
def _sm107_mxfp8_cute_dsl_kernel():
    """The SM107 CuTe-DSL block-scaled GEMM kernel class, or None if the installed
    CuTe DSL lacks the Rubin API it is built on (CuTe DSL >= 4.8)."""
    from ..cute_dsl.availability import is_rubin_cute_dsl_available

    if not is_rubin_cute_dsl_available():
        return None
    from .kernels.dense_blockscaled_gemm_sm107 import (
        Sm107BlockScaledPersistentDenseGemmKernel,
    )

    return Sm107BlockScaledPersistentDenseGemmKernel


def _use_sm107_mxfp8_cute_dsl(
    major: int, minor: int, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> bool:
    """Whether mm_mxfp8(backend="cute-dsl") runs the SM107 kernel.

    On SM107 the SM100 kernels only serve what the SM107 kernel cannot run: a
    non-contiguous out, or an N or K that breaks its 16-byte alignment.
    """
    return (
        (major, minor) == (10, 7)
        and out.is_contiguous()
        and b.shape[1] % 8 == 0
        and a.shape[1] % 16 == 0
        and _sm107_mxfp8_cute_dsl_kernel() is not None
    )


_CUTE_DSL_MM_MXFP8_SM107_KERNEL_CACHE: dict[tuple, tuple] = {}


def _cute_dsl_gemm_mxfp8_sm107_runner(out_dtype: torch.dtype):
    """CuTe-DSL mm_mxfp8 runner for Sm107BlockScaledPersistentDenseGemmKernel.

    Tactics are (mma_tiler_mn, cluster_shape_mn, swap_ab, mma_inst_shape_m). The
    kernel has no PDL support, so unlike the SM100 runner it takes no enable_pdl.
    """
    import cutlass

    from ..cute_dsl.utils import torch_to_cutlass_dtype

    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"cute_dsl mm_mxfp8 does not support output dtype {out_dtype}. "
            "Supported: torch.bfloat16, torch.float16."
        )
    c_cutlass_dtype = torch_to_cutlass_dtype(out_dtype)
    Sm107Kernel = _sm107_mxfp8_cute_dsl_kernel()

    class CuteDSLMxfp8Sm107GemmRunner(TunableRunner):
        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            _, _, _, _, _, out, _ = inputs
            return (str(out.dtype), *sm_budget_cache_key())

        def get_tactic_cache_key(self, inputs: List[torch.Tensor]) -> tuple:
            # Same reason as the SM100 runner: a budgeted winner must retune when
            # the budget or the shortlist policy changes.
            budget = _mm_mxfp8_cute_dsl_max_tactics(_MM_MXFP8_SM107_DEFAULT_MAX_TACTICS)
            if budget == 0:
                return ("max_tactics", 0)
            return ("max_tactics", budget, "rank", _SM107_MXFP8_RANK_POLICY)

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> list:
            a, b, _, _, _, _, _ = inputs
            m, n, real_k = a.shape[0], b.shape[1], a.shape[1]
            tactics = _get_sm107_mxfp8_tactics(m, n, real_k, c_cutlass_dtype)
            budget = _mm_mxfp8_cute_dsl_max_tactics(_MM_MXFP8_SM107_DEFAULT_MAX_TACTICS)
            return _rank_sm107_mxfp8_autotune_tactics(
                tactics, m, n, real_k, get_device_sm_count(a.device), budget
            )

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=None,
            do_preparation: bool = False,
            **kwargs,
        ):
            (a, b, a_descale, b_descale, _, out, _) = inputs
            m = a.shape[0]
            real_k = a.shape[1]
            n = b.shape[1]

            if tactic is None or tactic == -1:
                tactic = _select_sm107_mm_mxfp8_cute_dsl_tactic(
                    m, n, real_k, get_device_sm_count(a.device)
                )
                if tactic is None:
                    raise ValueError(
                        f"The SM107 CuTe-DSL kernel cannot run mm_mxfp8 with "
                        f"m={m}, n={n}, k={real_k}."
                    )
            mma_tiler_mn, cluster_shape_mn, swap_ab, mma_inst_shape_m = tactic

            sf_vec_size = 32
            if swap_ab:
                kernel_m, kernel_n = n, m
                kernel_a, kernel_b = b.T, a
                kernel_a_sf, kernel_b_sf = b_descale, a_descale
            else:
                kernel_m, kernel_n = m, n
                kernel_a, kernel_b = a, b.T
                kernel_a_sf, kernel_b_sf = a_descale, b_descale

            sf_m = (kernel_m + 127) // 128
            sf_n = (kernel_n + 127) // 128
            sf_k = (real_k // sf_vec_size + 3) // 4

            compiled_gemm, _ = _compile_block_scaled_gemm(
                _CUTE_DSL_MM_MXFP8_SM107_KERNEL_CACHE,
                _mm_mxfp8_sm107_cache_key(
                    mma_tiler_mn, cluster_shape_mn, swap_ab, mma_inst_shape_m, out_dtype
                ),
                lambda: Sm107Kernel(
                    sf_vec_size,
                    (mma_inst_shape_m, mma_tiler_mn[1], _SM107_MXFP8_MMA_INST_SHAPE_K),
                    (mma_tiler_mn[0], mma_tiler_mn[1], _SM107_MXFP8_MMA_TILER_K),
                    cluster_shape_mn,
                ),
                ab_cutlass_dtype=cutlass.Float8E4M3FN,
                sf_dtype=cutlass.Float8E8M0FNU,
                c_cutlass_dtype=c_cutlass_dtype,
                ab_assumed_align=16,
                cluster_shape_mn=cluster_shape_mn,
                swap_ab=swap_ab,
                sf_m=sf_m,
                sf_n=sf_n,
                sf_k=sf_k,
                batch_size=1,
                cache_module_name="mm_mxfp8_sm107",
                device_index=get_device_index(a.device),
                disk_kernel_name_fn=_mxfp8_sm107_kernel_disk_name,
                cache_key_files_fn=_blockscaled_mxfp8_sm107_cache_key_files,
            )

            launch_out = (
                out.as_strided(out.shape, (1, out.shape[0])) if swap_ab else out
            )
            compiled_gemm(
                kernel_a,
                kernel_b,
                launch_out,
                sf_m,
                sf_n,
                sf_k,
                kernel_a_sf.data_ptr(),
                kernel_b_sf.data_ptr(),
                _prepare_alpha_for_launch(None, a.device),
            )
            return out

    return CuteDSLMxfp8Sm107GemmRunner()


_CUTE_DSL_BMM_MXFP8_SM107_KERNEL_CACHE: dict[tuple, Callable[..., Any]] = {}


def _bmm_mxfp8_sm107_out_scale_geometry(
    shape: Tuple[int, int, int], strides: Tuple[int, int, int]
) -> Optional[Tuple[int, int, int]]:
    """(row pitch, batch byte offset, required bytes) of the 128x4-swizzled scale of an
    output [b, m, n] with these strides, read as the 2-D row-major matrix that stores it;
    None when one constant per-batch offset cannot describe it (each batch must start
    on a 128x128 block boundary and fit in a row without carrying into the next)."""
    b, m, n = shape
    batch_stride, pitch, inner = strides
    if inner != 1 or pitch <= 0 or pitch % 128 != 0 or (b > 1 and batch_stride <= 0):
        return None
    row0, col0 = divmod(batch_stride, pitch) if b > 1 else (0, 0)
    if row0 % 128 != 0 or col0 % 128 != 0 or (b - 1) * col0 + n > pitch:
        return None
    offset = (row0 // 128) * pitch * 4 + (col0 // 128) * 512
    rows = (b - 1) * row0 + m
    return pitch, offset, ((rows + 127) // 128) * 128 * pitch // 32


def _sm107_bmm_mxfp8_mxfp8_out_fits(m, n, tactic):
    """MXFP8 output stores its scale bytes without bounds checks, so every CTA the tile
    scheduler launches, including those that round the grid up to whole clusters, must
    cover in-range rows and 128-column scale groups of its own batch."""
    (tile_m, tile_n), (cluster_m, cluster_n), _, inst_m = tactic
    cta_tile_m = tile_m // (2 if inst_m == 256 else 1)
    return (
        tile_n % 128 == 0
        and m % (cta_tile_m * cluster_m) == 0
        and n % (tile_n * cluster_n) == 0
    )


@functools.lru_cache(maxsize=1024)
def _sm107_bmm_mxfp8_tactics(m, n, real_k, out_dtype):
    """Non-swapped SM107 tactics for bmm_mxfp8(backend="cute-dsl")."""
    from ..cute_dsl.utils import torch_to_cutlass_dtype

    mxfp8_out = out_dtype == torch.float8_e4m3fn
    return tuple(
        t
        for t in _get_sm107_mxfp8_tactics(
            m, n, real_k, torch_to_cutlass_dtype(out_dtype)
        )
        if not t[2] and (not mxfp8_out or _sm107_bmm_mxfp8_mxfp8_out_fits(m, n, t))
    )


def _as_sm107_bmm_mxfp8_tactic(tactic):
    """A tactic as the hashable tuple _sm107_bmm_mxfp8_tactics lists (a tuning cache
    loaded from JSON holds lists)."""
    (tile_m, tile_n), (cluster_m, cluster_n), swap_ab, inst_m = tactic
    return (
        (int(tile_m), int(tile_n)),
        (int(cluster_m), int(cluster_n)),
        bool(swap_ab),
        int(inst_m),
    )


@functools.lru_cache(maxsize=1024)
def _select_sm107_bmm_mxfp8_tactic(m, n, real_k, batch, sm_count, out_dtype):
    """Untuned bmm_mxfp8(backend="cute-dsl") tactic: the best-scored tactic of
    _sm107_bmm_mxfp8_tactics whose instruction M equals its tile M."""
    from .kernels.utils import _score_block_scaled_tactic

    best, best_score = None, -1.0
    for tile, cluster, swap_ab, inst_m in _sm107_bmm_mxfp8_tactics(
        m, n, real_k, out_dtype
    ):
        if inst_m != tile[0]:
            continue
        score = _score_block_scaled_tactic(
            m, n, real_k, sm_count, tile, cluster, False, batch=batch
        )
        if score > best_score:
            best, best_score = (tile, cluster, swap_ab, inst_m), score
    return best


def _cute_dsl_bmm_mxfp8_sm107_runner(out_dtype: torch.dtype):
    """CuTe-DSL bmm_mxfp8 runner for Sm107BlockScaledPersistentDenseGemmKernel.

    One launch covers the batch. A and out may be strided views (row-major per batch);
    float8_e4m3fn output also writes ``out_scale`` (see bmm_mxfp8).
    """
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as cutlass_utils
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.runtime import from_dlpack, make_ptr

    from ..cute_dsl.utils import get_max_active_clusters, torch_to_cutlass_dtype

    if out_dtype not in (torch.bfloat16, torch.float16, torch.float8_e4m3fn):
        raise ValueError(
            f"cute_dsl bmm_mxfp8 does not support output dtype {out_dtype}. "
            "Supported: torch.bfloat16, torch.float16, torch.float8_e4m3fn."
        )
    c_cutlass_dtype = torch_to_cutlass_dtype(out_dtype)
    mxfp8_out = out_dtype == torch.float8_e4m3fn
    Sm107Kernel = _sm107_mxfp8_cute_dsl_kernel()

    def ptr(dtype, tensor, align):
        return make_ptr(
            dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
        )

    class CuteDSLBmmMxfp8Sm107Runner(TunableRunner):
        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            return (str(inputs[4].dtype),)

        def get_valid_tactics(
            self, inputs: List[torch.Tensor], profile: OptimizationProfile
        ) -> list:
            A, B, _, _, _, _ = inputs
            if A.shape[1] % 128 != 0 or B.shape[2] % 128 != 0:
                return []
            return list(
                _sm107_bmm_mxfp8_tactics(A.shape[1], B.shape[2], A.shape[2], out_dtype)
            )

        def is_tactic_compatible(
            self, inputs: List[torch.Tensor], tactic: object
        ) -> bool:
            if tactic == -1:
                return True
            A, B, *_ = inputs
            try:
                tactic = _as_sm107_bmm_mxfp8_tactic(tactic)
            except (TypeError, ValueError):
                return False
            return tactic in _sm107_bmm_mxfp8_tactics(
                A.shape[1], B.shape[2], A.shape[2], out_dtype
            )

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=None,
            do_preparation: bool = False,
            **kwargs,
        ):
            A, B, A_scale, B_scale, out, out_scale = inputs
            batch, m, real_k = A.shape
            n = B.shape[2]
            if tactic is None or tactic == -1:
                tactic = _select_sm107_bmm_mxfp8_tactic(
                    m, n, real_k, batch, get_device_sm_count(A.device), out_dtype
                )
                if tactic is None:
                    if do_preparation:
                        return out
                    raise ValueError(
                        f"The SM107 CuTe-DSL kernel cannot run bmm_mxfp8 with "
                        f"b={batch}, m={m}, n={n}, k={real_k}."
                    )
            tactic = _as_sm107_bmm_mxfp8_tactic(tactic)
            mma_tiler_mn, cluster_shape_mn, _, mma_inst_shape_m = tactic
            if mxfp8_out and not _sm107_bmm_mxfp8_mxfp8_out_fits(m, n, tactic):
                raise ValueError(
                    f"MXFP8 output cannot use tile {mma_tiler_mn} with cluster "
                    f"{cluster_shape_mn} at m={m}, n={n}: its CTAs would store scales "
                    "out of range."
                )

            key = (
                mma_tiler_mn,
                cluster_shape_mn,
                mma_inst_shape_m,
                out_dtype,
                batch,
                A.device.index,
            )
            alpha = _prepare_alpha_for_launch(None, A.device)
            f8, e8 = cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU
            sfc = ptr(cutlass.Uint8, out_scale, 4) if mxfp8_out else None
            pitch, sfc_offset, _ = (
                _bmm_mxfp8_sm107_out_scale_geometry(tuple(out.shape), out.stride())
                if mxfp8_out
                else (0, 0, 0)
            )
            args = (
                ptr(f8, A, 16),
                ptr(f8, B, 16),
                ptr(e8, A_scale, 16),
                ptr(e8, B_scale, 16),
                ptr(c_cutlass_dtype, out, 16),
                from_dlpack(alpha),
            )
            problem = (cutlass.Int32(m), cutlass.Int32(n), cutlass.Int32(real_k), batch)
            strides = (
                cutlass.Int64(out.stride(1)),
                sfc,
                cutlass.Int64(pitch),
                cutlass.Int64(sfc_offset),
                cutlass.Int64(A.stride(1)),
                cutlass.Int64(A.stride(0)),
                cutlass.Int64(out.stride(0)),
            )
            with torch.cuda.device(A.device):
                stream = cuda.CUstream(torch.cuda.current_stream(A.device).cuda_stream)
                if key not in _CUTE_DSL_BMM_MXFP8_SM107_KERNEL_CACHE:
                    gemm = Sm107Kernel(
                        32,
                        (
                            mma_inst_shape_m,
                            mma_tiler_mn[1],
                            _SM107_MXFP8_MMA_INST_SHAPE_K,
                        ),
                        (mma_tiler_mn[0], mma_tiler_mn[1], _SM107_MXFP8_MMA_TILER_K),
                        cluster_shape_mn,
                    )
                    layouts = (
                        OperandMajorMode.K,
                        OperandMajorMode.K,
                        cutlass_utils.LayoutEnum.ROW_MAJOR,
                    )
                    _CUTE_DSL_BMM_MXFP8_SM107_KERNEL_CACHE[key] = cute.compile(
                        gemm,
                        *args,
                        layouts,
                        problem,
                        get_max_active_clusters(
                            cluster_shape_mn[0] * cluster_shape_mn[1]
                        ),
                        stream,
                        lambda x: x,
                        *strides,
                        True,
                    )
                runtime_strides = strides if mxfp8_out else strides[:1] + strides[2:]
                _CUTE_DSL_BMM_MXFP8_SM107_KERNEL_CACHE[key](
                    *args, problem, stream, *runtime_strides
                )
            return out

    return CuteDSLBmmMxfp8Sm107Runner()


@functools.cache
def _cute_dsl_warp_splitk_mxfp8_gemm_runner(enable_pdl: bool):
    """Warp split-K MXFP8 runner for ``backend="cute-dsl"`` (M <= 16, K <= 5120).

    Registered next to ``CuteDSLMxfp8GemmRunner`` so one autotune call profiles
    both; it offers no tactics for a profile it cannot serve.
    """
    from .kernels.dense_mxfp8_gemm_warp_splitk import (
        MxFp8WarpSplitKTactic,
        autotune_tactics,
        default_tactic,
        run_mxfp8_warp_splitk,
        validate_inputs,
        validate_tactic,
    )

    class CuteDSLMxfp8WarpSplitKRunner(TunableRunner):
        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            _, _, _, _, _, out, _ = inputs
            return (str(out.dtype), enable_pdl)

        def supports_inputs(
            self, inputs: List[torch.Tensor], check_m: bool = True
        ) -> bool:
            a, b, a_descale, b_descale, _, out, _ = inputs
            try:
                validate_inputs(a, b, a_descale, b_descale, out, check_m)
            except ValueError:
                return False
            return True

        def is_tactic_compatible(
            self, inputs: List[torch.Tensor], tactic: object
        ) -> bool:
            if tactic == -1:
                return True
            if not isinstance(tactic, (tuple, list)):
                return False
            a, b, *_ = inputs
            try:
                # The SMEM bound is the device's.
                with torch.cuda.device(a.device):
                    validate_tactic(
                        MxFp8WarpSplitKTactic(*tactic),
                        a.shape[0],
                        b.shape[1],
                        a.shape[1],
                    )
            except (TypeError, ValueError):
                return False
            return True

        def get_valid_tactics(
            self, inputs: List[torch.Tensor], profile: OptimizationProfile
        ) -> list[tuple[int, int, int, int, int]]:
            if not self.supports_inputs(inputs):
                return []
            a, b, *_ = inputs
            with torch.cuda.device(a.device):
                return [
                    astuple(config)
                    for config in autotune_tactics(a.shape[0], b.shape[1], a.shape[1])
                ]

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=-1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            a, b, a_descale, b_descale, _, out, _ = inputs
            with torch.cuda.device(a.device):
                if tactic == -1:
                    tactic = default_tactic(a.shape[0], b.shape[1], a.shape[1])
                else:
                    try:
                        tactic = MxFp8WarpSplitKTactic(*tactic)
                    except TypeError as error:
                        raise ValueError(
                            "CuTeDSL MXFP8 warp split-K tactics must be "
                            "(output_tile, token_tile, k_tile, stages, "
                            "b_loader_warps)."
                        ) from error
                return run_mxfp8_warp_splitk(
                    a, b, a_descale, b_descale, out, enable_pdl, tactic
                )

    return CuteDSLMxfp8WarpSplitKRunner()


def _cute_dsl_mxfp8_runners(
    sm_major: int,
    sm_minor: int,
    enable_pdl: bool,
    out_dtype: torch.dtype,
    inputs: List[torch.Tensor],
) -> List[TunableRunner]:
    """Runners of ``mm_mxfp8(backend="cute-dsl")``; ``[0]`` is the untuned default."""
    from ..cute_dsl.availability import is_cute_dsl_experimental_available

    # Older DSLs lack cutlass.experimental; only the block-scaled runner remains.
    # Under an SM budget too: warp split-K launches one block per output tile.
    if not is_cute_dsl_experimental_available() or get_sm_budget() is not None:
        return [_cute_dsl_gemm_mxfp8_runner(sm_major, sm_minor, enable_pdl, out_dtype)]
    warp = _cute_dsl_warp_splitk_mxfp8_gemm_runner(enable_pdl)
    # One autotune call profiles every M bucket with these runners, so whether the
    # warp runner is registered must not depend on M; per profile it offers
    # tactics only for the M it serves.
    if not warp.supports_inputs(inputs, check_m=False):
        return [_cute_dsl_gemm_mxfp8_runner(sm_major, sm_minor, enable_pdl, out_dtype)]
    cluster_splitk = _cute_dsl_gemm_mxfp8_runner(
        sm_major,
        sm_minor,
        enable_pdl,
        out_dtype,
        warp_splitk_supports=warp.supports_inputs,
    )
    a, b = inputs[0], inputs[1]
    # Untuned, warp split-K runs first only while its 16-wide output tiles fit in
    # one wave. On wider N the cluster split-K default is faster in back-to-back
    # PDL calls, where its prologue overlaps the previous kernel (#6839).
    if warp.supports_inputs(inputs) and b.shape[1] // 16 <= get_device_sm_count(
        a.device
    ):
        return [warp, cluster_splitk]
    return [cluster_splitk, warp]


def _cute_dsl_mxfp8_runners_sm107(
    out_dtype: torch.dtype, inputs: List[torch.Tensor]
) -> List[TunableRunner]:
    """SM107 ``mm_mxfp8(backend="cute-dsl")`` runners; ``[0]`` is the untuned default."""
    from ..cute_dsl.availability import is_cute_dsl_experimental_available

    sm107 = _cute_dsl_gemm_mxfp8_sm107_runner(out_dtype)
    low_m = _cute_dsl_gemm_mxfp8_runner(10, 7, True, out_dtype, low_m_only=True)
    a, b, _, _, _, out, _ = inputs
    m, k = a.shape
    n = b.shape[1]
    warp = None
    # Warp split-K launches one block per output tile, so it cannot honour an SM budget.
    if is_cute_dsl_experimental_available() and get_sm_budget() is None:
        warp = _cute_dsl_warp_splitk_mxfp8_gemm_runner(enable_pdl=True)
        # The runner set must not depend on M; the warp runner gates M per tactic.
        if not warp.supports_inputs(inputs, check_m=False):
            warp = None
    tail = [warp] if warp is not None else []
    # Untuned, warp split-K goes first only while its default grid (32-wide
    # output tiles, 16-wide if N % 32) fits two waves; past that it falls behind.
    warp_grid_fits = n // (32 if n % 32 == 0 else 16) <= 2 * get_device_sm_count(
        a.device
    )
    if (
        warp is not None
        and warp.supports_inputs(inputs)
        and m <= 8
        and k <= 2048
        and warp_grid_fits
    ):
        return [warp, low_m, sm107]
    # The low-M runner goes first only up to M=16: its 32-token tile with K split
    # in 4 is slower than the SM107 kernel at M=17-32.
    if m <= 16 and out.is_contiguous():
        return [low_m, sm107] + tail
    return [sm107, low_m] + tail


@functools.lru_cache(maxsize=64)
def _cudnn_mm_mxfp8_runner():
    """Build a TunableRunner for the cuDNN MXFP8 (2D mm) backend.

    The cuDNN MXFP8 GEMM graph operates on batched (3D) tensors, so the 2D mm
    problem is promoted to a batch-size-1 bmm internally.  The runner follows
    the ``mm_mxfp8`` inputs layout
    ``[a, b, a_descale, b_descale, out_dtype, out, workspace_buffer]`` so it can
    be tuned by the shared AutoTuner alongside the CUTLASS/TRTLLM/cute-dsl
    runners.

    When cuDNN supports it, the override-shape path is used: a single graph is
    compiled per ``cache_m`` bucket and reused for any runtime M, with the real
    shapes supplied through ``override_shapes`` at execute time.  Otherwise a
    per-shape graph is built (HEURISTICS_CHOICE).
    """

    class CudnnMmMxfp8GemmRunner(TunableRunner):
        # Plan enumeration can fail even when the backend is eligible.
        _retry_empty_tactics = True

        def __init__(self):
            super().__init__()
            self._tuning_config = _MM_MXFP8_TUNING_CONFIG
            self._use_override_shape = _is_cudnn_override_shape_available()

        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            a, b, _, _, _, out, _ = inputs
            return (a.dtype, b.dtype, out.dtype)

        def _get_override_graph(self, a, b, out, tactic=-1, shared=False):
            # a is [m, k], b is [k, n] (2D mm promoted to batch-size-1 bmm).
            actual_m = a.shape[0]
            k = a.shape[1]
            n = b.shape[1]
            cache_m = _cudnn_override_cache_m(self._tuning_config, actual_m, shared)
            if shared:
                tactic = 0
            return _get_cudnn_override_graph(
                build_cudnn_gemm_mxfp8_graph_override_shape,
                tactic,
                batch=1,
                n=n,
                k=k,
                a_type=_torch_data_type_to_cudnn_data_type(a.dtype),
                b_type=_torch_data_type_to_cudnn_data_type(b.dtype),
                o_type=_torch_data_type_to_cudnn_data_type(out.dtype),
                block_size=32,
                device=a.device,
                cache_m=cache_m,
            )

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> List[tuple]:
            a, b, _, _, _, out, _ = inputs
            try:
                if self._use_override_shape:
                    graph = self._get_override_graph(a, b, out, shared=True)
                else:
                    a3 = a.unsqueeze(0)
                    b3 = b.unsqueeze(0)
                    graph = build_cudnn_gemm_mxfp8_graph(
                        a_shape=a3.shape,
                        a_stride=a3.stride(),
                        a_type=_torch_data_type_to_cudnn_data_type(a.dtype),
                        b_shape=b3.shape,
                        b_stride=b3.stride(),
                        b_type=_torch_data_type_to_cudnn_data_type(b.dtype),
                        o_type=_torch_data_type_to_cudnn_data_type(out.dtype),
                        block_size=32,
                        device=a.device,
                        tactic=0,
                    )
            except (cudnn.cudnnGraphNotSupportedError, RuntimeError) as exc:
                # A declined graph leaves the other auto candidates to the tuner.
                logger.debug("cuDNN mm_mxfp8 graph unsupported, no tactics: %s", exc)
                return []
            return _cudnn_graph_engine_knob_tactics(graph)

        def validate_tactic(self, inputs: List[torch.Tensor], tactic) -> bool:
            return (
                type(tactic) is int and tactic == -1
            ) or _is_valid_cudnn_engine_knob_tactic(tactic)

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=-1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            a, b, a_descale, b_descale, _out_dtype, out, workspace_buffer = inputs
            # unsqueeze(0) returns views sharing storage, so writes to the 3D
            # output view land in the user-provided 2D ``out`` tensor.
            try:
                if self._use_override_shape:
                    graph = self._get_override_graph(
                        a,
                        b,
                        out,
                        tactic=tactic,
                        shared=_times_on_shared_cudnn_graph(tactic),
                    )
                    execute_cudnn_gemm_mxfp8_graph_override_shape(
                        graph=graph,
                        a=a.unsqueeze(0),
                        b=b.unsqueeze(0),
                        a_descale=a_descale,
                        b_descale=b_descale,
                        c_final=out.unsqueeze(0),
                        workspace=workspace_buffer,
                        tactic=tactic,
                    )
                else:
                    _cudnn_gemm_mxfp8(
                        a=a.unsqueeze(0),
                        b=b.unsqueeze(0),
                        a_descale=a_descale,
                        b_descale=b_descale,
                        out=out.unsqueeze(0),
                        out_dtype=out.dtype,
                        workspace_buffer=workspace_buffer,
                        tactic=tactic,
                    )
            except CudnnCaptureUnsafeError:
                raise
            except Exception as exc:
                # During autotuner profiling, report the failed tactic as
                # unsupported (the autotuner marks it inf and disqualifies it)
                # instead of silently timing tactic=-1 -- otherwise the
                # fallback's time is attributed to the requested tactic and a
                # tactic that never ran can win (raised in #3707 review).
                # Serving keeps the warn+fallback for robustness.
                if is_in_profile_measurement():
                    raise
                warnings.warn(
                    "cuDNN mxfp8 GEMM tactic failed; falling back to default "
                    f"tactic=-1. ({exc})",
                    stacklevel=2,
                )
                _cudnn_gemm_mxfp8(
                    a=a.unsqueeze(0),
                    b=b.unsqueeze(0),
                    a_descale=a_descale,
                    b_descale=b_descale,
                    out=out.unsqueeze(0),
                    out_dtype=out.dtype,
                    workspace_buffer=workspace_buffer,
                    tactic=-1,
                )
            return out

    return CudnnMmMxfp8GemmRunner()


# The kernel is SM107-only, so the checker gates "specialized" to CC 10.7
# (the same pattern as the SM120 "specialized" mm_fp4 backend): explicit
# backend="specialized" on any other arch raises the decorator's standard
# unsupported-backend error, and auto resolution never lists it there. On
# SM107 the dispatcher still owns the fine-grained gates (allowlist, scale
# layout, alignment, kill switch) and refuses explicit calls it cannot serve
# with the precise reason (NotImplementedError) — an explicitly selected
# backend never falls back. The auto heuristic ranks "specialized" FIRST
# exactly when the call is on the kernel's measured allowlist
# (specialized_mm_mxfp8_eligible), so it is a default auto candidate and a
# first-class autotune candidate there.
@supported_compute_capability([107])
def _specialized_mm_mxfp8_requirement(
    a: torch.Tensor,  # unused
    b: torch.Tensor,  # unused
    a_descale: torch.Tensor,  # unused
    b_descale: torch.Tensor,  # unused
    out: Optional[torch.Tensor] = None,  # unused
    out_dtype: torch.dtype = torch.bfloat16,  # unused
    use_8x4_sf_layout: bool = True,  # unused
    backend: str = "auto",  # unused
    batch_invariant: bool = False,  # unused
):
    # The specialized backend is always selectable: an explicit call its
    # kernel cannot serve (shape off the allowlist, non-SM107 device, kill
    # switch, JIT failure) raises NotImplementedError inside mm_mxfp8 with
    # the precise refusal reason — it never falls back to any other
    # implementation.
    return True


# The generated sm_107a MXFP8 decode programs (flashinfer/gemm/cake_mxfp8_decode_gemm.py).
# Explicit backend="cake" is served in mm_mxfp8 (a call the programs cannot serve
# raises NotImplementedError with the reason; never a fallback). backend="auto"
# runs them on their measured cells before the runner machinery. The checker reads
# only ``backend``: it admits explicit "cake" and returns False under "auto" (it
# runs on every auto call of every architecture), so "cake" is never an auto or
# autotune candidate.
@supported_compute_capability([107])
def _cake_mm_mxfp8_requirement(
    a: torch.Tensor,  # unused
    b: torch.Tensor,  # unused
    a_descale: torch.Tensor,  # unused
    b_descale: torch.Tensor,  # unused
    out: Optional[torch.Tensor] = None,  # unused
    out_dtype: torch.dtype = torch.bfloat16,  # unused
    use_8x4_sf_layout: bool = True,  # unused
    backend: str = "auto",
    batch_invariant: bool = False,  # unused
):
    return backend == "cake"


_MM_MXFP8_SM12X_B12X_MAX_M = 1024
_MM_MXFP8_SM12X_CUDNN_N_ALIGNMENT = 8


def _heuristic_func_mm_mxfp8(
    suitable_backends: List[str],
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    use_8x4_sf_layout: bool = True,
    backend: Literal["cutlass", "cute-dsl", "trtllm", "cudnn", "auto"] = "auto",
    batch_invariant: bool = False,
) -> List[str]:
    if batch_invariant:
        # the batch-invariant class runs in place of the backends: their availability does not decide the call
        return ["batch_invariant"]
    # The specialized SM107 small-M kernel ranks first exactly on its
    # measured (M, N, K) allowlist (and the rest of its dispatch guards):
    # there it is the default auto choice (untuned calls run the first
    # suitable backend) AND a first-class autotune candidate (the tuner
    # races it as itself against the stock backends below). Off the
    # allowlist it is absent and the stock ranking is untouched.
    specialized_first: List[str] = []
    if "specialized" in suitable_backends and (
        specialized_mm_mxfp8_eligible(
            a, b, a_descale, b_descale, out, out_dtype, use_8x4_sf_layout
        )
        is None
    ):
        specialized_first = ["specialized"]
    if "b12x" in suitable_backends:
        if (
            CUDNN_AVAILABLE
            and "cudnn" in suitable_backends
            and a.shape[0] > _MM_MXFP8_SM12X_B12X_MAX_M
            and b.shape[1] % _MM_MXFP8_SM12X_CUDNN_N_ALIGNMENT == 0
        ):
            order = ["cudnn", "b12x", "cutlass"]
        else:
            order = ["b12x", "cutlass"] + (["cudnn"] if CUDNN_AVAILABLE else [])
        return specialized_first + [c for c in order if c in suitable_backends]
    # don't select trtllm since it requires weight shuffling
    if "cutlass" in suitable_backends:
        major, minor = get_compute_capability(a.device)
        if (major, minor) != (10, 7):
            return specialized_first + ["cutlass"]
        # On SM107 untuned calls run the first suitable backend (the
        # specialized kernel on its allowlist, CUTLASS otherwise); the
        # autotuner ranks every listed candidate.
        return specialized_first + [
            c for c in ("cutlass", "cute-dsl", "cudnn") if c in suitable_backends
        ]
    # fall back to cudnn (e.g. on SM12x when CUTLASS scale-layout
    # requirements are not met) when it is available.
    if CUDNN_AVAILABLE and "cudnn" in suitable_backends:
        return specialized_first + ["cudnn"]
    if CUTE_DSL_AVAILABLE and "cutedsl_low_latency" in suitable_backends:
        return specialized_first + ["cutedsl_low_latency"]
    return specialized_first


# Backends of mm_mxfp8, as plain strings. "specialized" is the agent-generated
# SM107 small-M kernel (flashinfer/gemm/mxfp8_smallm_sm107.py): a default
# auto/autotune candidate on its shape allowlist (ranked first by the
# heuristic there), absent elsewhere.
MM_MXFP8_BACKENDS = (
    "auto",
    "specialized",
    "cake",
    "cutlass",
    "cute-dsl",
    "cutedsl_low_latency",
    "trtllm",
    "cudnn",
    "b12x",
)


_mxfp8_auto_choice = ContextVar("mxfp8_auto_choice", default=None)


def _scope_mxfp8_choice(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        token = _mxfp8_auto_choice.set(None)
        try:
            return fn(*args, **kwargs)
        finally:
            _mxfp8_auto_choice.reset(token)

    return wrapped


def _resolve_mxfp8_choice(*args, **kwargs):
    names = _heuristic_func_mm_mxfp8(*args, **kwargs)
    _mxfp8_auto_choice.set(tuple(names))
    return names


@_scope_mxfp8_choice
@backend_requirement(
    {
        "specialized": _specialized_mm_mxfp8_requirement,
        "cake": _cake_mm_mxfp8_requirement,
        "cutlass": _cutlass_gemm_mxfp8_requirement,
        "trtllm": _trtllm_gemm_mxfp8_requirement,
        "cute-dsl": _cute_dsl_gemm_mxfp8_requirement,
        "cutedsl_low_latency": _cutedsl_low_latency_gemm_mxfp8_requirement,
        "cudnn": _cudnn_mm_mxfp8_requirement,
        "b12x": _b12x_gemm_mxfp8_requirement,
    },
    common_check=_check_mm_mxfp8_problem_size,
    heuristic_func=_resolve_mxfp8_choice,
    bypass=_batch_invariant_requested,
)
@flashinfer_api(trace=mm_mxfp8_trace)
def mm_mxfp8(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    use_8x4_sf_layout: bool = False,
    backend: Literal[
        "cutlass",
        "cute-dsl",
        "cutedsl_low_latency",
        "trtllm",
        "cudnn",
        "b12x",
        "specialized",
        "cake",
        "auto",
    ] = "auto",
    *,
    batch_invariant: bool = False,
) -> torch.Tensor:
    r"""MM MXFP8 (block size 32)

    Parameters
    ----------
    a: torch.Tensor
        Input A tensor, shape (m, k), mxfp8 e4m3.

    b: torch.Tensor
        Input B tensor, shape (k, n), should be column major, mxfp8 e4m3.

    a_descale: torch.Tensor
        Block scale tensor for A, uint8 (fp8 e8m0), 1D swizzled layout:
        shape (M_padded * K_padded,) where M_padded = round_up(m, 8 if 8x4
        layout else 128) and K_padded = round_up(k // 32, 4). Produced by
        ``mxfp8_quantize(..., is_sf_swizzled_layout=True)``. The 8x4 layout
        (``use_8x4_sf_layout=True``) is only consumed by the trtllm backend.
        2D linear scales are not supported by any backend and raise ValueError.

    b_descale: torch.Tensor
        Block scale tensor for B, uint8 (fp8 e8m0), 1D swizzled 128x4 layout:
        shape (N_padded * K_padded,) where N_padded = round_up(n, 128) and
        K_padded = round_up(k // 32, 4), flattened from the (N_padded,
        K_padded) grid. For the trtllm backend, quantize with the linear
        layout and shuffle with ``shuffle_matrix_sf_a`` instead (it emits the
        swizzled+shuffled layout trtllm expects).

    out: Optional[torch.Tensor]
        Out tensor, shape (m, n), bf16 or fp16. If provided, the result is written
        into it (supported by the CUTLASS, cuDNN, b12x, and cutedsl_low_latency backends).
        Defaults to ``None``.

    out_dtype: torch.dtype
        Output dtype, bf16 or fp16. Defaults to ``torch.bfloat16``.

    use_8x4_sf_layout: bool
        Whether the scale tensors for a are in 8x4 layout (vs 128x4).

    backend: Literal["cutlass", "cute-dsl", "cutedsl_low_latency", "trtllm", "cudnn", "b12x", "specialized", "cake", "auto"]
        The backend to use for the operation. Defaults to ``"auto"``.
        ``"auto"`` selects the CUTLASS backend when available and otherwise
        falls back to the cuDNN backend. On SM107, with CUTLASS available, the
        autotuner also ranks the CuTe-DSL and cuDNN backends where they are
        suitable; untuned calls run CUTLASS. On SM120/SM121, when the b12x
        backend's requirements are met, ``"auto"`` prefers b12x for ``M <= 1024``
        or when ``N % 8 != 0``, and prefers cuDNN over b12x when ``M > 1024``,
        ``N % 8 == 0``, and cuDNN is available and suitable. Eligible
        ``"cutedsl_low_latency"`` problems include it as the last heuristic
        candidate.
        - The ``"b12x"`` backend (SM120/SM121) is a warp-level MMA kernel with
          small-M decode tiles. It requires CUDA 13+, nvidia-cutlass-dsl >=
          4.6.0, 1D swizzled 128x4 scales, and K divisible by 128.
        - On SM120/SM121, b12x, CUTLASS and cuDNN require nonempty, 16-byte
          aligned inputs, scales and output. b12x requires 32-byte alignment
          for ``a`` and ``b``. Auto skips incompatible backends.
        - The ``"cute-dsl"`` backend currently requires swizzled 1D scales
          (``mxfp8_quantize(..., is_sf_swizzled_layout=True)``).
        - The ``"cutedsl_low_latency"`` backend requires SM100/SM103, ``M <= 8``,
          ``K % 128 == 0``, and 16-byte aligned swizzled 1D scales in the 128x4
          layout.
        - The ``"trtllm"`` requires b to be quantized with 128x4 swizzle layout and shuffled.
          a can be quantized with either 128x4 or 8x4 layout (controlled by `use_8x4_sf_layout`).
        - The ``"cutlass"`` backend only supports 1D swizzled scales
          (``SfLayout.layout_128x4``); the kernel has no linear-scale path.
          Passing 2D linear scales raises ValueError. Use
          ``mxfp8_quantize(..., is_sf_swizzled_layout=True)``.
        - The ``"cudnn"`` backend consumes block scales in the F8_128x4 swizzled
          layout (``use_8x4_sf_layout=False``) and is supported on SM100/103/107/110/120/121.
        - The ``"specialized"`` backend is an agent-generated SM107 small-M
          kernel for decode-size shapes (bf16 out, 1D swizzled 128x4 scales).
          It is a DEFAULT auto candidate on its exact measured (M, N, K)
          allowlist (``flashinfer/mm_mxfp8_specialized_sm107_workloads.json``):
          there the heuristic ranks it first (untuned ``"auto"`` runs it) and
          the autotuner races it as a first-class candidate against the stock
          SM107 backends, caching whichever wins per bucket; every other
          shape keeps the stock ranking. An explicitly selected backend is
          never silently swapped and never falls back: explicit
          ``backend="specialized"`` that cannot serve a call (off-list shape,
          kill switch, JIT failure) raises ``NotImplementedError`` with the
          refusal reason, and on a non-SM107 device the backend checker
          raises its standard unsupported-backend error; only ``"auto"``
          routes around a refusal.
          ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` (read at call time)
          disables the kernel: ``"auto"`` keeps the stock path, explicit
          ``backend="specialized"`` raises.
          The kernel is launched as a programmatic-dependent-launch kernel,
          like the CuTe-DSL kernels;
          ``FLASHINFER_MXFP8_SMALLM_SM107_PDL_DISABLE=1`` (read at call time)
          restores the plain launch.
        - The ``"cake"`` backend runs the generated sm_107a MXFP8 decode programs
          (``flashinfer.gemm.cake_mxfp8_decode_gemm``): float16 output only,
          ``a`` contiguous ``(m, k)``, ``b`` the transpose of a contiguous
          ``(n, k)`` weight, 1D swizzled 128x4 scales, a 212-SM sm_107a device
          and a CUDA 13.5+ toolkit; ``(n, k)`` of ``(7168, 7168)`` or
          ``(2048, 7168)``, ``m`` up to 256. Explicit ``backend="cake"`` never
          falls back: a call it cannot serve raises ``NotImplementedError``.
          Unlike the other Cake backends of FlashInfer, untuned ``"auto"`` runs
          these programs directly on their measured cells (exact ``(m, n, k)``
          with ``out_dtype=torch.float16``; the default ``bfloat16`` output never
          routes) when the device's memory runs at its full clock and no
          autotuning context is active; every other call keeps the ranking
          above. The first call of a program builds it with FlashInfer's JIT.
          ``FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES=1`` (read at call time)
          turns the ``"auto"`` route off; explicit ``backend="cake"`` is not
          affected.
          Die-homed weight, only for a caller that homes the ``(7168, 7168)``
          weight ``w`` exactly as below: with float16 output, ``"auto"`` and
          ``"cake"`` then run locality-domain twin programs at ``m`` 1-64 (one
          launch over both dies' halves of ``w``; the same bits as the whole
          programs) and the whole program at ``m`` 72-128. Home ``w`` once at
          load time, outside CUDA graph capture, and keep ``w_homed`` alive as
          long as a CUDA graph that reads it (an ``nn.Parameter`` over it keeps
          the homing)::

              from flashinfer import cake_locality

              dev = w.device  # w: the contiguous (7168, 7168) float8_e4m3fn weight
              ok = cake_locality.sm_table(dev) is not None
              if ok and cake_locality.memory_at_full_clock(dev):
                  w_homed = cake_locality.split_empty(w.shape, w.dtype, 25165824, dev)
                  w_homed.copy_(w)
                  cake_locality.reserve_launch_counters(2, dev)
                  w = w_homed  # pass w.t() as b; b_descale is unchanged

          The cut must be exactly 25165824 bytes (12 granules of 2 MiB); any
          other placement, and any copy of ``w_homed``, is an ordinary weight.
          A caller that does not home ``w`` loses nothing: no cell needs a
          homed weight, and on an ordinary weight ``"auto"`` and ``"cake"``
          run the whole programs, the measured route for it. Cost of homing:
          every call on ``w_homed`` that no program serves (bfloat16 output,
          the default, and ``m`` off the cells) runs the other backends on the
          homed memory at 0.97-1.05x their time on an ordinary weight, and
          CUTLASS (the untuned ``"auto"`` choice) at 0.82-1.16x by shape and
          device (measured). Home ``w`` only when its decode calls use float16
          output.

    batch_invariant: bool
        ``True`` runs the batch-invariant MXFP8 GEMM class in place of the
        backends (requires ``backend="auto"``, the 128x4 swizzled scale layout
        and bf16 / fp16 output): a row of the output is bit-identical whatever
        the number of rows, the row's position in the batch or the
        configuration chosen, and the result is deterministic. cuDNN selects the
        batch-invariant plan directly, including inside FlashInfer autotuning. ``b`` must be
        the transpose of a row-major ``(n, k)`` weight (the block-scaled
        instruction takes K-major operands only). The class is the architecture's
        (the SM107 instruction folds 64
        elements per step, the SM100 / SM103 one 32), so the specification is
        ``flashinfer.batch_invariant.fingerprint("mm_mxfp8", N=, K=, out_dtype=,
        arch=)``. Unsupported inputs raise
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`
        instead of falling back. See ``flashinfer/batch_invariant/README.md``.
        Defaults to ``False``.

    Returns
    -------
    out: torch.Tensor
        Out tensor, shape (m, n), bf16 or fp16.

    Examples
    --------
    >>> import torch
    >>> from flashinfer import mxfp8_quantize, mm_mxfp8
    >>> m, n, k = 512, 256, 128
    >>> # Create input tensors - note: weight is [n, k] for typical NN layers
    >>> a = torch.randn([m, k], device="cuda", dtype=torch.bfloat16)
    >>> weight = torch.randn([n, k], device="cuda", dtype=torch.bfloat16)
    >>>
    >>> # Quantize input [m, k] - scales are 1D swizzled for (M, K/32) layout
    >>> a_mx, a_sf = mxfp8_quantize(input=a, is_sf_swizzled_layout=True)
    >>> # Quantize weight [n, k] - scales are 1D swizzled for (N, K/32) layout
    >>> w_mx, w_sf = mxfp8_quantize(input=weight, is_sf_swizzled_layout=True)
    >>> # Pass weight.T as [k, n] and 1D swizzled scales directly
    >>> out = mm_mxfp8(a_mx, w_mx.t(), a_sf, w_sf, out_dtype=torch.bfloat16)
    >>> out.shape
    torch.Size([512, 256])
    """

    if batch_invariant:
        from .batch_invariant.tuning import mm_mxfp8_batch_invariant_auto

        return mm_mxfp8_batch_invariant_auto(
            a, b, a_descale, b_descale, out, out_dtype, use_8x4_sf_layout, backend
        )

    assert a.ndim == 2, f"mm_mxfp8: a must be 2D, got {a.ndim}D with shape {a.shape}"
    assert b.ndim == 2, f"mm_mxfp8: b must be 2D, got {b.ndim}D with shape {b.shape}"
    assert a.shape[1] == b.shape[0], (
        f"mm_mxfp8: K dimension mismatch: a.shape[1]={a.shape[1]}, b.shape[0]={b.shape[0]}"
    )

    assert a_descale.ndim in (1, 2), (
        f"mm_mxfp8: a_descale must be 1D (swizzled) or 2D (legacy linear), "
        f"got {a_descale.ndim}D with shape {a_descale.shape}, dtype={a_descale.dtype}"
    )
    assert b_descale.ndim in (1, 2), (
        f"mm_mxfp8: b_descale must be 1D (swizzled) or 2D (legacy linear), "
        f"got {b_descale.ndim}D with shape {b_descale.shape}, dtype={b_descale.dtype}"
    )

    # NOTE: do NOT reshape swizzled 1D scales to 2D; it breaks the F8_128x4 layout.

    # allocate the output tensor if not provided
    if out is None:
        out = torch.empty(
            (a.shape[0], b.shape[1]),
            device=a.device,
            dtype=out_dtype,
        )

    # The "specialized" backend (agent-generated SM107 small-M kernel).
    # Explicit backend="specialized" is served here: the kernel on its
    # strict (M, N, K) allowlist of measured decode-size shapes; a call it
    # cannot serve raises NotImplementedError with the refusal reason — an
    # explicitly selected backend never falls back. Under backend="auto" the
    # kernel is a DEFAULT candidate of the runner machinery below instead:
    # the heuristic ranks it first exactly on its allowlist (untuned auto
    # therefore runs it there, via the runners[0] fallback convention) and
    # the autotuner races it as itself against the stock backends. An
    # explicitly selected stock backend is never swapped.
    # FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1 disables the kernel (auto:
    # stock path; explicit: raise). See flashinfer/gemm/mxfp8_smallm_sm107.py.
    if backend == "specialized":
        if dispatch_mm_mxfp8_specialized(
            a,
            b,
            a_descale,
            b_descale,
            out,
            out_dtype,
            use_8x4_sf_layout,
            explicit=True,
        ):
            return out

    # The generated sm_107a decode programs: explicit backend="cake" (raises
    # when it cannot serve the call), and backend="auto" on their measured
    # float16 cells only (flashinfer/gemm/cake_mxfp8_decode_gemm.py); every
    # other call runs the code below unchanged.
    if (
        backend == "cake"
        or (
            backend == "auto"
            and out_dtype == torch.float16
            and out.shape in _cake_mxfp8_decode_gemm.CELL_OUTPUTS
        )
    ) and _cake_mxfp8_decode_gemm.dispatch(
        a,
        b,
        a_descale,
        b_descale,
        out,
        out_dtype,
        use_8x4_sf_layout,
        explicit=backend == "cake",
    ):
        return out

    workspace_buffer = _get_stream_cache_buf(
        "mm_mxfp8_workspace", DEFAULT_WORKSPACE_SIZE, a.device
    )

    if backend == "auto":
        choice = _mxfp8_auto_choice.get()
        if not choice:
            raise ValueError("No auto backend resolved for this mm_mxfp8 call")
        backends = list(choice)
    else:
        backends = [backend]

    major, minor = get_compute_capability(a.device)

    inputs = [
        a,
        b,
        a_descale,
        b_descale,
        out_dtype,
        out,
        workspace_buffer,
    ]

    backend_to_runner_factory = {
        "specialized": lambda: SpecializedMxfp8SmallMRunner(use_8x4_sf_layout),
        "cutlass": lambda: get_cutlass_mxfp8_gemm_module(
            major
        ).cutlass_mxfp8_gemm_runner(),
        "trtllm": lambda: get_trtllm_gemm_module().trtllm_mxfp8_gemm_runner(
            use_8x4_sf_layout
        ),
        "cute-dsl": lambda: (
            _cute_dsl_mxfp8_runners_sm107(out_dtype, inputs)
            if _use_sm107_mxfp8_cute_dsl(major, minor, a, b, out)
            else _cute_dsl_mxfp8_runners(major, minor, True, out_dtype, inputs)
        ),
        "cutedsl_low_latency": lambda: _cutedsl_low_latency_blockscaled_gemm_runner(
            major * 10 + minor, True
        ),
        "cudnn": lambda: _cudnn_mm_mxfp8_runner(),
        "b12x": lambda: _b12x_gemm_mxfp8_runner(major, minor, True, out_dtype),
    }

    runners: List[TunableRunner] = []
    if major == 8:  # SM8x has no FP8 MMA: every backend runs the SM8x dense GEMM
        from .fp8_gemm_sm8x import sm8x_mxfp8_runner

        runners.append(
            sm8x_mxfp8_runner(a.device, list(backends) == ["trtllm"], use_8x4_sf_layout)
        )
    else:
        for cur_backend in backends:
            built = backend_to_runner_factory[cur_backend]()
            runners.extend(built if isinstance(built, list) else [built])

    tuner = AutoTuner.get()

    tuning_config = (
        _MM_MXFP8_CUTE_DSL_TUNING_CONFIG
        if "cute-dsl" in backends or backends == ["cutedsl_low_latency"]
        else _MM_MXFP8_TUNING_CONFIG
    )

    runner, tactic = tuner.choose_one(
        custom_op="mxfp8_gemm",
        runners=runners,
        tuning_config=tuning_config,
        inputs=inputs,
    )

    # A cached warp split-K entry is keyed by M bucket, so it can come from an M the
    # kernel does not serve or carry a tactic illegal for this shape. Fall back to
    # the first runner's default, as the autotuner itself does.
    def accepts(r, t):
        return (not hasattr(r, "supports_inputs") or r.supports_inputs(inputs)) and (
            not hasattr(r, "is_tactic_compatible") or r.is_tactic_compatible(inputs, t)
        )

    if not any(r is runner for r in runners) or not accepts(runner, tactic):
        for candidate in runners:
            if accepts(candidate, -1):
                runner, tactic = candidate, -1
                break
        else:
            raise ValueError("No mm_mxfp8 runner accepts these inputs")

    runner(inputs=inputs, tactic=tactic)
    return out


def _cudnn_gemm_fp4(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    block_size: int = 16,
    use_nvfp4: bool = True,
    workspace_buffer: torch.Tensor = None,
    tactic=-1,
):
    _check_cudnn_availability()

    if out is not None and not out.is_contiguous():
        raise ValueError(
            "mm_fp4 with backend='cudnn' requires contiguous out when cuDNN < 9.23.1 "
            "or when falling back to default tactic=-1."
        )

    # the fp4 cudnn graph will be shared for both mm and bmm, so
    # here we need to get the 3d shape and stride including the
    # batch dimension for both input and block scale tensors.
    real_a_shape, real_a_stride = _get_real_fp4_shape_from_packed_uint8(
        a, packed_dim=-1
    )
    real_b_shape, real_b_stride = _get_real_fp4_shape_from_packed_uint8(
        b, packed_dim=-2
    )
    batch = real_a_shape[0]
    expanded_a_descale_shape, expanded_a_descale_stride = (
        _expand_block_scale_tensor_shape(a_descale, batch)
    )
    expanded_b_descale_shape, expanded_b_descale_stride = (
        _expand_block_scale_tensor_shape(b_descale, batch)
    )

    # build the fp4 cudnn graph
    # Constructed graph is cached, via @functools.lru_cache decorator.
    graph = build_cudnn_gemm_fp4_graph(
        real_a_shape,
        real_a_stride,
        real_b_shape,
        real_b_stride,
        expanded_a_descale_shape,
        expanded_a_descale_stride,
        expanded_b_descale_shape,
        expanded_b_descale_stride,
        cudnn.data_type.FP4_E2M1,
        _torch_data_type_to_cudnn_data_type(out_dtype),
        block_size,
        a.device,
        alpha is not None,
        use_nvfp4,
        tactic=tactic,
    )

    # execute the fp4 cudnn graph
    execute_cudnn_gemm_fp4_graph(
        graph, a, b, a_descale, b_descale, alpha, out, workspace_buffer, tactic=tactic
    )

    return out


@functools.lru_cache(maxsize=64)
def _cudnn_gemm_fp4_runner(tuning_config):
    """Build a CudnnFp4GemmRunner.

    Args:
        tuning_config: The FP4 tuning config currently used by ``mm_fp4``.
            The runner derives the effective mapper from
            ``AutoTuner.get_effective_map_to_tuning_buckets`` so any
            ``with autotune(tuning_buckets=..., round_up=...)`` overrides
            propagate into the cuDNN graph.

    Why this matters:
        cuDNN's override-shape feature builds one graph keyed by
        ``cache_m`` and reuses it for any runtime M (the real shape is
        passed through ``override_shapes`` at execute time).  Serving
        builds the tuned (engine, knobs) tactic at ``cache_m =
        map_to_tuning_buckets(M)``, the bucket the AutoTuner stored it
        under, so the two must share one mapper.  Tuning itself times
        tactics on a single shared graph (``_cudnn_override_cache_m``).

        The mapper need NOT satisfy ``mapper(M) >= M`` -- cuDNN
        override-shape accepts arbitrary ``cache_m`` and ``actual_m``
        in any order.
    """

    class CudnnFp4GemmRunner(TunableRunner):
        def __init__(self):
            super().__init__()
            self._tuning_config = tuning_config
            self._use_override_shape = _is_cudnn_override_shape_available()

        def _get_override_graph(
            self, a, b, alpha, out_dtype, block_size, use_nvfp4, tactic=-1, shared=False
        ):
            real_a_shape, _ = _get_real_fp4_shape_from_packed_uint8(a, packed_dim=-1)
            real_b_shape, _ = _get_real_fp4_shape_from_packed_uint8(b, packed_dim=-2)

            batch = real_a_shape[0]
            actual_m = real_a_shape[1]
            k = real_a_shape[2]
            n = real_b_shape[2]

            cache_m = _cudnn_override_cache_m(self._tuning_config, actual_m, shared)
            if shared:
                tactic = 0

            graph = _get_cudnn_override_graph(
                build_cudnn_gemm_fp4_graph_override_shape,
                tactic,
                batch=batch,
                n=n,
                k=k,
                ab_type=cudnn.data_type.FP4_E2M1,
                o_type=_torch_data_type_to_cudnn_data_type(out_dtype),
                block_size=block_size,
                device=a.device,
                alpha_is_not_none=alpha is not None,
                use_nvfp4=use_nvfp4,
                cache_m=cache_m,
            )
            return graph

        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            # inputs layout: a, b, a_descale, b_descale, alpha, out_dtype,
            #                out, block_size, use_nvfp4, workspace_buffer
            # All four values affect which cuDNN graph is built.
            _, _, _, _, alpha, out_dtype, out, block_size, use_nvfp4, _ = inputs
            return (out_dtype, block_size, use_nvfp4, alpha is not None)

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> List[tuple]:
            (
                a,
                b,
                a_descale,
                b_descale,
                alpha,
                out_dtype,
                out,
                block_size,
                use_nvfp4,
                workspace_buffer,
            ) = inputs

            if self._use_override_shape:
                graph = self._get_override_graph(
                    a, b, alpha, out_dtype, block_size, use_nvfp4, shared=True
                )
            else:
                real_a_shape, real_a_stride = _get_real_fp4_shape_from_packed_uint8(
                    a, packed_dim=-1
                )
                real_b_shape, real_b_stride = _get_real_fp4_shape_from_packed_uint8(
                    b, packed_dim=-2
                )
                batch = real_a_shape[0]
                expanded_a_descale_shape, expanded_a_descale_stride = (
                    _expand_block_scale_tensor_shape(a_descale, batch)
                )
                expanded_b_descale_shape, expanded_b_descale_stride = (
                    _expand_block_scale_tensor_shape(b_descale, batch)
                )

                # ALL exposes every heuristic plan (heur_mode A+B) to the
                # autotuner; HEURISTICS_CHOICE would collapse to a single
                # plan. Graph is @lru_cache'd, so all plans built once/shape.
                graph = build_cudnn_gemm_fp4_graph(
                    real_a_shape,
                    real_a_stride,
                    real_b_shape,
                    real_b_stride,
                    expanded_a_descale_shape,
                    expanded_a_descale_stride,
                    expanded_b_descale_shape,
                    expanded_b_descale_stride,
                    cudnn.data_type.FP4_E2M1,
                    _torch_data_type_to_cudnn_data_type(out_dtype),
                    block_size,
                    a.device,
                    alpha is not None,
                    use_nvfp4,
                    tactic=0,
                )

            return _cudnn_graph_engine_knob_tactics(graph)

        def validate_tactic(self, inputs: List[torch.Tensor], tactic) -> bool:
            return (
                type(tactic) is int and tactic == -1
            ) or _is_valid_cudnn_engine_knob_tactic(tactic)

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=-1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            (
                a,
                b,
                a_descale,
                b_descale,
                alpha,
                out_dtype,
                out,
                block_size,
                use_nvfp4,
                workspace_buffer,
            ) = inputs

            try:
                if self._use_override_shape:
                    graph = self._get_override_graph(
                        a,
                        b,
                        alpha,
                        out_dtype,
                        block_size,
                        use_nvfp4,
                        tactic=tactic,
                        shared=_times_on_shared_cudnn_graph(tactic),
                    )

                    execute_cudnn_gemm_fp4_graph_override_shape(
                        graph,
                        a,
                        b,
                        a_descale,
                        b_descale,
                        alpha,
                        out,
                        workspace_buffer,
                        tactic=tactic,
                    )
                else:
                    _cudnn_gemm_fp4(
                        a,
                        b,
                        a_descale,
                        b_descale,
                        alpha,
                        out_dtype,
                        out,
                        block_size,
                        use_nvfp4,
                        workspace_buffer,
                        tactic=tactic,
                    )
            except CudnnCaptureUnsafeError:
                raise
            except Exception as exc:
                # During autotuner profiling, report the failed tactic as
                # unsupported (the autotuner marks it inf and disqualifies it)
                # instead of silently timing tactic=-1 -- otherwise the
                # fallback's time is attributed to the requested tactic and a
                # tactic that never ran can win (raised in #3707 review).
                # Serving keeps the warn+fallback for robustness.
                if is_in_profile_measurement():
                    raise
                warnings.warn(
                    "cuDNN fp4 GEMM tactic failed; falling back to default "
                    f"tactic=-1. ({exc})",
                    stacklevel=2,
                )
                _cudnn_gemm_fp4(
                    a,
                    b,
                    a_descale,
                    b_descale,
                    alpha,
                    out_dtype,
                    out,
                    block_size,
                    use_nvfp4,
                    workspace_buffer,
                    tactic=-1,
                )

            return out

    return CudnnFp4GemmRunner()


_FP4_PACKED_DTYPES = frozenset({torch.uint8, get_native_fp4_dtype()})
_NVFP4_SCALE_DTYPES = frozenset({torch.float8_e4m3fn, torch.uint8})
_MXFP4_SCALE_DTYPES = frozenset({torch.uint8})
_MM_FP4_OUT_DTYPES = (torch.bfloat16, torch.float16)


def _check_mm_fp4_problem_size(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,  # unused
    block_size: int = 16,
    use_8x4_sf_layout: bool = False,  # unused
    backend: Literal[
        "cudnn", "trtllm", "cutlass", "cute-dsl", "b12x", "cake", "auto"
    ] = "auto",
    use_nvfp4: bool = True,
    enable_pdl: bool = True,  # unused
    batch_invariant: bool = False,  # unused
):
    # Generic checks
    ## pre-check the input tensor, block scale tensor and alpha tensor
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"mm_fp4 accepts 2d tensors, got {a.shape} and {b.shape}")
    if a.size(1) != b.size(0):
        raise ValueError(
            f"K dimension mismatch in mm_fp4. got a.shape[1] = {a.shape[1]}, b.shape[0] = {b.shape[0]}"
        )
    if a.dtype not in _FP4_PACKED_DTYPES or b.dtype not in _FP4_PACKED_DTYPES:
        raise ValueError(
            f"a and b must have float4_e2m1fn_x2 packed into uint8. "
            f"Got {a.dtype} and {b.dtype}."
        )
    scale_dtypes = _NVFP4_SCALE_DTYPES if use_nvfp4 else _MXFP4_SCALE_DTYPES
    if a_descale.dtype not in scale_dtypes or b_descale.dtype not in scale_dtypes:
        expected = (
            "NVFP4 E4M3 (float8_e4m3fn or uint8)"
            if use_nvfp4
            else "MXFP4 UE8M0 (uint8)"
        )
        raise ValueError(
            f"a_descale and b_descale must hold {expected} scales. "
            f"Got {a_descale.dtype} and {b_descale.dtype}."
        )
    if alpha is not None and alpha.dtype != torch.float:
        raise ValueError(f"alpha must be a float tensor, got {alpha.dtype}")
    if alpha is not None and (alpha_numel := alpha.numel()) != 1:
        if alpha_numel != a.size(0):
            raise ValueError(
                "alpha must be a scalar, or one scale per row of a for the "
                f"per-token path. Got {alpha_numel} for m={a.shape[0]}."
            )
        if backend not in ("auto", "cute-dsl", "cake"):
            raise ValueError(
                "per-token alpha is only implemented by the 'cute-dsl' and 'cake' "
                f"backends (SM100/SM103), got backend={backend!r}."
            )

    if out_dtype not in _MM_FP4_OUT_DTYPES:
        raise ValueError(
            f"Unsupported output dtype: {out_dtype}. "
            f"Only torch.bfloat16 and torch.float16 are supported for FP4 GEMM operations."
        )

    if use_nvfp4 and block_size != 16:
        raise ValueError("nvfp4 only supports block_size = 16.")
    if not use_nvfp4 and block_size != 32:
        raise ValueError("mxfp4 only supports block_size = 32.")

    return True


def _fp4_short_scale_message(
    name: str,
    have: int,
    need: int,
    rows: int,
    cols: int,
    a: torch.Tensor,
    b: torch.Tensor,
    block_size: int,
    a_is_128x4: bool,
) -> str:
    eight_by_four = name == "a_descale" and not a_is_128x4
    return (
        f"{name} has {have} bytes of storage behind its data pointer, but the "
        f"{'8x4' if eight_by_four else '128x4'} block-scale layout for this "
        f"call reads {need} ({rows} padded rows of {cols} scales, in the "
        f"quantizer's row-major orientation); the backend would read past the "
        f"tensor's end. Quantize with that layout (fp4_quantize's "
        f"{'is_sf_8x4_layout=True' if eight_by_four else 'default'}) rather "
        f"than passing a linear "
        f"({a.shape[0] if name == 'a_descale' else b.shape[1]}, "
        f"{a.shape[1] * 2 // block_size}) array of scales."
        + (
            ""
            if name == "a_descale"
            else " Pass B's scales transposed, as the quantizer's output .T."
        )
    )


# The scale checks run on every mm_fp4 call, once per backend asked in auto mode.
# On the passing path this one reads only the element count and size, storage
# size and offset (the transposed-copy check reads strides); messages are built
# on failure.
def _fp4_short_scale_check(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    block_size: int,
    a_is_128x4: bool,
    sf_m: int,
    sf_n: int,
    sf_k: int,
) -> Optional[str]:
    problems = None
    for name, t, rows in (
        ("a_descale", a_descale, sf_m),
        ("b_descale", b_descale, sf_n),
    ):
        size = t.element_size()
        have = (
            t.untyped_storage().nbytes() - t.storage_offset() * size if t.numel() else 0
        )
        need = rows * sf_k * size
        if have < need:
            problems = problems or []
            problems.append(
                _fp4_short_scale_message(
                    name, have, need, rows, sf_k, a, b, block_size, a_is_128x4
                )
            )
    return " ".join(problems) if problems else None


def _fp4_scale_matrix(t: torch.Tensor) -> torch.Tensor:
    # The 2-D matrix a scale tensor of another rank holds once its size-1
    # dimensions are dropped, such as a (1, r, c) or an (r, 1, c) tensor; the
    # tensor itself otherwise. Layout dims are at least 4, so squeeze() never
    # drops one of them. A backend that reads the bytes at the data pointer
    # reads such a tensor as it reads that matrix.
    if t.dim() != 2:
        matrix = t.squeeze()
        if matrix.dim() == 2:
            return matrix
    return t


def _fp4_transposed_copy(t: torch.Tensor, rows: int, cols: int) -> bool:
    # A contiguous (cols, rows) tensor, or a (rows, cols) tensor whose strides are
    # those of a transposed contiguous one. Layout dims are at least 4, so no size-1
    # dimension makes the stride test differ from t.t().is_contiguous().
    if t.dim() != 2 or rows == cols:
        return False
    if t.is_contiguous():
        return tuple(t.shape) == (cols, rows)
    return tuple(t.shape) == (rows, cols) and t.stride() == (1, rows)


def _fp4_short_scale_problem(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    block_size: int,
) -> Optional[str]:
    """Return a message when a block-scale tensor cannot hold the layout a backend reads.

    A 128x4 backend reads the scales from the data pointer, whatever the
    tensor's shape. It reads rows padded to a multiple of 128 and columns
    padded to a multiple of 4. A tensor with fewer bytes behind its data
    pointer is read past its end. That gives wrong values with no error, so
    such a tensor is rejected. A tensor with enough bytes passes, whatever its
    shape. The byte count cannot tell a linear array on a large enough buffer
    (for example m a multiple of 128) from the layout.

    Returns ``None`` when both scale tensors pass. Otherwise returns one message
    per rejected tensor, joined with spaces.
    """
    sf_m, sf_n, sf_k = _calculate_block_scale_dims(
        a.shape[0], b.shape[1], a.shape[1] * 2, block_size
    )
    return _fp4_short_scale_check(
        a, b, a_descale, b_descale, block_size, True, sf_m, sf_n, sf_k
    )


def _fp4_scale_byte_order_problem(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    block_size: int,
    a_is_128x4: bool = True,
) -> Optional[str]:
    """Describe a 128x4 block-scale tensor that is a transposed copy of the quantizer output.

    The CUTLASS, b12x and TRT-LLM backends, and CuTe DSL on SM100, read the scale
    tensors' bytes from the data pointer in the order fp4 quantization writes
    them. Each backend may impose additional layout requirements. For an
    accepted tensor, shape and strides do not change the bytes read. A copy
    that holds the same values in a different byte order gives a wrong result.
    Shape and strides identify two such copies of an ``(r, c)`` quantizer output
    when ``r != c``. One is a contiguous ``(c, r)`` tensor, a contiguous copy of
    the transpose. The other is an ``(r, c)`` tensor with transposed strides,
    that copy transposed back. The quantizer output reshaped to
    ``(c, r)`` looks the same as the first copy and is rejected too. This check
    looks only at 2-D shapes and strides. A tensor of another rank whose other
    dimensions have size 1, such as a batch of one, is checked as the 2-D matrix
    it holds; other layouts are left to the backend. A's scales
    are checked only when ``a_is_128x4``; TRT-LLM can take them in its 8x4
    layout.

    The storage check ``_fp4_short_scale_check`` runs first. It rejects a scale
    tensor with fewer bytes behind its data pointer than the backend reads,
    whatever its rank.
    One limit remains: a tensor of the full size with its scales in a different
    order looks the same in shape, strides and storage, so neither check can
    see it.

    Returns ``None`` when neither scale tensor is a transposed copy or too short,
    else a message.
    """
    sf_m, sf_n, sf_k = _calculate_block_scale_dims(
        a.shape[0], b.shape[1], a.shape[1] * 2, block_size
    )
    short = _fp4_short_scale_check(
        a,
        b,
        a_descale,
        b_descale,
        block_size,
        a_is_128x4,
        sf_m if a_is_128x4 else (a.shape[0] + 7) // 8 * 8,
        sf_n,
        sf_k,
    )
    if short is not None:
        return short
    a_matrix = _fp4_scale_matrix(a_descale)
    b_matrix = _fp4_scale_matrix(b_descale)
    problems = []
    if a_is_128x4 and _fp4_transposed_copy(a_matrix, sf_m, sf_k):
        problems.append(
            "a_descale must hold the block scales in the order fp4 quantization of A "
            "writes them; pass them as returned. Got shape "
            f"{tuple(a_descale.shape)} with stride {tuple(a_descale.stride())}, the "
            "layout a transposed copy of the scales has."
        )
    if _fp4_transposed_copy(b_matrix, sf_n, sf_k):
        problems.append(
            "b_descale must hold the block scales in the order fp4 quantization of B "
            "writes them; pass the transpose of the (n, k // block_size) quantizer "
            "output as a view (that output's .T). Got shape "
            f"{tuple(b_descale.shape)} with stride {tuple(b_descale.stride())}, the "
            "layout a transposed copy of the scales has."
        )
    return " ".join(problems) if problems else None


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 110, 120, 121])
def _cudnn_gemm_fp4_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    block_size: int = 16,
    use_8x4_sf_layout: bool = False,
    backend: Literal["cudnn", "trtllm", "cutlass", "cute-dsl", "b12x", "auto"] = "auto",
    use_nvfp4: bool = True,
    enable_pdl: bool = True,  # unused
    batch_invariant: bool = False,  # unused
):
    """Return whether the cuDNN backend can run this ``mm_fp4`` call.

    The 8x4 scale-factor layout raises for any backend. Otherwise, with
    ``backend="cudnn"`` an unsupported call raises: the library's errors when
    cuDNN or its FP4 support is missing, and ``ValueError`` when a 2-D
    block-scale tensor does not match the 128x4 layout. With ``backend="auto"``
    such a call returns False, so another backend is chosen.
    """
    if use_8x4_sf_layout:
        raise ValueError("Only TRTLLM FP4 GEMM supports 8x4 scale factor layout.")
    if get_compute_capability(a.device)[0] == 8:  # SM8x runs its dense GEMM, not cuDNN
        return True

    if a.stride(-1) != 1 or b.stride(-2) != 1:
        if backend == "cudnn":
            raise ValueError(
                "mm_fp4 with backend='cudnn' requires packed FP4 operands to have "
                "unit stride along K (a.stride(-1) == 1 and b.stride(-2) == 1), "
                f"got {a.shape=}, {a.stride()=}, {b.shape=}, {b.stride()=}."
            )
        return False

    if (
        out is not None
        and not out.is_contiguous()
        and not _is_cudnn_override_shape_available()
    ):
        if backend == "cudnn":
            raise ValueError(
                "mm_fp4 with backend='cudnn' requires contiguous out when cuDNN < 9.23.1."
            )
        return False

    if not _cudnn_available_or_raise_for_backend(backend):
        return False

    try:
        _check_cudnn_fp4_availability()
    except RuntimeError:
        if backend == "cudnn":
            raise
        return False

    # cuDNN builds a batched descriptor with _expand_block_scale_tensor_shape.
    if a_descale.ndim not in (2, 3) or b_descale.ndim not in (2, 3):
        raise ValueError("cuDNN mm_fp4 requires 2D or 3D block scales.")

    if _match_sm_version(a.device, ["120", "121"]):
        if not use_nvfp4 and cudnn.backend_version() < 91400:
            if backend != "cudnn":
                return False
            raise LibraryError(CUDNN_FP4_MXFP4_SM120_CUDNN_VERSION_ERROR)
        _check_sm12x_blockscaled_alignment("cudnn", a, b, a_descale, b_descale, out)

    # cuDNN reads the scale bytes at the data pointer as a 128x4 layout. A linear
    # 2-D array or a short 3-D tensor holds fewer bytes than that, so cuDNN reads
    # past its end and gives wrong values with no error. The shape check below
    # looks only at 2-D tensors and 3-D tensors with a batch of one. The storage
    # check _fp4_short_scale_problem runs before it and catches a short tensor of
    # any rank. It also
    # catches linear scales whose buffer holds fewer bytes than the 128x4
    # block-scale layout reads. At k = 512 a row holds 512 / 16 = 32 one-byte
    # scales. At m = 120 nvfp4_quantize's linear scales hold 120 x 32 = 3840
    # bytes and are caught. At m = 128 they hold 128 x 32 = 4096 bytes, as many
    # as the layout reads, and pass the check. When the check catches a tensor,
    # the call raises with backend="cudnn"; in auto mode this requirement returns
    # False instead, so cuDNN is skipped.
    short = _fp4_short_scale_problem(a, b, a_descale, b_descale, block_size)
    if short is not None:
        if backend != "cudnn":
            return False
        raise ValueError(short)

    # cuDNN builds its block-scale descriptors from the scale tensors' shapes and
    # reads their bytes in the 128x4-swizzled order that fp4 quantization writes.
    # A's scales must therefore be the quantizer's output as returned, and B's
    # the transposed view of the quantizer's (n, k // block_size) output. The
    # untransposed B tensor (wrong shape) and a re-laid-out copy of either
    # (right shape, wrong byte order) are not rejected by cuDNN and give wrong
    # results or fault the device. Each 2-D scale tensor is checked on its own,
    # and a 3-D tensor with a batch of one as its 2-D matrix: cuDNN builds the
    # same descriptor for both.
    if a.dim() == 2:
        m, k, n = a.shape[0], a.shape[1] * 2, b.shape[1]
        sf_m, sf_n, sf_k = _calculate_block_scale_dims(m, n, k, block_size)
        a_matrix = (
            a_descale[0]
            if a_descale.dim() == 3 and a_descale.shape[0] == 1
            else a_descale
        )
        b_matrix = (
            b_descale[0]
            if b_descale.dim() == 3 and b_descale.shape[0] == 1
            else b_descale
        )
        a_bad_shape = a_matrix.dim() == 2 and tuple(a_matrix.shape) != (sf_m, sf_k)
        a_bad_order = (
            a_matrix.dim() == 2
            and not a_bad_shape
            and tuple(a_matrix.stride()) != (sf_k, 1)
        )
        b_bad_shape = b_matrix.dim() == 2 and tuple(b_matrix.shape) != (sf_k, sf_n)
        b_bad_order = (
            b_matrix.dim() == 2
            and not b_bad_shape
            and tuple(b_matrix.stride()) != (1, sf_k)
        )
        if a_bad_shape or a_bad_order or b_bad_shape or b_bad_order:
            if backend != "cudnn":
                return False
            problems = []
            if a_bad_shape or b_bad_shape:
                problems.append(
                    "cuDNN FP4 GEMM expects 128x4-layout block scales with a_descale "
                    f"of shape {(sf_m, sf_k)} and b_descale of shape {(sf_k, sf_n)} "
                    f"for m={m}, n={n}, k={k}, block_size={block_size}; got "
                    f"{tuple(a_descale.shape)} and {tuple(b_descale.shape)}. If "
                    "b_descale comes from fp4 quantization of B (n, k), pass its "
                    "transpose."
                )
            if a_bad_order:
                problems.append(
                    "cuDNN FP4 GEMM reads a_descale in the byte order that fp4 "
                    "quantization of A writes, so a_descale must be those scales "
                    f"as returned, with stride {(sf_k, 1)}; got stride "
                    f"{tuple(a_matrix.stride())}. Pass the quantized scales "
                    "unchanged, not a re-laid-out copy."
                )
            if b_bad_order:
                problems.append(
                    "cuDNN FP4 GEMM reads b_descale in the byte order that fp4 "
                    "quantization of B (n, k) writes, so b_descale must be the "
                    f"transposed view of those scales, with stride {(1, sf_k)}; got "
                    f"stride {tuple(b_matrix.stride())}. Pass the transpose of the "
                    "quantizer output as a view (that output's .T)."
                )
            raise ValueError(" ".join(problems))

    return True


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
def _trtllm_gemm_fp4_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,  # unused
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,  # unused
    block_size: int = 16,
    use_8x4_sf_layout: bool = False,
    backend: Literal["cudnn", "trtllm", "cutlass", "cute-dsl", "b12x", "auto"] = "auto",
    use_nvfp4: bool = True,
    enable_pdl: bool = True,  # unused
    batch_invariant: bool = False,  # unused
):
    if not use_nvfp4:
        raise ValueError("Only cudnn and auto FP4 GEMM supports mxfp4 quantization.")
    if out_dtype != torch.bfloat16:
        raise ValueError(
            f"Unsupported output dtype: {out_dtype}. "
            f"Only torch.bfloat16 is supported for TRTLLM FP4 GEMM operations."
        )
    # B's scales are 128x4 in both modes; A's are 8x4 when use_8x4_sf_layout is set
    problem = _fp4_scale_byte_order_problem(
        a,
        b,
        a_descale,
        b_descale,
        block_size,
        a_is_128x4=not use_8x4_sf_layout,
    )
    if problem is not None:
        if backend != "trtllm":
            return False
        raise ValueError(f"TRTLLM FP4 GEMM: {problem}")
    return True


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 110, 120, 121])
def _cutlass_gemm_fp4_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,  # unused
    out_dtype: torch.dtype = torch.bfloat16,  # unused
    out: Optional[torch.Tensor] = None,
    block_size: int = 16,
    use_8x4_sf_layout: bool = False,
    backend: Literal["cudnn", "trtllm", "cutlass", "cute-dsl", "b12x", "auto"] = "auto",
    use_nvfp4: bool = True,
    enable_pdl: bool = True,  # unused
    batch_invariant: bool = False,  # unused
):
    if use_8x4_sf_layout:
        raise ValueError("Only TRTLLM FP4 GEMM supports 8x4 scale factor layout.")
    if not use_nvfp4:
        raise ValueError("Only cudnn and auto FP4 GEMM supports mxfp4 quantization.")
    # On SM12x, require N (b.shape[1]) to be a multiple of 8, K (2 * a.shape[1])
    # a multiple of 32 and uint8-packed operands (not torch.float4_e2m1fn_x2).
    # a, b, a_descale, b_descale and a given out must start at 16-byte aligned
    # addresses. The layout of a and b is checked below, on every arch. On the
    # RTX 5090, calls outside these limits failed at kernel launch. An a, b,
    # a_descale or b_descale offset by 1 or 8
    # bytes, or a bfloat16 out offset by 2, 4 or 8 bytes, raised an
    # illegal-instruction CUDA error, which leaves the CUDA context unusable.
    # Rejecting these calls here removes CUTLASS from auto's candidates for the
    # call. An explicit backend="cutlass" call gets a ValueError instead.
    # mm_fp4 returns an empty batch (no rows in a) before any launch, so these
    # limits do not apply to it.
    if get_compute_capability(a.device)[0] == 12 and a.shape[0] != 0:
        # Reject the native FP4 dtype, which the binding does not take.
        native_fp4 = getattr(torch, "float4_e2m1fn_x2", None)
        if native_fp4 is not None and native_fp4 in (a.dtype, b.dtype):
            raise ValueError(
                "The SM12x CUTLASS FP4 GEMM backend requires uint8-packed FP4 "
                f"operands, got {a.dtype} and {b.dtype}."
            )
        if b.shape[1] % 8 != 0:
            raise ValueError(
                "The SM12x CUTLASS FP4 GEMM backend requires N to be a multiple of 8."
            )
        if (a.shape[1] * 2) % 32 != 0:
            raise ValueError(
                "The SM12x CUTLASS FP4 GEMM backend requires K to be a multiple of 32."
            )
        if a.data_ptr() % 16 or b.data_ptr() % 16:
            raise ValueError(
                "The SM12x CUTLASS FP4 GEMM backend requires a and b to start at "
                "16-byte aligned addresses."
            )
        if out is not None and out.data_ptr() % 16:
            raise ValueError(
                "The SM12x CUTLASS FP4 GEMM backend requires out to start at a "
                "16-byte aligned address."
            )
        if a_descale.data_ptr() % 16 or b_descale.data_ptr() % 16:
            raise ValueError(
                "The SM12x CUTLASS FP4 GEMM backend requires a_descale and "
                "b_descale to start at 16-byte aligned addresses."
            )
    if out is not None and not out.is_contiguous():
        raise ValueError(
            "The CUTLASS FP4 GEMM backend requires a contiguous output tensor."
        )
    # The binding refuses a strided a or b (b.T) on every arch. Report it here so
    # backend="auto" moves on to a backend that serves the view.
    if not _is_contiguous_a_column_major_b(a, b):
        if backend != "cutlass":
            return False
        raise ValueError(
            "The CUTLASS FP4 GEMM backend requires a contiguous (M, K) tensor "
            "and a column-major (K, N) tensor."
        )
    problem = _fp4_scale_byte_order_problem(a, b, a_descale, b_descale, block_size)
    if problem is not None:
        if backend != "cutlass":
            return False
        raise ValueError(f"CUTLASS FP4 GEMM: {problem}")

    # The SM10x/SM11x bindings require contiguous scale tensors. The runner
    # reverses B's scale dimensions before handing it to the binding.
    if get_compute_capability(a.device)[0] in (10, 11):
        b_scale_for_binding = b_descale.permute(tuple(reversed(range(b_descale.ndim))))
        if not a_descale.is_contiguous() or not b_scale_for_binding.is_contiguous():
            if backend != "cutlass":
                return False
            raise ValueError(
                "The CUTLASS FP4 GEMM backend on SM10x/SM11x requires contiguous "
                "a_descale and b_descale.T."
            )
    return True


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 120, 121])
def _cute_dsl_gemm_fp4_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,  # unused
    out: Optional[torch.Tensor] = None,  # unused
    block_size: int = 16,
    use_8x4_sf_layout: bool = False,
    backend: Literal["cudnn", "trtllm", "cutlass", "cute-dsl", "b12x", "auto"] = "auto",
    use_nvfp4: bool = True,
    enable_pdl: bool = True,  # unused
    batch_invariant: bool = False,  # unused
):
    major, minor = get_compute_capability(a.device)
    if major * 10 + minor in (120, 121):
        if backend == "auto":
            return False
        from .kernels.sm12x_cute.runner import check_requirement

        _check_cute_dsl_availability()
        _check_cute_dsl_arch(a.device)
        return check_requirement(
            a,
            b,
            a_descale,
            b_descale,
            alpha,
            out_dtype,
            out,
            block_size,
            use_nvfp4,
            use_8x4_sf_layout,
        )

    # cute_dsl backend requires 128x4 scale factor layout.
    # The kernel internally uses CUTLASS BlockScaledBasicChunk which expects
    # M/N padded to 128, K padded to 4 -- matching FlashInfer's quantization
    # preparation for 128x4 layout.
    if use_8x4_sf_layout:
        raise ValueError("cute_dsl FP4 GEMM only supports 128x4 scale factor layout.")
    if b.shape[1] % 8 != 0:
        if backend != "cute-dsl":
            return False
        raise ValueError(f"CuTe-DSL FP4 GEMM requires N % 8 == 0, got n={b.shape[1]}")
    # The kernels read a and b through their base pointers as a compact (m, k)
    # matrix and a compact column-major (k, n) matrix, so a strided view would
    # be read as the wrong elements.
    if not _is_contiguous_a_column_major_b(a, b):
        if backend != "cute-dsl":
            return False
        raise ValueError(
            "CuTe-DSL FP4 GEMM requires a contiguous (M, K) tensor and a "
            "column-major (K, N) tensor."
        )
    if _is_per_token_alpha(alpha):
        if major * 10 + minor not in _CUTE_DSL_PER_TOKEN_ALPHA_CCS:
            if backend != "cute-dsl":
                return False
            raise ValueError(
                "CuTe-DSL FP4 GEMM per-token alpha is implemented on SM100/SM103 "
                f"only, got SM{major}{minor}."
            )
    problem = _fp4_scale_byte_order_problem(a, b, a_descale, b_descale, block_size)
    if problem is not None:
        if backend != "cute-dsl":
            return False
        raise ValueError(f"CuTe-DSL FP4 GEMM: {problem}")
    _check_cute_dsl_availability()
    if major != 8:  # SM8x generates no CuTe-DSL code
        _check_cute_dsl_arch(a.device)
    return True


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
def _cutedsl_low_latency_gemm_fp4_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,  # unused
    out_dtype: torch.dtype = torch.bfloat16,  # unused
    out: Optional[torch.Tensor] = None,  # unused
    block_size: int = 16,
    use_8x4_sf_layout: bool = False,
    backend: Literal["cutedsl_low_latency", "auto"] = "auto",
    use_nvfp4: bool = True,
    enable_pdl: bool = True,  # unused
    batch_invariant: bool = False,  # unused
):
    if use_8x4_sf_layout:
        if backend != "cutedsl_low_latency":
            return False
        raise ValueError("cutedsl_low_latency FP4 GEMM requires 128x4 scale tensors")
    if not a.is_contiguous() or b.stride() != (1, b.shape[0]):
        if backend != "cutedsl_low_latency":
            return False
        raise ValueError(
            "cutedsl_low_latency FP4 GEMM requires a contiguous (M, K) "
            "tensor and a column-major (K, N) tensor"
        )
    real_k = a.shape[1] * 2
    k_alignment = 64 if use_nvfp4 else 128
    if a.shape[0] > 8 or real_k % k_alignment != 0:
        if backend != "cutedsl_low_latency":
            return False
        raise ValueError(
            f"cutedsl_low_latency FP4 GEMM requires M <= 8 and K divisible by {k_alignment}"
        )
    problem = _fp4_scale_byte_order_problem(a, b, a_descale, b_descale, block_size)
    if problem is not None:
        if backend != "cutedsl_low_latency":
            return False
        raise ValueError(f"cutedsl_low_latency FP4 GEMM: {problem}")
    if not _check_cutedsl_low_latency_scale_alignment(
        "cutedsl_low_latency FP4 GEMM",
        a_descale,
        b_descale,
        return_false=(backend != "cutedsl_low_latency"),
    ):
        return False
    return True


@supported_compute_capability([120, 121])
def _b12x_gemm_fp4_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,  # unused
    out_dtype: torch.dtype = torch.bfloat16,  # unused
    out: Optional[torch.Tensor] = None,
    block_size: int = 16,
    use_8x4_sf_layout: bool = False,
    backend: Literal["cudnn", "trtllm", "cutlass", "cute-dsl", "b12x", "auto"] = "auto",
    use_nvfp4: bool = True,
    enable_pdl: bool = True,  # unused
    batch_invariant: bool = False,  # unused
):
    cuda_version = get_cuda_version()
    min_cuda_version = _MIN_B12X_CUDA_VERSION if use_nvfp4 else Version("13.0")
    if cuda_version < min_cuda_version:
        raise ValueError(
            f"b12x {'NVFP4' if use_nvfp4 else 'MXFP4'} GEMM requires "
            f"CUDA {min_cuda_version} or later. "
            f"Current CUDA version: {cuda_version}."
        )
    if use_8x4_sf_layout:
        raise ValueError("b12x FP4 GEMM only supports 128x4 scale factor layout.")
    # K floor is 32 (TMA assumed_align=16 on K-major packed FP4), not tile_k=128: the
    # mainloop predicates the partial tile, so ragged K (192) works. Mirror can_implement.
    real_k = a.shape[1] * 2
    if real_k % 32 != 0:
        if backend != "b12x":
            return False  # let "auto" fall back to cutlass/cudnn
        raise ValueError(
            "b12x FP4 GEMM requires the contraction dim K to be a multiple of 32 "
            f"(TMA 16-byte alignment). Got K={real_k}."
        )
    _check_sm12x_blockscaled_alignment("b12x", a, b, a_descale, b_descale, out)
    problem = _fp4_scale_byte_order_problem(a, b, a_descale, b_descale, block_size)
    if problem is not None:
        if backend != "b12x":
            return False
        raise ValueError(f"b12x FP4 GEMM: {problem}")
    _check_cute_dsl_availability()
    return True


# Keyed by device, dtypes, launch options, and tactic.
_CUTEDSL_LOW_LATENCY_BLOCK_SCALED_KERNEL_CACHE: dict[tuple, Callable] = {}

# Default autotune candidate count of the cutedsl_low_latency runner; 0 profiles
# every enumerated tactic.
_CUTEDSL_LOW_LATENCY_DEFAULT_MAX_TACTICS = 16
# Pipeline depths the shortlist keeps, in priority order. The winner is decided
# by split_k; at the default CTA-K, depths 4-12 time within a few percent.
_CUTEDSL_LOW_LATENCY_SHORTLIST_STAGES = (4, 8, 6, 12)


def _cutedsl_low_latency_max_tactics() -> int:
    """``FLASHINFER_CUTEDSL_LOW_LATENCY_MAX_TACTICS``; 0 is full search.

    The global ``FLASHINFER_AUTOTUNE_MAX_CANDIDATES=0`` switch also means
    full search, so it overrides this runner's own budget: profiling only
    the shortlist while the tuning cache records a full-search winner would
    suppress a later full-search retune.
    """
    if autotune_max_candidates() is None:
        return 0
    budget = int(
        os.environ.get(
            "FLASHINFER_CUTEDSL_LOW_LATENCY_MAX_TACTICS",
            str(_CUTEDSL_LOW_LATENCY_DEFAULT_MAX_TACTICS),
        )
    )
    if budget < 0:
        raise ValueError("cutedsl_low_latency tactic budget must be nonnegative")
    return budget


def _cutedsl_low_latency_shortlist(
    tactics: list[tuple[int, int, int, int]], budget: int
) -> list[tuple[int, int, int, int]]:
    """At most ``budget`` of ``tactics``: the untuned default (``tactics[0]``),
    then every split_k at the default's CTA-K for each depth in
    ``_CUTEDSL_LOW_LATENCY_SHORTLIST_STAGES``.

    A list within the budget is returned as is, so a caller that narrows
    ``autotune_tactics`` (e.g. to one pinned tactic) keeps its list.
    """
    if budget == 0 or len(tactics) <= budget:
        return tactics
    default = tactics[0]
    rank = {stages: i for i, stages in enumerate(_CUTEDSL_LOW_LATENCY_SHORTLIST_STAGES)}
    kept = sorted(
        (t for t in tactics if t[0] == default[0] and t[1] in rank and t != default),
        key=lambda t: (rank[t[1]], t[3]),
    )
    return [default, *kept][:budget]


# These kernels run a few microseconds, so single-launch samples tie at timer
# resolution and the first of the tied tactics wins. As mm_mxfp8 does, time a
# chain of 16 cold-L2 launches, each on its own lane of the weights and scales.
def _cutedsl_low_latency_chain_timing(
    config: TuningConfig, b_index: int, b_descale_index: int
) -> TuningConfig:
    return replace(
        config,
        use_cuda_graph=True,
        use_cold_l2_graph_replay=True,
        use_cold_l2_cache=True,
        cold_chain_launches=16,
        profile_arena_input_indices=(b_index, b_descale_index),
    )


# mm_fp8 and the blockscaled TGV path pass (b, a, b_descale, ...).
_CUTEDSL_LOW_LATENCY_TUNING_CONFIG = _cutedsl_low_latency_chain_timing(
    TuningConfig(), 0, 2
)


@functools.lru_cache(maxsize=64)
def _cutedsl_low_latency_blockscaled_gemm_runner(
    sm_version: int,
    enable_pdl: bool,
) -> TunableRunner:
    """Create a runner for low-latency block-scaled GEMM tactics."""
    import cutlass
    import cutlass.cute as cute
    import cuda.bindings.driver as cuda_driver
    from cutlass.cute.runtime import make_fake_stream, make_ptr

    from .kernels.cute_dsl.low_latency_blockscaled_gemm import (
        LowLatencyBlockscaledGemmKernel,
        autotune_tactics,
    )
    from ..cute_dsl.utils import torch_to_cutlass_dtype

    def gmem_ptr(dtype, address, align):
        return make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)

    def prepare_inputs(inputs):
        if len(inputs) == 7:
            a, b, a_descale, b_descale, _, out, workspace = inputs
            native_inputs = [
                b.T,
                a,
                b_descale,
                a_descale,
                out.T,
                workspace,
                (b.shape[1], a.shape[0], a.shape[1], 1),
                None,
                None,
            ]
            dtypes = (
                torch_to_cutlass_dtype(b.dtype),
                torch_to_cutlass_dtype(a.dtype),
                cutlass.Float8E8M0FNU,
                32,
            )
        elif len(inputs) == 10:
            a, b, a_descale, b_descale, alpha, _, out, block_size, _, workspace = inputs
            native_inputs = [
                b.T,
                a,
                b_descale,
                a_descale,
                out.T,
                workspace,
                (b.shape[1], a.shape[0], a.shape[1] * 2, 1),
                alpha,
                None,
            ]
            dtypes = (
                cutlass.Float4E2M1FN,
                cutlass.Float4E2M1FN,
                cutlass.Float8E4M3FN if block_size == 16 else cutlass.Float8E8M0FNU,
                block_size,
            )
        else:
            native_inputs = inputs
            a, b, a_descale, *_ = inputs

            def operand_dtype(tensor):
                return (
                    cutlass.Float4E2M1FN
                    if tensor.dtype == get_native_fp4_dtype()
                    else torch_to_cutlass_dtype(tensor.dtype)
                )

            sf_cutlass_dtype = (
                cutlass.Float8E8M0FNU
                if a_descale.dtype == torch.float8_e8m0fnu
                else torch_to_cutlass_dtype(a_descale.dtype)
            )
            dtypes = (
                operand_dtype(a),
                operand_dtype(b),
                sf_cutlass_dtype,
                16 if sf_cutlass_dtype is cutlass.Float8E4M3FN else 32,
            )

        out_dtype = native_inputs[4].dtype
        return native_inputs, (*dtypes, torch_to_cutlass_dtype(out_dtype), out_dtype)

    def valid_tactics(prepared_inputs, dtypes):
        _, _, _, _, _, _, problem_mnkl, _, _ = prepared_inputs
        a_dtype, b_dtype, sf_dtype, sf_vec_size, c_dtype, _ = dtypes
        _, n, _, _ = problem_mnkl
        if sm_version not in (100, 103, 107) or n > 8:
            return []
        return autotune_tactics(
            problem_mnkl,
            a_dtype,
            b_dtype,
            sf_dtype,
            sf_vec_size,
            c_dtype,
        )

    class CutedslLowLatencyBlockscaledGemmRunner(TunableRunner):
        """TunableRunner for CuTe DSL low-latency block-scaled dense GEMM.

        Tactics are tuples:
            (cta_k, num_ab_stage, num_sfb_tmem_stage, split_k)
        where:
            - cta_k: number of threads per CTA
            - num_ab_stage: number of stages in the AB stage
            - num_sfb_tmem_stage: number of stages in the SFB stage
            - split_k: whether to split the K dimension
        """

        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            inputs, dtypes = prepare_inputs(inputs)
            *_, alpha_tensor, bias_tensor = inputs
            return (
                *dtypes,
                enable_pdl,
                alpha_tensor is not None,
                bias_tensor is not None,
            )

        def get_tactic_cache_key(self, inputs: List[torch.Tensor]) -> tuple:
            # The budget trims get_valid_tactics() without changing the runner's
            # identity; a winner tuned under one budget must not serve another.
            budget = _cutedsl_low_latency_max_tactics()
            if budget == 0:
                return ("max_tactics", 0)
            return (
                "max_tactics",
                budget,
                "stages",
                _CUTEDSL_LOW_LATENCY_SHORTLIST_STAGES,
            )

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> list[tuple[int, int, int, int]]:
            # forward() still accepts every enumerated tactic and keeps its
            # untuned default; only the profiled candidates are trimmed.
            return _cutedsl_low_latency_shortlist(
                valid_tactics(*prepare_inputs(inputs)),
                _cutedsl_low_latency_max_tactics(),
            )

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=None,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            inputs, dtypes = prepare_inputs(inputs)
            tactics = valid_tactics(inputs, dtypes)
            (
                a_cutlass_dtype,
                b_cutlass_dtype,
                sf_cutlass_dtype,
                sf_vec_size,
                c_cutlass_dtype,
                out_dtype,
            ) = dtypes
            (
                a,
                b,
                a_descale,
                b_descale,
                out,
                workspace_buffer,
                problem_mnkl,
                alpha_tensor,
                bias_tensor,
            ) = inputs
            if tactic is None or tactic == -1:
                if not tactics:
                    raise ValueError(
                        "The low-latency block-scaled GEMM kernel cannot "
                        f"implement problem {problem_mnkl}"
                    )
                tactic = tactics[0]
            elif tactic not in tactics:
                raise ValueError(f"Invalid low-latency GEMM tactic: {tactic}")

            m, n, _, batch_size = problem_mnkl
            cta_k, num_ab_stage, num_sfb_tmem_stage, split_k = tactic
            is_kernel_output = (
                batch_size == 1
                and out.dtype == out_dtype
                and out.shape == (m, n)
                and out.stride() == (1, m)
            ) or (
                out.dtype == out_dtype
                and out.shape == (m, n, batch_size)
                and out.stride() == (1, m, m * n)
            )
            if is_kernel_output:
                kernel_out = out
                copy_back = False
            else:
                required_bytes = (
                    m * n * batch_size * torch.empty((), dtype=out_dtype).element_size()
                )
                if required_bytes > workspace_buffer.numel():
                    raise ValueError(
                        "low-latency block-scaled GEMM needs "
                        f"{required_bytes} bytes of output workspace, but only "
                        f"{workspace_buffer.numel()} bytes are available"
                    )
                output_storage = workspace_buffer[:required_bytes].view(out_dtype)
                kernel_out = torch.as_strided(
                    output_storage,
                    (m, n, batch_size),
                    (1, m, m * n),
                )
                copy_back = True

            a_ptr = gmem_ptr(a_cutlass_dtype, a.data_ptr(), 16)
            b_ptr = gmem_ptr(b_cutlass_dtype, b.data_ptr(), 16)
            sfa_ptr = gmem_ptr(sf_cutlass_dtype, a_descale.data_ptr(), 16)
            sfb_ptr = gmem_ptr(sf_cutlass_dtype, b_descale.data_ptr(), 16)
            c_ptr = gmem_ptr(c_cutlass_dtype, kernel_out.data_ptr(), 16)
            scale_tensor = None
            scale_ptr = None
            if alpha_tensor is not None:
                scale_tensor = _prepare_alpha_for_launch(alpha_tensor, a.device).to(
                    device=a.device, dtype=torch.float32
                )
                scale_ptr = gmem_ptr(cutlass.Float32, scale_tensor.data_ptr(), 4)
            bias_ptr = None
            if bias_tensor is not None:
                if bias_tensor.shape != (m,) or bias_tensor.dtype != out_dtype:
                    raise ValueError(
                        f"bias must have shape ({m},) and dtype {out_dtype}"
                    )
                bias_ptr = gmem_ptr(
                    c_cutlass_dtype,
                    bias_tensor.data_ptr(),
                    bias_tensor.element_size(),
                )
            problem_mnkl_cute = tuple(cutlass.Int32(x) for x in problem_mnkl)
            stream = cuda_driver.CUstream(
                torch.cuda.current_stream(a.device).cuda_stream
            )

            cache_key = (
                get_device_index(a.device),
                a_cutlass_dtype,
                b_cutlass_dtype,
                sf_cutlass_dtype,
                sf_vec_size,
                c_cutlass_dtype,
                enable_pdl,
                scale_tensor is not None,
                bias_tensor is not None,
                tactic,
            )
            compiled_gemm = _CUTEDSL_LOW_LATENCY_BLOCK_SCALED_KERNEL_CACHE.get(
                cache_key
            )
            if compiled_gemm is None:
                fake_a_ptr = gmem_ptr(a_cutlass_dtype, 16, 16)
                fake_b_ptr = gmem_ptr(b_cutlass_dtype, 16, 16)
                fake_sfa_ptr = gmem_ptr(sf_cutlass_dtype, 16, 16)
                fake_sfb_ptr = gmem_ptr(sf_cutlass_dtype, 16, 16)
                fake_c_ptr = gmem_ptr(c_cutlass_dtype, 16, 16)
                fake_scale_ptr = (
                    gmem_ptr(cutlass.Float32, 16, 4)
                    if scale_tensor is not None
                    else None
                )
                fake_bias_ptr = (
                    gmem_ptr(c_cutlass_dtype, 16, bias_tensor.element_size())
                    if bias_tensor is not None
                    else None
                )
                dummy_mnkl = tuple(cutlass.Int32(x) for x in (128, 8, cta_k, 1))
                gemm = LowLatencyBlockscaledGemmKernel(
                    acc_dtype=cutlass.Float32,
                    mma_tiler_mnk=(128, 8, cta_k),
                    num_ab_stage=num_ab_stage,
                    num_sfb_tmem_stage=num_sfb_tmem_stage,
                    sf_vec_size=sf_vec_size,
                    use_pdl=enable_pdl,
                    split_k=split_k,
                    use_scale=scale_tensor is not None,
                    use_bias=bias_tensor is not None,
                )
                from ..gdn_kernels.cute_dsl_cache_naming import make_kernel_name
                from ..jit.cute_dsl_core import build_and_load_cute_dsl_kernel
                from .kernels import epilogue_utils
                from .kernels.cute_dsl import low_latency_blockscaled_gemm

                # The on-disk name is the rest of cache_key: its device
                # (cache_key[0]) only selects the compile target, which the
                # module directory keys. The bias pointer's alignment is its
                # element size, which c_cutlass_dtype determines. Persisted as
                # a plain object file (no TVM-FFI): the kernel is launched
                # with CuTe pointers, which the reloaded function accepts.
                with torch.cuda.device(a.device):
                    compiled_gemm = build_and_load_cute_dsl_kernel(
                        "gemm_low_latency_blockscaled",
                        make_kernel_name("gemm", *cache_key[1:]),
                        lambda: cute.compile(
                            gemm,
                            fake_a_ptr,
                            fake_sfa_ptr,
                            fake_b_ptr,
                            fake_sfb_ptr,
                            fake_c_ptr,
                            fake_scale_ptr,
                            fake_bias_ptr,
                            dummy_mnkl,
                            make_fake_stream(),
                        ),
                        extra_key_files=(
                            low_latency_blockscaled_gemm.__file__,
                            epilogue_utils.__file__,
                            __file__,
                        ),
                        enable_tvm_ffi=False,
                    )
                _CUTEDSL_LOW_LATENCY_BLOCK_SCALED_KERNEL_CACHE[cache_key] = (
                    compiled_gemm
                )

            compiled_gemm(
                a_ptr,
                sfa_ptr,
                b_ptr,
                sfb_ptr,
                c_ptr,
                scale_ptr,
                bias_ptr,
                problem_mnkl_cute,
                stream,
            )

            if copy_back:
                if batch_size == 1:
                    out.copy_(kernel_out[:, :, 0])
                else:
                    out.view(batch_size, m, n).copy_(kernel_out.permute(2, 0, 1))
            return out

    return CutedslLowLatencyBlockscaledGemmRunner()


# Module-level kernel cache for CuTe DSL GEMM, shared across runner instances.
# Keyed by (sf_vec_size, mma_tiler_mn, cluster_shape_mn, swap_ab, use_prefetch,
#            kernel_type, use_tma_store, enable_pdl, out_dtype).
_CUTE_DSL_MM_FP4_KERNEL_CACHE: dict[tuple, tuple] = {}

# Deep-K persistent tactic: 8 MMA K instructions per stage (K tile 512 for FP4)
# instead of 4, so every TMA row fetch is 256 B. Carried in the use_tma_store
# slot of an "sm100" tactic. Wins for narrow (<= 32) token tiles once the
# weight grid is about a wave or more (>= _SM100_DEEP_K_MIN_TILES weight
# tiles); below that the longer pipeline fill/drain costs 1-2 %.
_SM100_DEEP_K_INST = 8


_SM100_DEEP_K_TILE = 512
_SM100_DEEP_K_MIN_TILES = 128


@functools.lru_cache(maxsize=None)
def _select_sm100_mm_fp4_splitk_tactic(
    m, n, real_k, sm_count, out_contiguous, sm_minor=0
):
    """Untuned low-M choice between the persistent kernel and cluster split-K.

    Cached per shape: this sits on the eager launch path of every mm_fp4 call.

    Measured on B200 and GB300 (NVFP4, bf16 out, cold L2): split-K wins only
    while the default tile grid leaves most SMs idle and the per-CTA K slice
    stays long enough to amortise the cluster reduction:
      * <= 20 weight tiles (N <= 2560) with M <= 16 (8/16-wide token tile):
        four K slices, 1.18-1.24x;
      * <= 20 weight tiles with 17 <= M <= 32: the 8-wide token tile split
        over several N tiles (SFB sub-tile addressing), two K slices,
        1.20-1.23x (the 32-wide single tile only reaches 17-20 CTAs);
      * otherwise up to sm_count/2 tiles with K >= 16384: two slices,
        1.03-1.09x (K = 8192 at 64 tiles is within noise, the 32-wide token
        tile below K = 16384 loses);
      * otherwise, with >= _SM100_DEEP_K_MIN_TILES weight tiles (about one
        wave) and K a multiple of 512, the persistent kernel with the K tile
        512 variant (1.01-1.02x on B200 and GB300 at 144 tiles, 1.01-1.02x on
        B200 / within noise on GB300 at 224 tiles; 64 tiles lose 1-2 % to
        the longer fill/drain);
      * SM103 only (sm_minor == 3): with <= sm_count/2 tiles and
        8192 <= K < 16384, 17 <= M <= 32 takes the persistent kernel with
        TMA prefetch (1.03x over six rounds; neutral-to-negative on B200, so
        off there). Two K slices for M <= 16 on the same shapes looked like
        1.01-1.02x in single-process probes but measured 0.99 in the paired
        six-round final, so they are not taken.
    Returns the tactic tuple or None when the default persistent tactic
    should run.
    """
    from .kernels.dense_blockscaled_gemm_sm100_splitk import (
        Sm100BlockScaledSplitKGemmKernel as _SK,
    )

    if not out_contiguous or n % 8 != 0 or not _SK.supports_m(m):
        return None
    tile = _SK.mma_tiler_mn_for_m(m)
    n_tiles = (n + 127) // 128
    if tile[1] <= 16 and n_tiles <= 20:
        split_k_slices = 4
    elif n_tiles <= 20:
        tile = (128, 8)
        split_k_slices = 2
    elif n_tiles <= sm_count // 2 and real_k >= 16384:
        split_k_slices = 2
    else:
        persistent = None
        if n_tiles >= _SM100_DEEP_K_MIN_TILES and real_k % _SM100_DEEP_K_TILE == 0:
            # About a wave or more of narrow tiles: the weight stream is
            # DRAM-efficiency bound, take the K tile 512 variant.
            persistent = _select_sm100_mm_fp4_cute_dsl_tactic(
                m, n, real_k, sm_count, 16
            )
            if persistent is not None and persistent[0][1] <= 32:
                return (*persistent[:5], _SM100_DEEP_K_INST)
        if (
            sm_minor == 3
            and tile[1] == 32
            and n_tiles <= sm_count // 2
            and 8192 <= real_k < 16384
        ):
            # SM103, 32-wide token tile: TMA prefetch of the next tile.
            persistent = _select_sm100_mm_fp4_cute_dsl_tactic(
                m, n, real_k, sm_count, 16
            )
            if persistent is not None and persistent[0][1] <= 32:
                return (*persistent[:3], True, *persistent[4:])
        return None
    import cutlass

    if not _SK.is_valid_tactic(m, real_k, cutlass.Float4E2M1FN, split_k_slices):
        return None
    return (tile, (1, 1), True, False, _SM100_SPLITK_KERNEL_TYPE, split_k_slices)


def _select_mm_fp4_cute_dsl_untuned_tactic(
    m, n, real_k, sm_count, sm_minor, out_contiguous, use_nvfp4, use_sm107_kernel
):
    """The tactic mm_fp4(backend="cute-dsl") runs untuned.

    ``use_sm107_kernel``: the SM107 kernel is available (SM107 with a CuTe DSL
    that supports it).
    """
    sf_vec_size = 16 if use_nvfp4 else 32
    low_m = (
        _select_sm100_mm_fp4_splitk_tactic(
            m, n, real_k, sm_count, out_contiguous, sm_minor
        )
        if use_nvfp4
        else None
    )
    # A split-K grid cannot shrink, so drop the pick if it overflows the SM
    # budget; the persistent kernels below honour it.
    if (
        low_m is not None
        and low_m[4] == _SM100_SPLITK_KERNEL_TYPE
        and not _split_k_fits_sm_budget(m, n, low_m[0], low_m[5])
    ):
        low_m = None
    if use_sm107_kernel:
        # Take the SM100 split-K kernel's picks: low-M, large-weight shapes
        # otherwise leave most SMs idle.
        if low_m is not None and low_m[4] == _SM100_SPLITK_KERNEL_TYPE:
            return low_m
        return _select_sm107_mm_fp4_cute_dsl_tactic(m, n, real_k, sm_count, sf_vec_size)
    return low_m or _select_sm100_mm_fp4_cute_dsl_tactic(
        m, n, real_k, sm_count, sf_vec_size
    )


@functools.lru_cache(maxsize=64)
def _cute_dsl_gemm_fp4_runner(
    sm_major: int,
    sm_minor: int,
    enable_pdl: bool,
    out_dtype: torch.dtype,
    use_nvfp4: bool,
):
    """Create a CuTe DSL FP4 GEMM runner for the cute_dsl backend.

    On SM100: uses the SM100 kernel only.
    On SM103: uses both SM100 kernel and the SM103-specific 3xFP4 kernel.
    On SM107: uses all SM100, SM103 and SM107 kernels.
    The autotuner selects the best (kernel_type, tile, cluster, swap_ab, prefetch,
    use_tma_store) combination.
    """
    if sm_major == 12:
        from .kernels.sm12x_cute.runner import get_runner

        return get_runner()

    import cutlass

    from .kernels.dense_blockscaled_gemm_sm100 import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )
    from .kernels.dense_blockscaled_gemm_sm100_splitk import (
        Sm100BlockScaledSplitKGemmKernel as _SplitKKernel,
    )

    sm_version = sm_major * 10 + sm_minor

    # TODO(yunzheq): Re-enable SM103 kernel on Blackwell once cutlass-dsl package
    # includes SM103MmaMXF4Op and compatible PersistentTileSchedulerParams. On
    # Blackwell (sm103) this stays disabled to match main; the Sm103 kernel class
    # is only used on Rubin (sm107), where the internal cutlass-dsl wheel supports it.
    Sm103Kernel = None
    if sm_version == 107:
        try:
            from .kernels.dense_blockscaled_gemm_sm103 import (
                Sm103BlockScaledPersistentDenseGemmKernel,
            )

            Sm103Kernel = Sm103BlockScaledPersistentDenseGemmKernel
        except ImportError:
            pass

    Sm107Kernel = None
    if sm_version == 107:
        try:
            from .kernels.dense_blockscaled_gemm_sm107 import (
                Sm107BlockScaledPersistentDenseGemmKernel,
            )

            Sm107Kernel = Sm107BlockScaledPersistentDenseGemmKernel
        except ImportError:
            pass

    from ..cute_dsl.utils import torch_to_cutlass_dtype

    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"cute_dsl backend does not support output dtype {out_dtype}. "
            f"Supported: torch.bfloat16, torch.float16."
        )
    c_cutlass_dtype = torch_to_cutlass_dtype(out_dtype)

    class CuteDSLFp4GemmRunner(TunableRunner):
        """TunableRunner for CuTe DSL block-scaled FP4 dense GEMM.

        Tactics are tuples:
            (mma_tiler_mn, cluster_shape_mn, swap_ab, use_prefetch, kernel_type, use_tma_store)
        where:
            - kernel_type: "sm100" or "sm103"
            - use_tma_store: None for sm100, True/False for sm103
        """

        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            _, _, _, _, alpha, _, _, block_size, _, _ = inputs
            return (
                str(out_dtype),
                block_size,
                use_nvfp4,
                enable_pdl,
                alpha is not None,
                *sm_budget_cache_key(),
            )

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> list:
            (a, b, a_descale, b_descale, alpha, _, out, _, _, _) = inputs
            m = a.shape[0]
            k_packed = a.shape[1]
            n = b.shape[1]
            real_k = k_packed * 2  # FP4 packed as uint8

            sf_vec_size = 16 if use_nvfp4 else 32
            ab_dtype = cutlass.Float4E2M1FN
            sf_dtype = cutlass.Float8E4M3FN if use_nvfp4 else cutlass.Float8E8M0FNU

            # SM100 tactics (shared enumeration with mxfp8)
            sm100_base = _get_sm100_block_scaled_tactics(
                m,
                n,
                real_k,
                ab_dtype,
                sf_dtype,
                sf_vec_size,
                c_cutlass_dtype,
                a.device,
            )

            if m <= 32:
                allowed_tiles = {
                    (128, 8),
                    (128, 16),
                    (128, 32),
                    (256, 8),
                    (256, 16),
                    (256, 32),
                }

                sm100_base = [t for t in sm100_base if t[0] in allowed_tiles and t[2]]

            valid_tactics = [(*t, "sm100", None) for t in sm100_base]
            # Deep-K variant (K tile 512, use_tma_store slot = 8 MMA K
            # instructions per stage) for narrow N tiles; see
            # _select_sm100_mm_fp4_splitk_tactic for where it wins untuned.
            if real_k % _SM100_DEEP_K_TILE == 0:
                valid_tactics += [
                    (*t, "sm100", _SM100_DEEP_K_INST)
                    for t in sm100_base
                    if t[0][1] <= 32
                ]

            # Low-M cluster split-K (swap_ab only; the use_tma_store slot
            # carries the K-slice count). Its epilogue applies the per-token
            # alpha after the FP32 cluster reduction, so it stays valid for
            # per-token alpha.
            if use_nvfp4 and out.is_contiguous() and _SplitKKernel.supports_m(m):
                for split_k_slices in _SplitKKernel.SUPPORTED_SPLIT_K_SLICES:
                    if not _SplitKKernel.is_valid_tactic(
                        m, real_k, ab_dtype, split_k_slices
                    ):
                        continue
                    for sk_tile in _SplitKKernel.mma_tilers_for_m(m):
                        if not _split_k_fits_sm_budget(m, n, sk_tile, split_k_slices):
                            continue
                        valid_tactics.append(
                            (
                                sk_tile,
                                (1, 1),
                                True,
                                False,
                                _SM100_SPLITK_KERNEL_TYPE,
                                split_k_slices,
                            )
                        )

            # Shared by the SM103 and SM107 tactic blocks below. Hoisted out of
            # the SM103 block: the two blocks have independent guards (the SM103
            # kernel needs the internal cutlass-dsl wheel, the SM107 one needs
            # rubin_helpers), so on a public DSL with Sm103Kernel None but
            # Sm107Kernel present the SM107 block would otherwise reference these
            # before assignment.
            batch_size = 1
            m_aligned = m % 8 == 0
            n_aligned = n % 8 == 0

            # --- SM103 tactics (only on SM103) ---
            if sm_version in [103, 107] and Sm103Kernel is not None:
                sm103_mma_tiler_candidates = [
                    (128, 128),
                    (256, 128),
                    (128, 256),
                    (256, 256),
                ]

                for mma_tiler_mn in sm103_mma_tiler_candidates:
                    for cluster_shape_mn in _CLUSTER_SHAPE_MN_CANDIDATES:
                        for swap_ab in (False, True):
                            if not swap_ab and not n_aligned:
                                continue
                            if swap_ab and not m_aligned:
                                continue

                            if swap_ab:
                                c_major = "m"
                                kernel_m, kernel_n = n, m
                            else:
                                c_major = "n"
                                kernel_m, kernel_n = m, n

                            for use_tma_store in (True, False):
                                if not Sm103Kernel.can_implement(
                                    ab_dtype,
                                    sf_dtype,
                                    sf_vec_size,
                                    c_cutlass_dtype,
                                    mma_tiler_mn,
                                    cluster_shape_mn,
                                    kernel_m,
                                    kernel_n,
                                    real_k,
                                    batch_size,
                                    "k",
                                    "k",
                                    c_major,
                                    use_tma_store,
                                ):
                                    continue

                                valid_tactics.append(
                                    (  # type: ignore[arg-type]
                                        mma_tiler_mn,
                                        cluster_shape_mn,
                                        swap_ab,
                                        False,
                                        "sm103",
                                        use_tma_store,
                                    )
                                )

            # --- SM107 tactics (only on SM107) ---
            if sm_version == 107 and Sm107Kernel is not None:
                sm107_mma_tiler_mn_candidates = [
                    (128, 64),
                    (256, 64),
                    (128, 128),
                    (256, 128),
                    (128, 192),
                    (256, 192),
                    (128, 256),
                    (256, 256),
                ]
                sm107_mma_inst_shape_m_candidates = [128, 256]

                for mma_tiler_mn in sm107_mma_tiler_mn_candidates:
                    for mma_inst_shape_m in sm107_mma_inst_shape_m_candidates:
                        mma_inst_shape_k = 128  # fixed for FP4
                        mma_tiler_k = 256  # fixed for FP4
                        mma_inst_shape = (
                            mma_inst_shape_m,
                            mma_tiler_mn[1],
                            mma_inst_shape_k,
                        )

                        for cluster_shape_mn in _CLUSTER_SHAPE_MN_CANDIDATES:
                            for swap_ab in (False, True):
                                if not swap_ab and not n_aligned:
                                    continue
                                if swap_ab and not m_aligned:
                                    continue

                                if swap_ab:
                                    c_major = "m"
                                    kernel_m, kernel_n = n, m
                                else:
                                    c_major = "n"
                                    kernel_m, kernel_n = m, n

                                if not Sm107Kernel.can_implement(
                                    ab_dtype,
                                    sf_dtype,
                                    sf_vec_size,
                                    c_cutlass_dtype,
                                    mma_tiler_mn,
                                    mma_inst_shape,
                                    cluster_shape_mn,
                                    kernel_m,
                                    kernel_n,
                                    real_k,
                                    batch_size,
                                    "k",
                                    "k",
                                    c_major,
                                ):
                                    continue

                                # prefetch_dist: 0=off (best default at generic
                                # shapes), 2=shallow, None=auto (num_ab_stage
                                # depth; helps at long-K DSV4-like shapes)
                                for prefetch_dist in (0, 2, None):
                                    valid_tactics.append(
                                        (  # type: ignore[arg-type]
                                            mma_tiler_mn,
                                            cluster_shape_mn,
                                            swap_ab,
                                            False,  # use_prefetch is SM100-only
                                            "sm107",
                                            (
                                                mma_inst_shape_m,
                                                mma_tiler_mn[1],
                                                mma_inst_shape_k,
                                                mma_tiler_k,
                                                prefetch_dist,
                                            ),
                                        )
                                    )

            if _is_per_token_alpha(alpha):
                # Only the SM100 kernel has the per-row alpha epilogue. The
                # SM103/SM107 tactics would each raise in forward() and cost the
                # tuner a profiling pass for a tactic that can never win.
                valid_tactics = [
                    t
                    for t in valid_tactics
                    if t[4] in ("sm100", _SM100_SPLITK_KERNEL_TYPE)
                ]

            # Rank individual tactics so the limit is an actual benchmark
            # budget. Group-counting with ``max_tactics // 2`` only produced
            # the intended number for SM100's two use_prefetch variants; SM103
            # and SM107 groups usually contain one tactic.
            sm_count = get_device_sm_count(a.device)
            return _rank_mm_fp4_autotune_tactics(
                valid_tactics,
                m,
                n,
                real_k,
                sm_count,
                _MM_FP4_CUTE_DSL_MAX_TUNING_CONFIGS,
            )

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=None,
            do_preparation: bool = False,
            **kwargs,
        ):
            (a, b, a_descale, b_descale, alpha_tensor, _, out, _, _, _) = inputs
            m = a.shape[0]
            k_packed = a.shape[1]
            n = b.shape[1]
            real_k = k_packed * 2

            sf_vec_size = 16 if use_nvfp4 else 32
            sf_dtype = cutlass.Float8E4M3FN if use_nvfp4 else cutlass.Float8E8M0FNU
            batch_size = 1

            per_token_alpha = _is_per_token_alpha(alpha_tensor)

            if do_preparation:
                try:
                    precompile_mm_fp4_tactics(
                        self.get_valid_tactics(inputs, None),
                        m,
                        n,
                        real_k,
                        use_nvfp4,
                        enable_pdl,
                        out_dtype,
                        _CUTE_DSL_MM_FP4_KERNEL_CACHE,
                        a.device,
                        per_token_alpha,
                    )
                except Exception as e:  # noqa: BLE001 -- serial fallback is intentional
                    logger.warning(
                        f"[mm_fp4 cute-dsl] tactic precompilation failed "
                        f"({type(e).__name__}: {e}); tactics will compile "
                        f"serially during profiling."
                    )

            # Untuned path: use the analytical heuristic on every arch, including
            # sm107. The sm100 selector is the right one here, not an sm107-specific
            # one: the sm100 kernel runs on Rubin via the sm_100f family target, and
            # get_valid_tactics enumerates sm100 tactics on sm107, so both the untuned
            # path and the autotuner may pick them. Small-M shapes in particular are
            # won by swap_ab tactics on tile_n in {8, 16, 32}, which the sm107 kernel
            # cannot express (is_valid_mma_tiler_and_cluster_shape floors tile_n at 64
            # and its swap_ab requires m % 8 == 0) -- exactly where low-concurrency
            # decode lives.
            # trtllm_fp4_block_scale_moe, which this path does not touch.
            def untuned_tactic():
                return _select_mm_fp4_cute_dsl_untuned_tactic(
                    m,
                    n,
                    real_k,
                    get_device_sm_count(a.device),
                    sm_minor,
                    out.is_contiguous(),
                    use_nvfp4,
                    sm_version == 107 and Sm107Kernel is not None,
                )

            if tactic is None or tactic == -1:
                tactic = untuned_tactic()

            (
                mma_tiler_mn,
                cluster_shape_mn,
                swap_ab,
                use_prefetch,
                kernel_type,
                use_tma_store,
            ) = tactic

            # Autotune cache entries are bucketed by M, so a tactic tuned for a
            # low-M bucket can be replayed at a runtime M it cannot serve (floor
            # mapping, clamp above the top bucket, stale cache): a narrow tile
            # past Sm100BlockScaledPersistentDenseGemmKernel.narrow_tile_ok
            # faults with cudaErrorMisalignedAddress, and a split-K tactic past
            # the split-K kernel's M range is shape-invalid. Fall back to the
            # untuned selector, which only returns tactics valid for this M.
            # Structurally malformed split-K tactics still raise below, as in
            # the mm_mxfp8 runner.
            if kernel_type == _SM100_SPLITK_KERNEL_TYPE:
                stale = (
                    cluster_shape_mn == (1, 1) and swap_ab and not use_prefetch
                ) and (
                    not out.is_contiguous()
                    or not _SplitKKernel.is_valid_tactic(
                        m, real_k, cutlass.Float4E2M1FN, int(use_tma_store)
                    )
                    or not _SplitKKernel.supports_mma_tiler_for_m(mma_tiler_mn, m)
                    or not _split_k_fits_sm_budget(
                        m, n, mma_tiler_mn, int(use_tma_store)
                    )
                )
            else:
                stale = not Sm100BlockScaledPersistentDenseGemmKernel.narrow_tile_ok(
                    mma_tiler_mn[1], m if swap_ab else n
                )
            if stale:
                tactic = untuned_tactic()
                (
                    mma_tiler_mn,
                    cluster_shape_mn,
                    swap_ab,
                    use_prefetch,
                    kernel_type,
                    use_tma_store,
                ) = tactic

            # Non-swapped SM103 direct stores require 32-byte alignment. Use the
            # same tile's TMA-store variant to support 16-byte-aligned outputs.
            if (
                kernel_type == "sm103"
                and use_tma_store is False
                and not swap_ab
                and out.data_ptr() % 32 != 0
            ):
                use_tma_store = True
                tactic = (*tactic[:5], True)

            if swap_ab:
                kernel_m, kernel_n = n, m
                # Swap A/B: kernel expects both mA and mB with shape (*, K).
                # b is (k_packed, n) col-major → b.T is (n, k_packed) row-major.
                # a is already (m, k_packed) row-major — no transpose needed.
                kernel_a, kernel_b = b.T, a
                kernel_a_sf, kernel_b_sf = b_descale.T, a_descale
            else:
                kernel_m, kernel_n = m, n
                # b comes in as (k_packed, n), need (n, k_packed) for the kernel
                kernel_a, kernel_b = a, b.T
                kernel_a_sf, kernel_b_sf = a_descale, b_descale.T

            # Scale factor dimensions (128x4 padded)
            sf_m = (kernel_m + 127) // 128
            sf_n = (kernel_n + 127) // 128
            sf_k = (real_k // sf_vec_size + 3) // 4

            alpha_mode = per_token_alpha_mode(per_token_alpha, swap_ab)
            l2_policy = mm_fp4_l2_policy(m, mma_tiler_mn, swap_ab, kernel_type)
            cache_key = _mm_fp4_cache_key(
                sf_vec_size, tactic, enable_pdl, out_dtype, alpha_mode, l2_policy
            )

            split_k_slices = 1
            make_kernel: Callable
            if kernel_type == _SM100_SPLITK_KERNEL_TYPE:
                split_k_slices = int(use_tma_store)
                if (
                    cluster_shape_mn != (1, 1)
                    or not swap_ab
                    or use_prefetch
                    or not out.is_contiguous()
                    or not _SplitKKernel.is_valid_tactic(
                        m, real_k, cutlass.Float4E2M1FN, split_k_slices
                    )
                    or not _SplitKKernel.supports_mma_tiler_for_m(mma_tiler_mn, m)
                ):
                    raise ValueError(f"Invalid FP4 split-K tactic: {tactic}")
                make_kernel = lambda: make_mm_fp4_kernel(cache_key)
            elif kernel_type == "sm107" and Sm107Kernel is not None:
                if alpha_mode is not None:
                    raise ValueError(
                        "The SM107 FP4 CuTe-DSL kernel has no per-token alpha epilogue."
                    )
                make_kernel = lambda: make_mm_fp4_kernel(cache_key)
            elif kernel_type == "sm103" and Sm103Kernel is not None:
                if alpha_mode is not None:
                    raise ValueError(
                        "The SM103 3xFP4 CuTe-DSL kernel has no per-token alpha "
                        "epilogue."
                    )
                make_kernel = lambda: make_mm_fp4_kernel(cache_key)
            else:
                # use_tma_store slot: None (K tile 256) or _SM100_DEEP_K_INST
                # (K tile 512, narrow N tiles only).
                if use_tma_store is not None and (
                    use_tma_store != _SM100_DEEP_K_INST
                    or mma_tiler_mn[1] > 32
                    or real_k % _SM100_DEEP_K_TILE != 0
                ):
                    raise ValueError(f"Invalid FP4 SM100 tactic: {tactic}")
                make_kernel = lambda: make_mm_fp4_kernel(cache_key)

            # The occupancy is a launch argument, so one object per tactic
            # serves every SKU and jit-cache providers can ship it.
            compiled_gemm, max_active_clusters = _compile_block_scaled_gemm(
                _CUTE_DSL_MM_FP4_KERNEL_CACHE,
                cache_key,
                make_kernel,
                ab_cutlass_dtype=cutlass.Uint8,
                sf_dtype=sf_dtype,
                c_cutlass_dtype=c_cutlass_dtype,
                ab_assumed_align=32,
                cluster_shape_mn=cluster_shape_mn,
                swap_ab=swap_ab,
                sf_m=sf_m,
                sf_n=sf_n,
                sf_k=sf_k,
                batch_size=batch_size,
                cluster_shape_k=split_k_slices,
                cache_module_name="mm_fp4",
                device_index=get_device_index(a.device),
                per_token_alpha=alpha_mode,
                dynamic_max_active_clusters=True,
            )

            alpha_for_launch = (
                alpha_tensor.reshape(m).contiguous()
                if per_token_alpha
                else _prepare_alpha_for_launch(alpha_tensor, a.device)
            )

            # swap_ab compiled kernel expects column-major mC with shape
            # (sym_n, sym_m) = (m, n).  Reinterpret out's storage as
            # column-major so the runtime shape+stride checks pass.
            # The kernel reconstructs C's layout from the raw pointer,
            # so the view's strides don't affect computation.
            launch_out = (
                out.as_strided(out.shape, (1, out.shape[0])) if swap_ab else out
            )
            compiled_gemm(
                kernel_a,
                kernel_b,
                launch_out,
                sf_m,
                sf_n,
                sf_k,
                kernel_a_sf.data_ptr(),
                kernel_b_sf.data_ptr(),
                alpha_for_launch,
                max_active_clusters,
            )
            return out

    return CuteDSLFp4GemmRunner()


# Module-level kernel cache for b12x GEMM (separate from CuTe DSL SM100 cache).
_B12X_MM_FP4_KERNEL_CACHE: dict[tuple, tuple] = {}


def _sm12x_nvfp4_group_m(m: int, n: int, k: int, tile_m: int, l2_bytes: int) -> int:
    # NVFP4 uses 8 data bytes and one scale byte per 16 elements.
    # Narrow outputs regressed with some 64-row prefetch tactics.
    if n < 4096 or not 4096 <= k <= 28672:
        return 1
    # The crossover and panel budget were measured only at these L2 sizes.
    if l2_bytes not in (24 * 1024**2, 128 * 1024**2):
        return 1
    row_bytes = k * 9 // 16
    # The ordinary N walk can reuse a small B even for very tall inputs, so
    # group only when neither operand fits comfortably in L2. Grouping pays
    # from 3/4 of L2 on GB10 (24 MiB) and 7/8 on RTX PRO 6000 (128 MiB).
    eighths = 6 if l2_bytes == 24 * 1024**2 else 7
    if min(m, n) * row_bytes < l2_bytes * eighths // 8:
        return 1

    # Cap the panel at 15.75 MiB on a 24 MiB GB10. Rounding up to 16 MiB
    # regressed K=7200 and K=14400. Scale the budget with the device's L2.
    # Preserve the original order for tails to avoid padding the grid.
    panel_bytes = l2_bytes * 21 // 32
    for rows in (4096, 2048, 1024):
        if rows * row_bytes <= panel_bytes:
            return rows // tile_m if m % rows == 0 else 1
    return 1


def _b12x_gemm_fp4_runner(
    sm_major: int,
    sm_minor: int,
    enable_pdl: bool,
    out_dtype: torch.dtype,
    use_nvfp4: bool,
):
    """Create a b12x FP4 GEMM runner for SM120.

    Uses the SM120 warp-level MMA kernel with underfill tile selection.
    """
    import cutlass

    from .kernels.dense_blockscaled_gemm_sm120_b12x import (
        Sm120B12xBlockScaledDenseGemmKernel,
        _default_raster_along_m,
        _select_default_dense_gemm_plan,
    )

    from ..cute_dsl.utils import torch_to_cutlass_dtype

    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"b12x backend does not support output dtype {out_dtype}. "
            f"Supported: torch.bfloat16, torch.float16."
        )
    c_cutlass_dtype = torch_to_cutlass_dtype(out_dtype)

    def _default_dense_plan(m, n, real_k, device):
        return _select_default_dense_gemm_plan(
            m, n, real_k, get_device_sm_count(device), expected_m=m
        )

    class B12xFp4GemmRunner(TunableRunner):
        """TunableRunner for b12x block-scaled FP4 dense GEMM on SM120.

        Tactics are tuples:
            (mma_tiler_mn, cluster_shape_mn, swap_ab, use_prefetch, kernel_type, use_tma_store)
        where kernel_type is always "sm120" and use_tma_store=None selects
        the store path from the output row alignment.
        """

        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            _, _, _, _, alpha, _, _, block_size, _, _ = inputs
            return (
                str(out_dtype),
                block_size,
                use_nvfp4,
                enable_pdl,
                alpha is not None,
                *sm_budget_cache_key(),
            )

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> list:
            (a, b, a_descale, b_descale, alpha, _, out, _, _, _) = inputs
            m = a.shape[0]
            k_packed = a.shape[1]
            n = b.shape[1]
            real_k = k_packed * 2

            sf_vec_size = 16 if use_nvfp4 else 32
            ab_dtype = cutlass.Float4E2M1FN
            sf_dtype = cutlass.Float8E4M3FN if use_nvfp4 else cutlass.Float8E8M0FNU
            batch_size = 1

            valid_tactics = []

            def _add(mma_tiler_mn, swap_ab):
                # can_implement takes no m, so validity is M-independent.
                if not Sm120B12xBlockScaledDenseGemmKernel.can_implement(
                    ab_dtype,
                    sf_dtype,
                    sf_vec_size,
                    c_cutlass_dtype,
                    mma_tiler_mn,
                    (1, 1),
                    n,
                    real_k,
                    batch_size,
                    "k",
                    "k",
                    "n",
                    swap_ab=swap_ab,
                ):
                    return
                for use_prefetch in (False, True):
                    tac = (mma_tiler_mn, (1, 1), swap_ab, use_prefetch, "sm120", None)
                    if tac not in valid_tactics:
                        valid_tactics.append(tac)

            # A few balanced swap_ab-free tiles for the tuner to profile (a larger
            # grid overfit the bucket representative and made picks noisier).
            for mma_tiler_mn in [(64, 64), (64, 128), (128, 64), (128, 128)]:
                _add(mma_tiler_mn, swap_ab=False)

            # Also include the default-path tile (may be a narrow-N swap_ab tile
            # absent from the set above) so the tuner can't pick worse than static.
            plan = _default_dense_plan(m, n, real_k, a.device)
            _add(plan.mma_tiler_mn, swap_ab=plan.swap_ab)
            return valid_tactics

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=None,
            do_preparation: bool = False,
            **kwargs,
        ):
            (a, b, a_descale, b_descale, alpha_tensor, _, out, _, _, _) = inputs
            m = a.shape[0]
            k_packed = a.shape[1]
            n = b.shape[1]
            real_k = k_packed * 2

            sf_vec_size = 16 if use_nvfp4 else 32
            sf_dtype = cutlass.Float8E4M3FN if use_nvfp4 else cutlass.Float8E8M0FNU
            batch_size = 1

            if tactic is None or tactic == -1:
                # Default path: the m-aware plan picks the tile (and swap_ab for
                # narrow-N) for this shape; expected_m=m since m is the actual size.
                plan = _default_dense_plan(m, n, real_k, a.device)
                tactic = (
                    plan.mma_tiler_mn,
                    (1, 1),
                    plan.swap_ab,
                    False,
                    "sm120",
                    None,
                )

            (
                mma_tiler_mn,
                cluster_shape_mn,
                swap_ab,
                use_prefetch,
                kernel_type,
                use_tma_store,
            ) = tactic

            # TMA requires 16-byte output rows, also for cached/tuned tactics.
            use_tma_store = (
                use_tma_store is not False and n % (128 // c_cutlass_dtype.width) == 0
            )

            kernel_a, kernel_b = a, b.T
            kernel_a_sf, kernel_b_sf = a_descale, b_descale.T

            sf_m = (m + 127) // 128
            sf_n = (n + 127) // 128
            sf_k = (real_k // sf_vec_size + 3) // 4

            group_m = 1
            if (
                m >= 4096
                and (sm_major, sm_minor) in ((12, 0), (12, 1))
                and use_nvfp4
                and out_dtype == torch.bfloat16
                and mma_tiler_mn in ((128, 128), (64, 128), (128, 64), (64, 64))
                and not swap_ab
            ):
                l2_bytes = getattr(get_device_properties(a.device), "L2_cache_size", 0)
                group_m = _sm12x_nvfp4_group_m(m, n, real_k, mma_tiler_mn[0], l2_bytes)
            raster_along_m = group_m == 1 and _default_raster_along_m(m, n)

            cache_key = _mm_mxfp8_sm120_cache_key(
                sf_vec_size,
                mma_tiler_mn,
                cluster_shape_mn,
                swap_ab,
                use_prefetch,
                kernel_type,
                use_tma_store,
                enable_pdl,
                out_dtype,
                group_m,
                raster_along_m,
            )

            # ctor takes mma_k/tile_k/single_work_tile_per_cta before use_prefetch,
            # so pass the later args by keyword to avoid mis-binding.
            make_kernel = lambda: Sm120B12xBlockScaledDenseGemmKernel(
                sf_vec_size,
                mma_tiler_mn,
                cluster_shape_mn,
                use_prefetch=use_prefetch,
                enable_pdl=enable_pdl,
                swap_ab=swap_ab,
                use_tma_store=use_tma_store,
                raster_along_m=raster_along_m,
                group_m=group_m,
            )

            # swap_ab is device-internal (applied in the kernel ctor); public C
            # stays row-major (m, n). Pass swap_ab=False to the harness so it keeps
            # the (m, n) output convention, not the SM100 operand-swap one.
            compiled_gemm, _ = _compile_block_scaled_gemm(
                _B12X_MM_FP4_KERNEL_CACHE,
                cache_key,
                make_kernel,
                ab_cutlass_dtype=cutlass.Uint8,
                sf_dtype=sf_dtype,
                c_cutlass_dtype=c_cutlass_dtype,
                ab_assumed_align=32,
                cluster_shape_mn=cluster_shape_mn,
                swap_ab=False,
                sf_m=sf_m,
                sf_n=sf_n,
                sf_k=sf_k,
                batch_size=batch_size,
                cache_module_name="mm_fp4_sm120_b12x",
                device_index=get_device_index(a.device),
                disk_kernel_name_fn=_mxfp8_sm120_kernel_disk_name,
                cache_key_files_fn=_blockscaled_fp4_sm120_cache_key_files,
            )

            alpha_for_launch = _prepare_alpha_for_launch(alpha_tensor, a.device)

            # `out` passed as-is (row-major (m, n)).
            compiled_gemm(
                kernel_a,
                kernel_b,
                out,
                sf_m,
                sf_n,
                sf_k,
                kernel_a_sf.data_ptr(),
                kernel_b_sf.data_ptr(),
                alpha_for_launch,
                # Optional SVDQuant operands: a kernel reloaded from the disk
                # cache has no Python defaults, so pass them explicitly.
                None,
                None,
                None,
            )
            return out

    return B12xFp4GemmRunner()


def _heuristic_func_mm_fp4(
    suitable_backends: List[str],
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    block_size: int = 16,
    use_8x4_sf_layout: bool = False,
    backend: Literal[
        "cudnn",
        "trtllm",
        "cutlass",
        "cute-dsl",
        "cutedsl_low_latency",
        "b12x",
        "cake",
        "auto",
    ] = "cudnn",
    use_nvfp4: bool = True,
    enable_pdl: bool = True,  # unused
    batch_invariant: bool = False,
):
    r"""
    Heuristic function for mm_fp4 backend selection. Returns the backends auto
    may run, in order of preference, or ``["batch_invariant"]`` (see below); an
    empty list means none of them can. A
    per-token alpha keeps only the suitable backends that implement it:
    ``["cute-dsl"]``, or ``["cute-dsl", "cake"]`` when the experimental ``cake``
    backend may run too (its conditions are in the per-token paragraph below). ``batch_invariant=True`` gives
    ``["batch_invariant"]``.
    Note: trtllm is not considered in the backend selection because it requires a specific
    input quantization (swizzling/shuffling) that differs from the preparation used
    for cudnn and cutlass backends.

    Logic for which comes first:
    - If cuda version is 12 - use cutlass.
    - If cuda version is 13 and cudnn version is less than 9.15 - use cutlass.
    - If cuda version is 13 and cudnn version is 9.15 or greater:
      - On SM103 (B300) - use cutlass (faster based on benchmarks).
      - On SM100 (B200) - use cudnn (faster based on benchmarks).
    - On SM12x (SM120, SM121) with FLASHINFER_FP4_GEMM_DISABLE_STREAM_K=1, use
      cutlass alone if "cutlass" is in suitable_backends. Otherwise the other
      rules apply, and if a backend remains, a warning is logged on the
      first such call.
      batch_invariant=True and a per-token alpha (next paragraph) are checked
      before this rule and still decide those calls.

    A per-token alpha overrides all of the above, the flag rule included: of the
    stable backends only the CuTe-DSL SM100 kernel has a per-row alpha epilogue,
    and any other backend
    would apply alpha[0] to every row.  The experimental ``cake`` backend has one
    too.  It follows ``cute-dsl`` as the last candidate when ``cute-dsl`` is
    also suitable, the call passes its checker,
    ``FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1`` lets experimental backends
    into ``suitable_backends``, ``FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES``
    is not ``1``, and the tuner may select it (tuning without an autotune
    process group, or a held ``cake`` result; see
    :func:`_cake_auto_candidate_open`).  The untuned call runs
    ``cute-dsl``; ``cake`` runs only when ``flashinfer.autotune()`` measures it
    faster.
    """
    if batch_invariant:
        # the batch-invariant class runs in place of the backends: their availability does not decide the call
        return ["batch_invariant"]
    if _is_per_token_alpha(alpha):
        if "cute-dsl" not in suitable_backends:
            return []
        # backend_requirement has already removed "cake" (an experimental
        # backend) unless FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1.
        if "cake" in suitable_backends and _cake_auto_candidate_open(
            _CAKE_FP4_GEMM_RUNNER
        ):
            return ["cute-dsl", "cake"]
        return ["cute-dsl"]

    cuda_version = get_cuda_version()
    # Get compute capability to distinguish between SM100 (10.0) and SM103 (10.3)
    major, minor = get_compute_capability(a.device)
    is_sm107 = major == 10 and minor == 7
    is_sm103 = major == 10 and minor == 3
    is_sm120 = major == 12 and minor == 0

    # SM120 prefers b12x from CUDA 12.9 for NVFP4 and CUDA 13 for MXFP4.
    # SM121 (GB10) is intentionally excluded from automatic selection because
    # cutlass/cudnn are faster in most cases; b12x remains explicitly selectable.
    b12x_cuda_supported = (
        cuda_version >= _MIN_B12X_CUDA_VERSION
        if use_nvfp4
        else cuda_version.major >= 13
    )
    # FLASHINFER_FP4_GEMM_DISABLE_STREAM_K=1 keeps CUTLASS on data-parallel
    # tactics (docs/development/environment_variables.md). The flag does not
    # control the summation order of b12x or cuDNN, so on SM12x auto offers
    # CUTLASS alone. When "cutlass" is not among the suitable
    # backends (for example a call _cutlass_gemm_fp4_requirement rejects), auto
    # chooses as it does without the flag. If that leaves any backend, it logs
    # on the first such call that the flag did not narrow auto. Scale tensors that are a
    # transposed copy of the quantizer output (and not square) fail
    # _fp4_scale_byte_order_problem in _cutlass_gemm_fp4_requirement, so
    # "cutlass" is then not suitable.
    flag_without_cutlass = False
    if major == 12 and _fp4_gemm_stream_k_flag_set():
        if "cutlass" in suitable_backends:
            return ["cutlass"]
        flag_without_cutlass = True
    if is_sm120 and b12x_cuda_supported:
        candidates = [c for c in ("b12x", "cutlass", "cudnn") if c in suitable_backends]
        if flag_without_cutlass:
            _log_fp4_flag_no_effect_once(candidates)
        return candidates

    candidate_backends: Tuple[str, ...]
    # If cuda version is 13 or greater and cudnn version is 9.15 or greater:
    # On SM103 (B300), cutlass is more performant than cudnn.
    # On SM100 (B200), cudnn is more performant than cutlass.
    if (
        CUDNN_AVAILABLE
        and cuda_version.major >= 13
        and cudnn.backend_version() >= 91500
    ):
        if is_sm103:
            candidate_backends = ("cutlass", "cudnn")
        elif is_sm107:
            candidate_backends = ("cudnn", "cutlass", "cute-dsl")
        else:
            candidate_backends = ("cudnn", "cutlass")
    # Otherwise, prioritize cutlass
    elif is_sm107:
        candidate_backends = ("cutlass", "cudnn", "cute-dsl")
    else:
        candidate_backends = ("cutlass", "cudnn")
    if CUTE_DSL_AVAILABLE and "cutedsl_low_latency" in suitable_backends:
        candidate_backends = (*candidate_backends, "cutedsl_low_latency")
    # Filter and return only supported backends
    candidates = [c for c in candidate_backends if c in suitable_backends]
    if flag_without_cutlass:
        _log_fp4_flag_no_effect_once(candidates)
    return candidates


def _pad_up(x, y):
    return ((x + y - 1) // y) * y


def _mxfp8_swizzled_scale_len(m: int, k: int, swizzle_layout: SfLayout) -> int:
    """Return the 1D swizzled scale length for MXFP8."""
    if swizzle_layout == SfLayout.layout_128x4:
        m_padded = _pad_up(m, 128)
        num_k_tiles = _pad_up(k, 128) // 128
        return m_padded * num_k_tiles * 4
    elif swizzle_layout == SfLayout.layout_8x4:
        m_padded = _pad_up(m, 8)
        num_k_tiles = _pad_up(k, 128) // 128
        return m_padded * num_k_tiles * 4
    elif swizzle_layout == SfLayout.layout_linear:
        return m * k
    else:
        raise ValueError(f"Unsupported swizzle layout: {swizzle_layout}")


@functools.cache
def _cake_per_token_auto_candidate():
    """The experimental module of the automatic per-token Cake ``mm_fp4``
    candidate (its operand check and runner), imported on first use: core
    reaches ``flashinfer.experimental`` through deferred imports only."""
    from ..experimental.cake_nvfp4_per_token import auto_candidate

    return auto_candidate


_MM_FP4_TUNING_CONFIG_8x4 = TuningConfig(
    use_cuda_graph=True,
    use_cold_l2_cache=True,
    tensor_initializers=(
        (6, autotuner_initializer_empty),
        (9, autotuner_initializer_empty),
    ),
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            (0,),  # a_tensor_index
            (0,),
            get_hybrid_num_tokens_buckets,
            map_to_hybrid_bucket_uncapped,
        ),
    ),
    constraint_specs=(
        ConstraintSpec(
            2,  # a_scale_tensor_index
            0,
            lambda shapes: _pad_up(shapes[0][0], 8),
        ),
        ConstraintSpec(
            6,  # out_tensor_index
            0,
            lambda shapes: shapes[0][0],
        ),
        ConstraintSpec(
            9,  # workspace_buffer index: scratch; exclude its (resizable)
            0,  # size from the cache key so a mid-tune resize never causes
            lambda shapes: shapes[9][0],  # a silent cache miss.
        ),
    ),
)


_MM_FP4_TUNING_CONFIG_128x4 = TuningConfig(
    use_cuda_graph=True,
    use_cold_l2_cache=True,
    tensor_initializers=(
        (6, autotuner_initializer_empty),
        (9, autotuner_initializer_empty),
    ),
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            (0,),  # a_tensor_index
            (0,),
            get_hybrid_num_tokens_buckets,
            map_to_hybrid_bucket_uncapped,
        ),
    ),
    constraint_specs=(
        ConstraintSpec(
            2,  # a_scale_tensor_index
            0,
            lambda shapes: _pad_up(shapes[0][0], 128),
        ),
        ConstraintSpec(
            6,  # out_tensor_index
            0,
            lambda shapes: shapes[0][0],
        ),
        ConstraintSpec(
            9,  # workspace_buffer index: scratch; exclude its (resizable)
            0,  # size from the cache key so a mid-tune resize never causes
            lambda shapes: shapes[9][0],  # a silent cache miss.
        ),
    ),
)


# Alpha has to follow the M the tuner picks for its profiling shapes, or the
# kernel reads past the caller's alpha while profiling a larger bucket.
_MM_FP4_TUNING_CONFIG_128x4_PER_TOKEN_ALPHA = replace(
    _MM_FP4_TUNING_CONFIG_128x4,
    constraint_specs=(
        *_MM_FP4_TUNING_CONFIG_128x4.constraint_specs,
        ConstraintSpec(
            4,  # alpha_tensor_index
            0,
            lambda shapes: shapes[0][0],
        ),
    ),
)


_MM_MXFP8_TUNING_CONFIG = TuningConfig(
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            (0,),  # a_tensor_index
            (0,),
            get_hybrid_num_tokens_buckets,
            map_to_hybrid_bucket_uncapped,
        ),
    ),
    constraint_specs=(
        ConstraintSpec(
            2,  # a_descale_tensor_index
            0,
            lambda shapes: (
                _mxfp8_swizzled_scale_len(
                    shapes[0][0], shapes[0][1], SfLayout.layout_128x4
                )
                if len(shapes[2]) == 1
                else shapes[0][0]
            ),
        ),
        ConstraintSpec(
            5,  # out_tensor_index
            0,
            lambda shapes: shapes[0][0],
        ),
    ),
)

_MM_MXFP8_CUTE_DSL_TUNING_CONFIG = replace(
    _MM_MXFP8_TUNING_CONFIG,
    use_cuda_graph=True,
    # Rank the runners from a cold L2.
    use_cold_l2_graph_replay=True,
    use_cold_l2_cache=True,
    # As for BF16 (#6360), time a chain of 16 back-to-back launches per cold-L2
    # sample instead of a single launch, each launch on its own lane of the
    # weights and their scales.
    cold_chain_launches=16,
    profile_arena_input_indices=(1, 3),  # b, b_descale
)


def _bmm_mxfp8_cute_dsl_m_buckets(max_m: int) -> Tuple[int, ...]:
    """M buckets for bmm_mxfp8(backend="cute-dsl"), which only runs m % 128 == 0."""
    buckets = get_hybrid_num_tokens_buckets(max_m, 128)
    return tuple(m for m in buckets if m % 128 == 0) or (128,)


# bmm_mxfp8(backend="cute-dsl") inputs: A [b, m, k], B, A_scale, B_scale, out [b, m, n],
# out_scale. Profiling tensors for an M bucket are contiguous; the kernel pads each
# batch's scales to whole 128-row blocks.
_BMM_MXFP8_CUTE_DSL_TUNING_CONFIG = TuningConfig(
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            (0,),
            (1,),
            _bmm_mxfp8_cute_dsl_m_buckets,
            map_to_hybrid_bucket_uncapped,
        ),
    ),
    constraint_specs=(
        ConstraintSpec(
            2,
            0,
            lambda shapes: (
                shapes[0][0]
                * _mxfp8_swizzled_scale_len(
                    shapes[0][1], shapes[0][2], SfLayout.layout_128x4
                )
            ),
        ),
        ConstraintSpec(4, 1, lambda shapes: shapes[0][1]),
        ConstraintSpec(
            5,
            0,
            lambda shapes: (
                _pad_up(shapes[0][0] * shapes[0][1], 128) * shapes[4][2] // 32
                if shapes[5][0]
                else 0
            ),
        ),
    ),
    use_cuda_graph=True,
    use_cold_l2_graph_replay=True,
    use_cold_l2_cache=True,
)


# SM8x only: ``mm_fp4`` imports the runners factory here on its first call.
_sm8x_mm_fp4_runners: Optional[Callable[..., Any]] = None


def _is_capturing_on(device: torch.device) -> bool:
    """Whether ``device``'s current stream is capturing a CUDA graph (``torch.cuda`` reads the
    current device's, which a tensor on another device is not on)."""
    if device.index == torch.cuda.current_device():
        return torch.cuda.is_current_stream_capturing()
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


# bmm_mxfp8(backend="cudnn") inputs: A [b, m, k], B, A_scale, B_scale, out, workspace.
# The cuDNN graph reads A_scale as [b, pad128(m), pad4(k / 32)] for the profiled M,
# so A_scale must grow with the M bucket like A and out do.
_BMM_MXFP8_CUDNN_TUNING_CONFIG = TuningConfig(
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            (0,),  # a_tensor_index
            (-2,),
            get_hybrid_num_tokens_buckets,
            map_to_hybrid_bucket_uncapped,
        ),
    ),
    constraint_specs=(
        ConstraintSpec(
            2,  # a_descale_tensor_index
            0,
            lambda shapes: (
                shapes[0][0]
                * _mxfp8_swizzled_scale_len(
                    shapes[0][1], shapes[0][2], SfLayout.layout_128x4
                )
            ),
        ),
        ConstraintSpec(
            4,  # out_tensor_index
            -2,
            lambda shapes: shapes[0][-2],
        ),
        ConstraintSpec(
            5,  # workspace_buffer index: wildcarded out of the cache key, as in
            0,  # _FP8_GEMM_SM100_TUNING_CONFIG
            lambda shapes: shapes[5][0],
        ),
    ),
)


@backend_requirement(
    {
        "cudnn": _cudnn_gemm_fp4_requirement,
        "trtllm": _trtllm_gemm_fp4_requirement,
        "cutlass": _cutlass_gemm_fp4_requirement,
        "cute-dsl": _cute_dsl_gemm_fp4_requirement,
        "cutedsl_low_latency": _cutedsl_low_latency_gemm_fp4_requirement,
        "b12x": _b12x_gemm_fp4_requirement,
        "cake": cake_mm_fp4_requirement,
    },
    common_check=_check_mm_fp4_problem_size,
    heuristic_func=_heuristic_func_mm_fp4,  # result stored in mm_fp4.suitable_auto_backends
    bypass=_batch_invariant_requested,
)
@flashinfer_api(trace=mm_fp4_trace, pdl_static=("b", "b_descale"))
def mm_fp4(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    block_size: int = 16,
    use_8x4_sf_layout: bool = False,
    backend: Literal[
        "cudnn",
        "trtllm",
        "cutlass",
        "cute-dsl",
        "cutedsl_low_latency",
        "b12x",
        "cake",
        "auto",
    ] = "auto",
    use_nvfp4: bool = True,
    enable_pdl: bool = True,
    *,
    batch_invariant: bool = False,
) -> torch.Tensor:
    r"""MM FP4

    Parameters
    ----------
    a: torch.Tensor
        Input tensor, shape (m, k), fp4 e2m1fn_x2 or uint8.
        ``backend="cudnn"`` requires unit stride along packed K (``a.stride(-1) == 1``).

    b: torch.Tensor
        Mat2 tensor, shape (k, n), should be column major, fp4 e2m1fn_x2 or uint8.
        ``backend="cudnn"`` requires unit stride along packed K (``b.stride(-2) == 1``).

    a_descale: torch.Tensor
        Block scale tensor for A, shape (m, k // block_size): the scales that fp4
        quantization of A returns, unchanged. NVFP4 uses E4M3 (float8_e4m3fn or
        uint8), MXFP4 uses UE8M0 (uint8). With the 128x4 layout both dimensions
        are padded (m to a multiple of 128, k // block_size to a multiple of 4).

    b_descale: torch.Tensor
        Block scale tensor for B, shape (k // block_size, n): the transpose of the
        (n, k // block_size) scales that fp4 quantization of B returns. The same
        encoding rules apply as for a_descale. With the 128x4 layout both
        dimensions are padded (k // block_size to a multiple of 4, n to a
        multiple of 128).

    alpha: Optional[torch.Tensor]
        Global scale tensor, float scalar, or a float32 tensor of ``m``
        elements holding one dequant scale per row of ``a`` (activations
        quantized with a dynamic per-token NVFP4 global scale). The per-token
        form is implemented by the ``"cute-dsl"`` backend on SM100/SM103
        (``backend="auto"`` selects it) and by the experimental ``"cake"``
        backend (explicit opt-in, or a tuned ``"auto"`` candidate; see
        ``backend``).

        With ``"cutlass"`` on GPUs other than SM8x, ``None`` means a scalar
        1.0, also under CUDA graph capture. A call under capture uses the
        cached 1.0 of ``_prepare_alpha_for_launch``, or, while none is cached
        on that device, a new 1.0 created inside the graph. On SM8x every
        backend runs the SM8x dense FP4 GEMM, where ``None`` also means 1.0,
        but the first such call on a device must run outside capture.

        Cost: with ``"cutlass"`` (and ``"auto"`` when it runs CUTLASS) on
        GPUs other than SM8x, a call with ``alpha=None`` outside capture may
        find no 1.0 cached for its device. It then fills one on a private
        stream and synchronizes that stream before caching it. On the RTX 5090
        there was one more wait. When this private stream was the first CUDA
        stream the process created, creating it also waited for work queued
        on the default stream.

    out_dtype: torch.dtype
        Output dtype, bf16 or fp16. When ``backend="trtllm"``, only ``bf16`` is supported.

    out: Optional[torch.Tensor]
        Out tensor, shape (m, n), bf16 or fp16, defaults to ``None``.
        Must be contiguous for ``backend="cudnn"`` when the cuDNN override-shape
        path is unavailable (cuDNN < 9.23.1); ``backend="auto"`` then skips cuDNN.

    block_size: int
        Block size for FP4 quantization, only 16 and 32 are supported. 16 in case of nvfp4 quantization. 32 in case of mxfp4 quantization.

    use_8x4_sf_layout: bool
        Whether to use 8x4 scale factor layout or 128x4 scale factor layout, defaults to False.

    backend: Literal["cudnn", "trtllm", "cutlass", "cute-dsl", "cutedsl_low_latency", "b12x", "cake", "auto"]
        Backend to use, defaults to ``"auto"``. On SM120, ``"auto"`` prefers
        ``"b12x"`` (NVFP4 from CUDA 12.9, MXFP4 from CUDA 13), then
        ``"cutlass"``, then ``"cudnn"``. With
        ``FLASHINFER_FP4_GEMM_DISABLE_STREAM_K=1`` on SM12x (SM120, SM121),
        ``"auto"`` offers only ``"cutlass"`` when CUTLASS can run the call.
        ``batch_invariant=True`` and a per-token ``alpha`` still decide their
        calls first.
        Otherwise it chooses as it does without the flag. When another
        backend can run the call, it logs on the first such call that the flag
        did not narrow it to CUTLASS. With the flag, an ``"auto"``
        call narrowed to CUTLASS that finds no valid tuned tactic uses
        CUTLASS's default tactic; under ``autotune_v2`` strict replay such a
        miss raises instead. On SM12x,
        ``"cutlass"`` requires N to be a multiple of 8, K a multiple of 32,
        uint8-packed operands, a contiguous ``a``, and a ``b`` whose
        transpose is contiguous, both starting at 16-byte aligned addresses.
        ``a_descale``, ``b_descale`` and a given ``out`` must also start at
        16-byte aligned addresses. The N, K, dtype and address limits do not
        apply to an ``a`` with no rows.
        On other
        architectures, ``"auto"`` selects between ``"cudnn"`` and ``"cutlass"``
        based on the current CUDA and cuDNN versions. The ``"trtllm"`` and
        ``"cute-dsl"`` backends are never auto-selected because they require
        different weight preparation. The ``"cutedsl_low_latency"`` backend is the last
        heuristic candidate for eligible SM100/SM103 problems and requires
        ``M <= 8``, 16-byte aligned 128x4 scale factors, and K divisible by 64
        for NVFP4 or 128 for MXFP4. The experimental ``"cake"`` backend (SM100/SM103) serves
        the per-token alpha NVFP4 case only: ``alpha`` of shape ``(m,)``,
        128x4 scale factors, ``b`` the column-major view of a contiguous
        ``(n, k)`` weight, ``N % 8 == 0`` and ``N >= 32``, ``K % 256 == 0``,
        ``enable_pdl``, and a contiguous bf16 / fp16 output; see
        ``flashinfer/experimental/cake_nvfp4_per_token/README.md``. For such a
        call ``"auto"`` adds ``"cake"`` after ``"cute-dsl"`` when
        ``FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1`` is set and
        ``FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES=1`` is not, and outside
        tuning only while the autotuner holds a ``"cake"`` result. Without
        tuning, ``"auto"`` still runs ``"cute-dsl"``. Under ``flashinfer.autotune()``,
        ``"cake"`` is measured with ``"cute-dsl"`` and runs only when it is
        the fastest.
        On SM120/SM121, explicit ``"cute-dsl"`` supports packed
        uint8 NVFP4 inputs with BF16 output, 128x4 scale factors, and logical
        N and K divisible by 64. Logical M may be ragged. A and B scale storage
        must retain physical M and N padding, respectively, to multiples of
        128 rows. Packed inputs and output retain their logical dimensions.

    use_nvfp4: bool
        Whether to use nvfp4 quantization or mxfp4 quantization, defaults to ``True``.
        See the ``block_size`` parameter for related constraints.
        For raw uint8 scales, the caller must supply the matching encoding.

    enable_pdl: bool
        Whether to enable Programmatic Dependent Launch (PDL) for the ``cute_dsl``
        and ``cutedsl_low_latency`` backends, defaults to ``True``. PDL allows overlapping
        the tail of one kernel with the start of the next for reduced launch latency.
        The SM120/SM121 ``"cute-dsl"`` implementation uses ordinary
        stream-ordered launches for either value. This parameter is ignored
        by other backends.
    batch_invariant: bool
        ``True`` runs the batch-invariant NVFP4 (``use_nvfp4=True``) or MXFP4
        GEMM class in place of the backends (requires ``backend="auto"``, the
        128x4 swizzled scale layout, a scalar ``alpha`` and bf16 / fp16
        output): a row of the output is bit-identical whatever the number of
        rows, the row's position in the batch or the configuration chosen, and
        the result is deterministic. cuDNN selects the batch-invariant plan directly.
        The specification is ``flashinfer.batch_invariant.fingerprint("mm_fp4", N=,
        K=, out_dtype=, use_nvfp4=, arch=)``. Unsupported inputs raise
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`
        instead of falling back. See ``flashinfer/batch_invariant/README.md``.

    Notes
    -----
    On SM120 and SM121, b12x and cuDNN require nonempty, 16-byte aligned inputs,
    scales and output. b12x requires 32-byte alignment for ``a`` and ``b``.

    For NVFP4 with cuDNN or CUTLASS, use the 128x4 scale layout for both
    operands with ``nvfp4_quantize(..., do_shuffle=False)``. For MXFP4 with
    cuDNN, use ``mxfp4_quantize(...)``.

    On all supported architectures, cuDNN requires ``a_descale`` and
    ``b_descale`` to each be 2D or 3D.
    A flat scale tensor raises ``ValueError`` with ``backend="cudnn"`` and
    excludes cuDNN from ``backend="auto"``.

    When trtllm backend is used, b must be quantized with 128x4 layout and `do_shuffle=True`. a can be quantized with either 128x4 or 8x4 layout (controlled by `use_8x4_sf_layout`) and `do_shuffle=False`.
    When cute_dsl backend is used, both a and b should be quantized with 128x4 scale factor layout:
    nvfp4_quantize(..., do_shuffle=False) for NVFP4, or mxfp4_quantize(...) for MXFP4.
    The cutedsl_low_latency backend uses the same 128x4 scale factor layouts and requires
    a_descale and b_descale to start at a 16-byte aligned address.
    On SM8x every backend runs the SM8x dense GEMM, which sums each k128 in FP32. On SM86 and
    SM89, for an FP16 output of unshuffled NVFP4 operands with 128x4 scales, the autotuner may
    instead pick the candidate that sums each k128 in FP16, which loses products below FP16's
    subnormal range; untuned calls keep FP32.

    On SM120 and SM121 devices with 24 or 128 MiB of L2, b12x can group
    output tiles for large NVFP4 prefills with BF16 output. Each worker
    compiles and caches a kernel in memory on first use of each tactic and
    group size. A short warmup can miss these variants and add compilation
    latency to the first long request. To avoid this, warm each worker with
    the tactics and long-prefill shapes expected in production.

    Returns
    -------
    out: torch.Tensor
        Out tensor, shape (m, n), bf16 or fp16.

    Examples
    --------
    >>> import torch
    >>> from flashinfer import nvfp4_quantize, mm_fp4, SfLayout
    >>> a = torch.randn([48, 128], device="cuda", dtype=torch.bfloat16)
    >>> b = torch.randn([256, 128], device="cuda", dtype=torch.bfloat16)
    >>> a_global_sf = (448 * 6) / a.float().abs().nan_to_num().max()
    >>> b_global_sf = (448 * 6) / b.float().abs().nan_to_num().max()
    >>> a_fp4, a_sf = nvfp4_quantize(a, a_global_sf, sfLayout=SfLayout.layout_128x4, do_shuffle=False)
    >>> b_fp4, b_sf = nvfp4_quantize(b, b_global_sf, sfLayout=SfLayout.layout_128x4, do_shuffle=True)
    >>> out = mm_fp4(a_fp4, b_fp4.T, a_sf, b_sf.T, 1.0/(a_global_sf * b_global_sf), torch.bfloat16, None, backend="trtllm")
    >>> out.shape
    torch.Size([48, 256])
    """
    if (
        isinstance(alpha, torch.Tensor)
        and alpha.device != a.device
        and (batch_invariant or a.shape[0] != 0)
    ):
        # Move an alpha on the host or on another GPU to a's device once,
        # before dispatch and tuning. The b12x and CUTLASS backends copy a
        # host alpha to the GPU at launch. Under autotune(True), however, the
        # tuner profiles each tactic inside CUDA graph capture, where that
        # copy is not allowed. The cuDNN backend passes alpha's address to its
        # kernel unchanged, so with a host alpha the kernel would read host
        # memory. The cake backend and the batch-invariant path require every
        # operand on one CUDA device. Without batch_invariant, an empty batch
        # returns below without reading alpha.
        alpha = alpha.to(a.device)

    if batch_invariant:
        from .batch_invariant.tuning import mm_fp4_batch_invariant_auto

        return mm_fp4_batch_invariant_auto(
            a,
            b,
            a_descale,
            b_descale,
            alpha,
            out_dtype,
            out,
            block_size,
            use_8x4_sf_layout,
            backend,
            use_nvfp4,
        )

    # allocate the output tensor if not provided
    if out is None:
        out = torch.empty(
            (a.shape[0], b.shape[1]),
            device=a.device,
            dtype=out_dtype,
        )
    # An empty batch has nothing to compute, and the kernels cannot be
    # launched on it (the CuTe-DSL one dies with SIGFPE).
    if a.shape[0] == 0:
        return out

    major, minor = get_compute_capability(a.device)
    # a capturing SM8x stream takes its scratch from the allocator, not the shared stream cache
    workspace_buffer = (
        None
        if major == 8 and _is_capturing_on(a.device)
        else _get_stream_cache_buf("mm_fp4_workspace", DEFAULT_WORKSPACE_SIZE, a.device)
    )

    # Auto-select the best backend
    if backend == "auto":
        backends = mm_fp4.suitable_auto_backends
    else:
        backends = [backend]

    # At this point, backends contains a supported backend if specified, or all supported backends if backend='auto'.
    # Lazy initialization of runners to avoid overhead of creating a new runner that will not be used

    # For a per-token alpha the requirement functions and _heuristic_func_mm_fp4
    # have already narrowed the candidates to the CuTe-DSL backend, followed by
    # the cake backend when it is an automatic candidate. A backend without the
    # per-row epilogue would silently apply alpha[0] to every row, so keep a
    # backstop for skip_check=True rather than trust the list.
    per_token_alpha = _is_per_token_alpha(alpha)
    if per_token_alpha and backends not in (
        ["cute-dsl"],
        ["cake"],
        ["cute-dsl", "cake"],
    ):
        raise ValueError(
            "per-token alpha is only implemented by the 'cute-dsl' and 'cake' "
            f"backends (SM100/SM103), got backends {list(backends)}."
        )
    if backends == ["cake"]:
        # Experimental generated-program backend: its own host dispatch, no
        # autotuner. Explicit backend="cake" only: "auto" lists cake after
        # cute-dsl, never alone, and tunes it through cake_gemm_fp4_runner.
        from ..experimental.cake_nvfp4_per_token.cake_backend import (
            mm_fp4_per_token,
        )

        return mm_fp4_per_token(a, b, a_descale, b_descale, alpha, out)

    tuner = AutoTuner.get()
    if per_token_alpha:
        # Rides on the 128x4 config: _cute_dsl_gemm_fp4_requirement rejects 8x4
        # scales, so an 8x4 + per-token call never reaches this point.
        tuning_config = _MM_FP4_TUNING_CONFIG_128x4_PER_TOKEN_ALPHA
    elif use_8x4_sf_layout:
        tuning_config = _MM_FP4_TUNING_CONFIG_8x4
    else:
        tuning_config = _MM_FP4_TUNING_CONFIG_128x4
    if list(backends) == ["cutedsl_low_latency"]:
        tuning_config = _cutedsl_low_latency_chain_timing(tuning_config, 1, 3)

    if major == 8:  # every backend runs the SM8x dense GEMM
        global _sm8x_mm_fp4_runners
        if _sm8x_mm_fp4_runners is None:
            from .fp4_dense_sm8x import sm8x_mm_fp4_runners

            _sm8x_mm_fp4_runners = sm8x_mm_fp4_runners

        runners = _sm8x_mm_fp4_runners(
            a, b, a_descale, b_descale, alpha, out_dtype, out, use_8x4_sf_layout,
            backends == ["trtllm"], use_nvfp4,
        )  # fmt: skip
    else:
        backend_to_runner_factory = {
            "cudnn": lambda: _cudnn_gemm_fp4_runner(tuning_config),
            "trtllm": lambda: get_trtllm_gemm_module().trtllm_fp4_gemm_runner(
                use_8x4_sf_layout
            ),
            "cutlass": lambda: get_cutlass_fp4_gemm_module(
                major, minor
            ).cutlass_fp4_gemm_runner(),
            "cute-dsl": lambda: _cute_dsl_gemm_fp4_runner(
                major, minor, enable_pdl, out_dtype, use_nvfp4
            ),
            "cutedsl_low_latency": lambda: _cutedsl_low_latency_blockscaled_gemm_runner(
                major * 10 + minor, enable_pdl
            ),
            "b12x": lambda: _b12x_gemm_fp4_runner(
                major, minor, enable_pdl, out_dtype, use_nvfp4
            ),
            "cake": lambda: _cake_per_token_auto_candidate().cake_gemm_fp4_runner(
                use_8x4_sf_layout, enable_pdl
            ),
        }
        runners = [backend_to_runner_factory[cur_backend]() for cur_backend in backends]

    inputs = [
        a,
        b,
        a_descale,
        b_descale,
        alpha,
        out_dtype,
        out,
        block_size,
        use_nvfp4,
        workspace_buffer,
    ]
    # The automatic cake candidate follows cute-dsl, listed by
    # _heuristic_func_mm_fp4 only while the tuner may select it. Drop it when
    # these exact operands are outside what it serves, so a cached cake winner
    # never meets operands it rejects; the call then keeps cute-dsl.
    if (
        major != 8
        and len(runners) > 1
        and backends[-1] == "cake"
        and not _cake_per_token_auto_candidate().cake_fp4_gemm_serves(
            inputs, use_8x4_sf_layout, enable_pdl
        )
    ):
        runners.pop()
    runner, tactic = tuner.choose_one(
        "fp4_gemm",
        runners,
        tuning_config,
        inputs,
    )

    runner(inputs=inputs, tactic=tactic)
    return out


@supported_compute_capability([80, 86, 87, 89, 90, 100, 103, 107, 110, 120, 121])
def _cudnn_bmm_fp8_requirement(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cudnn", "cublas", "cutlass", "auto"] = "cublas",
    batch_invariant: bool = False,
    bias: Optional[torch.Tensor] = None,
):
    if bias is not None:
        raise ValueError("bmm_fp8 supports a bias only with the cublas backend.")
    return _cudnn_available_or_raise_for_backend(backend)


@supported_compute_capability([80, 86, 87, 89, 90, 100, 103, 107, 110, 120, 121])
def _cublas_bmm_fp8_requirement(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cudnn", "cublas", "cutlass", "auto"] = "cublas",
    batch_invariant: bool = False,
    bias: Optional[torch.Tensor] = None,
):
    return True


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 110, 120, 121])
def _cutlass_bmm_fp8_requirement(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cudnn", "cublas", "cutlass", "auto"] = "cublas",
    batch_invariant: bool = False,
    bias: Optional[torch.Tensor] = None,
):
    if bias is not None:
        raise ValueError("bmm_fp8 supports a bias only with the cublas backend.")
    if A.dtype == torch.float8_e5m2 or B.dtype == torch.float8_e5m2:
        raise ValueError("e5m2 is not supported for bmm_fp8 with cutlass backend")
    return True


# cute-dsl bmm_fp8 is Rubin (sm107) only; the heuristic below never offers it
# on sm100/sm103, so advertising those here would let an explicit
# backend="cute-dsl" through to an empty runner list and an assert.
# SM8x takes the empty list to its dense GEMM.
@supported_compute_capability([80, 86, 87, 89, 107])
def _cute_dsl_bmm_fp8_requirement(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cudnn", "cublas", "cutlass", "cute-dsl", "auto"] = "cublas",
    batch_invariant: bool = False,
    bias: Optional[torch.Tensor] = None,
):
    """Requirement check for CuTe-DSL FP8 BMM backend."""
    if bias is not None:
        raise ValueError("bmm_fp8 supports a bias only with the cublas backend.")
    if not CUTE_DSL_AVAILABLE:
        raise ValueError(
            "CuTe-DSL is not available. Please install cutlass with cute support."
        )
    if get_compute_capability(A.device)[0] != 8:  # SM8x generates no CuTe-DSL code
        _check_cute_dsl_arch(A.device)

    # Check dimensions are 3D (batch, m, k) and (batch, k, n)
    if A.dim() != 3 or B.dim() != 3:
        raise ValueError("CuTe-DSL FP8 BMM requires 3D tensors")

    # Check alignment (16-byte alignment for TMA)
    batch, m, k = A.shape
    _, _, n = B.shape
    if m % 16 != 0 or n % 16 != 0 or k % 16 != 0:
        raise ValueError("CuTe-DSL FP8 BMM requires dimensions to be multiples of 16")

    # Blackwell/Rubin kernel requires A and B to have the same dtype
    if A.dtype != B.dtype:
        raise ValueError(
            "CuTe-DSL FP8 BMM requires A and B to have the same dtype. "
            f"Got A.dtype={A.dtype}, B.dtype={B.dtype}"
        )

    return True


def _validate_bmm_fp8_scales(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
) -> None:
    for scale_name, scale_tensor, operand in [
        ("A_scale", A_scale, A),
        ("B_scale", B_scale, B),
    ]:
        if scale_tensor.numel() != 1:
            raise ValueError(
                f"{scale_name} must be a scalar (tensorwide FP32), got shape {scale_tensor.shape}. "
                "For groupwise scaling, use gemm_fp8_nt_groupwise instead."
            )
        if scale_tensor.dtype != torch.float32:
            raise ValueError(
                f"{scale_name} must be torch.float32, got {scale_tensor.dtype}"
            )
        if scale_tensor.device != operand.device or scale_tensor.device.type != "cuda":
            raise ValueError(
                f"{scale_name} must be on the same CUDA device as the operand, "
                f"got {scale_tensor.device} vs {operand.device}"
            )


@supported_compute_capability([100, 103, 107])
def _check_bmm_fp8_problem_size(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cudnn", "cublas", "cutlass", "auto"] = "cublas",
    batch_invariant: bool = False,
    bias: Optional[torch.Tensor] = None,
):
    _validate_fp8_output_dtype(dtype)
    _validate_bmm_fp8_scales(A, B, A_scale, B_scale)
    if bias is not None:
        if bias.shape != (B.shape[2],) or bias.dtype != dtype:
            raise ValueError(
                f"bias must have shape {(B.shape[2],)} and dtype {dtype}, "
                f"got {tuple(bias.shape)} and {bias.dtype}."
            )
        # cuBLASLt FP8 GEMMs need 16-byte-aligned pointers, the bias included;
        # with a bias that is not, it lists no algo.
        if not bias.is_contiguous() or bias.data_ptr() % 16 != 0:
            raise ValueError("bias must be contiguous and 16-byte aligned.")
    return True


# One-shot guard so the SM12x cuDNN-skip warning fires once per process, not
# on every ``bmm_fp8(backend="auto")`` call (the heuristic runs per-call).
_CUDNN_SM12X_SKIP_LOGGED: set = set()


def _heuristic_func_bmm_fp8(
    suitable_backends: List[str],
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cudnn", "cublas", "cutlass", "cute-dsl", "auto"] = "cublas",
    batch_invariant: bool = False,
    bias: Optional[torch.Tensor] = None,
):
    # No e5m2 for cutlass (but cute-dsl supports it)
    is_e5m2 = A.dtype == torch.float8_e5m2 or B.dtype == torch.float8_e5m2
    is_sm_supported = _match_sm_version(A.device, ["100", "103", "107", "110"])
    is_sm107_supported = _match_sm_version(A.device, ["107"])
    is_sm120_supported = _match_sm_version(A.device, ["120", "121"])

    # Check if dimensions are aligned for cute-dsl (16-byte alignment)
    batch, m, k = A.shape
    _, _, n = B.shape
    is_cute_dsl_aligned = (m % 16 == 0) and (n % 16 == 0) and (k % 16 == 0)
    # Blackwell/Rubin kernel requires A and B to have the same dtype
    is_cute_dsl_same_dtype = A.dtype == B.dtype

    # preserve order of ["cutlass", "cublas", "cudnn", "cute-dsl"]
    # cute-dsl is placed last as it's still experimental
    heuristic_backends = []

    if "cutlass" in suitable_backends and not is_e5m2:
        if is_sm_supported:
            heuristic_backends.append("cutlass_sm10x")
        elif is_sm120_supported:
            # supports all K values through padding
            heuristic_backends.append("cutlass_sm12x")
    if "cublas" in suitable_backends:
        heuristic_backends.append("cublas")
    if CUDNN_AVAILABLE and "cudnn" in suitable_backends:
        # On SM12x without override_shape (cuDNN backend < 9.23.1), cuDNN's
        # per-shape ``policy=ALL`` graph build is unbounded host-side work at
        # serving time and its async CUDA fault escapes #3707's synchronous
        # fallback. Gate it out; keep cublas/cutlass. See RFC #3920 rule 6.
        if is_sm120_supported and not _is_cudnn_override_shape_available():
            if "sm12x" not in _CUDNN_SM12X_SKIP_LOGGED:
                _CUDNN_SM12X_SKIP_LOGGED.add("sm12x")
                logger.warning(
                    "Skipping cuDNN in bmm_fp8 auto candidates on SM12x: "
                    "override_shape unavailable (cuDNN backend < 9.23.1); "
                    "policy=ALL per-shape build is unbounded at serving time."
                )
        else:
            heuristic_backends.append("cudnn")

    # SM12x CUTLASS copies the full weight to pad N to 128. In the
    # measured M ranges prefer cuBLAS when that copy is needed. With
    # aligned N the winner varies across devices and cache conditions.
    # Keep CUTLASS first for unaligned K: cuBLASLt can find no algorithm.
    if (
        "cutlass_sm12x" in heuristic_backends
        and "cublas" in heuristic_backends
        and n % 128 != 0
        and n % 16 == 0
        and k % 16 == 0
        and (m <= 2 or 33 <= m <= 128)
    ):
        heuristic_backends.remove("cutlass_sm12x")
        heuristic_backends.append("cutlass_sm12x")

    # On SM107 cuBLAS is the faster untuned default; autotuning still tries all.
    if is_sm107_supported and "cublas" in heuristic_backends:
        heuristic_backends.remove("cublas")
        heuristic_backends.insert(0, "cublas")

    # CuTe-DSL backend is placed last (experimental)
    # Note: CuTe-DSL supports both Float8E4M3FN and Float8E5M2, but requires same dtype
    if (
        CUTE_DSL_AVAILABLE
        and "cute-dsl" in suitable_backends
        and is_cute_dsl_aligned
        and is_cute_dsl_same_dtype
    ):
        # cute-dsl bmm_fp8 is Rubin (sm107) only. Blackwell (sm100/sm103) aligns
        # with main, which has no cute-dsl bmm_fp8 backend.
        if is_sm107_supported:
            heuristic_backends.append("cute-dsl_sm107")

    return heuristic_backends


@backend_requirement(
    {
        "cudnn": _cudnn_bmm_fp8_requirement,
        "cublas": _cublas_bmm_fp8_requirement,
        "cutlass": _cutlass_bmm_fp8_requirement,
        "cute-dsl": _cute_dsl_bmm_fp8_requirement,
    },
    common_check=_check_bmm_fp8_problem_size,
    heuristic_func=_heuristic_func_bmm_fp8,
    bypass=_batch_invariant_requested,
)
@flashinfer_api(trace=bmm_fp8_trace_dispatch)
def bmm_fp8(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cudnn", "cublas", "cutlass", "cute-dsl", "auto"] = "cublas",
    *,
    batch_invariant: bool = False,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""BMM FP8

    Parameters
    ----------
    A: torch.Tensor
        Input tensor, shape (b, m, k), fp8 e4m3 or fp8 e5m2.

    B: torch.Tensor
        Mat2 tensor, shape (b, k, n), should be column major, fp8 e4m3 or fp8 e5m2.

    A_scale: torch.Tensor
        Tensorwide scalar scale tensor for A (1-element ``torch.float32`` on
        the same CUDA device as ``A``). For groupwise scaling, use
        :func:`gemm_fp8_nt_groupwise`.

    B_scale: torch.Tensor
        Tensorwide scalar scale tensor for B (1-element ``torch.float32`` on
        the same CUDA device as ``B``). For groupwise scaling, use
        :func:`gemm_fp8_nt_groupwise`.

    dtype: torch.dtype
        out dtype, bf16 or fp16.

    out: Optional[torch.Tensor]
        Out tensor, shape (b, m, n), bf16 or fp16, defaults to ``None``.

    backend: Literal["cudnn", "cublas", "cutlass", "cute-dsl", "auto"]
        The backend to use for the operation. Defaults to ``"cublas"``.
        ``"auto"`` allows selecting the best tactic from all available backends when autotune is enabled.
        ``"cute-dsl"`` uses CuTe-DSL kernels optimized for SM100+ (Blackwell/Rubin) architectures.

    batch_invariant: bool
        ``True`` runs the batch-invariant fp8 GEMM class in place of the
        backends (requires ``backend="auto"``, A and B of one fp8 dtype, bf16
        or fp16 output): a row's bits are identical whatever the number of
        rows, the row's position, the batch size, the element's position in
        the batch or the configuration chosen, and the result is deterministic.
        ``A_scale * B_scale`` is formed once on the device and applied after
        the fold. cuDNN selects the batch-invariant plan directly. Unsupported inputs raise
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`
        instead of falling back. See ``flashinfer/batch_invariant/README.md``.
        Defaults to ``False``.

    bias: Optional[torch.Tensor]
        Bias tensor, shape (n,), contiguous and 16-byte aligned, with the out
        dtype, added to every batch in the GEMM epilogue. Only the ``"cublas"``
        backend supports it (``"auto"`` picks it). Defaults to ``None``.

    Returns
    -------
    out: torch.Tensor
        Out tensor, shape (b, m, n), bf16 or fp16.

    Examples
    --------
    >>> import torch
    >>> import torch.nn.functional as F
    >>> import flashinfer
    >>> def to_float8(x, dtype=torch.float8_e4m3fn):
    ...     finfo = torch.finfo(dtype)
    ...     min_val, max_val = x.aminmax()
    ...     amax = torch.maximum(min_val.abs(), max_val.abs()).clamp(min=1e-12)
    ...     scale = finfo.max / amax
    ...     x_scl_sat = (x * scale).clamp(min=finfo.min, max=finfo.max)
    ...     return x_scl_sat.to(dtype), scale.float().reciprocal()
    >>>
    >>> input = torch.randn([16, 48, 64], device="cuda", dtype=torch.bfloat16)
    >>> input_fp8, input_inv_s = to_float8(input, dtype=torch.float8_e4m3fn)
    >>> # column major weight
    >>> weight = torch.randn([16, 80, 64], device="cuda", dtype=torch.bfloat16).transpose(-2, -1)
    >>> weight_fp8, weight_inv_s = to_float8(weight, dtype=torch.float8_e4m3fn)
    >>> out = flashinfer.bmm_fp8(input_fp8, weight_fp8, input_inv_s, weight_inv_s, torch.bfloat16)
    >>> out.shape
    torch.Size([16, 48, 80])
    >>> out.dtype
    torch.bfloat16
    """

    if batch_invariant:
        # Here rather than in the problem-size check, which skip_check=True skips.
        if bias is not None:
            raise ValueError(
                "bmm_fp8 supports a bias only with the cublas backend, "
                "not with batch_invariant=True."
            )
        from .batch_invariant.tuning import bmm_fp8_batch_invariant_auto

        return bmm_fp8_batch_invariant_auto(A, B, A_scale, B_scale, dtype, out, backend)

    if out is None:
        out = torch.empty(
            (A.shape[0], A.shape[1], B.shape[2]),
            device=A.device,
            dtype=dtype,
        )

    workspace_buffer = _get_stream_cache_buf(
        "bmm_fp8_workspace", DEFAULT_WORKSPACE_SIZE, A.device
    )

    if backend == "auto":
        # With a bias only cublas qualifies, whatever list the decorator last
        # stored on the function (a concurrent call can replace it).
        backends = ["cublas"] if bias is not None else bmm_fp8.suitable_auto_backends
    elif backend == "cutlass":
        backends = _heuristic_func_bmm_fp8(
            ["cutlass"], A, B, A_scale, B_scale, dtype, out, backend
        )
    elif backend == "cute-dsl":
        backends = _heuristic_func_bmm_fp8(
            ["cute-dsl"], A, B, A_scale, B_scale, dtype, out, backend
        )
    elif backend == "cudnn" and CUDNN_AVAILABLE:
        backends = ["cudnn"]
    else:
        backends = [backend]

    fp8_gemm_sm100(A, B, A_scale, B_scale, out, workspace_buffer, backends, bias)
    return out


class Sm12xGroupwiseShapeError(ValueError, RuntimeError):
    """128-unaligned N rejected on sm120/sm121 (#9555).

    Derives from ValueError so automatic backend selection catches it and
    skips the cutlass backend, and from RuntimeError so explicit
    ``backend="cutlass"`` callers see the same exception type the sm120
    launcher raises for an unimplementable problem (the contract
    ``test_fp8_groupwise_gemm_sm12x_unsupported_shape_raises`` asserts).
    """


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 120, 121])
def _cutlass_gemm_fp8_nt_groupwise_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    scale_major_mode: Optional[Literal["MN", "K"]] = None,
    mma_sm: int = 1,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["cutlass", "trtllm"] = "cutlass",
    batch_invariant: bool = False,
):
    # SM120/121: the stock CUTLASS groupwise kernel accepts 128-unaligned N
    # but returns silently wrong output there (#9555). Reject it so the call
    # fails loudly instead of computing garbage.
    if is_sm12x_supported(a.device) and b.shape[0] % 128 != 0:
        raise Sm12xGroupwiseShapeError(
            "N must be a multiple of 128 for the cutlass fp8 groupwise "
            f"backend on sm120/sm121 (got N={b.shape[0]}); see issue #9555"
        )

    if scale_major_mode is None:
        raise ValueError("scale_major_mode is required in CUTLASS")

    if is_sm12x_supported(a.device):
        m_g, n_g, k_g = scale_granularity_mnk
        if m_g not in (1, 128) or (n_g, k_g) != (128, 128):
            raise ValueError(
                "SM12x CUTLASS requires scale_granularity_mnk=(1, 128, 128) "
                f"or (128, 128, 128), got {scale_granularity_mnk}"
            )
        m, n = a.shape[0], b.shape[0]
        if m % m_g:
            raise ValueError(
                f"M must be a multiple of {m_g} for scale granularity "
                f"{scale_granularity_mnk} on SM12x CUTLASS, got M={m}"
            )
        if n % n_g:
            raise ValueError(
                f"N must be a multiple of {n_g} for scale granularity "
                f"{scale_granularity_mnk} on SM12x CUTLASS, got N={n}"
            )

    return True


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
def _trtllm_gemm_fp8_nt_groupwise_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    scale_major_mode: Optional[Literal["MN", "K"]] = None,
    mma_sm: int = 1,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["cutlass", "trtllm"] = "cutlass",
    batch_invariant: bool = False,
):
    if scale_granularity_mnk != (1, 128, 128):
        raise ValueError("scale_granularity_mnk must be (1, 128, 128) in TRTLLM")
    if a.shape[1] < 256:
        raise ValueError("a.shape[1] must be >= 256 in TRTLLM")
    # The block-scaled FP8 trtllm-gen kernels use TileK=128 with
    # UnrollLoop2xForMma, so K must be a multiple of 2 * TileK = 256.
    if a.shape[1] % 256 != 0:
        raise ValueError(
            f"a.shape[1] must be a multiple of 256 in TRTLLM, got {a.shape[1]}; "
            "use backend='cutlass' for this K"
        )

    return True


def _check_gemm_fp8_nt_groupwise_problem_size(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    scale_major_mode: Optional[Literal["MN", "K"]] = None,
    mma_sm: int = 1,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["cutlass", "trtllm"] = "cutlass",
    batch_invariant: bool = False,
):
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Shape mismatch. a.shape = {a.shape}, b.shape = {b.shape}")

    if a.shape[1] != b.shape[1]:
        raise ValueError(
            f"Shape mismatch. a.shape[1] = {a.shape[1]}, b.shape[1] = {b.shape[1]}"
        )

    if out is None:
        out_dtype = out_dtype or torch.bfloat16
    else:
        out_dtype = out.dtype
    _validate_fp8_output_dtype(out_dtype)
    return True


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 110, 120, 121])
def _cutile_gemm_fp8_nt_groupwise_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    scale_major_mode: Optional[Literal["MN", "K"]] = None,
    mma_sm: int = 1,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["cutlass", "trtllm", "cutile"] = "cutlass",
    batch_invariant: bool = False,
):
    # v1 supports only K-major scales + (1, 128, 128) granularity.
    # MN-major and other granularities are documented follow-ups.
    if scale_major_mode not in (None, "K"):
        raise ValueError(
            f"The cuTile backend currently supports scale_major_mode='K' only; "
            f"got {scale_major_mode!r}."
        )
    m_g, n_g, k_g = scale_granularity_mnk
    if m_g != 1 or (n_g, k_g) != (128, 128):
        raise ValueError(
            f"The cuTile backend currently supports scale_granularity_mnk=(1, 128, 128) only; "
            f"got {scale_granularity_mnk}."
        )
    return True


@supported_compute_capability([107])
def _cute_dsl_gemm_fp8_nt_groupwise_requirement(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    scale_major_mode: Optional[Literal["MN", "K"]] = None,
    mma_sm: int = 1,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["cutlass", "trtllm"] = "cutlass",
    batch_invariant: bool = False,
):
    from ..cute_dsl.availability import is_rubin_cute_dsl_available
    from .kernels.gemm_fp8_groupwise_sm107 import check_problem

    if not is_rubin_cute_dsl_available():
        raise ValueError("The cute-dsl SM107 backend requires CuTe DSL >= 4.8.")
    check_problem(
        a,
        b,
        a_scale,
        b_scale,
        scale_major_mode,
        scale_granularity_mnk,
        out.dtype if out is not None else (out_dtype or torch.bfloat16),
    )
    return True


def _sm107_groupwise_prefers_cute_dsl(
    m: int, n: int, k: int, device: torch.device
) -> bool:
    """Whether the SM107 cute-dsl kernel beats CUTLASS (measured crossover).

    CUTLASS uses a swap-AB kernel for M <= 32, which wins there unless N <= 8192 and K is
    short, long, or split at least 4 ways.
    """
    if m > 32:
        return True
    if n > 8192:
        return False
    if k <= 1280 or k >= 14336:
        return True
    from .kernels.gemm_fp8_groupwise_sm107 import default_tactic

    return default_tactic(m, n, k, device).split_k >= 4


def _heuristic_func_gemm_fp8_nt_groupwise(
    suitable_backends: List[str],
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    scale_major_mode: Optional[Literal["MN", "K"]] = None,
    mma_sm: int = 1,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    backend: str = "auto",
    batch_invariant: bool = False,
):
    if batch_invariant:
        return [
            "batch_invariant"
        ]  # the class replaces the backends (none may be chosen)
    # "trtllm" takes a different scale layout and "cutile" is K-major only, so the
    # automatic choice is between the two backends that share the cutlass contract.
    heuristic_backends = []
    if "specialized" in suitable_backends:
        # allowlisted shape on SM120: the specialized kernels are the
        # measured-fastest choice (and the correct one for unaligned N)
        heuristic_backends.append("specialized")
    if (
        "cute-dsl" in suitable_backends
        and CUTE_DSL_AVAILABLE
        and _match_sm_version(a.device, ["107"])
        and _sm107_groupwise_prefers_cute_dsl(
            a.shape[0], b.shape[0], a.shape[1], a.device
        )
    ):
        heuristic_backends.append("cute-dsl")
    if "cutlass" in suitable_backends:
        heuristic_backends.append("cutlass")
    # Only on a miss: CUTLASS cannot serve the partial N tile (#9555).
    # cuTile eligibility confirms the K-major mode and block granularity;
    # do not launch cuTile or infer native admission from this fallback.
    if (
        not heuristic_backends
        and "cutile" in suitable_backends
        and b.shape == (64, 2048)
        and 1
        <= a.shape[0]
        <= _groupwise_specialized_impl()._allowlist().get((64, 2048), 0)
        and _groupwise_specialized_impl()._is_sm120_exactly(a.device)
        and a.dtype == b.dtype == torch.float8_e4m3fn
        and a_scale.dtype == b_scale.dtype == torch.float32
        and a_scale.shape == (a.shape[0], 16)
        and b_scale.shape == (1, 16)
        and a.device == b.device == a_scale.device == b_scale.device
        and (out is None or (out.device == a.device and out.shape == (a.shape[0], 64)))
    ):
        heuristic_backends.append("composable")
    return heuristic_backends


@functools.cache
def _groupwise_specialized_impl():
    from . import specialized_fp8_blockwise_sm120

    return specialized_fp8_blockwise_sm120


@supported_compute_capability([120])
def _specialized_gemm_fp8_nt_groupwise_requirement(*args, **kwargs):
    return _groupwise_specialized_impl().check_specialized_requirement(*args, **kwargs)


# Carry the heuristic's first eligible backend to the body of this auto call.
# The decorator's suitable_auto_backends attribute is shared across callers.
_groupwise_auto_choice = ContextVar("_groupwise_auto_choice", default=None)


def _select_groupwise_auto_backend(*args, **kwargs):
    choices = _heuristic_func_gemm_fp8_nt_groupwise(*args, **kwargs)
    if choices:
        _groupwise_auto_choice.set(choices[0])
    return choices


def _scope_groupwise_auto_choice(fn):
    @functools.wraps(fn)
    def scoped(*args, **kwargs):
        # backend is the tenth positional parameter; its default is cutlass.
        backend = args[9] if len(args) > 9 else kwargs.get("backend")
        if backend != "auto":
            return fn(*args, **kwargs)
        token = _groupwise_auto_choice.set(None)
        try:
            return fn(*args, **kwargs)
        finally:
            _groupwise_auto_choice.reset(token)

    # Keep the decorator's live introspection attributes on the public API.
    scoped.__dict__ = fn.__dict__
    return scoped


@_scope_groupwise_auto_choice
@backend_requirement(
    {
        "specialized": _specialized_gemm_fp8_nt_groupwise_requirement,
        "cutlass": _cutlass_gemm_fp8_nt_groupwise_requirement,
        "trtllm": _trtllm_gemm_fp8_nt_groupwise_requirement,
        "cutile": _cutile_gemm_fp8_nt_groupwise_requirement,
        "cute-dsl": _cute_dsl_gemm_fp8_nt_groupwise_requirement,
    },
    common_check=_check_gemm_fp8_nt_groupwise_problem_size,
    heuristic_func=_select_groupwise_auto_backend,
)
@flashinfer_api(trace=gemm_fp8_nt_groupwise_trace)
def gemm_fp8_nt_groupwise(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    scale_major_mode: Optional[Literal["MN", "K"]] = None,
    mma_sm: int = 1,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal[
        "cutlass", "trtllm", "cutile", "cute-dsl", "specialized", "auto"
    ] = "cutlass",
    *,
    batch_invariant: bool = False,
) -> torch.Tensor:
    r"""Performs matrix multiplication with FP8 data types using groupwise scaling.

    This function implements a GEMM operation that allows for fine-grained control over
    scale granularity across different dimensions. Currently only supported on NVIDIA
    Blackwell architecture.

    Parameters
    ----------
    a: torch.Tensor
        Row-major input tensor shape (m, k), fp8 e4m3 or fp8 e5m2.

    b: torch.Tensor
        Column-major input tensor shape (n, k), fp8 e4m3 or fp8 e5m2.

    a_scale: torch.Tensor
        if the backend is ``cutlass``:
            Column-major scale tensor for a, shape ``(m, k // block_size)`` if scale_major_mode is ``K``
            or shape ``(k // block_size, m)`` if scale_major_mode is ``MN``
        if the backend is ``trtllm``:
            scale_major_mode should be None, the scale tensor should be (m, k // block_size),
            contiguous on the first dimension

    b_scale: torch.Tensor
        if the backend is ``cutlass``:
            Row-major scale tensor for b, shape ``(n // block_size, k // block_size)`` if scale_major_mode is ``K``
            or shape ``(k // block_size, n // block_size)`` if scale_major_mode is ``MN``
        if the backend is ``trtllm``:
            scale_major_mode should be None, the scale tensor should be (k // block_size, n // block_size),
            contiguous on the first dimension

    scale_granularity_mnk: Tuple[int, int, int]
        The granularity of the scale tensor, (m_granularity, n_granularity, k_granularity).

    scale_major_mode: Literal["MN", "K"]
        The layout mode of scale tensor, `MN` for MN-major scale with shape of
        ``(ceil(k / k_granularity), *)`` and `K` for K-major scale with shape of
        ``(*, ceil(k / k_granularity))``

    mma_sm: int
        How many SMs to use for the MMA operation, must be 1 or 2.
        2 is faster when number of rows (M) per group is large (>= 256).

    out: Optional[torch.Tensor]
        Output tensor, shape (m, n). If not specified, we will create an output tensor explicitly.

    out_dtype: Optional[torch.dtype]
        If out is not specified, we will create an output tensor with this dtype.
        Defaults to ``torch.bfloat16``.

    backend: Literal["cutlass", "trtllm", "cutile", "cute-dsl", "specialized", "auto"]
        The backend to use for the operation. Defaults to ``"cutlass"``.

        ``"specialized"`` (SM120 only) runs agent-generated shape-specialized
        kernels for the fp8 1x128/128x128 blockwise decode shapes listed in
        ``specialized_fp8_blockwise_sm120_allowlist.json``; a call it cannot
        serve falls back to a composable torch path (dequant + matmul),
        never to another fused backend. ``"auto"`` also routes to it on the
        allowlisted shapes. If the native kernel declines the SM120 N=64
        decode class, auto uses dequant + matmul because CUTLASS cannot serve
        that N. ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` disables the
        native specialized kernel.

        ``"auto"`` chooses between ``"cutlass"`` and ``"cute-dsl"``: on sm_107 it runs
        ``"cute-dsl"`` where that is faster (see ``_sm107_groupwise_prefers_cute_dsl``),
        and ``"cutlass"`` everywhere else.

        ``"cute-dsl"`` (sm_107 only) runs the CuTe-DSL ``SM107BlockwiseGemmKernel`` with
        split-K. It requires ``scale_major_mode="MN"``,
        ``scale_granularity_mnk=(1, 128, 128)``, e4m3 inputs, ``n`` and ``k`` multiples of
        128 and ``m`` a multiple of 4; ``mma_sm`` is ignored.

        ``"cutile"`` (sm_100 / sm_103 / sm_110 / sm_120 / sm_121) is a pure
        ``cuda.tile`` Python kernel. v1 restrictions enforced by
        ``_cutile_gemm_fp8_nt_groupwise_requirement``: ``scale_major_mode``
        must be ``"K"`` (or ``None``), and ``scale_granularity_mnk`` must be
        ``(1, 128, 128)``. ``out_dtype`` is restricted to bfloat16 / float16
        (the function-level ``_validate_fp8_output_dtype`` rejects fp32 for
        all FP8 backends).

    batch_invariant: bool
        ``True`` runs the batch-invariant block-scale fp8 GEMM class in place of
        the backends (requires ``backend="auto"``, ``scale_granularity_mnk =
        (1, 128, 128)``, e4m3 operands, ``k`` a multiple of 128 and bf16 / fp16
        output; both scale layouts are accepted): a row of the output is
        bit-identical whatever the number of rows, the row's position in the
        batch or the configuration chosen, and the result is deterministic.
        Under autotuning the class's top configurations for the shape are
        profiled; all of them compute the same bits. The specification is
        ``flashinfer.batch_invariant.fingerprint("gemm_fp8_nt_groupwise", K=,
        out_dtype=)``. Unsupported inputs raise
        :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`
        instead of falling back; the operator's own problem-size check runs
        first on this path, as for every backend, and raises ``ValueError``
        for an operand that is not 2-D, a ``k`` mismatch or an output dtype
        other than bf16 / fp16. See ``flashinfer/batch_invariant/README.md``.
        Defaults to ``False``.

    Returns
    -------
    out: torch.Tensor
        Output tensor, shape (m, n).

    Notes
    -----
    The ``m`` should be padded to a multiple of 4 before calling this function, to accommodate the kernel's requirement.
    On SM120/SM121 CUTLASS (``backend="cutlass"``), ``n`` must be a multiple of 128, and ``m`` must also be a multiple of 128 when ``scale_granularity_mnk=(128, 128, 128)``.
    """
    if batch_invariant:
        from .batch_invariant.tuning import gemm_fp8_nt_groupwise_batch_invariant_auto

        return gemm_fp8_nt_groupwise_batch_invariant_auto(
            a,
            b,
            a_scale,
            b_scale,
            scale_major_mode,
            mma_sm,
            scale_granularity_mnk,
            out,
            out_dtype,
            backend,
        )

    allocating_out = out is None
    if allocating_out:
        out_dtype = out_dtype or torch.bfloat16
    else:
        out_dtype = out.dtype

    # NOTE(Zihao): (out_specified, need_padding)
    # (False, False) -> create out_padded tensor explicitly
    # (False, True) -> create out_padded tensor explicitly
    # (True, False) -> use out tensor as out_padded
    # (True, True) -> create out_padded tensor explicitly

    if out is None:
        out = torch.empty(
            a.shape[0],
            b.shape[0],
            device=a.device,
            dtype=out_dtype,
        )

    auto_requested = backend == "auto"
    if auto_requested:
        backend = _groupwise_auto_choice.get()
        if backend is None:
            raise RuntimeError("Missing groupwise auto backend selection")
        if backend == "composable":
            return _groupwise_specialized_impl().run_composable_fallback(
                a, b, a_scale, b_scale, out, scale_major_mode, scale_granularity_mnk
            )

    # "specialized": agent-generated shape-specialized SM120 kernels (see
    # specialized_fp8_blockwise_sm120.py). Reached either explicitly or via
    # "auto" through the backend_requirement heuristic (allowlisted shapes
    # only). An explicitly selected OTHER backend never lands here; an
    # explicit "specialized" the kernel cannot serve falls back to the
    # composable torch path, never to another fused backend.
    if backend == "specialized":
        spec = _groupwise_specialized_impl()

        # Auto checked all supplied tensors (and probed module availability).
        # A fresh contiguous out has the admitted shape, device and dtype and
        # cannot alias a live input. Its address was not known at admission.
        admitted = auto_requested and (not allocating_out or out.data_ptr() % 4 == 0)
        if admitted or spec.is_specialized_supported(
            a,
            b,
            a_scale,
            b_scale,
            scale_major_mode,
            scale_granularity_mnk,
            out,
        ):
            spec.run_specialized_gemm_fp8_blockwise(a, b, a_scale, b_scale, out)
        else:
            spec.run_composable_fallback(
                a,
                b,
                a_scale,
                b_scale,
                out,
                scale_major_mode,
                scale_granularity_mnk,
            )
        return out

    # SM8x runs every backend on its dense GEMM, without the workspace
    sm8x = get_compute_capability(a.device)[0] == 8
    if backend in ("cutlass", "trtllm") and not sm8x:
        workspace_buffer = _get_stream_cache_buf(
            "gemm_fp8_nt_groupwise_workspace", DEFAULT_WORKSPACE_SIZE, a.device
        )

    if sm8x:
        from .fp8_gemm_sm8x import sm8x_gemm_fp8_nt_groupwise

        sm8x_gemm_fp8_nt_groupwise(
            a, b, a_scale, b_scale, out, scale_major_mode, mma_sm, scale_granularity_mnk, backend
        )  # fmt: skip
    elif backend == "cutlass":
        if is_sm12x_supported(a.device):
            # SM120/121 doesn't use mma_sm parameter
            get_gemm_sm120_module().gemm_fp8_nt_groupwise(
                workspace_buffer,
                a,
                b,
                a_scale,
                b_scale,
                out,
                *scale_granularity_mnk,
                scale_major_mode,
            )
        elif is_sm100a_supported(a.device):
            get_gemm_sm100_module().gemm_fp8_nt_groupwise(
                workspace_buffer,
                a,
                b,
                a_scale,
                b_scale,
                out,
                *scale_granularity_mnk,
                scale_major_mode,
                mma_sm,
            )
        else:
            raise ValueError(f"Unsupported device for FP8 GEMM: {a.device}")
    elif backend == "trtllm":
        # mma_sm is ignored
        get_trtllm_gemm_module().trtllm_gemm(
            DtypeTrtllmGen.E4m3,
            DtypeTrtllmGen.Bfloat16,
            workspace_buffer,
            a,
            b,
            a_scale,
            b_scale,
            None,
            out,
            False,
            -1,
        )
    elif backend == "cute-dsl":
        from .kernels.gemm_fp8_groupwise_sm107 import gemm_fp8_nt_groupwise_sm107

        gemm_fp8_nt_groupwise_sm107(a, b, a_scale, b_scale, out)
    elif backend == "cutile":
        from .kernels.cutile.gemm_fp8_nt_groupwise_cutile import (
            gemm_fp8_nt_groupwise_cutile,
        )

        gemm_fp8_nt_groupwise_cutile(
            a,
            b,
            a_scale,
            b_scale,
            out,
            scale_granularity_mnk=scale_granularity_mnk,
            scale_major_mode=scale_major_mode or "K",
        )

    return out


def get_trtllm_gemm_module():
    device = torch.device("cuda", torch.cuda.current_device())
    enable_rubin = get_compute_capability(device) == (10, 7)
    return _get_trtllm_gemm_module_impl(enable_rubin)


@functools.cache
def _get_trtllm_gemm_module_impl(enable_rubin: bool):
    mod = gen_trtllm_gen_gemm_module(enable_rubin=enable_rubin)
    op = mod.build_and_load()
    for library_path in mod.get_library_paths():
        setup_cubin_loader(str(library_path))

    class TrtllmGemmRunner(TunableRunner):
        def __init__(
            self,
            input_dtype: DtypeTrtllmGen,
            output_dtype: DtypeTrtllmGen,
            use_8x4_sf_layout: bool = True,
        ):
            self._gemm_runner = op.trtllm_gemm
            self._use_8x4_sf_layout = use_8x4_sf_layout
            self._input_dtype = input_dtype
            self._output_dtype = output_dtype

        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            return (
                self._use_8x4_sf_layout,
                int(self._input_dtype),
                int(self._output_dtype),
            )

        def unpack_inputs(
            self,
            inputs: List[torch.Tensor],
        ) -> Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]:
            (
                a,
                b,
                a_descale,
                b_descale,
                alpha,
                _,
                out,
                _,
                _,
                workspace_buffer,
            ) = inputs
            return a, b, a_descale, b_descale, alpha, out, workspace_buffer

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> List[int]:
            a_tensor_index = 0
            b_tensor_index = 1

            a = profile.get_opt_shapes()[a_tensor_index]
            b = profile.get_opt_shapes()[b_tensor_index]
            m = a[0]
            n = b[1]
            assert a[1] == b[0], (
                f"The k dimension is inconsistent between A ({a}) and B ({b})"
            )
            if self._input_dtype == DtypeTrtllmGen.E2m1:
                k = a[1] * 2
            else:
                k = a[1]
            (
                a,
                b,
                a_descale,
                b_descale,
                alpha,
                out,
                workspace_buffer,
            ) = self.unpack_inputs(inputs)
            return list(
                op.trtllm_gemm_tactics(
                    m,
                    n,
                    k,
                    self._input_dtype,
                    self._output_dtype,
                    self._use_8x4_sf_layout,
                )
            )

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic: int = -1,
            do_preparation: bool = False,
            **kwargs,
        ):
            a, b, a_descale, b_descale, alpha, out, workspace_buffer = (
                self.unpack_inputs(inputs)
            )
            self._gemm_runner(
                self._input_dtype,
                self._output_dtype,
                workspace_buffer,
                a,
                b.T,
                a_descale,
                b_descale.T,
                alpha,
                out,
                self._use_8x4_sf_layout,
                tactic,
            )
            return out

    def trtllm_gemm_runner(
        input_dtype: DtypeTrtllmGen,
        output_dtype: DtypeTrtllmGen,
        use_8x4_sf_layout: bool = True,
    ):
        return TrtllmGemmRunner(input_dtype, output_dtype, use_8x4_sf_layout)

    def trtllm_fp4_gemm_runner(
        use_8x4_sf_layout: bool = True,
    ):
        return TrtllmGemmRunner(
            DtypeTrtllmGen.E2m1, DtypeTrtllmGen.Bfloat16, use_8x4_sf_layout
        )

    def trtllm_mxfp8_gemm_runner(
        use_8x4_sf_layout: bool = True,
    ):
        # monkey patch to align with cutlass runner's input format
        class TrtllmMxFp8GemmRunner(TrtllmGemmRunner):
            def unpack_inputs(
                self,
                inputs: List[torch.Tensor],
            ) -> Tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]:
                (
                    a,
                    b,
                    a_descale,
                    b_descale,
                    out_dtype,
                    out,
                    workspace_buffer,
                ) = inputs
                assert out_dtype == torch.bfloat16
                return a, b, a_descale, b_descale, None, out, workspace_buffer

        return TrtllmMxFp8GemmRunner(
            DtypeTrtllmGen.MxE4m3, DtypeTrtllmGen.Bfloat16, use_8x4_sf_layout
        )

    # Register the module
    return SimpleNamespace(
        trtllm_gemm_runner=functools.lru_cache(maxsize=64)(trtllm_gemm_runner),
        trtllm_fp4_gemm_runner=functools.lru_cache(maxsize=64)(trtllm_fp4_gemm_runner),
        trtllm_mxfp8_gemm_runner=functools.lru_cache(maxsize=64)(
            trtllm_mxfp8_gemm_runner
        ),
        trtllm_gemm=op.trtllm_gemm,
    )


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 120, 121])
def _check_gemm_fp8_nt_blockscaled_problem_size(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    scale_major_mode: Optional[Literal["MN", "K"]] = "MN",
    mma_sm: int = 1,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
):
    _check_gemm_fp8_nt_groupwise_problem_size(
        a,
        b,
        a_scale,
        b_scale,
        scale_major_mode,
        mma_sm,
        scale_granularity_mnk=(128, 128, 128),
        out=out,
        out_dtype=out_dtype,
        backend="cutlass",
    )

    _cutlass_gemm_fp8_nt_groupwise_requirement(
        a,
        b,
        a_scale,
        b_scale,
        scale_major_mode,
        mma_sm,
        scale_granularity_mnk=(128, 128, 128),
        out=out,
        out_dtype=out_dtype,
        backend="cutlass",
    )

    return True


@backend_requirement(
    {},
    common_check=_check_gemm_fp8_nt_blockscaled_problem_size,
)
@flashinfer_api
def gemm_fp8_nt_blockscaled(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    scale_major_mode: Optional[Literal["MN", "K"]] = "MN",
    mma_sm: int = 1,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    r"""Performs matrix multiplication with FP8 data types using block-scaled scaling.

    Block-scaled scaling is a special case of groupwise scaling where the scale
    granularity is ``(128, 128, 128)``.  See :func:`gemm_fp8_nt_groupwise` for the
    semantics of each parameter.

    Parameters
    ----------
    a : torch.Tensor
        FP8 input tensor.  Shape ``(M, K)``.
    b : torch.Tensor
        FP8 input tensor (transposed weight).  Shape ``(N, K)``.
    a_scale : torch.Tensor
        FP32 block-scale tensor for ``a``, layout determined by ``scale_major_mode``.
    b_scale : torch.Tensor
        FP32 block-scale tensor for ``b``, layout determined by ``scale_major_mode``.
    scale_major_mode : Optional[Literal["MN", "K"]]
        Storage order for the scale tensors.  ``"MN"`` (default) places the
        non-contracted dimension in the major direction; ``"K"`` places the
        contracted dimension in the major direction.
    mma_sm : int
        Number of SMs to fuse per MMA (``1`` or ``2``).  Defaults to ``1``.
    out : Optional[torch.Tensor]
        Pre-allocated output tensor of shape ``(M, N)``.  If ``None``, a new tensor
        is allocated.
    out_dtype : Optional[torch.dtype]
        Output data type.  Defaults to ``torch.bfloat16``.

    Returns
    -------
    torch.Tensor
        Output tensor of shape ``(M, N)`` with dtype ``out_dtype``.

    Notes
    -----
    On SM120/SM121 CUTLASS, both ``M`` and ``N`` must be multiples of ``128``.
    """
    return gemm_fp8_nt_groupwise(
        a,
        b,
        a_scale,
        b_scale,
        scale_granularity_mnk=(128, 128, 128),
        scale_major_mode=scale_major_mode,
        mma_sm=mma_sm,
        out=out,
        out_dtype=out_dtype,
    )


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 120, 121])
def _check_group_gemm_fp8_nt_groupwise_problem_size(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    scale_major_mode: Literal["MN", "K"] = "MN",
    mma_sm: int = 1,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["trtllm", "cutile"] = "trtllm",
    segment_alignment: int = 1,
):
    """Validate the grouped FP8 groupwise GEMM problem size, scales and layout."""
    if segment_alignment < 1:
        raise ValueError(f"segment_alignment must be >= 1, but got {segment_alignment}")
    if a.dtype not in [torch.float8_e4m3fn, torch.float8_e5m2]:
        raise ValueError(f"a must be a float8 tensor, but got {a.dtype}")
    if b.dtype not in [torch.float8_e4m3fn, torch.float8_e5m2]:
        raise ValueError(f"b must be a float8 tensor, but got {b.dtype}")
    if a_scale.dtype not in [torch.float32]:
        raise ValueError(f"a_scale must be a float32 tensor, but got {a_scale.dtype}")
    if b_scale.dtype not in [torch.float32]:
        raise ValueError(f"b_scale must be a float32 tensor, but got {b_scale.dtype}")
    if m_indptr.dtype not in [torch.int32]:
        raise ValueError(f"m_indptr must be a int32 tensor, but got {m_indptr.dtype}")
    if scale_major_mode not in ["MN", "K"]:
        raise ValueError(
            f"scale_major_mode must be either 'MN' or 'K', but got {scale_major_mode}"
        )
    if mma_sm not in [1, 2]:
        raise ValueError(f"mma_sm must be either 1 or 2, but got {mma_sm}")

    # assert a.shape[0] == m_indptr[-1].item()  # Not enabled in consideration of performance
    n = b.shape[1]
    k = b.shape[2]

    if out is None:
        if out_dtype is None:
            out_dtype = torch.bfloat16
    else:
        if out_dtype is None:
            out_dtype = out.dtype
        if out.shape != (a.shape[0], n):
            raise ValueError(
                f"Shape mismatch. out.shape = {out.shape}, (a.shape[0], n) = {(a.shape[0], n)}"
            )
        if out.dtype != out_dtype:
            raise ValueError(
                f"dtype mismatch. out.dtype = {out.dtype}, out_dtype = {out_dtype}"
            )

    _validate_fp8_output_dtype(out_dtype)

    if a.shape[1] != k:
        raise ValueError(f"Shape mismatch. a.shape[1] = {a.shape[1]}, k = {k}")
    if n % 8 != 0:
        raise ValueError(f"n must be a multiple of 8, but got {n}")
    if k % 16 != 0:
        raise ValueError(f"k must be a multiple of 16, but got {k}")

    num_groups = m_indptr.shape[0] - 1

    if is_sm12x_supported(a.device):
        if num_groups > 1:
            raise RuntimeError(
                "group_gemm_fp8_nt_groupwise has correctness issues for num_groups > 1 on SM120/121"
            )

    return True


@backend_requirement(
    {},
    common_check=_check_group_gemm_fp8_nt_groupwise_problem_size,
)
@flashinfer_api
def group_gemm_fp8_nt_groupwise(
    a: torch.Tensor,  # (cum_m, k)
    b: torch.Tensor,  # (batch_size, n, k)
    a_scale: torch.Tensor,  # (ceil(k / gk), ceil(cum_m / gm))
    b_scale: torch.Tensor,  # (batch_size, ceil(k / gk), ceil(n / gn))
    m_indptr: torch.Tensor,  # (batch_size + 1, )
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    scale_major_mode: Literal["MN", "K"] = "MN",
    mma_sm: int = 1,
    out: Optional[torch.Tensor] = None,  # (cum_m, n)
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["trtllm", "cutile"] = "trtllm",
    segment_alignment: int = 1,
) -> torch.Tensor:
    r"""Perform group GEMM with FP8 data types using groupwise scaling. Currently only supported on NVIDIA
    Blackwell architecture.

    Parameters
    ----------
    a: torch.Tensor
        Row-major input tensor shape ``(cum_m, k)``, data type is ``torch.float8_e4m3fn`` or ``torch.float8_e5m2``.
        ``cum_m`` is the cumulative sum of the segment lengths.

    b: torch.Tensor
        Column-major input tensor shape ``(batch_size, n, k)``, data type is ``torch.float8_e4m3fn`` or ``torch.float8_e5m2``.

    a_scale: torch.Tensor
        Column-major scale tensor for a, shape ``(ceil(cum_m / m_granularity), ceil(k / k_granularity))``
        if scale_major_mode is ``K`` or shape ``(ceil(k / k_granularity), ceil(cum_m / m_granularity))``
        if scale_major_mode is ``MN``, data type is ``torch.float32``.

    b_scale: torch.Tensor
        Row-major scale tensor for b, shape ``(batch_size, ceil(n / n_granularity), ceil(k / k_granularity))``
        if scale_major_mode is ``K``, or shape ``(batch_size, ceil(k / k_granularity), ceil(n / n_granularity))``
        if scale_major_mode is ``MN``, with data type ``torch.float32``.

    m_indptr: torch.Tensor
        The indptr of the segment lengths, shape ``(batch_size + 1,)``, data type is ``torch.int32``.
        Each element in ``m_indptr`` must be a multiple of 4.

    scale_granularity_mnk: Tuple[int, int, int]
        The granularity of the scale tensor, (m_granularity, n_granularity, k_granularity).

    scale_major_mode: Literal["MN", "K"]
        The layout mode of scale tensor, `MN` for MN-major scale with shape of
        ``(ceil(k / k_granularity), *)`` and `K` for K-major scale with shape of
        ``(*, ceil(k / k_granularity))``

    mma_sm: int
        How many SMs to use for the MMA operation, must be 1 or 2.
        2 is faster when number of rows (M) per group is large (>= 256).

    out: Optional[torch.Tensor]
        The output tensor, shape ``(cum_m, n)``. If not specified, we will create an output tensor explicitly.

    out_dtype: Optional[torch.dtype]
        The data type of the output tensor, must be ``torch.bfloat16`` or ``torch.float16``.

    backend: Literal["trtllm", "cutile"]
        Backend implementation to use.  ``"trtllm"`` uses the TensorRT-LLM
        grouped GEMM kernel; ``"cutile"`` uses the cuTile Python kernel.
        Defaults to ``"trtllm"``.

    segment_alignment: int
        Row alignment the caller GUARANTEES for every ``m_indptr`` segment offset.
        ``cutile``-backend only. Default ``1`` (arbitrary) uses a gather-based
        fused kernel. Passing a multiple of 128 (segment token counts padded to
        that many rows — the common MoE case) selects a much faster
        aligned-segment TMA kernel. It is a caller contract: it cannot be
        validated at runtime without a host sync that would break CUDA-graph
        capture, and a wrong value silently corrupts output. Ignored by
        ``trtllm``.

    Returns
    -------
    out: torch.Tensor
        The output tensor, shape ``(cum_m, n)``.

    Notes
    -----
    Each value in ``m_indptr`` should be padded to a multiple of 4 before calling this function,
    to accommodate the kernel's requirement.
    """
    if out is None:
        if out_dtype is None:
            out_dtype = torch.bfloat16
    else:
        if out_dtype is None:
            out_dtype = out.dtype

    n = b.shape[1]
    k = b.shape[2]

    out_shape = (a.shape[0], n)
    if out is None:
        out = torch.empty(out_shape, dtype=out_dtype, device=a.device)

    # SM8x runs both backends on its dense GEMM
    if a.is_cuda and get_compute_capability(a.device)[0] == 8:
        from .fp8_gemm_sm8x import sm8x_group_gemm_fp8_nt_groupwise

        sm8x_group_gemm_fp8_nt_groupwise(
            a, b, a_scale, b_scale, m_indptr, out, scale_granularity_mnk, scale_major_mode,
            backend,
        )  # fmt: skip
        return out

    int_workspace_buffer = _get_stream_cache_buf(
        "group_gemm_fp8_nt_groupwise_int_workspace", DEFAULT_WORKSPACE_SIZE, a.device
    )
    float_workspace_buffer = _get_stream_cache_buf(
        "group_gemm_fp8_nt_groupwise_float_workspace", DEFAULT_WORKSPACE_SIZE, a.device
    )

    # cuTile backend: pure cuda.tile Python kernel. A single fused persistent
    # launch handles all groups (boundaries read on-device from ``m_indptr``),
    # so it is CUDA-graph-capturable — no per-group host loop / D2H sync.
    # Constraints are checked by ``_cutile_group_gemm_fp8_nt_groupwise_requirement``.
    if backend == "cutile":
        from .kernels.cutile.gemm_fp8_nt_groupwise_cutile import (
            group_gemm_fp8_nt_groupwise_cutile,
        )

        return group_gemm_fp8_nt_groupwise_cutile(
            a=a,
            b=b,
            a_scale=a_scale,
            b_scale=b_scale,
            m_indptr=m_indptr,
            out=out,
            scale_granularity_mnk=scale_granularity_mnk,
            scale_major_mode=scale_major_mode or "K",
            segment_alignment=segment_alignment,
        )

    batch_size = b.shape[0]
    scale_granularity_m, scale_granularity_n, scale_granularity_k = (
        scale_granularity_mnk
    )
    sf_m = (a.shape[0] + scale_granularity_m - 1) // scale_granularity_m
    sf_n = (n + scale_granularity_n - 1) // scale_granularity_n
    sf_k = (k + scale_granularity_k - 1) // scale_granularity_k
    if scale_major_mode == "K":
        expected_b_scale_shape = (batch_size, sf_n, sf_k)
        if a_scale.ndim != 2 or a_scale.shape[0] < sf_m or a_scale.shape[1] != sf_k:
            raise ValueError(
                f"a_scale shape mismatch for K-major mode: expected (>={sf_m}, {sf_k}), "
                f"got {tuple(a_scale.shape)}"
            )
    elif scale_major_mode == "MN":
        expected_b_scale_shape = (batch_size, sf_k, sf_n)
        if a_scale.ndim != 2 or a_scale.shape[0] != sf_k or a_scale.shape[1] < sf_m:
            raise ValueError(
                f"a_scale shape mismatch for MN-major mode: expected ({sf_k}, >={sf_m}), "
                f"got {tuple(a_scale.shape)}"
            )
    else:
        raise ValueError(f"Unsupported scale_major_mode: {scale_major_mode}")
    if tuple(b_scale.shape) != expected_b_scale_shape:
        raise ValueError(
            f"b_scale shape mismatch for {scale_major_mode}-major mode: "
            f"expected {expected_b_scale_shape}, got {tuple(b_scale.shape)}"
        )

    if is_sm12x_supported(a.device):
        # SM120/121 doesn't use mma_sm parameter
        get_gemm_sm120_module().group_gemm_fp8_nt_groupwise(
            int_workspace_buffer,
            float_workspace_buffer,
            a,
            b,
            a_scale,
            b_scale,
            out,
            m_indptr,
            n,
            k,
            *scale_granularity_mnk,
            scale_major_mode,
        )
    elif is_sm100a_supported(a.device):
        get_gemm_sm100_module().group_gemm_fp8_nt_groupwise(
            int_workspace_buffer,
            float_workspace_buffer,
            a,
            b,
            a_scale,
            b_scale,
            out,
            m_indptr,
            n,
            k,
            *scale_granularity_mnk,
            scale_major_mode,
            mma_sm,
        )
    return out


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 110, 120, 121])
def _check_group_gemm_mxfp8_mxfp4_nt_groupwise_problem_size(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    mma_sm: int = 1,
    tile_m: int = 128,
    tile_n: int = 128,
    tile_k: int = 128,
    swap_ab: bool = True,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
):
    if a.dtype not in [torch.float8_e4m3fn, torch.float8_e5m2]:
        raise ValueError(
            f"a must be a float8_e4m3fn or float8_e5m2 tensor, but got {a.dtype}"
        )
    if b.dtype != torch.uint8:
        raise ValueError(f"b must be a uint8 tensor, but got {b.dtype}")
    if a_scale.dtype != torch.uint8:
        raise ValueError(f"a_scale must be a uint8 tensor, but got {a_scale.dtype}")
    if b_scale.dtype != torch.uint8:
        raise ValueError(f"b_scale must be a uint8 tensor, but got {b_scale.dtype}")
    if m_indptr.dtype != torch.int32:
        raise ValueError(f"m_indptr must be a int32 tensor, but got {m_indptr.dtype}")
    if swap_ab not in [True, False]:
        raise ValueError(f"swap_ab must be a boolean value, but got {swap_ab}")

    if is_sm12x_supported(a.device):
        if mma_sm not in [1]:
            raise ValueError(f"mma_sm must be 1, but got {mma_sm}")
        if tile_m not in [128]:
            raise ValueError(f"tile_m must be 128, but got {tile_m}")
        if tile_n not in [32, 64, 128]:
            raise ValueError(f"tile_n must be 32, 64, or 128, but got {tile_n}")
        if tile_k not in [128]:
            raise ValueError(f"tile_k must be 128, but got {tile_k}")
    else:
        if mma_sm not in [1, 2]:
            raise ValueError(f"mma_sm must be either 1 or 2, but got {mma_sm}")
        if tile_m not in [128]:
            raise ValueError(f"tile_m must be 128, but got {tile_m}")
        if tile_n not in [64, 128, 192, 256]:
            raise ValueError(
                f"tile_n must be one of [64, 128, 192, 256], but got {tile_n}"
            )
        if tile_k not in [128, 256]:
            raise ValueError(f"tile_k must be either 128 or 256, but got {tile_k}")

    # Determine out_dtype if not specified
    if out is None:
        if out_dtype is None:
            out_dtype = torch.bfloat16
    else:
        if out_dtype is None:
            out_dtype = out.dtype

    if out_dtype not in [torch.bfloat16, torch.float16]:
        raise ValueError(
            f"out_dtype must be either torch.bfloat16 or torch.float16, but got {out_dtype}"
        )

    num_groups = m_indptr.shape[0] - 1
    if b.shape[0] != num_groups:
        raise ValueError(
            f"b.shape[0] must equal num_groups (m_indptr.shape[0] - 1), but got b.shape[0]={b.shape[0]}, num_groups={num_groups}"
        )

    n = b.shape[1]
    k = b.shape[2] * 2  # Multiply by 2 because b is e2m1 packed as uint8

    # assert a.shape[0] == m_indptr[-1].item()  # Not enabled in consideration of performance
    if a.shape[1] != k:
        raise ValueError(
            f"a.shape[1] must equal k, but got a.shape[1]={a.shape[1]}, k={k}"
        )

    align_n = 8
    align_k = 128
    if n % align_n != 0:
        raise ValueError(f"n must be a multiple of {align_n}, but got n={n}")
    if k % align_k != 0:
        raise ValueError(f"k must be a multiple of {align_k}, but got k={k}")

    out_shape = (a.shape[0], n)
    if out is not None:
        if out.shape != out_shape:
            raise ValueError(f"out.shape must be {out_shape}, but got {out.shape}")
        if out.dtype != out_dtype:
            raise ValueError(f"out.dtype must be {out_dtype}, but got {out.dtype}")

    return True


@backend_requirement(
    {},
    common_check=_check_group_gemm_mxfp8_mxfp4_nt_groupwise_problem_size,
)
@flashinfer_api
def group_gemm_mxfp8_mxfp4_nt_groupwise(
    a: torch.Tensor,  # (cum_m, k)
    b: torch.Tensor,  # (batch_size, n, k // 2)
    a_scale: torch.Tensor,  # (cum_m_padded, k // 32)
    b_scale: torch.Tensor,  # (batch_size, n_padded, k // 32)
    m_indptr: torch.Tensor,  # (batch_size + 1, )
    mma_sm: int = 1,
    tile_m: int = 128,
    tile_n: int = 128,
    tile_k: int = 128,
    swap_ab: bool = True,
    out: Optional[torch.Tensor] = None,  # (cum_m, n)
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    r"""Perform group GEMM with MXFP4 data types using groupwise scaling. Currently only supported on NVIDIA
    Blackwell, Blackwell Geforce, and DGX Spark architectures.

    Parameters
    ----------
    a: torch.Tensor
        Row-major input tensor, shape ``(cum_m, k)``, data type is ``torch.float8_e4m3fn`` or ``torch.float8_e5m2``.
        ``cum_m`` is the cumulative sum of the segment lengths.

    b: torch.Tensor
        Column-major input tensor, shape ``(batch_size, n, k // 2)``, data type is ``torch.uint8``.

    a_scale: torch.Tensor
        Column-major scale tensor for a, shape ``(cum_m_padded, k // 32)``, data type is ``torch.uint8``.

    b_scale: torch.Tensor
        Row-major scale tensor for b, shape ``(batch_size, n_padded, k // 32)``, data type is ``torch.uint8``.

    m_indptr: torch.Tensor
        The indptr of the segment lengths, shape ``(batch_size + 1,)``, data type is ``torch.int32``.
        Each element in ``m_indptr`` must be a multiple of 4.

    mma_sm: int
        How many SMs to use for the MMA operation, must be 1 or 2. 2 is not supported on SM120/121.
        2 is faster when number of rows (M) per group is large (>= 256).

    tile_m: int
        The tile size for the M dimension, must be 128.

    tile_n: int
        The tile size for the N dimension, must be 32, 64, 128, 192, or 256.
        Only 32, 64, and 128 are supported on SM120/121.
        Only 64, 128, 192, 256 is supported on SM100, SM103, and SM110.

    tile_k: int
        The tile size for the K dimension, must be 128 or 256. Only 128 is supported on SM120/121.

    swap_ab: bool
        Whether to swap the A and B tensors.

    out: Optional[torch.Tensor]
        The output tensor, shape ``(cum_m, n)``. If not specified, we will create an output tensor explicitly.

    out_dtype: Optional[torch.dtype]
        The data type of the output tensor, must be ``torch.bfloat16`` or ``torch.float16``.

    Returns
    -------
    out: torch.Tensor
        The output tensor, shape ``(cum_m, n)``.

    Notes
    -----
    Each value in ``m_indptr`` should be padded to a multiple of 4 before calling this function,
    to accommodate the kernel's requirement.
    """
    # Determine out_dtype if not specified
    if out is None:
        if out_dtype is None:
            out_dtype = torch.bfloat16
    else:
        if out_dtype is None:
            out_dtype = out.dtype

    n = b.shape[1]
    k = b.shape[2] * 2  # Multiply by 2 because b is e2m1 packed as uint8

    out_shape = (a.shape[0], n)
    if out is None:
        out = torch.empty(out_shape, dtype=out_dtype, device=a.device)

    if get_compute_capability(a.device)[0] == 8:
        from .fp8_gemm_sm8x import sm8x_group_gemm_mxfp8_mxfp4_nt_groupwise

        sm8x_group_gemm_mxfp8_mxfp4_nt_groupwise(a, b, a_scale, b_scale, m_indptr, out)
        return out

    int_workspace_buffer = _get_stream_cache_buf(
        "group_gemm_mxfp4_nt_groupwise_int_workspace", DEFAULT_WORKSPACE_SIZE, a.device
    )
    float_workspace_buffer = _get_stream_cache_buf(
        "group_gemm_mxfp4_nt_groupwise_float_workspace",
        DEFAULT_WORKSPACE_SIZE,
        a.device,
    )
    if is_sm12x_supported(a.device):
        # SM120/121 doesn't use mma_sm parameter
        get_gemm_sm120_module().group_gemm_mxfp4_nt_groupwise(
            int_workspace_buffer,
            float_workspace_buffer,
            a,
            b,
            a_scale,
            b_scale,
            out,
            m_indptr,
            n,
            k,
            tile_m,
            tile_n,
            tile_k,
            swap_ab,
        )
    elif is_sm100a_supported(a.device):
        get_gemm_sm100_module().group_gemm_mxfp4_nt_groupwise(
            int_workspace_buffer,
            float_workspace_buffer,
            a,
            b,
            a_scale,
            b_scale,
            out,
            m_indptr,
            n,
            k,
            mma_sm,
            tile_m,
            tile_n,
            tile_k,
            swap_ab,
        )
    else:
        raise ValueError(f"Unsupported device for MXFP4 group GEMM: {a.device}")
    return out


# NOTE(Zihao): keep the old name for backward compatibility
group_gemm_mxfp4_nt_groupwise = group_gemm_mxfp8_mxfp4_nt_groupwise


# NOTE: Just 120/121 support has been added, but it is trivial to generalize
@supported_compute_capability([120, 121])
def _check_group_gemm_nvfp4_nt_groupwise_problem_size(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    tile_m: int = 128,
    tile_n: int = 128,
    tile_k: int = 128,
    swap_ab: bool = True,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
):
    if a.dtype not in [torch.uint8]:
        raise ValueError(f"a must be a uint8 tensor, but got {a.dtype}")
    if b.dtype != torch.uint8:
        raise ValueError(f"b must be a uint8 tensor, but got {b.dtype}")
    if a_scale.dtype != torch.uint8:
        raise ValueError(f"a_scale must be a uint8 tensor, but got {a_scale.dtype}")
    if b_scale.dtype != torch.uint8:
        raise ValueError(f"b_scale must be a uint8 tensor, but got {b_scale.dtype}")
    if m_indptr.dtype != torch.int32:
        raise ValueError(f"m_indptr must be a int32 tensor, but got {m_indptr.dtype}")
    if alpha is not None and alpha.dtype != torch.float32:
        raise ValueError(
            f"alpha must be a float32 tensor or None, but got {alpha.dtype}"
        )
    if tile_m not in [128]:
        raise ValueError(f"tile_m must be 128, but got {tile_m}")
    if tile_n not in [32, 64, 128]:
        raise ValueError(f"tile_n must be one of 32, 64, 128, but got {tile_n}")
    if tile_k not in [128, 256]:
        raise ValueError(f"tile_k must be either 128 or 256, but got {tile_k}")
    if swap_ab not in [True, False]:
        raise ValueError(f"swap_ab must be a boolean value, but got {swap_ab}")

    # Determine out_dtype if not specified
    if out is None:
        if out_dtype is None:
            out_dtype = torch.bfloat16
    else:
        if out_dtype is None:
            out_dtype = out.dtype

    if out_dtype not in [torch.bfloat16, torch.float16]:
        raise ValueError(
            f"out_dtype must be either torch.bfloat16 or torch.float16, but got {out_dtype}"
        )

    num_groups = m_indptr.shape[0] - 1

    if alpha is not None:
        if alpha.dtype != torch.float32:
            raise ValueError(f"alpha must be a float32 tensor, but got {alpha.dtype}")
        if alpha.device != a.device:
            raise ValueError(
                f"alpha must be on the same device as a, but got alpha.device={alpha.device}, a.device={a.device}"
            )
        if alpha.numel() != 0 and alpha.shape != (num_groups,):
            raise ValueError(
                f"alpha must be a empty or have shape {(num_groups,)}, but got alpha.shape={alpha.shape}"
            )

    if b.shape[0] != num_groups:
        raise ValueError(
            f"b.shape[0] must equal num_groups (m_indptr.shape[0] - 1), but got b.shape[0]={b.shape[0]}, num_groups={num_groups}"
        )

    # Check b, a_scale, and b_scale are all on the same device
    if b.device != a.device:
        raise ValueError(
            f"b must be on the same device as a, but got b.device={b.device}, a.device={a.device}"
        )
    if a_scale.device != a.device:
        raise ValueError(
            f"a_scale must be on the same device as a, but got a_scale.device={a_scale.device}, a.device={a.device}"
        )
    if b_scale.device != b.device:
        raise ValueError(
            f"b_scale must be on the same device as b, but got b_scale.device={b_scale.device}, b.device={b.device}"
        )

    n = b.shape[1]
    k = b.shape[2] * 2  # Multiply by 2 because b is e2m1 packed as uint8

    # assert a.shape[0] == m_indptr[-1].item()  # Not enabled in consideration of performance
    if a.shape[1] * 2 != k:
        raise ValueError(
            f"a.shape[1] * 2 must equal k, but got a.shape[1]={a.shape[1]}, k={k}"
        )

    align_n = 8
    align_k = 128
    if n % align_n != 0:
        raise ValueError(f"n must be a multiple of {align_n}, but got n={n}")
    if k % align_k != 0:
        raise ValueError(f"k must be a multiple of {align_k}, but got k={k}")

    out_shape = (a.shape[0], n)
    if out is not None:
        if out.shape != out_shape:
            raise ValueError(f"out.shape must be {out_shape}, but got {out.shape}")
        if out.dtype != out_dtype:
            raise ValueError(f"out.dtype must be {out_dtype}, but got {out.dtype}")

    return True


@backend_requirement(
    {},
    common_check=_check_group_gemm_nvfp4_nt_groupwise_problem_size,
)
@flashinfer_api
def group_gemm_nvfp4_nt_groupwise(
    a: torch.Tensor,  # (cum_m, k)
    b: torch.Tensor,  # (batch_size, n, k // 2)
    a_scale: torch.Tensor,  # (cum_m_padded, k // 16)
    b_scale: torch.Tensor,  # (batch_size, n_padded, k // 16)
    m_indptr: torch.Tensor,  # (batch_size + 1, )
    alpha: Optional[torch.Tensor] = None,  # (batch_size, )
    tile_m: int = 128,
    tile_n: int = 128,
    tile_k: int = 128,
    swap_ab: bool = True,
    out: Optional[torch.Tensor] = None,  # (cum_m, n)
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    r"""Perform group GEMM with NVFP4 data types using groupwise scaling. Currently only implemented on NVIDIA
    Blackwell Geforce, and DGX Spark architectures.

    Parameters
    ----------
    a: torch.Tensor
        Row-major input tensor, shape ``(cum_m, k // 2)``, data type is ``torch.uint8`` (packed NVFP4).
        ``cum_m`` is the cumulative sum of the segment lengths.

    b: torch.Tensor
        Column-major input tensor, shape ``(batch_size, n, k // 2)``, data type is ``torch.uint8``.

    a_scale: torch.Tensor
        Column-major scale tensor for a, shape ``(cum_m_padded, k // 16)``, data type is ``torch.uint8``.

    b_scale: torch.Tensor
        Row-major scale tensor for b, shape ``(batch_size, n_padded, k // 16)``, data type is ``torch.uint8``.

    m_indptr: torch.Tensor
        The indptr of the segment lengths, shape ``(batch_size + 1,)``, data type is ``torch.int32``.
        Each element in ``m_indptr`` must be a multiple of 4.

    alpha: Optional[torch.Tensor] = None, # (batch_size, )
        The alpha tensor, shape ``(batch_size, )``, data type is ``torch.float32``.

    tile_m: int
        The tile size for the M dimension, must be 128.

    tile_n: int
        The tile size for the N dimension, must be 32, 64, or 128.

    tile_k: int
        The tile size for the K dimension, must be 128 or 256.

    swap_ab : bool
        Whether to compute ``Output^T = Weight^T Activation^T`` instead of
        ``Output = Activation Weight``.  Defaults to ``True``.

    out: Optional[torch.Tensor]
        The output tensor, shape ``(cum_m, n)``. If not specified, we will create an output tensor explicitly.

    out_dtype: Optional[torch.dtype]
        The data type of the output tensor, must be ``torch.bfloat16`` or ``torch.float16``.

    Returns
    -------
    out: torch.Tensor
        The output tensor, shape ``(cum_m, n)``.

    Notes
    -----
    Each value in ``m_indptr`` should be padded to a multiple of 4 before calling this function,
    to accommodate the kernel's requirement.
    """
    int_workspace_buffer = _get_stream_cache_buf(
        "group_gemm_nvfp4_nt_groupwise_int_workspace", DEFAULT_WORKSPACE_SIZE, a.device
    )
    float_workspace_buffer = _get_stream_cache_buf(
        "group_gemm_nvfp4_nt_groupwise_float_workspace",
        DEFAULT_WORKSPACE_SIZE,
        a.device,
    )
    # Determine out_dtype if not specified
    if out is None:
        if out_dtype is None:
            out_dtype = torch.bfloat16
    else:
        if out_dtype is None:
            out_dtype = out.dtype

    n = b.shape[1]
    k = b.shape[2] * 2  # Multiply by 2 because b is e2m1 packed as uint8

    out_shape = (a.shape[0], n)
    if out is None:
        out = torch.empty(out_shape, dtype=out_dtype, device=a.device)

    if alpha is None:
        # empty torch tensor
        alpha = torch.tensor([], dtype=torch.float32, device=a.device)

    get_gemm_sm120_module().group_gemm_nvfp4_nt_groupwise(
        int_workspace_buffer,
        float_workspace_buffer,
        a,
        b,
        a_scale,
        b_scale,
        out,
        alpha,
        m_indptr,
        n,
        k,
        tile_m,
        tile_n,
        tile_k,
        swap_ab,
    )

    return out


def pad_indptr_to_multiple_of_4(
    m_indptr: torch.Tensor,
):
    from ..triton.gemm import compute_padding_mapping

    batch_size = m_indptr.shape[0] - 1
    m = m_indptr[1:] - m_indptr[:-1]
    m = m + 3 - (m + 3) % 4
    padded_m_indptr = torch.cat((torch.zeros((1,), device=m.device, dtype=m.dtype), m))
    padded_m_indptr = padded_m_indptr.cumsum(dim=0, dtype=padded_m_indptr.dtype)

    m_rank = torch.zeros((m_indptr[-1],), dtype=m_indptr.dtype, device=m_indptr.device)
    padded_m_rank = torch.zeros(
        (m_indptr[-1],), dtype=m_indptr.dtype, device=m_indptr.device
    )

    compute_padding_mapping[(batch_size,)](
        m_indptr, padded_m_indptr, m_rank, padded_m_rank
    )

    return padded_m_indptr, padded_m_rank


@functools.cache
def get_deepgemm_sm100_module():
    module = gen_deepgemm_sm100_module()
    return module


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
def _check_group_deepgemm_fp8_nt_groupwise_problem_size(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indices: torch.Tensor,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> bool:
    from flashinfer.deep_gemm import (
        _check_group_deepgemm_fp8_nt_contiguous_problem_size,
    )

    if out is None:
        out_dtype = out_dtype or torch.bfloat16
        out = torch.empty(a.shape[0], b.shape[1], dtype=out_dtype, device=a.device)

    return _check_group_deepgemm_fp8_nt_contiguous_problem_size(
        (a, a_scale), (b, b_scale), out, m_indices, scale_granularity_mnk
    )


@backend_requirement(
    {},
    common_check=_check_group_deepgemm_fp8_nt_groupwise_problem_size,
)
@flashinfer_api
def group_deepgemm_fp8_nt_groupwise(
    a: torch.Tensor,  # (m, k)
    b: torch.Tensor,  # (batch_size, n, k)
    a_scale: torch.Tensor,  # (m, k // block_size)
    b_scale: torch.Tensor,  # (batch_size, n // block_size, k // block_size)
    m_indices: torch.Tensor,  # (m, )
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,  # (m, n)
    out_dtype: Optional[torch.dtype] = None,
):
    r"""Perform grouped matrix multiplication with FP8 data types using DeepGEMM backend.

    This function performs a grouped GEMM operation where each group in tensor `b` is multiplied
    with the corresponding rows in tensor `a`. The grouping is determined by the `m_indices` tensor,
    which specifies which group each row belongs to. This is particularly useful for scenarios
    like mixture of experts (MoE) where different tokens are routed to different experts.

    The operation can be conceptualized as:

    >>> for i in range(num_groups):
    >>>    row_slice = slice(i * m_per_group, (i + 1) * m_per_group)
    >>>    output[row_slice] = a[row_slice] @ b[i].T

    Currently only supported on NVIDIA Blackwell (SM100) architecture.

    Parameters
    ----------
    a : torch.Tensor
        Input tensor A of shape ``(m, k)`` with FP8 data type (``torch.float8_e4m3fn``).
        This tensor contains all rows that will be multiplied with different groups in `b`.

    b : torch.Tensor
        Input tensor B of shape ``(batch_size, n, k)`` with FP8 data type (``torch.float8_e4m3fn``).
        Each slice ``b[i]`` represents a different group/expert that will be multiplied with
        the corresponding rows in `a`.

    a_scale : torch.Tensor
        Scaling factors for tensor `a` of shape ``(m, k // block_size)`` with ``torch.float32`` dtype.
        These are typically generated from per-token quantization of the original float32 tensor.
        On SM100 / SM103 / SM107 the DeepGEMM kernels consume UE8M0 scales: each
        ``torch.float32`` scale is converted by keeping only its exponent, i.e.
        to ``2 ** floor(log2(scale))``, so a scale that is not a power of two is
        applied up to 2x too small, without an error. Pass power-of-two scales
        (for example ``2 ** ceil(log2(amax.clamp(min=1e-4) / 448))``, as
        ``per_token_cast_to_fp8`` and ``per_block_cast_to_fp8`` in
        ``flashinfer.testing.utils`` produce).

    b_scale : torch.Tensor
        Scaling factors for tensor `b` of shape ``(batch_size, n // block_size, k // block_size)``
        with ``torch.float32`` dtype. These are typically generated from per-block quantization
        of the original float32 tensor for each group. The same power-of-two requirement as
        `a_scale` applies.

    m_indices : torch.Tensor
        Group assignment tensor of shape ``(m,)`` with ``torch.int32`` dtype. Each element
        specifies which group (index into `b`) the corresponding row in `a` belongs to.
        For example, if ``m_indices[i] = j``, then row ``i`` in `a` will be multiplied with
        group ``j`` in `b`.

    scale_granularity_mnk : Tuple[int, int, int], optional
        The granularity of the scaling factors as ``(m_granularity, n_granularity, k_granularity)``.
        Default is ``(1, 128, 128)`` which means per-token scaling for `a` and 128x128 block
        scaling for `b`.

    out : Optional[torch.Tensor], optional
        Pre-allocated output tensor of shape ``(m, n)``. If not provided, a new tensor will be
        created.

    out_dtype : Optional[torch.dtype], optional
        Data type of the output tensor. If `out` is provided, this parameter is ignored.
        Default is ``torch.bfloat16``.

    Returns
    -------
    torch.Tensor
        Output tensor of shape ``(m, n)`` containing the results of the grouped matrix multiplication.

    Examples
    --------
    >>> import torch
    >>> from flashinfer.gemm import group_deepgemm_fp8_nt_groupwise
    >>> from flashinfer.testing.utils import per_token_cast_to_fp8, per_block_cast_to_fp8
    >>>
    >>> # Setup: 2 groups, 128 tokens per group, 4096 hidden size, 2048 expert size
    >>> m_per_group, n, k = 128, 2048, 4096
    >>> group_size = 2
    >>> m = m_per_group * group_size
    >>>
    >>> # Create float32 inputs
    >>> a_f32 = torch.randn(m, k, device="cuda", dtype=torch.float32)
    >>> b_f32 = torch.randn(group_size, n, k, device="cuda", dtype=torch.float32)
    >>>
    >>> # Quantize to FP8 with appropriate scaling
    >>> a_fp8, a_scale = per_token_cast_to_fp8(a_f32)
    >>> b_fp8 = torch.empty_like(b_f32, dtype=torch.float8_e4m3fn)
    >>> b_scale = torch.empty((group_size, n // 128, k // 128), device="cuda", dtype=torch.float32)
    >>> for i in range(group_size):
    ...     b_fp8[i], b_scale[i] = per_block_cast_to_fp8(b_f32[i])
    >>>
    >>> # Create group assignment
    >>> m_indices = torch.empty(m, device="cuda", dtype=torch.int32)
    >>> for i in range(group_size):
    ...     row_slice = slice(i * m_per_group, (i + 1) * m_per_group)
    ...     m_indices[row_slice] = i
    >>>
    >>> # Perform grouped GEMM
    >>> result = group_deepgemm_fp8_nt_groupwise(
    ...     a_fp8, b_fp8, a_scale, b_scale, m_indices, out_dtype=torch.bfloat16
    ... )
    >>> print(result.shape)  # torch.Size([256, 2048])

    Notes
    -----
    - This function requires NVIDIA Blackwell (SM100) architecture
    - The scaling factors should be generated using appropriate quantization functions
      like ``per_token_cast_to_fp8`` for `a` and ``per_block_cast_to_fp8`` for `b`
    - The function internally uses the DeepGEMM backend for optimized FP8 computation
    - All input tensors must be on the same CUDA device
    - The block size for scaling is determined by the ``scale_granularity_mnk`` parameter
    """
    from flashinfer.deep_gemm import m_grouped_fp8_gemm_nt_contiguous

    if out is None:
        out_dtype = out_dtype or torch.bfloat16
        out = torch.empty(a.shape[0], b.shape[1], dtype=out_dtype, device=a.device)

    if get_compute_capability(a.device)[0] == 8:  # SM8x runs its dense GEMM
        from .fp8_gemm_sm8x import sm8x_deepgemm_fp8_nt_groupwise

        sm8x_deepgemm_fp8_nt_groupwise(
            a, b, a_scale, b_scale, m_indices, out, scale_granularity_mnk
        )
        return out

    m_grouped_fp8_gemm_nt_contiguous(
        (a, a_scale), (b, b_scale), out, m_indices, scale_granularity_mnk
    )

    return out


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
def _check_group_gemm_fp8_nt_groupwise_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indices: torch.Tensor,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    validate_indices: bool = False,
) -> bool:
    """Check tensor metadata and optionally the synchronized routing contract."""
    if not CUTE_DSL_AVAILABLE:
        raise ValueError("The cute_dsl backend requires nvidia-cutlass-dsl")
    if get_compute_capability(a.device)[0] != 8:  # SM8x generates no CuTe-DSL code
        _check_cute_dsl_arch(a.device)
    if scale_granularity_mnk != (1, 128, 128):
        raise ValueError(
            "The cute_dsl backend requires scale_granularity_mnk=(1, 128, 128), "
            f"but got {scale_granularity_mnk}"
        )

    if a.ndim != 2 or b.ndim != 3:
        raise ValueError("a must have shape (M, K) and b must have shape (G, N, K)")
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        raise ValueError("a and b must use torch.float8_e4m3fn")

    m, k = a.shape
    num_groups, n, b_k = b.shape
    if k != b_k:
        raise ValueError("a and b must have the same K dimension")
    if m_indices.dtype != torch.int32:
        raise ValueError("m_indices must use torch.int32")
    if m_indices.numel() != m:
        raise ValueError("m_indices must contain one expert index per row of a")
    effective_out_dtype = (
        out.dtype if out is not None else (out_dtype or torch.bfloat16)
    )
    if effective_out_dtype != torch.bfloat16:
        raise ValueError("out must use torch.bfloat16")
    if out is not None and out.shape != (m, n):
        raise ValueError(f"out.shape must be {(m, n)}, but got {out.shape}")
    if min(n, k, num_groups) <= 0:
        raise ValueError("n, k, and the number of groups must be positive")
    for dim_name, dim_value in (("n", n), ("k", k)):
        if dim_value % 128 != 0:
            raise ValueError(
                f"The cute_dsl backend requires {dim_name} to be a multiple "
                f"of 128, but got {dim_value}"
            )

    expected_a_scale_shape = (m, k // 128)
    expected_b_scale_shape = (num_groups, n // 128, k // 128)
    if a_scale.shape != expected_a_scale_shape:
        raise ValueError(
            f"a_scale.shape must be {expected_a_scale_shape}, but got {a_scale.shape}"
        )
    if b_scale.shape != expected_b_scale_shape:
        raise ValueError(
            f"b_scale.shape must be {expected_b_scale_shape}, but got {b_scale.shape}"
        )
    if a_scale.dtype != torch.float32 or b_scale.dtype != torch.float32:
        raise ValueError("a_scale and b_scale must use torch.float32")

    tensors = [a, b, a_scale, b_scale, m_indices]
    if m_indices.ndim != 1:
        raise ValueError("m_indices must be one-dimensional")
    if out is not None:
        tensors.append(out)
    if any(tensor.device != a.device for tensor in tensors):
        raise ValueError("All inputs and out must be on the same CUDA device")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("All inputs and out must be contiguous")
    if any(tensor.data_ptr() % 16 != 0 for tensor in tensors):
        raise ValueError("All inputs and out must be at least 16-byte aligned")

    if validate_indices and m:
        with torch.cuda.device(a.device):
            if torch.cuda.is_current_stream_capturing():
                raise ValueError(
                    "validate_indices=True synchronizes with the CPU; validate "
                    "routing before CUDA graph capture and use validate_indices=False "
                    "during capture"
                )
            previous, following = m_indices[:-1], m_indices[1:]
            rows = torch.arange(1, m, device=a.device)
            checks = torch.stack(
                [
                    ((m_indices >= 0) & (m_indices < num_groups)).all(),
                    (following >= previous).all(),
                    ((following == previous) | (rows % 128 == 0)).all(),
                ]
            ).tolist()
        for valid, message in zip(
            checks,
            (
                "m_indices must satisfy 0 <= index < num_groups; -1 padding is unsupported",
                "m_indices must be sorted in nondecreasing order",
                "Internal expert boundaries in m_indices must be aligned to 128 rows",
            ),
            strict=True,
        ):
            if not valid:
                raise ValueError(message)

    return True


@backend_requirement(
    {},
    common_check=_check_group_gemm_fp8_nt_groupwise_contiguous,
)
@flashinfer_api(trace=group_gemm_fp8_nt_groupwise_contiguous_trace)
def group_gemm_fp8_nt_groupwise_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indices: torch.Tensor,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    validate_indices: bool = False,
) -> torch.Tensor:
    r"""Compute contiguous grouped FP8 GEMM using CuTe DSL on SM100/SM103.

    Each row of `a` is multiplied by the transposed expert matrix selected
    by `m_indices`. Input A uses per-row, 128-element K-block scales; B uses
    128x128 block scales. The output uses bfloat16.

    Parameters
    ----------
    a : torch.Tensor
        Contiguous FP8 E4M3 input of shape ``(M, K)``.
    b : torch.Tensor
        Contiguous FP8 E4M3 expert weights of shape ``(G, N, K)``.
    a_scale : torch.Tensor
        Contiguous float32 scales of shape ``(M, K // 128)``.
    b_scale : torch.Tensor
        Contiguous float32 scales of shape ``(G, N // 128, K // 128)``.
    m_indices : torch.Tensor
        Contiguous int32 expert indices of shape ``(M,)``, sorted in
        nondecreasing order. Internal expert boundaries must align to 128 rows;
        the final expert may end in a partial tile. All values must satisfy
        ``0 <= index < G``; ``-1`` padding is unsupported.
    scale_granularity_mnk : Tuple[int, int, int], optional
        Scale granularity. Only ``(1, 128, 128)`` is supported.
    out : Optional[torch.Tensor], optional
        Contiguous bfloat16 output of shape ``(M, N)``. Allocated if omitted.
    out_dtype : Optional[torch.dtype], optional
        Output dtype when allocating; only ``torch.bfloat16`` is supported.
        Ignored when `out` is supplied.
    validate_indices : bool, optional
        Validate expert-index values, sortedness and boundary alignment.
        Defaults to ``False`` to avoid a GPU-to-CPU synchronization per call.
        Enable for new routing data outside CUDA graph capture. Ignored with
        ``skip_check=True``.

    Returns
    -------
    torch.Tensor
        The supplied or allocated bfloat16 output of shape ``(M, N)``.

    Notes
    -----
    Requires ``nvidia-cutlass-dsl``. N and K must be positive multiples of 128,
    and G must be positive. M may be zero, in which case no kernel is launched.
    All tensors must be on the same CUDA device and at least 16-byte aligned.

    Index values are unchecked unless ``validate_indices=True``. Violating
    their preconditions results in undefined behavior, including incorrect
    results or invalid memory accesses.

    Execution uses PyTorch's current stream for ``a.device``. Compilation is
    cached by device, weight shape, and M's 128-row alignment class; warm both
    classes used by a workload before CUDA graph capture.

    Examples
    --------
    >>> from flashinfer.gemm import group_gemm_fp8_nt_groupwise_contiguous
    >>> # a/b are FP8; a_scale/b_scale are float32 block scales.
    >>> out = group_gemm_fp8_nt_groupwise_contiguous(
    ...     a, b, a_scale, b_scale, m_indices, validate_indices=True
    ... )
    """
    if out is None:
        out = torch.empty(
            a.shape[0],
            b.shape[1],
            dtype=out_dtype or torch.bfloat16,
            device=a.device,
        )
    if a.shape[0] == 0:
        return out
    if get_compute_capability(a.device)[0] == 8:  # the SM8x group GEMM over the runs
        from .fp8_gemm_sm8x import sm8x_group_gemm_fp8_nt_groupwise

        groups = torch.arange(b.shape[0] + 1, dtype=torch.int32, device=a.device)
        m_indptr = torch.searchsorted(m_indices, groups, out_int32=True)
        sm8x_group_gemm_fp8_nt_groupwise(
            a, b, a_scale, b_scale, m_indptr, out, (1, 128, 128), "K", "trtllm"
        )
        return out

    from .kernels.grouped_gemm_contiguous_blackwell import (
        grouped_gemm_fp8_nt_groupwise_contiguous_sm100,
    )

    grouped_gemm_fp8_nt_groupwise_contiguous_sm100(
        a, b, a_scale, b_scale, m_indices, out
    )
    return out


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
def _check_batch_deepgemm_fp8_nt_groupwise(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> bool:
    from flashinfer.deep_gemm import _check_m_grouped_fp8_gemm_nt_masked_problem_size

    if out is None:
        out_dtype = out_dtype or torch.bfloat16
        out = torch.empty(
            a.shape[0], a.shape[1], b.shape[1], dtype=out_dtype, device=a.device
        )

    return _check_m_grouped_fp8_gemm_nt_masked_problem_size(
        (a, a_scale), (b, b_scale), out, masked_m, expected_m, scale_granularity_mnk
    )


@functools.cache
def _cake_batch_deepgemm_fp8() -> Any:
    """The Cake batch DeepGEMM FP8 module, imported on first use (once, not per
    call: the public call reaches it three times)."""
    from . import cake_batch_deepgemm_fp8

    return cake_batch_deepgemm_fp8


@supported_compute_capability([100, 103, 107])
def _check_batch_deepgemm_fp8_nt_groupwise_cake(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["deepgemm", "cake"] = "cake",
) -> bool:
    """Admission of the generated Cake programs: exactly the band the Cake dispatcher owns.

    SM100a / SM103a / SM107a devices with an exported SM count (packed-scale
    serving problems: any SM count of SM107a), the ``(N, K)``
    geometries the architecture's route chain owns, 128-aligned ``M`` / ``N`` / ``K``, contiguous FP8
    operands with float32 ``(1, 128, 128)`` scales (or the native MN-major packed
    UE8M0 int32 scales of the serving routes), int32 ``masked_m`` and a bfloat16
    output.  Every other problem raises through ``backend_requirement``.  The
    resolved problem is reused by the run of the same call when its operands
    are unchanged, so a call resolves it once.
    """
    del backend
    return _cake_batch_deepgemm_fp8()._admit_public_call(
        a,
        b,
        a_scale,
        b_scale,
        masked_m,
        expected_m,
        scale_granularity_mnk=scale_granularity_mnk,
        out=out,
        out_dtype=out_dtype,
    )


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
def _check_batch_deepgemm_fp8_nt_groupwise_deepgemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["deepgemm", "cake"] = "deepgemm",
) -> bool:
    del backend
    return _check_batch_deepgemm_fp8_nt_groupwise(
        a,
        b,
        a_scale,
        b_scale,
        masked_m,
        expected_m,
        scale_granularity_mnk=scale_granularity_mnk,
        out=out,
        out_dtype=out_dtype,
    )


def _open_batch_deepgemm_fp8_nt_groupwise_cake_call(*args, **kwargs) -> bool:
    """Start of every :func:`batch_deepgemm_fp8_nt_groupwise` call (the
    ``bypass`` hook of its ``backend_requirement``; never bypasses): with
    ``backend="cake"`` it opens the call, so the problem the admission check of
    this call resolves is reused by the run of this call only."""
    # Why the bypass hook: backend_requirement runs it first on every call
    # (skip_check=True too), before the admission check, and it is the only
    # per-call point there.  It returns False, so the wrapper still runs every
    # check; it only marks this call.  It sees the arguments as passed, so
    # ``backend`` passed by position (the 10th argument) is read as well.
    backend = kwargs["backend"] if "backend" in kwargs else (args[9:10] or [None])[0]
    if backend == "cake":
        _cake_batch_deepgemm_fp8()._open_public_call()
    return False


@backend_requirement(
    {
        "deepgemm": _check_batch_deepgemm_fp8_nt_groupwise_deepgemm,
        "cake": _check_batch_deepgemm_fp8_nt_groupwise_cake,
    },
    # Never bypasses (returns False): opens a backend="cake" call before its
    # admission check, so the check's resolved problem is reused by this call.
    bypass=_open_batch_deepgemm_fp8_nt_groupwise_cake_call,
)
@flashinfer_api(trace=batch_deepgemm_fp8_nt_groupwise_trace)
def batch_deepgemm_fp8_nt_groupwise(
    a: torch.Tensor,  # (batch_size, m, k)
    b: torch.Tensor,  # (batch_size, n, k)
    a_scale: torch.Tensor,  # (batch_size, m, k // block_size)
    b_scale: torch.Tensor,  # (batch_size, n // block_size, k // block_size)
    masked_m: torch.Tensor,  # (batch_size, )
    expected_m: int,
    scale_granularity_mnk: Tuple[int, int, int] = (1, 128, 128),
    out: Optional[torch.Tensor] = None,  # (batch_size, m, n)
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["deepgemm", "cake"] = "deepgemm",
):
    r"""Perform batch matrix multiplication with FP8 data types using DeepGEMM backend.

    This function performs a batch GEMM operation where each group in tensor `b` is multiplied
    with the corresponding group of rows in tensor `a`. The results of each group are masked by
    the `masked_m` tensor, which specifies how many rows are used in each group. This is particularly
    useful for scenarios like mixture of experts (MoE) where different tokens are routed to different experts.

    The operation can be conceptualized as:

    >>> for i in range(num_groups):
    >>>     output[i, :masked_m[i]] = a[i, :masked_m[i]] @ b[i].T

    Currently only supported on NVIDIA Blackwell (SM100) architecture.

    Parameters
    ----------
    a : torch.Tensor
        Input tensor A of shape ``(batch_size, m, k)`` with FP8 data type (``torch.float8_e4m3fn``).
        Each slice ``a[i]`` represents a group of rows that will be multiplied with
        the corresponding group/expert in `b`.

    b : torch.Tensor
        Input tensor B of shape ``(batch_size, n, k)`` with FP8 data type (``torch.float8_e4m3fn``).
        Each slice ``b[i]`` represents a different group/expert that will be multiplied with
        the corresponding rows in `a`.

    a_scale : torch.Tensor
        Scaling factors for tensor `a` of shape ``(batch_size, m, k // block_size)`` with ``torch.float32`` dtype.
        These are typically generated from per-token quantization of the original float32 tensor.
        On SM100 / SM103 / SM107 the default DeepGEMM backend consumes UE8M0 scales: each
        ``torch.float32`` scale is converted by keeping only its exponent, i.e.
        to ``2 ** floor(log2(scale))``, so a scale that is not a power of two is
        applied up to 2x too small, without an error. Pass power-of-two scales
        (for example ``2 ** ceil(log2(amax.clamp(min=1e-4) / 448))``, as
        ``per_token_cast_to_fp8`` and ``per_block_cast_to_fp8`` in
        ``flashinfer.testing.utils`` produce).
        ``backend="cake"`` has the same requirement: its block-scaled routes truncate the
        scales the same way.

    b_scale : torch.Tensor
        Scaling factors for tensor `b` of shape ``(batch_size, n // block_size, k // block_size)``
        with ``torch.float32`` dtype. These are typically generated from per-block quantization
        of the original float32 tensor for each group. The same power-of-two requirement as
        `a_scale` applies.

    masked_m : torch.Tensor
        Masking tensor of shape ``(batch_size,)`` with ``torch.int32`` dtype. Each element
        specifies the effective rows to be multiplied in each group.
        For example, if ``masked_m[i] = j``, then first ``j`` rows in `a[i]` will be multiplied with
        group ``i`` in `b`.

    expected_m : int
        A value hint (which is a value on CPU) for the M expectation of each batch, correctly setting
        this value may lead to better performance.

    scale_granularity_mnk : Tuple[int, int, int], optional
        The granularity of the scaling factors as ``(m_granularity, n_granularity, k_granularity)``.
        Default is ``(1, 128, 128)`` which means per-token scaling for `a` and 128x128 block
        scaling for `b`.

    out : Optional[torch.Tensor], optional
        Pre-allocated output tensor of shape ``(batch_size, m, n)``. If not provided, a new tensor will be
        created.

    out_dtype : Optional[torch.dtype], optional
        Data type of the output tensor. If `out` is provided, this parameter is ignored.
        Default is ``torch.bfloat16``.

    backend : {"deepgemm", "cake"}, optional
        ``"deepgemm"`` (default) runs the bundled DeepGEMM masked kernel.
        ``"cake"`` runs the generated Cake programs for the band they own
        (SM100a / SM103a; ``(n, k)`` in ``{(128, 512), (512, 128),
        (4096, 7168), (7168, 2048), (6144, 7168), (7168, 3072), (4096, 4096),
        (4096, 2048)}``; SM107a: the masked BLOCK_N programs, ``(n, k)`` in
        ``{(128, 512), (512, 128), (4096, 7168), (7168, 2048)}``; bfloat16 output; FP32 accumulation with the same
        ordered block-scale application as DeepGEMM) and raises for every other
        problem.  With ``backend="cake"`` the scales may also be the native
        MN-major packed UE8M0 ``torch.int32`` tensors of the serving routes
        (``a_scale`` of shape ``(batch_size, m, k // 512)``, ``b_scale`` of
        shape ``(batch_size, n, k // 512)``) for ``(n, k)`` in
        ``{(4096, 7168), (7168, 2048)}`` and ``batch_size`` 32 or 64 on
        SM100a, SM103a and SM107a, consumed without conversion.
        On a dual-die SM107a GPU, packed-scale problems whose ``b`` was homed per
        die by
        :func:`flashinfer.gemm.cake_batch_deepgemm_fp8.localize_weights` run a
        locality-domain form of the serving program: one launch over both dies,
        each die reading first the expert weights homed in its own memory.  Its
        result is equal within tolerance to the whole-GPU program's, not
        bitwise.  Its per-die claim counters are reused, not allocated per call:
        eager calls on one stream share that stream's pair, and a captured call
        gets a pre-zeroed pair of its own (see
        :func:`flashinfer.gemm.cake_batch_deepgemm_fp8.run_batch_deepgemm_fp8_nt_groupwise`);
        a graph holding such a call must not replay on two streams at once.
        Every launch of the Cake backend, including the first, may be captured
        into a CUDA graph; see
        :func:`flashinfer.gemm.cake_batch_deepgemm_fp8.prepare_batch_deepgemm_fp8_nt_groupwise`
        for the allocation-free prepared form.

    Returns
    -------
    torch.Tensor
        Output tensor of shape ``(batch_size, m, n)`` containing the results of the batch matrix multiplication.

    Examples
    --------
    >>> import torch
    >>> from flashinfer.gemm import batch_deepgemm_fp8_nt_groupwise
    >>> from flashinfer.testing.utils import per_token_cast_to_fp8, per_block_cast_to_fp8
    >>>
    >>> # Setup: 2 groups, 128 tokens per group, 4096 hidden size, 2048 expert size
    >>> m, n, k = 128, 2048, 4096
    >>> group_size = 2
    >>>
    >>> # Create float32 inputs
    >>> a = torch.rand((group_size, m, k), device="cuda", dtype=torch.float32)
    >>> b = torch.rand((group_size, n, k), device="cuda", dtype=torch.float32)
    >>> masked_m = torch.randint(0, m, (group_size,), device="cuda", dtype=torch.int32)
    >>> a_fp8 = torch.empty_like(a, device="cuda", dtype=torch.float8_e4m3fn)
    >>> a_scale = torch.empty((group_size, m, k // 128), device="cuda", dtype=torch.float32)
    >>> b_fp8 = torch.empty_like(b, device="cuda", dtype=torch.float8_e4m3fn)
    >>> b_scale = torch.empty(
    ...    (group_size, n // 128, k // 128), device="cuda", dtype=torch.float32
    ... )
    >>> for i in range(group_size):
    ...    a_fp8[i], a_scale[i] = per_token_cast_to_fp8(a[i])
    ...    b_fp8[i], b_scale[i] = per_block_cast_to_fp8(b[i])
    >>>
    >>> expected_m = min(int(masked_m.float().mean()) + 1, m)
    >>>
    >>> # Perform batch GEMM
    >>> result = batch_deepgemm_fp8_nt_groupwise(
    ...     a_fp8, b_fp8, a_scale, b_scale, masked_m, expected_m, out_dtype=torch.bfloat16
    ... )
    >>> print(result.shape)  # torch.Size([2, 128, 2048])

    Notes
    -----
    - This function requires NVIDIA Blackwell (SM100) architecture
    - The scaling factors should be generated using appropriate quantization functions
      like ``per_token_cast_to_fp8`` for `a` and ``per_block_cast_to_fp8`` for `b`
    - The function internally uses the DeepGEMM backend for optimized FP8 computation
    - All input tensors must be on the same CUDA device
    - The block size for scaling is determined by the ``scale_granularity_mnk`` parameter
    """
    if backend == "cake":
        cake = _cake_batch_deepgemm_fp8()
        # Taken first: an admission is never left behind for another call.
        admitted = cake._take_public_admission()
        if out is None:
            out = torch.empty(
                a.shape[0],
                a.shape[1],
                b.shape[1],
                dtype=out_dtype or torch.bfloat16,
                device=a.device,
            )
        return cake._run_public_call(
            admitted, a, b, a_scale, b_scale, masked_m, expected_m, out=out
        )

    if out is None:
        out_dtype = out_dtype or torch.bfloat16
        out = torch.empty(
            a.shape[0], a.shape[1], b.shape[1], dtype=out_dtype, device=a.device
        )

    if get_compute_capability(a.device)[0] == 8:  # SM8x runs its dense GEMM
        from .fp8_gemm_sm8x import sm8x_deepgemm_fp8_nt_groupwise

        sm8x_deepgemm_fp8_nt_groupwise(
            a, b, a_scale, b_scale, masked_m, out, scale_granularity_mnk
        )
        return out

    from flashinfer.deep_gemm import m_grouped_fp8_gemm_nt_masked

    m_grouped_fp8_gemm_nt_masked(
        (a, a_scale), (b, b_scale), out, masked_m, expected_m, scale_granularity_mnk
    )

    return out


@functools.cache
def get_fp8_blockscale_gemm_runner_sm90():
    """Get the FP8 block scale GEMM runner module for SM90."""
    module = gen_fp8_blockscale_gemm_sm90_module().build_and_load()
    from ..jit import env as jit_env

    deepgemm_include_dir = str(
        jit_env.FLASHINFER_CSRC_DIR / "nv_internal" / "tensorrt_llm"
    )
    module.set_deepgemm_jit_include_dirs([deepgemm_include_dir])
    return module.init()


@flashinfer_api(trace=fp8_blockscale_gemm_sm90_trace)
def fp8_blockscale_gemm_sm90(
    input: torch.Tensor,
    weight: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    weight_scale: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    enable_pdl: Optional[bool] = None,
    *,
    backend: Literal["auto", "specialized", "deepgemm"] = "auto",
) -> torch.Tensor:
    """
    Perform FP8 block-scaled GEMM with automatic swapAB optimization.
    This function automatically selects between normal and swapAB kernel based on
    the M dimension. For small M (< 32), it uses the swapAB kernel for
    better performance.

    Supported Dtype Combinations
    -----------------------------
    - **BF16 + BF16 → BF16**: Both inputs BF16, internal quantization (no scales needed)
    - **BF16 + FP8 → BF16**: BF16 input, FP8 weight
    - **FP8 + FP8 → BF16** (W8A8): Both inputs FP8 with scales required

    Parameters
    ----------
    input : torch.Tensor
        Input activation tensor of shape (M, K).
        - BF16 (torch.bfloat16) with internal quantization
    weight : torch.Tensor
        Weight tensor of shape (N, K). Can be:
        - FP8 (torch.float8_e4m3fn) with weight_scale required
        - BF16 (torch.bfloat16) for internal quantization
    input_scale : torch.Tensor, optional
    weight_scale : torch.Tensor, optional
        Scaling factors for weight. Required if weight is FP8.
    out : torch.Tensor, optional
        Output tensor of shape (M, N). If None, will be allocated.
    out_dtype : torch.dtype, optional
        Output data type. Default is torch.bfloat16.
    enable_pdl : bool, optional
        Launch the activation quantization and the GEMM with programmatic
        dependent launch (PDL), so each kernel can start while the previous
        kernel in the stream drains. Defaults to True on SM90 and newer.
        Applies to the DeepGEMM-backed route; the specialized decode-M
        backend ignores it.
    backend : str
        One of ``("auto", "specialized", "deepgemm")``, keyword-only.
        ``"auto"`` (the default) is the stock route, except that it routes
        to ``"specialized"`` — an SM90 decode-M kernel for the
        BF16-activation / FP8-weight / 128x128-block-scale form with the
        1x128 activation quantization fused in — only on that kernel's
        packaged allowlist
        (``flashinfer/fp8bs_gemm_decodem_sm90_dispatch.json``: M <= 24, the
        measured decode envelope). ``"specialized"`` selects it explicitly;
        a call it cannot serve raises ``NotImplementedError`` with the
        refusal reason (also recorded in
        ``flashinfer.gemm.fp8bs_decodem_sm90._fp8bs_decodem_stats()``) — an
        explicitly selected backend never falls back; only ``"auto"`` routes
        around a refusal.
        ``"deepgemm"`` pins the stock DeepGEMM-backed route: an explicitly
        selected backend is never silently swapped. Unknown names raise
        ``ValueError``.
        ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` (read per call) keeps
        ``backend="auto"`` on the stock route; an explicit
        ``backend="specialized"`` call under the switch raises
        ``NotImplementedError`` (reason ``kill_switch``) rather than being
        rerouted — the switch disables the kernel, it does not swap an
        explicitly selected backend.
    Returns
    -------
    torch.Tensor
        Output tensor of shape (M, N) with dtype `out_dtype`.
    Examples
    --------
    >>> import torch
    >>> from flashinfer.gemm import fp8_blockscale_gemm_sm90
    >>>
    >>> M, N, K = 16, 4096, 4096
    >>> device = "cuda"
    >>>
    >>> # BF16 inputs
    >>> input_bf16 = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    >>> weight_bf16 = torch.randn(N, K, device=device, dtype=torch.bfloat16)
    >>> output = fp8_blockscale_gemm_sm90(input_bf16, weight_bf16)
    >>> print(output.shape)  # torch.Size([16, 4096])
    >>>
    >>> # Mixed: BF16 input + FP8 weight
    >>> from flashinfer.testing.utils import per_token_cast_to_fp8
    >>> input_bf16 = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    >>> weight_bf16 = torch.randn(N, K, device=device, dtype=torch.bfloat16)
    >>> weight_fp8, weight_scale = per_token_cast_to_fp8(weight_bf16)
    >>> output = fp8_blockscale_gemm_sm90(input_bf16, weight_fp8, None, weight_scale)
    >>> print(output.shape)  # torch.Size([16, 4096])
    >>>
    >>> # FP8 weight with 128x128 block scales
    >>> from flashinfer.testing.utils import per_block_cast_to_fp8
    >>> weight_bf16 = torch.randn(N, K, device=device, dtype=torch.bfloat16)
    >>> weight_fp8, weight_scale = per_block_cast_to_fp8(weight_bf16)
    >>> # weight_scale has shape (N // 128, K // 128)
    >>> input_bf16 = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    >>> output = fp8_blockscale_gemm_sm90(input_bf16, weight_fp8, None, weight_scale)
    >>> print(output.shape)  # torch.Size([16, 4096])
    Notes
    -----
    - This function requires NVIDIA Hopper (SM90) architecture and CUDA 12.8+
    - SwapAB kernel is automatically used when M < 32 (threshold)
    - For FP8 inputs, scaling factors must be provided
    - For BF16 inputs, quantization and scaling happen internally
    - Weight scales support two granularities:
      * Per-token (1x128 blocks): (N, K//128)
      * Per-block (128x128 blocks): (N//128, K//128)
    - Input scales only support per-token format: (M, K//128)
    - The function uses DeepGEMM backend with JIT compilation
    """
    from .fp8bs_decodem_sm90 import (
        FP8BS_GEMM_BACKENDS,
        _fp8bs_decodem_try_dispatch,
        _stats as _fp8bs_stats,
    )

    if backend not in FP8BS_GEMM_BACKENDS:
        raise ValueError(
            f"fp8_blockscale_gemm_sm90 supports backend in "
            f"{FP8BS_GEMM_BACKENDS}, got {backend!r}; an explicitly "
            "selected backend is never silently swapped"
        )
    # Validate architecture support
    if not _match_sm_version(input.device, ["90", "90a"]):
        raise ValueError(
            "fp8_blockscale_gemm_sm90 is only supported on SM90 (Hopper) architecture."
        )

    # Validate tensor dimensions
    if input.ndim != 2:
        raise ValueError(f"Input must be 2D (M, K), got shape {input.shape}")
    if weight.ndim != 2:
        raise ValueError(f"Weight must be 2D (N, K), got shape {weight.shape}")

    M, K = input.shape
    N, K_weight = weight.shape

    if K_weight != K:
        raise ValueError(
            f"K dimension mismatch: input has K={K}, weight has K={K_weight}"
        )

    # Validate K is divisible by block size (128)
    BLOCK_SIZE = 128
    if K % BLOCK_SIZE != 0:
        raise ValueError(
            f"K dimension must be divisible by block size ({BLOCK_SIZE}), got K={K}"
        )

    if N % 64 != 0:
        raise ValueError(f"N dimension must be divisible by 64, got N={N}")

    # Validate dtype combinations
    input_is_fp8 = input.dtype == torch.float8_e4m3fn
    weight_is_fp8 = weight.dtype == torch.float8_e4m3fn
    input_is_bf16 = input.dtype == torch.bfloat16
    weight_is_bf16 = weight.dtype == torch.bfloat16

    # Explicitly reject FP8 input + BF16 weight (missing kernel implementation)
    if input_is_fp8 and weight_is_bf16:
        raise ValueError(
            "FP8 input + BF16 weight is not supported (missing kernel implementation). "
        )

    # Validate scale requirements for FP8 inputs
    if input_is_fp8:
        if input_scale is None:
            raise ValueError("input_scale is required when input is FP8. ")
        if input_scale.dtype != torch.float32:
            raise ValueError(f"input_scale must be float32, got {input_scale.dtype}")
        if input_scale.device != input.device:
            raise ValueError(
                f"input_scale device mismatch. Expected {input.device}, "
                f"got {input_scale.device}"
            )
    else:
        if not input_is_bf16:
            raise ValueError(
                f"Input must be either FP8 (torch.float8_e4m3fn) or BF16 (torch.bfloat16), "
                f"got {input.dtype}"
            )
        if input_scale is not None:
            raise ValueError(
                "input_scale should not be provided for BF16 inputs. "
                "Use FP8 inputs if you want to provide external scales."
            )

    if weight_is_fp8:
        if weight_scale is None:
            raise ValueError("weight_scale is required when weight is FP8. ")
        expected_per_token_shape = (N, K // BLOCK_SIZE)
        expected_per_block_shape = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE, K // BLOCK_SIZE)
        is_per_token = weight_scale.shape == expected_per_token_shape
        is_per_block = weight_scale.shape == expected_per_block_shape

        if not (is_per_token or is_per_block):
            raise ValueError(
                f"weight_scale shape mismatch. Expected either {expected_per_token_shape} "
                f"(per-token, 1x128 blocks) or {expected_per_block_shape} "
                f"(per-block, 128x128 blocks), got {weight_scale.shape}"
            )
        if weight_scale.dtype != torch.float32:
            raise ValueError(f"weight_scale must be float32, got {weight_scale.dtype}")
    else:
        if not weight_is_bf16:
            raise ValueError(
                f"Weight must be either FP8 (torch.float8_e4m3fn) or BF16 (torch.bfloat16), "
                f"got {weight.dtype}"
            )
        if weight_scale is not None:
            raise ValueError(
                "weight_scale should not be provided for BF16 weights. "
                "Use FP8 weights if you want to provide external scales."
            )

    # Validate output tensor if provided
    if out is not None:
        if out.shape != (M, N):
            raise ValueError(
                f"Output shape mismatch. Expected ({M}, {N}), got {out.shape}"
            )
        if out.device != input.device:
            raise ValueError(
                f"Output device mismatch. Expected {input.device}, got {out.device}"
            )
        if out.dtype not in [torch.bfloat16, torch.float16]:
            raise ValueError(
                f"Output dtype must be torch.bfloat16 or torch.float16, got {out.dtype}"
            )
        if out_dtype is not None and out.dtype != out_dtype:
            raise ValueError(
                f"Output dtype mismatch. Expected {out_dtype}, got {out.dtype}"
            )
        out_dtype = out.dtype
    else:
        # Allocate output
        out_dtype = out_dtype or torch.bfloat16
        if out_dtype not in [torch.bfloat16, torch.float16]:
            raise ValueError(
                f"Output dtype must be torch.bfloat16 or torch.float16, got {out_dtype}"
            )
        out = torch.empty(M, N, dtype=out_dtype, device=input.device)

    # Specialized SM90 decode-M backend (fp8bs_gemm_decodem_sm90): serves
    # the BF16-activation / FP8-weight / per-block-scale form at M <= 24 on
    # its packaged allowlist; explicit "deepgemm" never reaches it, an
    # "auto" call it cannot serve continues on the stock route below with
    # the reason recorded, and an explicit "specialized" call it cannot
    # serve raises (an explicitly selected backend never falls back).
    if backend in ("auto", "specialized"):
        res = _fp8bs_decodem_try_dispatch(
            input, weight, input_scale, weight_scale, out, requested=backend
        )
        if res is not None:
            return res
    _fp8bs_stats["backend_dispatches"]["deepgemm"] += 1

    # Get the runner
    runner = get_fp8_blockscale_gemm_runner_sm90()

    # Allocate workspace
    workspace_size = runner.get_workspace_size(M, N, K)
    workspace = None
    if workspace_size > 0:
        workspace = torch.empty(workspace_size, dtype=torch.uint8, device=input.device)
        runner.configure_workspace(workspace)

    if enable_pdl is None:
        enable_pdl = device_support_pdl(input.device)
    runner.run_gemm(input, weight, out, input_scale, weight_scale, enable_pdl)
    return out


def _calculate_block_scale_dims(
    m: int, n: int, k: int, block_size: int
) -> Tuple[int, int, int]:
    """Calculate block scale dimensions using indestructible block formula."""
    INDESTRUCTIBLE_128x4_BLOCK_M_N = 128
    INDESTRUCTIBLE_128x4_BLOCK_K = 4

    def div_up(a, b):
        return (a + b - 1) // b

    block_scale_dim_m = (
        div_up(m, INDESTRUCTIBLE_128x4_BLOCK_M_N) * INDESTRUCTIBLE_128x4_BLOCK_M_N
    )
    block_scale_dim_n = (
        div_up(n, INDESTRUCTIBLE_128x4_BLOCK_M_N) * INDESTRUCTIBLE_128x4_BLOCK_M_N
    )
    block_scale_dim_k = (
        div_up(div_up(k, block_size), INDESTRUCTIBLE_128x4_BLOCK_K)
        * INDESTRUCTIBLE_128x4_BLOCK_K
    )

    return block_scale_dim_m, block_scale_dim_n, block_scale_dim_k


@functools.lru_cache(maxsize=2048)
def build_cudnn_gemm_mxfp8_graph(
    a_shape,
    a_stride,
    a_type,  # cudnn.data_type, FP8_E4M3 or FP8_E5M2
    b_shape,
    b_stride,
    b_type,  # cudnn.data_type, FP8_E4M3 or FP8_E5M2
    block_size,
    o_type,  # cudnn.data_type, BF16 or FP16
    device,
    tactic=-1,
    *,
    batch_invariant: bool = False,
):
    if len(a_shape) != 3:
        raise ValueError(f"A shape must be 3D, got {a_shape}")
    if len(b_shape) != 3:
        raise ValueError(f"B shape must be 3D, got {b_shape}")

    if a_type not in [cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2]:
        raise ValueError(f"A type must be FP8_E4M3 or FP8_E5M2, got {a_type}")
    if b_type not in [cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2]:
        raise ValueError(f"B type must be FP8_E4M3 or FP8_E5M2, got {b_type}")
    if o_type not in [cudnn.data_type.BFLOAT16, cudnn.data_type.HALF]:
        raise ValueError(f"Output type must be BF16 or FP16, got {o_type}")

    # Extract batch, m, n, k dimensions
    b_dim = a_shape[0]
    m = a_shape[1]
    k = a_shape[2]
    n = b_shape[2]

    # Calculate block scale dimensions using indestructible block formula
    block_scale_dim_m, block_scale_dim_n, block_scale_dim_k = (
        _calculate_block_scale_dims(m, n, k, block_size)
    )

    # For mxfp8, scale tensors need to be reshaped to 3D with correct strides
    # cuDNN expects K-major layout: stride for K dimension should be 1
    # For block_descale_a: shape [b, block_scale_dim_m, block_scale_dim_k], stride [block_scale_dim_m * block_scale_dim_k, block_scale_dim_k, 1]
    # For block_descale_b: shape [b, block_scale_dim_k, block_scale_dim_n], stride [block_scale_dim_n * block_scale_dim_k, 1, block_scale_dim_k]

    a_descale_shape = (b_dim, block_scale_dim_m, block_scale_dim_k)
    a_descale_stride = (
        block_scale_dim_m * block_scale_dim_k,
        block_scale_dim_k,
        1,
    )

    b_descale_shape = (b_dim, block_scale_dim_k, block_scale_dim_n)
    b_descale_stride = (
        block_scale_dim_n * block_scale_dim_k,
        1,
        block_scale_dim_k,
    )

    # MXFP8 uses FP8_E4M3/FP8_E5M2 for quantized data
    # MXFP8 uses FP8_E8M0 for scale data
    scale_type = cudnn.data_type.FP8_E8M0

    with cudnn.graph(_cudnn_graph_handle(device, batch_invariant)) as (graph, _):
        a_cudnn_tensor = graph.tensor(
            name="a",
            dim=tuple(a_shape),  # [b, m, k]
            stride=tuple(a_stride),  # [m * k, k, 1]
            data_type=a_type,
        )
        b_cudnn_tensor = graph.tensor(
            name="b",
            dim=tuple(b_shape),  # [b, k, n]
            stride=tuple(b_stride),  # [k * n, 1, k]
            data_type=b_type,
        )
        block_descale_a_cudnn_tensor = graph.tensor(
            name="block_descale_a",
            dim=a_descale_shape,
            stride=a_descale_stride,
            data_type=scale_type,
            reordering_type=cudnn.tensor_reordering.F8_128x4,
        )
        block_descale_b_cudnn_tensor = graph.tensor(
            name="block_descale_b",
            dim=b_descale_shape,
            stride=b_descale_stride,
            data_type=scale_type,
            reordering_type=cudnn.tensor_reordering.F8_128x4,
        )

        # Dequantize the input tensors
        dequant_a_tensor = graph.block_scale_dequantize(
            a_cudnn_tensor,
            block_descale_a_cudnn_tensor,
            block_size=[1, block_size],
            name="dequant_a",
        )
        dequant_a_tensor.set_data_type(cudnn.data_type.FLOAT)
        dequant_b_tensor = graph.block_scale_dequantize(
            b_cudnn_tensor,
            block_descale_b_cudnn_tensor,
            block_size=[block_size, 1],
            name="dequant_b",
        )
        dequant_b_tensor.set_data_type(cudnn.data_type.FLOAT)

        # The actual matmul operation
        c_tensor = graph.matmul(
            dequant_a_tensor,
            dequant_b_tensor,
            compute_data_type=cudnn.data_type.FLOAT,
            name="gemm",
        )
        c_tensor.set_data_type(cudnn.data_type.FLOAT)

        # Output the dequantized result with the specified output dtype
        c_tensor.set_output(True).set_data_type(o_type)
        c_final_cudnn_tensor = c_tensor

        a_cudnn_tensor.set_uid(UIDs.A_UID.value)
        b_cudnn_tensor.set_uid(UIDs.B_UID.value)
        block_descale_a_cudnn_tensor.set_uid(UIDs.BLOCK_DESCALE_A_UID.value)
        block_descale_b_cudnn_tensor.set_uid(UIDs.BLOCK_DESCALE_B_UID.value)
        c_final_cudnn_tensor.set_uid(UIDs.O_UID.value)

        if batch_invariant:
            _finalize_batch_invariant_graph(graph)
            return graph
        _finalize_cudnn_graph_for_tactic(
            graph, tactic, [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK]
        )

        return graph


def _cudnn_gemm_mxfp8(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    workspace_buffer: torch.Tensor = None,
    tactic=-1,
):
    # mxfp8 block size is 32
    block_size = 32

    graph = build_cudnn_gemm_mxfp8_graph(
        a_shape=a.shape,
        a_stride=a.stride(),
        a_type=_torch_data_type_to_cudnn_data_type(a.dtype),
        b_shape=b.shape,
        b_stride=b.stride(),
        b_type=_torch_data_type_to_cudnn_data_type(b.dtype),
        o_type=_torch_data_type_to_cudnn_data_type(out_dtype),
        block_size=block_size,
        device=a.device,
        tactic=tactic,
    )
    # execute the mxfp8 cudnn graph
    execute_cudnn_gemm_mxfp8_graph(
        graph=graph,
        a=a,
        b=b,
        a_descale=a_descale,
        b_descale=b_descale,
        c_final=out,
        workspace_buffer=workspace_buffer,
        tactic=tactic,
    )


def _cudnn_gemm_mxfp8_runner():
    class CudnnMxfp8GemmRunner(TunableRunner):
        def __init__(self):
            super().__init__()
            self._tuning_config = _BMM_MXFP8_CUDNN_TUNING_CONFIG
            self._use_override_shape = _is_cudnn_override_shape_available()

        def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
            a, b, _, _, out, _ = inputs
            return (a.dtype, b.dtype, out.dtype)

        def _get_override_graph(self, a, b, out, tactic=-1, shared=False):
            batch = a.shape[0]
            actual_m = a.shape[-2]
            k = a.shape[-1]
            n = b.shape[-1]
            cache_m = _cudnn_override_cache_m(self._tuning_config, actual_m, shared)
            if shared:
                tactic = 0

            return _get_cudnn_override_graph(
                build_cudnn_gemm_mxfp8_graph_override_shape,
                tactic,
                batch=batch,
                n=n,
                k=k,
                a_type=_torch_data_type_to_cudnn_data_type(a.dtype),
                b_type=_torch_data_type_to_cudnn_data_type(b.dtype),
                o_type=_torch_data_type_to_cudnn_data_type(out.dtype),
                block_size=32,
                device=a.device,
                cache_m=cache_m,
            )

        def get_valid_tactics(
            self,
            inputs: List[torch.Tensor],
            profile: OptimizationProfile,
        ) -> List[tuple]:
            a, b, _, _, out, _ = inputs
            if self._use_override_shape:
                graph = self._get_override_graph(a, b, out, shared=True)
            else:
                graph = build_cudnn_gemm_mxfp8_graph(
                    a_shape=a.shape,
                    a_stride=a.stride(),
                    a_type=_torch_data_type_to_cudnn_data_type(a.dtype),
                    b_shape=b.shape,
                    b_stride=b.stride(),
                    b_type=_torch_data_type_to_cudnn_data_type(b.dtype),
                    o_type=_torch_data_type_to_cudnn_data_type(out.dtype),
                    block_size=32,
                    device=a.device,
                    tactic=0,
                )

            return _cudnn_graph_engine_knob_tactics(graph)

        def validate_tactic(self, inputs: List[torch.Tensor], tactic) -> bool:
            return (
                type(tactic) is int and tactic == -1
            ) or _is_valid_cudnn_engine_knob_tactic(tactic)

        def forward(
            self,
            inputs: List[torch.Tensor],
            tactic=-1,
            do_preparation: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            a, b, scale_a, scale_b, out, workspace_buffer = inputs
            try:
                if self._use_override_shape:
                    graph = self._get_override_graph(
                        a,
                        b,
                        out,
                        tactic=tactic,
                        shared=_times_on_shared_cudnn_graph(tactic),
                    )
                    execute_cudnn_gemm_mxfp8_graph_override_shape(
                        graph=graph,
                        a=a,
                        b=b,
                        a_descale=scale_a,
                        b_descale=scale_b,
                        c_final=out,
                        workspace=workspace_buffer,
                        tactic=tactic,
                    )
                else:
                    _cudnn_gemm_mxfp8(
                        a=a,
                        b=b,
                        a_descale=scale_a,
                        b_descale=scale_b,
                        out=out,
                        out_dtype=out.dtype,
                        workspace_buffer=workspace_buffer,
                        tactic=tactic,
                    )
            except CudnnCaptureUnsafeError:
                raise
            except Exception as exc:
                # During autotuner profiling, report the failed tactic as
                # unsupported (the autotuner marks it inf and disqualifies it)
                # instead of silently timing tactic=-1 -- otherwise the
                # fallback's time is attributed to the requested tactic and a
                # tactic that never ran can win (raised in #3707 review).
                # Serving keeps the warn+fallback for robustness.
                if is_in_profile_measurement():
                    raise
                warnings.warn(
                    "cuDNN mxfp8 GEMM tactic failed; falling back to default "
                    f"tactic=-1. ({exc})",
                    stacklevel=2,
                )
                _cudnn_gemm_mxfp8(
                    a=a,
                    b=b,
                    a_descale=scale_a,
                    b_descale=scale_b,
                    out=out,
                    out_dtype=out.dtype,
                    workspace_buffer=workspace_buffer,
                    tactic=-1,
                )
            return out

    return CudnnMxfp8GemmRunner()


def mxfp8_gemm_sm100(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out: torch.Tensor,
    workspace_buffer: torch.Tensor,
    runner_names: List[str],
) -> None:
    tuner = AutoTuner.get()

    runners = []
    # SM8x serves every backend name
    if a.is_cuda and get_compute_capability(a.device)[0] == 8:
        from .fp8_gemm_sm8x import sm8x_mxfp8_runner

        runners.append(sm8x_mxfp8_runner(a.device))
    elif "cudnn" in runner_names:
        runners.append(_cudnn_gemm_mxfp8_runner())
    assert runners, "No suitable runners found"

    inputs = [a, b, scale_a, scale_b, out, workspace_buffer]
    runner, tactic = tuner.choose_one(
        "mxfp8_gemm",  # TODO: check if this is correct
        runners,
        _BMM_MXFP8_CUDNN_TUNING_CONFIG,
        inputs,
    )

    runner(inputs=inputs, tactic=tactic)


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107, 110, 120, 121])
def _cudnn_bmm_mxfp8_requirement(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cudnn", "auto"] = "cudnn",
    out_scale: Optional[torch.Tensor] = None,
):
    if dtype == torch.float8_e4m3fn or out_scale is not None:
        return False
    return _cudnn_available_or_raise_for_backend(backend)


@supported_compute_capability([107])
def _cute_dsl_bmm_mxfp8_requirement(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cute-dsl", "auto"] = "cute-dsl",
    out_scale: Optional[torch.Tensor] = None,
):
    if tuple(get_compute_capability(A.device)) != (10, 7):
        return False
    if _sm107_mxfp8_cute_dsl_kernel() is None:
        return False
    batch, m, k = A.shape
    n = B.shape[2]
    if B.shape[0] != batch:
        return False
    if A.dtype != torch.float8_e4m3fn or B.dtype != torch.float8_e4m3fn:
        return False
    tensors = [B, A_scale, B_scale] + [t for t in (out, out_scale) if t is not None]
    if any(t.device != A.device for t in tensors):
        return False
    # A: row-major per batch (any 16-byte-aligned row/batch strides); B: the transpose of a contiguous [b, n, k]
    if A.stride(2) != 1 or B.transpose(1, 2).stride() != (n * k, k, 1):
        return False
    if m % 128 != 0 or n % 128 != 0 or A.stride(1) % 16 != 0 or A.stride(0) % 16 != 0:
        return False
    if any(t.data_ptr() % 16 != 0 for t in (A, B, A_scale, B_scale)):
        return False
    # The kernel reads the scales from their data pointers as 128x4-swizzled bytes
    if not (A_scale.is_contiguous() and B_scale.is_contiguous()):
        return False
    # 128x4-swizzled scales pad each row's k/32 columns to a multiple of 4
    sf_k = (k + 127) // 128 * 4
    if (
        A_scale.numel() * A_scale.element_size() < batch * m * sf_k
        or B_scale.numel() * B_scale.element_size() < batch * n * sf_k
    ):
        return False
    if out is not None:
        if out.dtype != dtype or out.shape != (batch, m, n) or out.stride(2) != 1:
            return False
        size = out.element_size()
        if (
            out.data_ptr() % 16 != 0
            or (out.stride(1) * size) % 16 != 0
            or (out.stride(0) * size) % 16 != 0
        ):
            return False
    if dtype == torch.float8_e4m3fn:
        if (
            out_scale is None
            or out_scale.dtype != torch.uint8
            or not out_scale.is_contiguous()
            or out_scale.data_ptr() % 4 != 0
        ):
            return False
        geometry = _bmm_mxfp8_sm107_out_scale_geometry(
            (batch, m, n), out.stride() if out is not None else (m * n, n, 1)
        )
        if geometry is None or out_scale.numel() < geometry[2]:
            return False
    elif out_scale is not None:
        return False
    return bool(_sm107_bmm_mxfp8_tactics(m, n, k, dtype))


def _validate_mxfp8_output_dtype(dtype: torch.dtype):
    """Validate that the output dtype is either bf16 or fp16."""
    if dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"Unsupported output dtype: {dtype}. "
            f"Only torch.bfloat16 and torch.float16 are supported for MXFP8 GEMM operations."
        )


def _check_bmm_mxfp8_problem_size(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cudnn"] = "cudnn",
    out_scale: Optional[torch.Tensor] = None,
):
    # Check input tensors
    if A.ndim != 3 or B.ndim != 3:
        # A is [b, m, k], B is [b, k, n]
        raise ValueError(f"bmm_mxfp8 accepts 3d tensors, got {A.shape=} and {B.shape=}")
    if A.shape[2] != B.shape[1]:
        raise ValueError(
            f"K dimension (last dim of A) mismatch in bmm_mxfp8. got {A.shape=}, {B.shape=}"
        )

    # mxfp8 GEMM needs n,k >= 128 (smaller dims can produce NaN/Inf garbage). mm_mxfp8 enforces this
    # in its common check (_check_mm_mxfp8_problem_size) but bmm_mxfp8 historically did not, so the
    # cuDNN bmm path SILENTLY returned garbage for 32<=n<128 instead of rejecting. Mirror the guard.
    # (B is [b, k, n] here -> n = B.shape[2], k = A.shape[2].)
    min_n = 128
    min_k = 128
    if B.shape[2] < min_n or A.shape[2] < min_k:
        raise ValueError(
            f"MXFP8 requires n >= {min_n} and k >= {min_k}. "
            f"got b={A.shape[0]}, m={A.shape[1]}, n={B.shape[2]}, k={A.shape[2]}."
        )

    if A_scale.ndim != 1 or B_scale.ndim != 1:
        raise ValueError(
            "bmm_mxfp8 requires 1D swizzled scale tensors "
            "(produced by mxfp8_quantize(..., is_sf_swizzled_layout=True)); "
            f"got A_scale.ndim={A_scale.ndim}, B_scale.ndim={B_scale.ndim}."
        )
    if dtype != torch.float8_e4m3fn:
        _validate_mxfp8_output_dtype(dtype)
    elif out_scale is None:
        raise ValueError("bmm_mxfp8 with float8_e4m3fn output needs out_scale")
    return True


@supported_compute_capability([120, 121])
def _cutlass_bmm_mxfp8_requirement(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cudnn", "cutlass", "auto"] = "auto",
    out_scale: Optional[torch.Tensor] = None,
):
    # SM120/121 CUTLASS MXFP8 only supports 1D swizzled scales.
    if A_scale.ndim != 1 or B_scale.ndim != 1:
        return False
    if dtype == torch.float8_e4m3fn or out_scale is not None:
        return False
    return True


def _heuristic_func_bmm_mxfp8(
    suitable_backends: List[str],
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cudnn", "cutlass", "auto"] = "auto",
    out_scale: Optional[torch.Tensor] = None,
):
    heuristic_backends = []
    major, _ = get_compute_capability(A.device)
    if major == 12 and "cutlass" in suitable_backends:
        heuristic_backends.append("cutlass")
    elif CUDNN_AVAILABLE and "cudnn" in suitable_backends:
        heuristic_backends.append("cudnn")
    # Only the CuTe-DSL backend writes MXFP8 output; otherwise it is opt-in.
    if not heuristic_backends and "cute-dsl" in suitable_backends:
        heuristic_backends.append("cute-dsl")
    return heuristic_backends


@backend_requirement(
    {
        "cudnn": _cudnn_bmm_mxfp8_requirement,
        "cutlass": _cutlass_bmm_mxfp8_requirement,
        "cute-dsl": _cute_dsl_bmm_mxfp8_requirement,
    },
    common_check=_check_bmm_mxfp8_problem_size,
    heuristic_func=_heuristic_func_bmm_mxfp8,
)
@flashinfer_api(trace=bmm_mxfp8_trace_dispatch)
def bmm_mxfp8(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["cudnn", "cutlass", "cute-dsl", "auto"] = "auto",
    out_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""BMM MXFP8

    Parameters
    ----------
    A: torch.Tensor
        Input tensor, shape (b, m, k), fp8 e4m3 or fp8 e5m2 (``"cute-dsl"``: e4m3 only).

    B: torch.Tensor
        Mat2 tensor, shape (b, k, n), must be column major, fp8 e4m3 or fp8 e5m2
        (``"cute-dsl"``: e4m3 only).
        Quantize the contiguous [b, n, k] weight (so the 32-element scale blocks
        run along k, the reduction dim) and pass the transpose of the quantized
        tensor, e.g. ``B = mxfp8_quantize(weight)[0].transpose(-2, -1)``
        (do NOT call ``.contiguous()`` on the transpose).

    A_scale: torch.Tensor
        Scale tensor for A, uint8 (fp8 e8m0 format), in the F8_128x4 swizzled
        layout produced by ``mxfp8_quantize(..., is_sf_swizzled_layout=True)``.

    B_scale: torch.Tensor
        Scale tensor for B, uint8 (fp8 e8m0 format), in the F8_128x4 swizzled
        layout, as returned by quantizing the [b, n, k] weight (see ``B``).

    dtype: torch.dtype
        out dtype, bf16 or fp16; ``"cute-dsl"`` also takes float8_e4m3fn (MXFP8 output,
        with ``out_scale``).

    out: Optional[torch.Tensor]
        Out tensor, shape (b, m, n), of ``dtype``, defaults to ``None``.

    backend: Literal["cudnn", "cutlass", "cute-dsl", "auto"]
        The backend to use for the operation. Defaults to ``"auto"``.
        ``"cute-dsl"`` runs on SM107 only (see below); ``"auto"`` picks it only when
        no other backend can run the call, e.g. float8_e4m3fn output.
        On SM120/121 GPUs, ``"auto"`` selects the CUTLASS backend; scales must
        be 1D swizzled (``SfLayout.layout_128x4``). Pass ``B`` in the standard
        shape ``[b, k, n]`` (column-major); the CUTLASS path transposes internally.
        Both the cuDNN and CUTLASS backends read the scale tensors in the
        F8_128x4 swizzled layout; linear-layout scales are not supported.
        Both layouts are flat 1D buffers, so a linear scale whose length happens
        to match the padded swizzled length cannot be detected at runtime. Ensure
        the scale was produced with the swizzled layout rather than relying on a
        warning.

    out_scale: Optional[torch.Tensor]
        Only for ``dtype=torch.float8_e4m3fn`` (``backend="cute-dsl"``, SM107): uint8 buffer that
        receives the UE8M0 scale of every 32 output columns, in the F8_128x4 swizzled layout of
        the 2-D row-major matrix that stores ``out`` (``out.stride(1)`` elements per row; batch
        ``i`` starts ``i * out.stride(0)`` elements in). For a contiguous ``out`` this is
        ``mxfp8_quantize(out_bf16.view(b * m, n), is_sf_swizzled_layout=True)``'s scale layout;
        for ``out = y.view(m, b, n).transpose(0, 1)`` it is the scale of ``y.view(m, b * n)``.
        For finite outputs the values match a bf16 ``bmm_mxfp8`` followed by ``mxfp8_quantize``
        bit for bit (an infinite accumulator becomes NaN here, where ``mxfp8_quantize`` saturates).

    The ``"cute-dsl"`` backend (SM107) runs the batch in one launch, takes ``A`` and ``out`` as
    strided views (row-major per batch, 16-byte-aligned strides) and needs ``m`` and ``n`` to be
    multiples of 128 and ``B.transpose(1, 2)`` to be contiguous.

    Returns
    -------
    out: torch.Tensor
        Out tensor, shape (b, m, n), bf16, fp16 or (cute-dsl) float8_e4m3fn.
    """

    if out is None:
        out = torch.empty(
            (A.shape[0], A.shape[1], B.shape[2]),
            device=A.device,
            dtype=dtype,
        )

    resolved_backend = backend
    if resolved_backend == "auto":
        if not bmm_mxfp8.suitable_auto_backends:
            raise ValueError("No suitable backend found for bmm_mxfp8")
        resolved_backend = bmm_mxfp8.suitable_auto_backends[0]

    if resolved_backend == "cute-dsl":
        scale_out = (
            out_scale
            if out_scale is not None
            else torch.empty(0, device=A.device, dtype=torch.uint8)
        )
        inputs = [A, B, A_scale, B_scale, out, scale_out]
        runner = _cute_dsl_bmm_mxfp8_sm107_runner(dtype)
        _, tactic = AutoTuner.get().choose_one(
            "bmm_mxfp8_cute_dsl_sm107",
            [runner],
            _BMM_MXFP8_CUTE_DSL_TUNING_CONFIG,
            inputs,
        )
        # The cache is keyed by M bucket; an MXFP8-output tactic tuned at the bucket's
        # M may not tile this M.
        if not runner.is_tactic_compatible(inputs, tactic):
            tactic = -1
        runner(inputs=inputs, tactic=tactic)
        return out

    workspace_buffer = _get_stream_cache_buf(
        "bmm_mxfp8_workspace", DEFAULT_WORKSPACE_SIZE, A.device
    )

    if resolved_backend == "cutlass":
        _check_mxfp8_gemm_strides(A, B, "CUTLASS")
        # SM120/121 CUTLASS path.
        # B is [b, k, n] col-major; CUTLASS expects mat2 as [B, N, K].
        # col-major [b, k, n] with strides (k*n, 1, k) → .transpose(1,2) → [b, n, k]
        # with strides (k*n, k, 1), which is contiguous row-major [B, N, K].
        B_cutlass = B.transpose(1, 2)
        if not B_cutlass.is_contiguous():
            B_cutlass = B_cutlass.contiguous()
        raw_module = _load_gemm_sm120_mxfp8_module()
        raw_module.mxfp8_gemm(A, B_cutlass, A_scale, B_scale, out, workspace_buffer, -1)
        return out

    if resolved_backend == "cudnn":
        if not CUDNN_AVAILABLE:
            raise ValueError("cudnn is not available")
        _check_cudnn_bmm_mxfp8_scale_len(A, B, A_scale, B_scale)
        mxfp8_gemm_sm100(
            A,
            B,
            A_scale,
            B_scale,
            out,
            workspace_buffer,
            ["cudnn"],
        )
        return out

    raise ValueError(f"Invalid backend: {backend}")
