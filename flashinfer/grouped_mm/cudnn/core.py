"""cuDNN backend for Grouped Matrix Multiplication (MoE Grouped GEMM).

This module owns every cuDNN-specific concern for the grouped GEMM family:

* Optional ``cudnn`` import + capability/version probes.
* cuDNN handle / dtype-mapping caches.
* Graph builders (cached with :func:`functools.lru_cache`) for the plain and
  block-scaled MOE grouped matmul variants.
* Runners that wire PyTorch tensors into the cuDNN graphs and execute them.
* Plan-count queries (:func:`_cudnn_moe_grouped_gemm_plan_count` and
  :func:`_cudnn_moe_block_scale_grouped_gemm_plan_count`) that tell autotuners
  which ``tactic`` indices a grouped GEMM accepts.

The public ``grouped_mm_*`` entry points in :mod:`..core` dispatch into the
``_run_*`` helpers exported here.  Anything cuDNN-specific should live in this
file (or sibling files in this subpackage); ``..core`` must remain
backend-agnostic.
"""

import functools
import logging
import os
from enum import Enum
from typing import Any, List, NamedTuple, Optional, Tuple

import torch

from ...gemm.gemm_base import (
    DEFAULT_WORKSPACE_SIZE,
    _check_cudnn_plan_build_not_capturing,
    _gemm_workspace_at_least,
    _get_real_fp4_shape_from_packed_uint8,
    _retain_cudnn_graph_if_capturing,
)
from ...utils import (
    _get_stream_cache_buf,
    _configure_cudnn_compiled_cache,
    get_compute_capability,
)

# ---------------------------------------------------------------------------
# Optional cuDNN import
# ---------------------------------------------------------------------------

_CUDNN_AVAILABLE = False
try:
    import cudnn

    _CUDNN_AVAILABLE = True
except ImportError:
    pass
except OSError as e:
    if any(ext in str(e).lower() for ext in [".so", ".dll"]):
        pass
    else:
        raise


# ---------------------------------------------------------------------------
# Constants / enums
# ---------------------------------------------------------------------------

_CUDNN_MOE_MIN_VERSION = 92100  # 9.21.0
_CUDNN_MOE_BLOCK_SCALE_SM12X_MIN_VERSION = 92200  # 9.22.0
# First backend that reads first_token_offset as explicit boundaries; it keeps
# the E segment-starts format (deprecated) only for E > 1.
_CUDNN_MOE_EXPLICIT_OFFSETS_MIN_VERSION = 92800  # 9.28.0
_CUDNN_MOE_SM107_BF16_FIX_VERSION = 92900  # 9.29.0


class _BadCudnnEngine(NamedTuple):
    """One cuDNN engine known to give wrong results for one grouped GEMM graph.

    The entry applies when the device's compute capability major is in
    ``sm_majors`` and ``cudnn_first_bad <= cudnn.backend_version() <
    cudnn_first_fixed``. ``cudnn_first_fixed`` is ``None`` while no fixed
    release is known. When NVIDIA ships a fix, fill in ``cudnn_first_fixed``
    and post the evidence on the linked issue. Keep the entry: users can still
    install the broken releases. An entry can be removed only once FlashInfer's
    minimum supported cuDNN is at or above its ``cudnn_first_fixed``.
    """

    graph: str  # graph name, e.g. "moe_block_scale_mxfp8"
    engine: str  # plan-name substring, matched the way deselect_engines matches
    sm_majors: Tuple[int, ...]
    cudnn_first_bad: int  # inclusive
    cudnn_first_fixed: Optional[int]  # exclusive; None = no fix known yet
    issue: str


_BAD_CUDNN_ENGINES: Tuple[_BadCudnnEngine, ...] = (
    # eng0 reads the token scales of every group after the first from the wrong
    # rows on compute capability 10.x. The issue lists the cuDNN and cuBLAS
    # builds known to be affected.
    #
    # cuDNN offers eng0 for this graph only when it loads cuBLASLt 13.8 or later.
    # The CUDA 13.0 wheels ship cuBLAS 13.1. Excluding an engine that is not
    # offered changes nothing, so the entry needs no cuBLASLt bound.
    #
    # The entry starts at the oldest cuDNN this graph supports, because every
    # release examined misreads.
    _BadCudnnEngine(
        graph="moe_block_scale_mxfp8",
        engine="eng0",
        sm_majors=(10,),
        cudnn_first_bad=_CUDNN_MOE_MIN_VERSION,
        cudnn_first_fixed=None,
        issue="https://github.com/NVIDIA/cudnn-frontend/issues/2081",
    ),
)
_CUDNN_BAD_ENGINES_ENV = "FLASHINFER_CUDNN_EXCLUDE_BAD_ENGINES"


class _CUDNN_UIDs(Enum):
    """Tensor UIDs for cuDNN MOE graphs (unique namespace)."""

    TOKEN = 20
    WEIGHT = 21
    FIRST_TOKEN_OFFSET = 22
    TOKEN_SCALE_FACTOR = 25
    WEIGHT_SCALE_FACTOR = 26
    ALPHA = 27
    OUTPUT = 100


# ---------------------------------------------------------------------------
# Module-level caches
# ---------------------------------------------------------------------------

_cudnn_handles: dict = {}
_bad_engine_logged: set = set()

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check_cudnn():
    if not _CUDNN_AVAILABLE:
        raise RuntimeError(
            "cuDNN is not available.  Install with: "
            "pip install nvidia-cudnn-cu12 nvidia-cudnn-frontend"
        )


def _cudnn_moe_block_scale_min_version(arch: int) -> int:
    """Minimum cuDNN backend version for the block-scaled MOE grouped GEMM on SM``arch``."""
    if arch in (120, 121):
        return _CUDNN_MOE_BLOCK_SCALE_SM12X_MIN_VERSION
    return _CUDNN_MOE_MIN_VERSION


def _check_cudnn_version(min_ver: int, feature: str):
    _check_cudnn()
    ver = cudnn.backend_version()
    if ver < min_ver:
        raise RuntimeError(
            f"cuDNN {feature} requires backend version >= {min_ver}, found {ver}."
        )
    # The cuDNN Python frontend package version can lag the backend lib, so
    # `backend_version() >= min_ver` is necessary but not sufficient. Probe the
    # actual symbol used by the MOE graph builders to fail fast with a clear
    # message instead of an opaque AttributeError deep in the graph code.
    if not hasattr(cudnn, "moe_grouped_matmul_mode"):
        raise RuntimeError(
            f"cuDNN {feature} requires a frontend exposing "
            "`cudnn.moe_grouped_matmul_mode`, but it is missing from the "
            "installed `cudnn` Python package. Upgrade with: "
            "pip install -U nvidia-cudnn-frontend"
        )


@functools.lru_cache(maxsize=None)
def _cudnn_moe_explicit_offsets() -> bool:
    """Whether the loaded cuDNN backend takes explicit MOE offset boundaries."""
    return cudnn.backend_version() >= _CUDNN_MOE_EXPLICIT_OFFSETS_MIN_VERSION


def _cudnn_moe_first_token_offset(m_indptr: torch.Tensor, cum_m: int) -> torch.Tensor:
    """``first_token_offset`` operand (``[F, 1, 1]`` int32) of the cuDNN MOE grouped matmul.

    FlashInfer passes the ``E`` segment starts ``m_indptr[:-1]``; cuDNN runs the
    last segment to the token count ``cum_m``. cuDNN >= 9.28 reads ``E + 1``
    explicit boundaries and keeps the starts format (deprecated) only for
    ``E > 1``, so there one expert gets ``[m_indptr[0], cum_m]``: the documented
    migration (append the old end), covering the same rows, also when
    ``cum_m > m_indptr[-1]``. Older backends do not support explicit boundaries
    and keep the starts format. Built on the device without a host sync (safe
    under CUDA-graph capture); the plan-count queries use it too, so their
    graphs and tactic indices match the runs.
    """
    starts = m_indptr[:-1]
    if starts.numel() == 1 and _cudnn_moe_explicit_offsets():
        starts = torch.cat((starts, starts.new_full((1,), cum_m)))
    return starts.reshape(-1, 1, 1).contiguous()


def _get_handle(device: torch.device):
    device = torch.device(device)
    key = (device.type, device.index)
    if key not in _cudnn_handles:
        _check_cudnn()
        _configure_cudnn_compiled_cache()
        _cudnn_handles[key] = cudnn.create_handle()
    stream = torch.cuda.current_stream(device).cuda_stream
    cudnn.set_stream(handle=_cudnn_handles[key], stream=stream)
    return _cudnn_handles[key]


_TORCH_TO_CUDNN = None


def _to_cudnn_dtype(dtype: torch.dtype):
    global _TORCH_TO_CUDNN
    if _TORCH_TO_CUDNN is None:
        _TORCH_TO_CUDNN = {
            torch.float16: cudnn.data_type.HALF,
            torch.bfloat16: cudnn.data_type.BFLOAT16,
            torch.float32: cudnn.data_type.FLOAT,
            torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3,
            torch.float8_e5m2: cudnn.data_type.FP8_E5M2,
            torch.float8_e8m0fnu: cudnn.data_type.FP8_E8M0,
        }
    return _TORCH_TO_CUDNN[dtype]


# ---------------------------------------------------------------------------
# Generic cuDNN MOE graph builder & executor
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1024)
def _build_cudnn_moe_grouped_gemm_graph(
    handle,
    token_shape,
    token_stride,
    token_cudnn_dtype,
    weight_shape,
    weight_stride,
    weight_cudnn_dtype,
    fto_shape,
    fto_stride,
    alpha_cudnn_dtype,
    output_cudnn_dtype,
    device,
    policy=None,
):
    if policy is None:
        policy = cudnn.build_plan_policy.HEURISTICS_CHOICE

    graph = cudnn.pygraph(
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=handle,
    )

    token = graph.tensor(
        name="token",
        dim=list(token_shape),
        stride=list(token_stride),
        data_type=token_cudnn_dtype,
        uid=_CUDNN_UIDs.TOKEN.value,
    )
    weight = graph.tensor(
        name="weight",
        dim=list(weight_shape),
        stride=list(weight_stride),
        data_type=weight_cudnn_dtype,
        uid=_CUDNN_UIDs.WEIGHT.value,
    )
    fto = graph.tensor(
        name="first_token_offset",
        dim=list(fto_shape),
        stride=list(fto_stride),
        data_type=cudnn.data_type.INT32,
        uid=_CUDNN_UIDs.FIRST_TOKEN_OFFSET.value,
    )

    accum = graph.moe_grouped_matmul(
        name="cudnn_moe_grouped_gemm",
        token=token,
        weight=weight,
        first_token_offset=fto,
        mode=cudnn.moe_grouped_matmul_mode.NONE,
        compute_data_type=cudnn.data_type.FLOAT,
    )

    if alpha_cudnn_dtype is not None:
        alpha = graph.tensor(
            name="alpha",
            dim=(1, 1, 1),
            stride=(1, 1, 1),
            data_type=alpha_cudnn_dtype,
            uid=_CUDNN_UIDs.ALPHA.value,
        )
        output = graph.mul(
            name="scale",
            a=accum,
            b=alpha,
            compute_data_type=cudnn.data_type.FLOAT,
        )
    else:
        output = accum

    output.set_uid(_CUDNN_UIDs.OUTPUT.value).set_output(True).set_data_type(
        output_cudnn_dtype
    )

    _check_cudnn_plan_build_not_capturing("grouped GEMM")
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    exclude_eng0 = (
        cudnn.backend_version() < _CUDNN_MOE_SM107_BF16_FIX_VERSION
        and get_compute_capability(device) == (10, 7)
        and all(
            dtype == cudnn.data_type.BFLOAT16
            for dtype in (token_cudnn_dtype, weight_cudnn_dtype, output_cudnn_dtype)
        )
    )
    if exclude_eng0:
        # Older backends can select cuBLASLt plans that leave BF16 output tiles
        # unwritten on SM107 (#7101). cuDNN 9.29 handles the cuBLASLt version
        # check internally. Exclude both heuristic and indexed plans until then.
        graph.deselect_engines(["eng0"])
    graph.check_support()
    graph.build_plans(policy)

    # deselect_engines does not remove entries from the frontend's plan list.
    # Expose contiguous tactic indices over only the executable plans.
    plan_indices = tuple(
        index
        for index in range(graph.get_execution_plan_count())
        if not exclude_eng0 or "eng0" not in graph.get_plan_name_at_index(index)
    )
    return graph, graph.get_workspace_size(), plan_indices


def _sm8x_fp8(a: torch.Tensor) -> bool:
    """Below SM89 (no cuDNN FP8): ``grouped_mm_fp8`` runs the plan-less SM8x GEMM."""
    major, minor = get_compute_capability(a.device)
    return major == 8 and minor < 9 and a.element_size() == 1


def _cudnn_moe_grouped_gemm_plan_count(
    a: torch.Tensor,
    b: torch.Tensor,
    m_indptr: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Return how many execution plans cuDNN offers for this grouped GEMM.

    The count is taken from the ``build_plan_policy.ALL`` graph that
    :func:`_run_cudnn_moe_grouped_gemm` executes for ``tactic >= 0``, so the
    valid tactic indices for these operand shapes, strides and dtypes are
    exactly ``range(count)``. Building that graph compiles every plan once and
    is refused while a CUDA graph is being captured, so autotuners must query it
    outside capture.
    """
    if _sm8x_fp8(a):
        return 0
    token_3d = a.unsqueeze(0)
    weight_3d = b.transpose(1, 2)
    fto = _cudnn_moe_first_token_offset(m_indptr, a.shape[0])
    _, _, plan_indices = _build_cudnn_moe_grouped_gemm_graph(
        _get_handle(a.device),
        token_3d.shape,
        token_3d.stride(),
        _to_cudnn_dtype(a.dtype),
        weight_3d.shape,
        weight_3d.stride(),
        _to_cudnn_dtype(b.dtype),
        fto.shape,
        fto.stride(),
        _to_cudnn_dtype(alpha.dtype) if alpha is not None else None,
        _to_cudnn_dtype(out_dtype),
        policy=cudnn.build_plan_policy.ALL,
        device=a.device,
    )
    return len(plan_indices)


def _run_cudnn_moe_grouped_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    m_indptr: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    tactic: int = -1,
):
    """Build/cache graph → allocate output → execute.

    Args:
        tactic: Execution plan index. -1 (default) uses the heuristic-best
            plan.  Non-negative values select a specific plan built with
            ``build_plan_policy.ALL``.
    """
    if _sm8x_fp8(a):
        if tactic != -1:
            return None  # beyond the plan count, which is 0
        from ...gemm.fp8_gemm_sm8x import sm8x_grouped_mm_fp8

        return sm8x_grouped_mm_fp8(a, b, m_indptr, alpha, out_dtype, out)
    token_cudnn_dtype = _to_cudnn_dtype(a.dtype)
    weight_cudnn_dtype = _to_cudnn_dtype(b.dtype)
    alpha_cudnn_dtype = _to_cudnn_dtype(alpha.dtype) if alpha is not None else None
    out_cudnn_dtype = _to_cudnn_dtype(out_dtype)

    cum_m = a.shape[0]
    _, n, _ = b.shape

    token_3d = a.unsqueeze(0)
    weight_3d = b.transpose(1, 2)
    fto = _cudnn_moe_first_token_offset(m_indptr, cum_m)
    alpha_3d = alpha.unsqueeze(0).unsqueeze(0) if alpha is not None else None

    handle = _get_handle(a.device)

    policy = (
        cudnn.build_plan_policy.HEURISTICS_CHOICE
        if tactic == -1
        else cudnn.build_plan_policy.ALL
    )

    graph, ws, plan_indices = _build_cudnn_moe_grouped_gemm_graph(
        handle,
        token_3d.shape,
        token_3d.stride(),
        token_cudnn_dtype,
        weight_3d.shape,
        weight_3d.stride(),
        weight_cudnn_dtype,
        fto.shape,
        fto.stride(),
        alpha_cudnn_dtype,
        out_cudnn_dtype,
        policy=policy,
        device=a.device,
    )

    if out is None:
        out = torch.empty(cum_m, n, dtype=out_dtype, device=a.device)
    out_3d = out.view(1, cum_m, n)

    variant_pack = {
        _CUDNN_UIDs.TOKEN.value: token_3d,
        _CUDNN_UIDs.WEIGHT.value: weight_3d,
        _CUDNN_UIDs.FIRST_TOKEN_OFFSET.value: fto,
        _CUDNN_UIDs.OUTPUT.value: out_3d,
    }
    if alpha is not None:
        variant_pack[_CUDNN_UIDs.ALPHA.value] = alpha_3d

    workspace = _gemm_workspace_at_least(
        _get_stream_cache_buf("grouped_mm_workspace", DEFAULT_WORKSPACE_SIZE, a.device),
        ws,
    )
    _retain_cudnn_graph_if_capturing(graph)
    if tactic == -1:
        graph.execute(variant_pack, workspace, handle=handle)
    else:
        if tactic >= len(plan_indices):
            return None
        graph.execute_plan_at_index(
            variant_pack, workspace, plan_indices[tactic], handle=handle
        )
    return out


def _segmented_token_scale_capacity_rows(total_rows: int, num_groups: int) -> int:
    """Upper bound on the rows of the per-group padded token scales cuDNN's MoE kernels read.

    Mirrors cuDNN frontend's ``segmented_row_scale_capacity_rows``. Let ``active =
    min(total_rows, num_groups)``. Padding every non-empty group to whole 128-row
    blocks needs at most ``active + (total_rows - active) // 128`` blocks. For
    example, 128 tokens in 2 groups need at most 2 + 126 // 128 = 2 blocks (256
    rows). The bound does not depend on the group lengths, so the buffer is sized
    without reading ``m_indptr`` on the host.
    """
    active = min(total_rows, num_groups)
    return 128 * (active + (total_rows - active) // 128)


def _segment_token_descale_on_device(
    a_descale: torch.Tensor, m_indptr: torch.Tensor, cum_m: int, k_blocks: int
) -> torch.Tensor:
    """Re-lay the token scales; the caller has made ``a_descale``'s device current.

    See :func:`_segment_token_descale_per_group`.
    """
    import triton

    from ...triton.kernels.grouped_scale import segment_scale_128x4_per_group_kernel

    cols = ((k_blocks + 3) // 4) * 4
    col_words = cols // 4
    padded_rows = (cum_m + 127) // 128 * 128
    if tuple(a_descale.shape) != (padded_rows, cols):
        raise ValueError(
            f"a_descale must hold the 128x4-swizzled scales of {cum_m} rows: "
            f"shape ({padded_rows}, {cols}), got {tuple(a_descale.shape)}"
        )
    rows = padded_rows
    num_groups = m_indptr.numel() - 1
    cap = _segmented_token_scale_capacity_rows(cum_m, num_groups)
    # cuDNN runs the last group to cum_m (see _cudnn_moe_first_token_offset), so
    # its scales are re-laid out up to cum_m too.
    # reshape(-1): an (E + 1, 1) m_indptr reads as the (E + 1,) one, as it did
    # before the re-layout
    ends = m_indptr.reshape(-1).to(dtype=torch.int32)
    ends = torch.cat((ends[:-1], ends.new_full((1,), cum_m))).contiguous()
    src = a_descale.contiguous().view(torch.uint8)
    if src.storage_offset() % 4:
        src = src.clone()  # an int32 view needs a 4-byte aligned start
    src = src.view(torch.int32)
    # Each call owns its buffer. The GEMM reads it after the re-layout kernel writes
    # it, and another call could overwrite a shared buffer in between.
    dst = torch.empty(cap * col_words, dtype=torch.int32, device=a_descale.device)
    block_c = min(32, triton.next_power_of_2(col_words))
    grid = (cap // 128, triton.cdiv(col_words, block_c))
    segment_scale_128x4_per_group_kernel[grid](
        src,
        dst,
        ends,
        num_groups,
        rows,
        num_col_words=col_words,
        BLOCK_G=max(16, triton.next_power_of_2(num_groups)),
        BLOCK_C=block_c,
    )
    return dst.view(torch.uint8).view(cap, cols).view(a_descale.dtype)


def _segment_token_descale_per_group(
    a_descale: torch.Tensor, m_indptr: torch.Tensor, cum_m: int, k_blocks: int
) -> torch.Tensor:
    """Re-lay A's token scales into the per-group padded layout cuDNN's MoE kernels read.

    ``grouped_mm_fp4`` / ``grouped_mm_mxfp8`` take ``a_descale`` in the F8_128x4 layout
    over all tokens as one matrix. That is what the quantizers produce (the layout is
    described in ``segment_scale_128x4_per_group_kernel``). cuDNN's MoE grouped
    block-scale kernels (SM100 and SM12x) instead read the F8_128x4 layout padded to
    whole 128-row blocks *per group*. The groups are concatenated in order. Group
    ``g`` starts at block ``sum(ceil(len_j / 128) for j < g)``, where ``len_j`` is
    group ``j``'s row count. Its rows are addressed group-locally. For example, with
    segments ``[16, 48, 64]`` group 1 starts at padded row 128, not at row 16.

    The two layouts are the same only when every group starts on a multiple of 128
    rows. For any other ``m_indptr``, the whole-matrix layout makes cuDNN read the
    wrong scales or read past the buffer. It then returns wrong values without an
    error.

    A Triton kernel does the re-layout. Each program writes one destination 128-row
    block and finds its group by reading ``m_indptr`` on the device. No group length
    is read on the host, so the call is safe under CUDA graph capture. Padding rows
    are zero. The last group runs to ``cum_m``, as in cuDNN's offsets.

    Raises ``ValueError`` unless ``a_descale`` has exactly the shape
    ``(round_up(cum_m, 128), round_up(k_blocks, 4))``. Returns a tensor of ``a_descale``'s dtype with
    ``_segmented_token_scale_capacity_rows(cum_m, m_indptr.numel() - 1)`` rows and
    ``round_up(k_blocks, 4)`` columns.
    """
    # The Triton launch uses the current device's stream, so make the operands'
    # device current.
    with torch.cuda.device(a_descale.device):
        return _segment_token_descale_on_device(a_descale, m_indptr, cum_m, k_blocks)


def _bind_as_declared(blob: torch.Tensor, declared: torch.Tensor) -> torch.Tensor:
    """A no-copy view of ``blob`` with ``declared``'s shape and dense strides.

    The graph declares the logical token scales. cuDNN reads the scale buffer only
    through its base pointer, and the re-laid-out buffer is never smaller. So the
    buffer is bound through a view with the declared shape. Binding a tensor of a different
    shape makes cuDNN take its per-call shape-override path, which adds about 25 ms
    of host time per execute. The view keeps the blob alive.
    """
    return blob.reshape(-1)[: declared.numel()].view(declared.shape)


def _executable_plan_indices(
    plan_names: List[str], excluded_engines: Tuple[str, ...]
) -> Tuple[int, ...]:
    """Indices of the plans whose name contains none of ``excluded_engines``.

    Same rule as the frontend's ``deselect_engines`` (name substring), so no
    index left names an engine that the heuristic choice leaves out.
    """
    return tuple(
        index
        for index, name in enumerate(plan_names)
        if not any(engine in name for engine in excluded_engines)
    )


def _bad_engines_for(
    graph: str,
    compute_capability: Tuple[int, int],
    backend_version: int,
    env_value: Optional[str],
) -> Tuple[str, ...]:
    """Engines to leave out of ``graph`` for this compute capability and cuDNN.

    ``env_value`` is the value of ``FLASHINFER_CUDNN_EXCLUDE_BAD_ENGINES``
    (``None`` when unset). It overrides the table:

    - ``0``: exclude nothing (to check whether a newer cuDNN fixed an engine).
    - ``1``: exclude every engine listed for ``graph``, on any device and version.
    - unset or anything else: apply the table.
    """
    if env_value == "0":
        return ()
    engines = []
    for entry in _BAD_CUDNN_ENGINES:
        if entry.graph != graph or entry.engine in engines:
            continue
        if env_value == "1" or (
            compute_capability[0] in entry.sm_majors
            and entry.cudnn_first_bad <= backend_version
            and (
                entry.cudnn_first_fixed is None
                or backend_version < entry.cudnn_first_fixed
            )
        ):
            engines.append(entry.engine)
    return tuple(engines)


def _bad_engines_override() -> Optional[str]:
    """The effective value of ``FLASHINFER_CUDNN_EXCLUDE_BAD_ENGINES``.

    ``"0"`` or ``"1"``; ``None`` when it is unset or has any other value, which
    applies the table (see :func:`_bad_engines_for`).
    """
    value = os.environ.get(_CUDNN_BAD_ENGINES_ENV, "").strip()
    return value if value in ("0", "1") else None


def _token_is_fp4(dtype: torch.dtype) -> bool:
    """Whether block-scaled tokens of ``dtype`` take the FP4 graph (packed FP4 codes)."""
    return dtype in (torch.uint8, torch.float4_e2m1fn_x2)


def _block_scale_excluded_engines(
    device: torch.device, token_is_fp4: bool
) -> Tuple[str, ...]:
    """Engines to exclude from the block-scale graph on ``device``.

    ``token_is_fp4`` selects the FP4 or the MXFP8 graph; see :func:`_bad_engines_for`.
    The tactic cache keys of the block-scale MoE runners hold this tuple, because
    the tactic indices number the plans left after these engines are left out.
    """
    return _bad_engines_for(
        "moe_block_scale_fp4" if token_is_fp4 else "moe_block_scale_mxfp8",
        get_compute_capability(device),
        cudnn.backend_version(),
        _bad_engines_override(),
    )


def _log_bad_engine_exclusion_once(
    excluded_engines: Tuple[str, ...], num_plans: int
) -> None:
    """Log once per (engines, cuDNN version) that ``num_plans`` plans were left out."""
    key = (excluded_engines, cudnn.backend_version())
    if key in _bad_engine_logged:
        return
    _bad_engine_logged.add(key)
    logger.info(
        "cuDNN grouped GEMM: leaving out %d plan(s) of engine(s) %s on cuDNN %d "
        "(listed in _BAD_CUDNN_ENGINES, or %s=1); set %s=0 to keep them.",
        num_plans,
        ", ".join(excluded_engines),
        key[1],
        _CUDNN_BAD_ENGINES_ENV,
        _CUDNN_BAD_ENGINES_ENV,
    )


@functools.lru_cache(maxsize=1024)
def _build_cudnn_moe_block_scale_grouped_gemm_graph(
    handle: Any,
    token_shape: Tuple[int, ...],
    token_stride: Tuple[int, ...],
    token_cudnn_dtype: Any,
    token_descale_shape: Tuple[int, ...],
    token_descale_stride: Tuple[int, ...],
    token_descale_cudnn_dtype: Any,
    weight_shape: Tuple[int, ...],
    weight_stride: Tuple[int, ...],
    weight_cudnn_dtype: Any,
    weight_descale_shape: Tuple[int, ...],
    weight_descale_stride: Tuple[int, ...],
    weight_descale_cudnn_dtype: Any,
    fto_shape: Tuple[int, ...],
    fto_stride: Tuple[int, ...],
    alpha_cudnn_dtype: Any,
    output_cudnn_dtype: Any,
    block_size: int,
    policy: Any = None,
    excluded_engines: Tuple[str, ...] = (),
) -> Tuple[Any, int, Tuple[int, ...]]:
    if policy is None:
        policy = cudnn.build_plan_policy.HEURISTICS_CHOICE

    graph = cudnn.pygraph(
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=handle,
    )

    token = graph.tensor(
        name="token",
        dim=list(token_shape),
        stride=list(token_stride),
        data_type=token_cudnn_dtype,
        uid=_CUDNN_UIDs.TOKEN.value,
    )
    token_descale = graph.tensor(
        name="token_descale",
        dim=list(token_descale_shape),
        stride=list(token_descale_stride),
        data_type=token_descale_cudnn_dtype,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
        uid=_CUDNN_UIDs.TOKEN_SCALE_FACTOR.value,
    )
    token_dequant = graph.block_scale_dequantize(
        token,
        token_descale,
        block_size=[1, block_size],
        name="token_dequant",
    )

    weight = graph.tensor(
        name="weight",
        dim=list(weight_shape),
        stride=list(weight_stride),
        data_type=weight_cudnn_dtype,
        uid=_CUDNN_UIDs.WEIGHT.value,
    )
    weight_descale = graph.tensor(
        name="weight_descale",
        dim=list(weight_descale_shape),
        stride=list(weight_descale_stride),
        data_type=weight_descale_cudnn_dtype,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
        uid=_CUDNN_UIDs.WEIGHT_SCALE_FACTOR.value,
    )
    weight_dequant = graph.block_scale_dequantize(
        weight,
        weight_descale,
        block_size=[block_size, 1],
        name="weight_dequant",
    )

    fto = graph.tensor(
        name="first_token_offset",
        dim=list(fto_shape),
        stride=list(fto_stride),
        data_type=cudnn.data_type.INT32,
        uid=_CUDNN_UIDs.FIRST_TOKEN_OFFSET.value,
    )

    accum = graph.moe_grouped_matmul(
        name="cudnn_moe_grouped_gemm",
        token=token_dequant,
        weight=weight_dequant,
        first_token_offset=fto,
        mode=cudnn.moe_grouped_matmul_mode.NONE,
        compute_data_type=cudnn.data_type.FLOAT,
    )

    if alpha_cudnn_dtype is not None:
        alpha = graph.tensor(
            name="alpha",
            dim=(1, 1, 1),
            stride=(1, 1, 1),
            data_type=alpha_cudnn_dtype,
            uid=_CUDNN_UIDs.ALPHA.value,
        )
        output = graph.mul(
            name="scale",
            a=accum,
            b=alpha,
            compute_data_type=cudnn.data_type.FLOAT,
        )
    else:
        output = accum

    output.set_uid(_CUDNN_UIDs.OUTPUT.value).set_output(True).set_data_type(
        output_cudnn_dtype
    )

    _check_cudnn_plan_build_not_capturing("grouped GEMM")
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])

    def plan_names() -> List[str]:
        return [
            graph.get_plan_name_at_index(index)
            for index in range(graph.get_execution_plan_count())
        ]

    if excluded_engines:
        # Fail before check_support and build_plans when every offered plan is excluded.
        offered = plan_names()
        if offered and not _executable_plan_indices(offered, excluded_engines):
            raise RuntimeError(
                f"cuDNN offers only plans of {', '.join(excluded_engines)} for this "
                "grouped GEMM, and the engine exclusion leaves them all out (see "
                f"_BAD_CUDNN_ENGINES); set {_CUDNN_BAD_ENGINES_ENV}=0 to run them anyway"
            )
        # Keeps the engines out of the heuristic choice (tactic -1); the indexed
        # plans are filtered below. See _BAD_CUDNN_ENGINES.
        graph.deselect_engines(list(excluded_engines))
    graph.check_support()
    graph.build_plans(policy)

    # deselect_engines does not remove entries from the frontend's plan list, and
    # executing an excluded index raises. Expose contiguous tactic indices over
    # only the executable plans.
    names = plan_names()
    plan_indices = _executable_plan_indices(names, excluded_engines)
    if len(plan_indices) < len(names):
        _log_bad_engine_exclusion_once(excluded_engines, len(names) - len(plan_indices))
    return graph, graph.get_workspace_size(), plan_indices


def _cudnn_moe_block_scale_grouped_gemm_plan_count(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    m_indptr: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    block_size: int = 32,
) -> int:
    """Return how many execution plans cuDNN offers for this block-scaled grouped GEMM.

    The count is taken from the ``build_plan_policy.ALL`` graph that
    :func:`_run_cudnn_moe_block_scale_grouped_gemm_mxfp8` (``block_size=32``,
    E4M3/E5M2 ``a``) or :func:`_run_cudnn_moe_block_scale_grouped_gemm_fp4`
    (packed FP4 ``a``) executes for ``tactic >= 0``, so the valid tactic
    indices for these operand shapes, strides and dtypes are exactly
    ``range(count)``. Plans of the engines excluded for this setup (see
    ``_bad_engines_for``) are not counted. Like the plain query, it compiles every
    plan once and is refused while a CUDA graph is being captured.
    """
    # SM8x: cuDNN has no block-scaled grouped GEMM, the plan-less SM8x dense GEMMs run
    if get_compute_capability(a.device)[0] == 8:
        return 0
    token_3d = a.unsqueeze(0)
    weight_3d = b.transpose(1, 2)
    a_descale = a_descale.contiguous()
    token_descale_3d = a_descale.unsqueeze(0)
    weight_descale_3d = b_descale.transpose(1, 2)
    fto = _cudnn_moe_first_token_offset(m_indptr, a.shape[0])
    token_is_fp4 = _token_is_fp4(a.dtype)
    if token_is_fp4:
        token_shape, token_stride = _get_real_fp4_shape_from_packed_uint8(
            token_3d, packed_dim=-1
        )
        weight_shape, weight_stride = _get_real_fp4_shape_from_packed_uint8(
            weight_3d, packed_dim=-2
        )
        token_cudnn_dtype = weight_cudnn_dtype = cudnn.data_type.FP4_E2M1
    else:
        token_shape, token_stride = token_3d.shape, token_3d.stride()
        weight_shape, weight_stride = weight_3d.shape, weight_3d.stride()
        token_cudnn_dtype = _to_cudnn_dtype(a.dtype)
        weight_cudnn_dtype = _to_cudnn_dtype(b.dtype)

    def descale_dtype(descale: torch.Tensor):
        if descale.dtype == torch.uint8:
            return cudnn.data_type.FP8_E8M0
        return _to_cudnn_dtype(descale.dtype)

    _, _, plan_indices = _build_cudnn_moe_block_scale_grouped_gemm_graph(
        _get_handle(a.device),
        token_shape,
        token_stride,
        token_cudnn_dtype,
        token_descale_3d.shape,
        token_descale_3d.stride(),
        descale_dtype(a_descale),
        weight_shape,
        weight_stride,
        weight_cudnn_dtype,
        weight_descale_3d.shape,
        weight_descale_3d.stride(),
        descale_dtype(b_descale),
        fto.shape,
        fto.stride(),
        _to_cudnn_dtype(alpha.dtype) if alpha is not None else None,
        _to_cudnn_dtype(out_dtype),
        block_size=block_size,
        policy=cudnn.build_plan_policy.ALL,
        excluded_engines=_block_scale_excluded_engines(a.device, token_is_fp4),
    )
    return len(plan_indices)


def _run_cudnn_moe_block_scale_grouped_gemm_mxfp8(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    m_indptr: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    tactic: int = -1,
):
    """Build/cache graph → allocate output → execute.

    Args:
        tactic: Execution plan index. -1 (default) uses the heuristic-best
            plan.  Non-negative values select a specific plan built with
            ``build_plan_policy.ALL``.
    """
    if get_compute_capability(a.device)[0] == 8 and alpha is None:
        if tactic != -1:
            return None  # beyond the plan count, which is 0
        from ...gemm.fp8_gemm_sm8x import sm8x_grouped_mm_mxfp8

        return sm8x_grouped_mm_mxfp8(
            a, b, a_descale, b_descale, m_indptr, out_dtype, out
        )
    token_cudnn_dtype = _to_cudnn_dtype(a.dtype)
    weight_cudnn_dtype = _to_cudnn_dtype(b.dtype)
    alpha_cudnn_dtype = _to_cudnn_dtype(alpha.dtype) if alpha is not None else None
    out_cudnn_dtype = _to_cudnn_dtype(out_dtype)

    cum_m = a.shape[0]
    _, n, _ = b.shape

    token_3d = a.unsqueeze(0)
    a_descale = a_descale.contiguous()
    token_descale_3d = a_descale.unsqueeze(0)
    # The graph declares the logical token-scale shape, but cuDNN's kernel reads the
    # per-group padded layout. Bind the re-laid-out scales under the declared shape.
    token_descale_runtime = _bind_as_declared(
        _segment_token_descale_per_group(
            a_descale,
            m_indptr,
            cum_m,
            a.shape[1] // 32,  # MXFP8: one UE8M0 scale per 32
        ),
        a_descale,
    ).unsqueeze(0)
    weight_3d = b.transpose(1, 2)
    weight_descale_3d = b_descale.transpose(1, 2)
    fto = _cudnn_moe_first_token_offset(m_indptr, cum_m)
    alpha_3d = alpha.unsqueeze(0).unsqueeze(0) if alpha is not None else None

    handle = _get_handle(a.device)

    policy = (
        cudnn.build_plan_policy.HEURISTICS_CHOICE
        if tactic == -1
        else cudnn.build_plan_policy.ALL
    )

    graph, ws, plan_indices = _build_cudnn_moe_block_scale_grouped_gemm_graph(
        handle,
        token_3d.shape,
        token_3d.stride(),
        token_cudnn_dtype,
        token_descale_3d.shape,
        token_descale_3d.stride(),
        cudnn.data_type.FP8_E8M0,
        weight_3d.shape,
        weight_3d.stride(),
        weight_cudnn_dtype,
        weight_descale_3d.shape,
        weight_descale_3d.stride(),
        cudnn.data_type.FP8_E8M0,
        fto.shape,
        fto.stride(),
        alpha_cudnn_dtype,
        out_cudnn_dtype,
        block_size=32,
        policy=policy,
        excluded_engines=_block_scale_excluded_engines(a.device, token_is_fp4=False),
    )

    if out is None:
        out = torch.empty(cum_m, n, dtype=out_dtype, device=a.device)
    out_3d = out.view(1, cum_m, n)

    variant_pack = {
        _CUDNN_UIDs.TOKEN.value: token_3d,
        _CUDNN_UIDs.TOKEN_SCALE_FACTOR.value: token_descale_runtime,
        _CUDNN_UIDs.WEIGHT.value: weight_3d,
        _CUDNN_UIDs.WEIGHT_SCALE_FACTOR.value: weight_descale_3d,
        _CUDNN_UIDs.FIRST_TOKEN_OFFSET.value: fto,
        _CUDNN_UIDs.OUTPUT.value: out_3d,
    }
    if alpha is not None:
        variant_pack[_CUDNN_UIDs.ALPHA.value] = alpha_3d

    workspace = _gemm_workspace_at_least(
        _get_stream_cache_buf(
            "grouped_mm_mxfp8_workspace", DEFAULT_WORKSPACE_SIZE, a.device
        ),
        ws,
    )
    _retain_cudnn_graph_if_capturing(graph)
    if tactic == -1:
        graph.execute(variant_pack, workspace, handle=handle)
    else:
        if not 0 <= tactic < len(plan_indices):
            return None
        graph.execute_plan_at_index(
            variant_pack, workspace, plan_indices[tactic], handle=handle
        )
    return out


def _run_cudnn_moe_block_scale_grouped_gemm_fp4(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    m_indptr: torch.Tensor,
    alpha: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    block_size: int = 16,
    tactic: int = -1,
):
    """Build/cache graph → allocate output → execute.

    Args:
        tactic: Execution plan index. -1 (default) uses the heuristic-best
            plan.  Non-negative values select a specific plan built with
            ``build_plan_policy.ALL``.
    """
    if get_compute_capability(a.device)[0] == 8:
        if tactic != -1:
            return None  # beyond the plan count, which is 0
        from ...gemm.fp8_gemm_sm8x import sm8x_grouped_mm_fp4

        return sm8x_grouped_mm_fp4(
            a, b, a_descale, b_descale, m_indptr, alpha, out_dtype, out, block_size
        )
    a_descale_cudnn_type = (
        cudnn.data_type.FP8_E8M0
        if a_descale.dtype == torch.uint8
        else _to_cudnn_dtype(a_descale.dtype)
    )
    b_descale_cudnn_type = (
        cudnn.data_type.FP8_E8M0
        if b_descale.dtype == torch.uint8
        else _to_cudnn_dtype(b_descale.dtype)
    )
    alpha_cudnn_dtype = _to_cudnn_dtype(alpha.dtype) if alpha is not None else None
    out_cudnn_dtype = _to_cudnn_dtype(out_dtype)

    cum_m = a.shape[0]
    _, n, _ = b.shape

    token_3d = a.unsqueeze(0)
    a_descale = a_descale.contiguous()
    token_descale_3d = a_descale.unsqueeze(0)
    # The graph declares the logical token-scale shape, but cuDNN's kernel reads the
    # per-group padded layout. Bind the re-laid-out scales under the declared shape.
    token_descale_runtime = _bind_as_declared(
        _segment_token_descale_per_group(
            a_descale,
            m_indptr,
            cum_m,
            a.shape[1] * 2 // block_size,  # packed FP4: two per byte
        ),
        a_descale,
    ).unsqueeze(0)
    weight_3d = b.transpose(1, 2)
    weight_descale_3d = b_descale.transpose(1, 2)
    fto = _cudnn_moe_first_token_offset(m_indptr, cum_m)
    alpha_3d = alpha.unsqueeze(0).unsqueeze(0) if alpha is not None else None

    token_logical_shape, token_logical_stride = _get_real_fp4_shape_from_packed_uint8(
        token_3d, packed_dim=-1
    )
    weight_logical_shape, weight_logical_stride = _get_real_fp4_shape_from_packed_uint8(
        weight_3d, packed_dim=-2
    )

    handle = _get_handle(a.device)

    policy = (
        cudnn.build_plan_policy.HEURISTICS_CHOICE
        if tactic == -1
        else cudnn.build_plan_policy.ALL
    )

    graph, ws, plan_indices = _build_cudnn_moe_block_scale_grouped_gemm_graph(
        handle,
        token_logical_shape,
        token_logical_stride,
        cudnn.data_type.FP4_E2M1,
        token_descale_3d.shape,
        token_descale_3d.stride(),
        a_descale_cudnn_type,
        weight_logical_shape,
        weight_logical_stride,
        cudnn.data_type.FP4_E2M1,
        weight_descale_3d.shape,
        weight_descale_3d.stride(),
        b_descale_cudnn_type,
        fto.shape,
        fto.stride(),
        alpha_cudnn_dtype,
        out_cudnn_dtype,
        block_size=block_size,
        policy=policy,
        excluded_engines=_block_scale_excluded_engines(a.device, token_is_fp4=True),
    )

    if out is None:
        out = torch.empty(cum_m, n, dtype=out_dtype, device=a.device)
    out_3d = out.view(1, cum_m, n)

    variant_pack = {
        _CUDNN_UIDs.TOKEN.value: token_3d,
        _CUDNN_UIDs.TOKEN_SCALE_FACTOR.value: token_descale_runtime,
        _CUDNN_UIDs.WEIGHT.value: weight_3d,
        _CUDNN_UIDs.WEIGHT_SCALE_FACTOR.value: weight_descale_3d,
        _CUDNN_UIDs.FIRST_TOKEN_OFFSET.value: fto,
        _CUDNN_UIDs.OUTPUT.value: out_3d,
    }
    if alpha is not None:
        variant_pack[_CUDNN_UIDs.ALPHA.value] = alpha_3d

    workspace = _gemm_workspace_at_least(
        _get_stream_cache_buf(
            "grouped_mm_fp4_workspace", DEFAULT_WORKSPACE_SIZE, a.device
        ),
        ws,
    )
    _retain_cudnn_graph_if_capturing(graph)
    if tactic == -1:
        graph.execute(variant_pack, workspace, handle=handle)
    else:
        if not 0 <= tactic < len(plan_indices):
            return None
        graph.execute_plan_at_index(
            variant_pack, workspace, plan_indices[tactic], handle=handle
        )
    return out
