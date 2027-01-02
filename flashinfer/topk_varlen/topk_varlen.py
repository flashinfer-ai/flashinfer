"""
Copyright (c) 2025 by FlashInfer team.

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

"""Top-K decode: GVR (Blackwell), CuTe DSL radix, and masked-radix backends.

Public API
----------
:func:`top_k_varlen` — top-k column indices per row of ``logits``: in decode
mode row ``i`` is one request's newest token scored against its ``seq_lens[i]``
cached keys; in windowed (prefill) mode (``row_starts``) each row is one prompt
token of a packed chunk scored over its request's key window.

Backend choices
---------------
``"radix"``          — CuTe DSL single-pass multi-CTA radix top-K; native
                       varlen (no logit masking). SM100, SM103, SM107, SM110,
                       SM120 and SM121 with nvidia-cutlass-dsl. ``pre_idx``
                       accepted and ignored. Decode mode only.
``"gvr"``            — GVR (Guess-Verify-Refine) load-balance kernel. SM100,
                       SM103 or SM107 with nvidia-cutlass-dsl; requires a
                       ``pre_idx`` hint from the previous decode step. Decode
                       mode only.
``"gvr_2"``          — self-sampling GVR V2 (sample-calibrated threshold
                       ladders; TRT-LLM PR #17821 port). SM100, SM103 or
                       SM107 with nvidia-cutlass-dsl; fp32 logits; ``pre_idx``
                       optional (hint-free engines sample the identity
                       positions when it is absent — exact either way, the
                       hint only steers sampling). The only backend of
                       windowed (prefill) mode (``row_starts``).
``"radix_cutlass"``  — masked-radix fallback; masks logits to ``seq_lens`` then
                       calls the FlashInfer CUTLASS radix top-K. Every GPU
                       FlashInfer supports (SM75 and up).
                       Decode mode only.
``"radix_filter"``   — filtered-radix (coarse histogram → filter → on-chip
                       refine); hint-free like ``"radix"``. SM100, SM103 or
                       SM107 with nvidia-cutlass-dsl >= 4.8.
                       ``pre_idx`` accepted and ignored. Decode mode only.
``"auto"``           — runs the highest-ranked backend among those whose
                       admission checks pass; the ranking is a static table on
                       dtype, ``top_k``, logits shape, request count and hint
                       presence. See "Backend selection" in ``top_k_varlen``
                       for exactness and CUDA graph warm-up requirements.
"""

import functools
import math
import sys
import warnings
from typing import Literal, Optional, Tuple

import torch

from ..api_logging import flashinfer_api
from ..trace.templates.topk import top_k_varlen_trace
from ..topk import _get_row_states_buffer, get_topk_module

from ..cute_dsl.availability import is_cute_dsl_available

_CUTE_DSL_AVAILABLE = is_cute_dsl_available()

from ..utils import (
    BackendSupportedError,
    backend_requirement,
    get_device_sm_count,
    get_shared_bytes_per_block_optin,
    supported_compute_capability,
)

# ---------------------------------------------------------------------------
# Supported compute-capability sets (major * 10 + minor)
# ---------------------------------------------------------------------------

# All SM tiers FlashInfer ships kernels for.
_ALL_CCS = [75, 80, 86, 89, 90, 100, 103, 107, 110, 120, 121]

# CuTe DSL radix backend: all Blackwell-plus tiers.
#
# Rubin (SM107) runs the Blackwell CuTe-DSL kernels as-is: they use only
# family-portable ops (block/warp scans, ``cute.arch.barrier``,
# ``shuffle_sync_up``, ``warp_redux_sync``, griddepcontrol) with no
# arch-specific ``tcgen05``/block-scaled MMA, so the DSL compiles them for
# ``sm_107a`` natively. ``_cute_dsl_supports_arch`` below keeps a DSL that
# predates the device from being selected.
_BLACKWELL_PLUS_CCS = [100, 103, 107, 110, 120, 121]

# GVR is B200-class only (SM100/103/107). The non-LB (cluster_size=1) GVR
# CuTe-DSL kernel fails to build on sm_120a: libNVVM rejects the generated
# device IR (verified on an RTX 5080), so consumer Blackwell (SM120/121) can't
# use GVR even without load balancing. The LB path additionally needs
# cluster_size=4 programmatic multicast, which SM120/121's 1×1×1 cluster shape
# lacks. Rubin keeps both (datacentre cluster shape, same PTX surface). radix
# serves SM110+.
_GVR_CCS = [100, 103, 107]

# top_k values the gvr_2 backend admits (see ``_gvr2_top_k_varlen_check``).
_GVR2_TOP_KS = (512, 1024, 2048, 4096, 8192, 16384)

# DKG filtered-radix backend (vendored CuTe-DSL kernel, see
# kernels/filtered_topk_util.py). Upstream's own arch table
# ``_LARGE_OCCUPANCY_MIN_BLOCKS_PER_MP`` covers sm_100/103/107/109. 109 is left
# out here because the shipped CuTe DSL has no ``sm_109`` entry in
# ``SMEM_CAPACITY_MAP``, so sizing raises before the kernel ever compiles.
_RADIX_FILTER_CCS = [100, 103, 107]

# ---------------------------------------------------------------------------
# Backend requirement checkers
# ---------------------------------------------------------------------------


@functools.cache
def _cute_dsl_supports_arch(major: int, minor: int) -> bool:
    """Whether the installed CuTe DSL can target this compute capability.

    The compute-capability lists above say which tiers FlashInfer *has* kernels
    for; this says whether the *installed* DSL can emit code for the device. The
    two differ on new silicon: a DSL release predating Rubin resolves ``sm_107a``
    to a ``KeyError`` deep inside ``cute.compile``. Consulting this here makes
    ``backend="auto"`` fall back to ``radix_cutlass`` instead of crashing, and
    an explicit ``backend=`` request fail at dispatch with a clear error.

    Note the introspection helper ``top_k_varlen.is_backend_supported`` does
    NOT consult this (or any) runtime probe: it answers the *static* question
    -- is the backend registered and does FlashInfer ship a kernel for this
    compute capability -- from the registration dict and the CC lists alone.
    Environment gates (installed-DSL arch support, the ``cutlass.memory``
    requirement of ``radix_filter``) apply only at call time, through the
    per-backend checkers. A True from ``is_backend_supported`` therefore does
    not guarantee a call will be accepted in this environment. Mirrors
    ``flashinfer.norm._cute_dsl_supports_arch``.
    """
    try:
        from ..cute_dsl.utils import is_cute_dsl_arch_supported

        return is_cute_dsl_arch_supported(major, minor)
    except Exception:
        # Never let the capability probe itself break top-k dispatch.
        return True


def _cute_dsl_ready(device: torch.device) -> bool:
    """``True`` when the CuTe-DSL backends are usable on ``device``."""
    if not _CUTE_DSL_AVAILABLE:
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return _cute_dsl_supports_arch(major, minor)


def _decode_defaults(
    next_n: Optional[int], compress_ratio: Optional[int]
) -> Tuple[int, int]:
    """Resolve the ``None`` sentinels of the two decode-mode arguments to ``1``.

    Both default to ``None`` so that the API body can tell an explicit value
    (refused in windowed (prefill) mode, where neither has a meaning) from an
    omitted one. The checkers and the heuristic see the caller's raw
    arguments, so they resolve the sentinels the same way before using them.
    """
    return (
        1 if next_n is None else next_n,
        1 if compress_ratio is None else compress_ratio,
    )


@supported_compute_capability(_ALL_CCS)
def _radix_cutlass_top_k_varlen_check(
    logits,
    seq_lens,
    top_k,
    *,
    row_starts=None,
    max_window_len=None,
    absolute_indices=False,
    page_table=None,
    page_size=None,
    compress_ratio=None,
    next_n=None,
    pre_idx=None,
    return_values=False,
    out_indices=None,
    out_values=None,
    backend="auto",
    load_balance=True,
    workspace=None,
):  # extra kwargs mirror the public signature; unused by the check
    """Radix masked-fallback: runs on all supported SM tiers, on contiguous
    logits (the CUDA launcher checks contiguity; gating here lets ``auto``
    pick a backend that handles strided views instead)."""
    if row_starts is not None or page_table is not None:
        return False  # windowed (prefill) and paged modes are served by gvr_2 only
    return logits.is_contiguous()


def _hint_problem(pre_idx, logits, seq_lens, top_k) -> Optional[str]:
    """Describe what is wrong with a caller-provided ``pre_idx``, or None.

    The hint contract shared by the ``gvr`` and ``gvr_2`` kernels (both
    compile it as a compact, 16-byte-aligned ``int32[batch, top_k]`` fake
    tensor on the logits device): a hint that breaks it is treated as absent
    by the checkers (so ``auto`` routes hint-free) and is dropped with a
    RuntimeWarning by the API body. Any of these would otherwise surface as a
    kernel-side RuntimeError or a DSL conversion error from the default path.
    """
    if not isinstance(pre_idx, torch.Tensor):
        return f"not a tensor ({type(pre_idx).__name__})"
    if logits.dim() != 2 or seq_lens.dim() != 1:
        # the API body rejects these with a ValueError; the checkers (which
        # run first) must not trip over them here
        return "logits/seq_lens malformed (validated by the API body)"
    if pre_idx.dim() != 2:
        return f"expected a 2-D tensor, got {pre_idx.dim()}-D"
    if pre_idx.dtype != torch.int32:
        return f"expected int32, got {pre_idx.dtype}"
    if not pre_idx.is_cuda or pre_idx.device != logits.device:
        return f"expected a CUDA tensor on {logits.device}, got {pre_idx.device}"
    expected = (seq_lens.shape[0], top_k)
    if tuple(pre_idx.shape) != expected:
        # run_varlen derives k from pre_idx.shape[1]; a mismatched width would
        # silently select pre_idx.shape[1] elements instead of top_k.
        return f"expected shape {expected} (one row per request), got {tuple(pre_idx.shape)}"
    if not pre_idx.is_contiguous():
        return "not contiguous"
    if pre_idx.data_ptr() & 15:
        return "base pointer not 16-byte aligned (shifted view)"
    return None


@supported_compute_capability(_GVR_CCS)
def _gvr_top_k_varlen_check(
    logits,
    seq_lens,
    top_k,
    *,
    row_starts=None,
    max_window_len=None,
    absolute_indices=False,
    page_table=None,
    page_size=None,
    compress_ratio=None,
    next_n=None,
    pre_idx=None,
    return_values=False,
    out_indices=None,
    out_values=None,
    backend="auto",
    load_balance=True,
    workspace=None,
):
    """Return True only when GVR can run on this exact configuration.

    Used by backend="auto" routing: returning False here causes the heuristic to
    fall back to radix or radix_cutlass rather than reaching GVR and crashing.
    """
    if row_starts is not None or page_table is not None:
        return False  # windowed (prefill) and paged modes are served by gvr_2 only
    if not (
        _cute_dsl_ready(logits.device)
        and pre_idx is not None
        and _hint_problem(pre_idx, logits, seq_lens, top_k) is None
    ):
        return False
    # GvrParams only has entries for top_k in {512, 1024, 2048}; other values
    # raise inside the kernel's __init__ during compilation.
    if top_k not in (512, 1024, 2048):
        return False
    # GvrTopKLBPrepareKernel asserts compress_ratio in (1, 4).
    _, compress_ratio = _decode_defaults(next_n, compress_ratio)
    if compress_ratio not in (1, 4):
        return False
    # GVR uses 128-bit vectorized loads — each row must be 16-byte aligned.
    N = logits.shape[1]
    elem_align = 16 // logits.element_size()
    if N % elem_align != 0:
        return False
    # LB prepare kernel caps batch_size at 1024 (max_batch_size must be a power
    # of 2 in [64, 1024]); the single-CTA path (load_balance=False) has no cap.
    if load_balance and seq_lens.shape[0] > 1024:
        return False
    return True


@supported_compute_capability(_GVR_CCS)
def _gvr2_top_k_varlen_check(
    logits,
    seq_lens,
    top_k,
    *,
    row_starts=None,
    max_window_len=None,
    absolute_indices=False,
    page_table=None,
    page_size=None,
    compress_ratio=None,
    next_n=None,
    pre_idx=None,
    return_values=False,
    out_indices=None,
    out_values=None,
    backend="auto",
    load_balance=True,
    workspace=None,
):
    """Return True only when the self-sampling GVR V2 port can run this config.

    Mirrors the TRT-LLM ``run_varlen`` hard contract so backend="auto" (and an
    explicit backend="gvr_2") never reaches a kernel-side RuntimeError.

    ``pre_idx`` is NOT a requirement: the kernels use the hint only as a
    sampling anchor, so the host runs the hint-free compiled engines (identity
    sample, TRT-LLM #18410) when it is absent — or malformed, in which case the
    API body discards it with a RuntimeWarning first.
    """
    # windowed (prefill) mode takes no pre_idx / next_n / compress_ratio: the
    # API body refuses them with a ValueError before any launch, and admitting
    # the call here is what lets ``auto`` report that error (not "no backend")
    _, compress_ratio = _decode_defaults(next_n, compress_ratio)
    if not _cute_dsl_ready(logits.device):
        return False
    # fp32 only: the upstream self-sampling kernels declare bf16/fp16 a
    # follow-up (run_varlen raises on any other dtype).
    if logits.dtype != torch.float32:
        return False
    # Validated K domain: {512, 1024, 2048} is the upstream dispatch tuning (and
    # the dsa.py gate), served in every mode. {4096, 8192, 16384} is the
    # FlashInfer-local large-K plan of the gvr_2 host (``_largek_plan``:
    # streaming engines only, exact for any k), validated in decode mode,
    # hinted or not and with paged output; the windowed (prefill) engines keep
    # the upstream domain.
    if top_k not in _GVR2_TOP_KS:
        return False
    if top_k > 2048 and row_starts is not None:
        return False
    if row_starts is None and compress_ratio not in (1, 4):
        return False  # a decode-mode value; in windowed mode the body refuses any value
    # float4 row loads: row stride must be a multiple of 4 and the base
    # 16-byte aligned (fresh torch allocations always are; sliced views may
    # not be). Wider-than-N row strides are accepted (paged arenas); rows that
    # overlap (stride(0) < shape[1], e.g. an expand view) are not a layout the
    # kernel can address — it derives the row pitch from stride(0).
    if logits.dim() != 2 or logits.stride(1) != 1:
        return False
    if logits.shape[0] > 1 and logits.stride(0) < logits.shape[1]:
        return False
    npad = logits.stride(0) if logits.shape[0] > 1 else logits.shape[1]
    if npad % 4 != 0:
        return False
    if logits.is_cuda and (logits.data_ptr() & 15):
        return False
    return True


def _top_k_varlen_heuristic(
    suitable_backends,
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    top_k: int,
    *,
    row_starts=None,
    max_window_len=None,
    absolute_indices=False,
    page_table=None,
    page_size: Optional[int] = None,
    compress_ratio: Optional[int] = None,
    next_n: Optional[int] = None,
    pre_idx=None,
    return_values: bool = False,
    out_indices=None,
    out_values=None,
    backend: str = "auto",
    load_balance: bool = True,
    workspace=None,
):
    """Shape/dtype-aware ranking so auto tracks the measured per-config winner.

    Grounded in a 500+-cell B200 sweep (uniform/mixed/short lengths,
    K in {512, 1024, 2048}, B in [1, 256], N in [1K, 128K], fp32/bf16/fp16,
    cr in {1, 4}, next_n in {1, 2}; see PR #4811). Decision rules, using only
    capture-stable host facts (dtype, logits shape, request count B):

    1. fp32: gvr_2 first, hinted or not — hinted it won 211/213 measured
       cells (geomean 2.1-3.8x over every other backend) and ~1.00x vs its
       TRT-LLM origin; HINT-FREE (identity-sample engines, TRT-LLM #18410;
       measured on the earlier arange-anchor form) it stays within ~10% of the
       hinted time on most cells and beats the best hint-free radix backend
       by 1.5-5x on every measured cell (B100, K in {512, 1024, 2048}, N in
       [4K, 512K], B in [1, 256], cr 1 and 4, uniform and mixed lengths)
       except one: K >= 2048 with N <= 4096 at B == 1, where radix_filter is
       ~1.3x faster (3.0 vs 3.9 us) — that cell is carved out, as is the
       static all-rows-short case N <= K (identity answer; radix_filter
       0.85 vs gvr_2 1.1 us), hinted or not.
    2. gvr vs radix (when a hint is given but gvr_2 is unsuitable, and for
       every bf16/fp16 hinted call): gvr only pays off when the batch is
       large AND rows are long — B*N >= 2^22 (fp32) / 2^23 (bf16/fp16).
       Below that radix wins by up to 2.8x; above it gvr wins by 1.03-1.76x.
    3. radix vs radix_cutlass: the masked-CUTLASS fallback only wins the
       fp32 big corner (N >= 65536 AND B*N >= 2^23, by up to 2.8x); radix
       wins everywhere else, and always wins for bf16/fp16 (1.2-3.2x).

    Refined by the auto-vs-oracle study (B100/B200 and Rubin; N 8K..1M,
    K in {1024, 2048}, fp32/bf16, hinted and hint-free, uniform/mixed/short
    lengths, CUDA-graph timing; PR #4811, section 7), which measured auto's
    efficiency = best-of-all / auto per cell:

    4. radix_filter is admitted ahead of radix/radix_cutlass where it was the
       fastest hint-free backend on SM100 (hint-free fp32 efficiency
       0.83 -> ~0.98, bf16 0.86 -> ~0.97):
         fp32: N >= 32K, except the single-row case at N >= 512K (radix
               wins there); and every N once B >= 256;
         half: 32K <= N <= 128K for B <= 16; N >= 128K for B >= 64;
               N <= 8K for B >= 256.
       One rule for every arch: radix_filter's margins are larger on SM107,
       so the SM100 crossover is conservative there.
    5. gvr (V1) for half precision only when B >= 256 and 32K <= N <= 512K
       (it beats radix/radix_filter there by 1.1-1.4x); the previous
       B*N >= 2^23 rule picked it at B <= 64 for N >= 512K, where it loses
       1.5-7x to radix. The fp32 gvr rule (B*N >= 2^22) is unchanged and
       only matters when gvr_2 is unsuitable; radix_filter ranks ahead of
       gvr there (1.2-3x faster in fp32).

    Known static blind spot: batches whose rows are mostly FAR shorter than
    N (detectable only by reading seq_lens contents — a D2H sync auto must
    not pay) favor radix over gvr_2 at large N; callers in that regime
    should pass backend="radix" explicitly.

    The full signature is spelled out (not **kwargs); the decorator calls this
    function with the call's arguments bound to it, with or without
    skip_check=True.  Mirrors the pattern used by _heuristic_func_mm_fp4.
    Tolerates logits/seq_lens=None (hardware-independent unit tests) by
    falling back to a static order.
    """
    if logits is None or seq_lens is None or logits.dim() != 2 or seq_lens.dim() != 1:
        # None / malformed tensors: static fallback order (no shape to justify
        # radix_filter, so it stays out). Malformed shapes must fall through
        # so the API's own validation asserts fire (the heuristic must never
        # be the thing that rejects bad input).
        order = ["gvr_2", "gvr", "radix", "radix_cutlass"]
        return [b for b in order if b in suitable_backends]

    fp32 = logits.dtype == torch.float32
    n_cols = logits.shape[1]
    batch = seq_lens.shape[0]
    elems = batch * n_cols
    if fp32:
        rf_first = batch >= 256 or (n_cols >= 32768 and (batch > 1 or n_cols <= 131072))
        gvr_first = elems >= (1 << 22)
    else:
        rf_first = (
            (batch <= 16 and 32768 <= n_cols <= 131072)
            or (batch >= 64 and n_cols >= 131072)
            or (batch >= 256 and n_cols <= 8192)
        )
        gvr_first = batch >= 256 and 32768 <= n_cols <= 524288
    cutlass_first = fp32 and n_cols >= 65536 and elems >= (1 << 23)
    # the one measured cell where hint-free radix_filter beats gvr_2 (rule 1);
    # hinted gvr_2 is still ahead there, so that carve-out is hint-free only.
    # N <= top_k is static "every row is the identity answer": radix_filter
    # emits it without reading logits, ~0.25 us under gvr_2's short-path
    # launch (0.85 vs 1.1 us on B100 and B200, hinted or not; re-measured
    # with the hint-free compiled engines, 2026-09).
    hinted = (
        pre_idx is not None and _hint_problem(pre_idx, logits, seq_lens, top_k) is None
    )
    all_short = n_cols <= top_k
    gvr2_tiny_loss = all_short or (
        (not hinted) and top_k >= 2048 and n_cols <= 4096 and batch == 1
    )
    # On B200, radix_filter wins at N=4*K for K=8192 and can still win
    # at N=5*K for large batches. Count all next_n logits rows per request.
    # K=16384 leaves no staging headroom above K.
    gvr2_large_k_loss = top_k > 8192
    if top_k in (4096, 8192):
        min_cols = (4 if top_k == 4096 else 5) * top_k
        if logits.shape[0] >= 1024:
            min_cols = 8 * top_k
        gvr2_large_k_loss = n_cols < min_cols

    order = [] if (gvr2_tiny_loss or gvr2_large_k_loss) else ["gvr_2"]
    if fp32:
        # radix_filter beats gvr in every measured fp32 cell (1.2-3x)
        if rf_first:
            order.append("radix_filter")
        if gvr_first:
            order.append("gvr")
    else:
        # in its half-precision window gvr edges radix_filter (B=256, 32K-512K)
        if gvr_first:
            order.append("gvr")
        if rf_first:
            order.append("radix_filter")
    if cutlass_first:
        order += ["radix_cutlass", "radix"]
    else:
        order += ["radix", "radix_cutlass"]
    if "gvr" not in order:
        # small-problem fallback rank: radix > gvr > radix_cutlass
        order.insert(order.index("radix") + 1, "gvr")
    if gvr2_tiny_loss:
        # radix_filter (the cell's winner) first, gvr_2 right behind it
        order = ["radix_filter", "gvr_2"] + [
            b for b in order if b not in ("radix_filter", "gvr_2")
        ]
    elif gvr2_large_k_loss:
        order.append("gvr_2")
    return [b for b in order if b in suitable_backends]


# ---------------------------------------------------------------------------
# Internal: compiled-kernel cache
# ---------------------------------------------------------------------------

if _CUTE_DSL_AVAILABLE:
    import cutlass
    import cutlass.cute as cute
    from .kernels.config import GvrTopKConfig, GvrTopKLBConfig
    from ..cute_dsl.utils import torch_to_cutlass_dtype
    from .kernels import (
        GvrTopKKernel,
        GvrTopKLBKernel,
        GvrTopKLBPrepareKernel,
        SinglePassMultiCTARadixTopKKernel,
    )
    from .kernels.radix_topk import STATE_SIZE as _RADIX_STATE_SIZE


@functools.cache
def _gvr_kernel_source_files() -> Tuple[str, ...]:
    # All source files whose content the compiled GVR kernels depend on, so a
    # change to any of them invalidates the persistent CuTe-DSL cache. The three
    # _compile_gvr* helpers share the "gvr_topk" module directory, so they MUST
    # pass an identical (union) key here — the key is module-level, and a
    # per-function subset would let one helper's build serve another's stale
    # artifact. GvrTopKLBKernel/GvrTopKLBPrepareKernel live in
    # gvr_topk_decode_lb.py, which imports GvrTopKKernel from gvr_topk_decode.py;
    # both decode modules pull warp_scan/block_prefix_sum from block_scan.py.
    from .kernels import gvr_topk_decode, gvr_topk_decode_lb, block_scan

    return (
        __file__,
        gvr_topk_decode.__file__,
        gvr_topk_decode_lb.__file__,
        block_scan.__file__,
    )


@functools.cache
def _radix_kernel_source_files() -> Tuple[str, ...]:
    # radix_topk.py defines SinglePassMultiCTARadixTopKKernel and pulls
    # block_prefix_sum_kernel from block_scan.py; both invalidate the cache.
    from .kernels import radix_topk, block_scan

    return (__file__, radix_topk.__file__, block_scan.__file__)


@functools.cache
def _compile_gvr_lb_prepare(num_threads: int, long_threshold: int, compress_ratio: int):
    # batch_size (the seq_lens length) is DYNAMIC: it is passed as a runtime scalar
    # (cutlass.Int32(batch_size)) and only bounds the classifier's per-thread guard
    # (tidx < batch_size); it is never a const_expr / SMEM size / static unroll, and
    # the grid is fixed (1,1,1). So seq_lens is compiled with a symbolic length and
    # one kernel serves every batch size. num_threads stays static (it sizes the
    # order_row buffer and the block-prefix-sum SMEM); counters is constant (2,).
    from ..jit.cute_dsl_core import build_and_load_cute_dsl_kernel

    prep = GvrTopKLBPrepareKernel(
        long_threshold=long_threshold,
        compress_ratio=compress_ratio,
        num_threads=num_threads,
    )
    sym_batch = cute.sym_int()

    def _compile_fn():
        return cute.compile(
            prep,
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32, (sym_batch,), stride_order=(0,)
            ),
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32, (num_threads,), stride_order=(0,)
            ),
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32, (2,), stride_order=(0,)
            ),
            cutlass.Int32(0),
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    return build_and_load_cute_dsl_kernel(
        "gvr_topk",
        f"lb_prepare_nt{num_threads}_lt{long_threshold}_cr{compress_ratio}",
        _compile_fn,
        extra_key_files=_gvr_kernel_source_files(),
    )


@functools.cache
def _compile_gvr_lb(
    cute_dtype,
    top_k,
    next_n,
    compress_ratio,
    max_batch_size,
    num_threads,
    cluster_size,
    return_output_values,
    # Launch-config knobs chosen by GvrTopKConfig.auto() per shape. Defaults
    # preserve the pre-auto() LB behavior (GvrTopKLBKernel's defaults, which
    # DIFFER from _compile_gvr: 256-bit loads ON, phase3-unroll OFF).
    min_blocks_per_mp=3,
    use_256bit_load=True,
    enable_unroll_4=True,
    enable_phase3_unroll=False,
    enable_warp_parallel_reduce=False,
):
    # num_rows and N are DYNAMIC (symbolic) — see _compile_gvr. The LB kernel's
    # grid is fixed at max_batch_size * next_n * cluster_size (surplus clusters
    # early-exit via counters), so num_rows never touches the launch config, and
    # N is a per-row runtime bound. Only max_batch_size stays static (it sizes the
    # grid and the order_row buffer). The cache keys on those specializations plus
    # the launch-config knobs; shapes stay symbolic within each.
    kernel = GvrTopKLBKernel(
        dtype=cute_dtype,
        top_k=top_k,
        next_n=next_n,
        num_threads=num_threads,
        compress_ratio=compress_ratio,
        return_output_values=return_output_values,
        cluster_size=cluster_size,
        max_batch_size=max_batch_size,
        min_blocks_per_mp=min_blocks_per_mp,
        use_256bit_load=use_256bit_load,
        enable_unroll_4=enable_unroll_4,
        enable_phase3_unroll=enable_phase3_unroll,
        enable_warp_parallel_reduce=enable_warp_parallel_reduce,
    )
    from ..jit.cute_dsl_core import build_and_load_cute_dsl_kernel

    sym_groups = cute.sym_int()  # request count (= num_rows // next_n)
    sym_n = cute.sym_int()  # per-row logits width
    sym_rows = sym_groups * next_n

    dtype_name = str(cute_dtype).split(".")[-1]
    kernel_name = (
        f"lb_{dtype_name}_topk{top_k}_nextn{next_n}_cr{compress_ratio}"
        f"_bs{max_batch_size}_nt{num_threads}_cl{cluster_size}_rv{int(return_output_values)}"
        f"_mbpm{min_blocks_per_mp}_256b{int(use_256bit_load)}_u4{int(enable_unroll_4)}"
        f"_p3u{int(enable_phase3_unroll)}_wpr{int(enable_warp_parallel_reduce)}"
    )

    def _compile_fn():
        return cute.compile(
            kernel,
            cute.runtime.make_fake_compact_tensor(
                cute_dtype, (sym_rows, sym_n), stride_order=(1, 0), assumed_align=16
            ),
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32,
                (sym_groups, top_k),
                stride_order=(1, 0),
                assumed_align=16,
            ),
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32, (sym_groups,), stride_order=(0,)
            ),
            cute.runtime.make_fake_compact_tensor(
                cute_dtype, (sym_rows, top_k), stride_order=(1, 0), assumed_align=16
            )
            if return_output_values
            else None,
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32, (sym_rows, top_k), stride_order=(1, 0), assumed_align=16
            ),
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32, (max_batch_size,), stride_order=(0,)
            ),
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32, (2,), stride_order=(0,)
            ),
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    return build_and_load_cute_dsl_kernel(
        "gvr_topk",
        kernel_name,
        _compile_fn,
        extra_key_files=_gvr_kernel_source_files(),
    )


@functools.cache
def _compile_gvr(
    cute_dtype,
    top_k,
    next_n,
    compress_ratio,
    num_threads,
    return_output_values,
    # Launch-config knobs chosen by GvrTopKConfig.auto() per shape. Each is a
    # compile-time specialization keying the JIT cache; defaults preserve the
    # pre-auto() behavior (GvrTopKKernel's defaults at num_threads=512).
    min_blocks_per_mp=3,
    use_256bit_load=False,
    enable_unroll_4=True,
    enable_phase3_unroll=True,
    enable_warp_parallel_reduce=False,
):
    # num_rows and N (per-row width) are DYNAMIC dimensions: the kernel reads
    # them from the tensor shapes at runtime (num_rows = input.shape[0] drives the
    # grid in __call__; N is derived per-row from seq_lens) and never uses them in
    # a const_expr / SMEM sizing / static unroll. So they are compiled symbolically
    # via cute.sym_int() — one compiled kernel serves every batch size and
    # sequence length, matching the FlashInfer CuTe-DSL convention (cf.
    # rmsnorm_fp4quant._get_compiled_kernel). The cache keys on the true
    # specializations (dtype, top_k, next_n, compress_ratio, return_output_values)
    # plus the launch-config knobs; shapes stay symbolic within each.
    # sym_groups is the request axis; num_rows = sym_groups * next_n.
    kernel = GvrTopKKernel(
        dtype=cute_dtype,
        top_k=top_k,
        next_n=next_n,
        num_threads=num_threads,
        compress_ratio=compress_ratio,
        return_output_values=return_output_values,
        cluster_size=1,
        min_blocks_per_mp=min_blocks_per_mp,
        use_256bit_load=use_256bit_load,
        enable_unroll_4=enable_unroll_4,
        enable_phase3_unroll=enable_phase3_unroll,
        enable_warp_parallel_reduce=enable_warp_parallel_reduce,
        use_constant_hint=False,
        seqlen_sorted=True,
    )
    from ..jit.cute_dsl_core import build_and_load_cute_dsl_kernel

    sym_groups = cute.sym_int()  # request count (= num_rows // next_n)
    sym_n = cute.sym_int()  # per-row logits width
    sym_rows = sym_groups * next_n

    dtype_name = str(cute_dtype).split(".")[-1]
    kernel_name = (
        f"{dtype_name}_topk{top_k}_nextn{next_n}_cr{compress_ratio}"
        f"_nt{num_threads}_rv{int(return_output_values)}"
        f"_mbpm{min_blocks_per_mp}_256b{int(use_256bit_load)}_u4{int(enable_unroll_4)}"
        f"_p3u{int(enable_phase3_unroll)}_wpr{int(enable_warp_parallel_reduce)}"
    )

    def _compile_fn():
        return cute.compile(
            kernel,
            cute.runtime.make_fake_compact_tensor(
                cute_dtype, (sym_rows, sym_n), stride_order=(1, 0), assumed_align=16
            ),
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32,
                (sym_groups, top_k),
                stride_order=(1, 0),
                assumed_align=16,
            ),
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32, (sym_groups,), stride_order=(0,)
            ),
            cute.runtime.make_fake_compact_tensor(
                cute_dtype, (sym_rows, top_k), stride_order=(1, 0), assumed_align=16
            )
            if return_output_values
            else None,
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32, (sym_rows, top_k), stride_order=(1, 0), assumed_align=16
            ),
            cute.runtime.make_fake_compact_tensor(  # order_row: request-level LJF order
                cutlass.Int32, (sym_groups,), stride_order=(0,)
            ),
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    return build_and_load_cute_dsl_kernel(
        "gvr_topk",
        kernel_name,
        _compile_fn,
        extra_key_files=_gvr_kernel_source_files(),
    )


# ---------------------------------------------------------------------------
# Radix CuTe DSL: SM-aware chunk / multi-CTA config
# ---------------------------------------------------------------------------
# The single-pass multi-CTA radix kernel stages one chunk of the row in shared
# memory per CTA (``shared_ordered[chunk_size]``, ordered_type). A single CTA
# can only cover a row that fits in SMEM; longer rows must be split across a
# CTA *group* (``ctas_per_group`` CTAs cooperating via a global histogram merge
# in ``row_states``). Historically ``_run_radix`` hardcoded
# ``ctas_per_group=1``, which (a) FAULTED on rows too large for SMEM
# (``chunk_size = N`` → ``2304 + itemsize*N`` bytes > the 232448-byte sm_100a
# cap at N≈115K bf16 / 57K fp32) and (b) left the kernel's multi-CTA path dead,
# serializing very long rows on one CTA. These helpers mirror TRT-LLM's
# ``_compute_max_chunk`` / ``_get_chunk_config`` (cute_dsl_custom_ops.py) so
# FlashInfer picks the same SMEM-bounded chunk_size and CTA count.

_RADIX_NUM_COPY_BITS = 256  # 256-bit vectorized SMEM loads (matches the kernel)
# Fixed per-CTA SMEM before shared_ordered, 128-byte-padded to match the
# kernel's SmemAllocator layout (radix_topk.py):
#   local_histogram[256] int32  = 1024
#   prefix_buf[256]      int32  = 1024
#   s_scalars[4]         int32  =   16 → padded to 128 (next alloc is 128-aligned)
#   s_warp_sums[8]       int32  =   32 → padded to 128
# Total = 2304. (Verified: 2304 + 2*131072 = 264448 == the observed overflow.)
_RADIX_SMEM_OVERHEAD = 2304


def _radix_ordered_elem_size(torch_dtype) -> int:
    """Bytes per staged ordered element: Uint32 (4) for fp32, Uint16 (2) for half."""
    return 4 if torch_dtype == torch.float32 else 2


def _radix_compute_max_chunk(
    torch_dtype, smem_capacity: int, num_copy_bits: int = _RADIX_NUM_COPY_BITS
) -> int:
    """Largest chunk_size (elements) a single CTA can stage in SMEM, vec-aligned.

    ``smem_capacity`` is the opt-in dynamic shared memory per block for the
    target device, obtained from ``get_shared_bytes_per_block_optin``.
    """
    ordered_elem_size = _radix_ordered_elem_size(torch_dtype)
    dtype_width_bits = 32 if torch_dtype == torch.float32 else 16
    vec_size = num_copy_bits // dtype_width_bits  # 8 fp32, 16 half
    max_chunk = (smem_capacity - _RADIX_SMEM_OVERHEAD) // ordered_elem_size
    max_chunk -= max_chunk % vec_size  # floor to a whole vector
    return max_chunk


def _radix_get_chunk_config(
    N: int,
    torch_dtype,
    num_rows: int,
    num_sms: int,
    smem_capacity: int,
    num_copy_bits: int = _RADIX_NUM_COPY_BITS,
) -> Tuple[int, int]:
    """Return ``(ctas_per_group, chunk_size)`` — SM-aware, mirrors TRT-LLM.

    Two regimes (TRT-LLM ``CuteDSLTopKDecodeSinglePassMultiCTARunner._get_chunk_config``):

    * **Large batch** (``num_sms // num_rows <= 1``): there is already one CTA
      per SM's worth of rows, so minimize ``ctas_per_group`` — split a row only
      as far as the SMEM cap forces (``ceil(N / max_chunk)``). Rows that fit in
      one CTA's SMEM stay single-CTA.
    * **Small batch, spare SMs** (``num_sms // num_rows > 1``): split each row
      across ``num_sms // num_rows`` CTAs to fill the machine (more parallelism
      over one long row), with a ``>= 8192`` min chunk to amortize the per-CTA
      reduce and a power-of-2 snap for JIT-cache friendliness. This is the
      regime that closes the 1.3-1.8x uniform large-N / small-batch gap — the
      old code left it single-CTA and serialized the whole row.
    """
    dtype_width_bits = 32 if torch_dtype == torch.float32 else 16
    vec_size = num_copy_bits // dtype_width_bits
    max_chunk = _radix_compute_max_chunk(torch_dtype, smem_capacity, num_copy_bits)

    ideal_ctas_per_group = max(1, num_sms // max(num_rows, 1))
    if ideal_ctas_per_group <= 1:
        # Large batch: minimize ctas_per_group, bounded by SMEM capacity.
        ctas_per_group = max(1, math.ceil(N / max_chunk))
        chunk_size = math.ceil(N / ctas_per_group)
        chunk_size = ((chunk_size + vec_size - 1) // vec_size) * vec_size
        chunk_size = min(chunk_size, max_chunk)
    else:
        # Small batch, spare SMs: split each row across ideal_ctas_per_group CTAs.
        chunk_size = math.ceil(N / ideal_ctas_per_group)
        chunk_size = max(chunk_size, 8192)  # min chunk: amortize per-CTA reduce
        ctas_per_group = math.ceil(N / chunk_size)
        if ctas_per_group == 2 and chunk_size < 32768:
            # A 2-way split with a small chunk costs more in sync than it saves.
            chunk_size = N
        # Snap up to a power of 2 (fewer distinct chunk_size specializations),
        # clamped to the SMEM cap.
        snap_up = 1 << math.ceil(math.log2(max(chunk_size, 1)))
        if snap_up > max_chunk:
            snap_up = 1 << int(math.log2(max_chunk))
        chunk_size = snap_up

    ctas_per_group = max(1, math.ceil(N / chunk_size))
    return ctas_per_group, chunk_size


@functools.cache
def _compile_radix(
    cute_dtype,
    top_k,
    next_n,
    compress_ratio,
    N,
    return_output_values,
    ctas_per_group,
    chunk_size,
    num_sms,
):
    # N (vocab size) is static: it feeds the fake input tensor's column extent so
    # the kernel is specialized per vocab width. chunk_size (the per-CTA SMEM
    # span) is passed explicitly — computed once by _radix_get_chunk_config so
    # the compiled SMEM constant matches the runtime budget — instead of being
    # re-derived here (the old N/ctas division could exceed the SMEM cap).
    # num_rows (batch) and sym_groups are dynamic — one compiled kernel serves all
    # batch sizes at this (dtype, top_k, N, ctas_per_group, chunk_size) specialization.
    # compress_ratio is a const_expr in the kernel so it is a cache key here too.
    from ..jit.cute_dsl_core import build_and_load_cute_dsl_kernel

    kernel = SinglePassMultiCTARadixTopKKernel(
        dtype=cute_dtype,
        chunk_size=chunk_size,
        top_k=top_k,
        next_n=next_n,
        compress_ratio=compress_ratio,
        ctas_per_group=ctas_per_group,
        num_sms=num_sms,
    )
    sym_groups = cute.sym_int()  # number of requests (= num_rows // next_n)
    sym_n = N  # static vocab width
    sym_rows = sym_groups * next_n
    max_num_groups = max(1, num_sms // ctas_per_group)

    dtype_name = str(cute_dtype).split(".")[-1]
    kernel_name = (
        f"{dtype_name}_topk{top_k}_nextn{next_n}_cr{compress_ratio}"
        f"_N{N}_rv{int(return_output_values)}_cta{ctas_per_group}_chunk{chunk_size}_sms{num_sms}"
    )

    def _compile_fn():
        return cute.compile(
            kernel,
            cute.runtime.make_fake_compact_tensor(
                cute_dtype, (sym_rows, sym_n), stride_order=(1, 0), assumed_align=16
            ),
            # The single-CTA kernel guards every row_states access with
            # const_expr(ctas_per_group > 1) and compiles them away, so it takes
            # no row_states tensor, like the absent output_values below.
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32, (max_num_groups, _RADIX_STATE_SIZE), stride_order=(1, 0)
            )
            if ctas_per_group > 1
            else None,
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32, (sym_groups,), stride_order=(0,)
            ),
            cute.runtime.make_fake_compact_tensor(
                cutlass.Int32, (sym_rows, top_k), stride_order=(1, 0), assumed_align=16
            ),
            cute.runtime.make_fake_compact_tensor(
                cute_dtype, (sym_rows, top_k), stride_order=(1, 0), assumed_align=16
            )
            if return_output_values
            else None,
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    return build_and_load_cute_dsl_kernel(
        "radix_topk",
        kernel_name,
        _compile_fn,
        extra_key_files=_radix_kernel_source_files(),
    )


# ---------------------------------------------------------------------------
# Internal: GVR backend implementation
# ---------------------------------------------------------------------------


def _lb_max_batch_size(batch_size: int) -> int:
    for cap in (64, 128, 256, 512, 1024):
        if batch_size <= cap:
            return cap
    raise ValueError(f"batch_size {batch_size} exceeds maximum supported 1024")


def _n_is_256bit_aligned(torch_dtype, N: int) -> bool:
    """256-bit vectorized loads need 32-byte-aligned rows: N * itemsize % 32 == 0.
    (The up-front N check only guarantees 16-byte / 128-bit alignment.)
    """
    itemsize = torch.tensor([], dtype=torch_dtype).element_size()
    return (N % (32 // itemsize)) == 0


def _auto_gvr_knobs(
    logits: torch.Tensor, is_lb: bool, cluster_size: int = 1
) -> Tuple[int, dict]:
    """Launch-config knobs from the shape-aware analytical heuristic
    GvrTopKConfig.auto(). These knobs (num_threads / min_blocks_per_mp /
    vec-width / unrolls) are memory-pipeline/occupancy parameters whose optimum
    is determined by the tensor shape, so an analytical rule picks them well —
    no runtime profiling needed. Returns (num_threads, knob_kwargs).

    ``cluster_size`` (LB long-row branch): each of the ``cluster_size`` CTAs in a
    cluster scans only ``N / cluster_size`` columns, so the knobs must be tuned
    on that *per-CTA* width, not the full row. Feeding the full N picks a
    much-too-large num_threads (1024 vs 512) / warp_parallel_reduce / wrong
    min_blocks_per_mp and regresses LB by up to 2x at N=131072. This mirrors
    TRT-LLM's ``N_per_cta = N_row // cluster_size`` fed to its ``_pick_tuning``.

    256-bit is force-disabled unless the FULL row is 32-byte aligned: the kernel
    issues a 32B-aligned LDG when use_256bit_load=True, which faults on a
    16B-but-not-32B-aligned row. auto() only enables 256-bit for fp32/large-N,
    but the LB path's historical default is 256-bit-on for any dtype (it measures
    faster for the clustered long-row branch on B200), so enable it there when
    the row is 32B-aligned.
    """
    N = logits.shape[1]
    num_rows = logits.shape[0]
    # Per-CTA scan width for the clustered (long-row) LB branch.
    n_eff = N // cluster_size if cluster_size > 1 else N
    cfg = GvrTopKConfig.auto(
        logits.dtype, n_eff, num_rows, get_device_sm_count(logits.device)
    )
    use_256 = cfg.use_256bit_load
    if is_lb:
        # LB historically prefers 256-bit; enable it when the row is 32B-aligned.
        use_256 = True
    if not _n_is_256bit_aligned(logits.dtype, N):  # alignment on the FULL row
        use_256 = False
    return cfg.num_threads_per_block, dict(
        min_blocks_per_mp=cfg.min_blocks_per_mp,
        use_256bit_load=use_256,
        enable_unroll_4=cfg.enable_unroll_4,
        enable_phase3_unroll=cfg.enable_phase3_unroll,
        enable_warp_parallel_reduce=cfg.enable_warp_parallel_reduce,
    )


def _run_gvr_lb(
    logits: torch.Tensor,
    pre_idx: torch.Tensor,
    seq_lens: torch.Tensor,
    top_k: int,
    next_n: int,
    compress_ratio: int,
    return_output_values: bool,
    out_indices: Optional[torch.Tensor],
    out_values: Optional[torch.Tensor],
    order_row: Optional[torch.Tensor] = None,
    counters: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """LB prepare (sort rows by length) + GVR decode."""
    cute_dtype = torch_to_cutlass_dtype(logits.dtype)
    batch_size = seq_lens.shape[0]
    max_batch_size = _lb_max_batch_size(batch_size)
    lb_cfg = GvrTopKLBConfig(max_batch_size=max_batch_size)

    # The prepare kernel overwrites both tensors before they are read, so
    # torch.empty is correct (no zero-initialization needed).
    if order_row is None:
        order_row = torch.empty(max_batch_size, dtype=torch.int32, device=logits.device)
    if counters is None:
        counters = torch.empty(2, dtype=torch.int32, device=logits.device)
    _compile_gvr_lb_prepare(max_batch_size, lb_cfg.long_threshold, compress_ratio)(
        seq_lens, order_row, counters, cutlass.Int32(batch_size)
    )

    # Shape-aware launch config from GvrTopKConfig.auto(), tuned on the per-CTA
    # scan width N/cluster_size (the long-row cluster branch splits the row).
    num_threads, knobs = _auto_gvr_knobs(
        logits, is_lb=True, cluster_size=lb_cfg.cluster_size
    )
    _compile_gvr_lb(
        cute_dtype,
        top_k,
        next_n,
        compress_ratio,
        max_batch_size,
        num_threads,
        lb_cfg.cluster_size,
        return_output_values,
        **knobs,
    )(
        logits,
        pre_idx,
        seq_lens,
        out_values if return_output_values else None,
        out_indices,
        order_row,
        counters,
    )
    return out_indices, (out_values if return_output_values else None)


def _run_gvr(
    logits: torch.Tensor,
    pre_idx: torch.Tensor,
    seq_lens: torch.Tensor,
    top_k: int,
    next_n: int,
    compress_ratio: int,
    return_output_values: bool,
    out_indices: Optional[torch.Tensor],
    out_values: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run GVR without load-balancing: one CTA per row, rows sorted longest-first."""
    cute_dtype = torch_to_cutlass_dtype(logits.dtype)

    # Sort requests longest-first (LJF) so early waves process the heaviest rows;
    # short rows fill the tail, eliminating the load-imbalance tail penalty.
    # seq_lens is already request-level with shape (num_rows // next_n,); slicing
    # with [::next_n] would produce a tensor that's next_n times too short.
    order_row = torch.argsort(seq_lens, descending=True).to(torch.int32)

    # Shape-aware launch config from GvrTopKConfig.auto().
    num_threads, knobs = _auto_gvr_knobs(logits, is_lb=False)
    _compile_gvr(
        cute_dtype,
        top_k,
        next_n,
        compress_ratio,
        num_threads,
        return_output_values,
        **knobs,
    )(
        logits,
        pre_idx,
        seq_lens,
        out_values if return_output_values else None,
        out_indices,
        order_row,
    )
    return out_indices, (out_values if return_output_values else None)


# ---------------------------------------------------------------------------
# Internal: gvr_2 (self-sampling GVR V2) backend implementation
# ---------------------------------------------------------------------------


def _run_gvr2(
    logits: torch.Tensor,
    pre_idx: Optional[torch.Tensor],
    seq_lens: torch.Tensor,
    top_k: int,
    next_n: int,
    compress_ratio: int,
    return_output_values: bool,
    out_indices: torch.Tensor,
    out_values: Optional[torch.Tensor],
    workspace: Optional[dict] = None,
    row_starts: Optional[torch.Tensor] = None,
    max_window_len: Optional[int] = None,
    absolute_indices: bool = False,
    page_table: Optional[torch.Tensor] = None,
    page_size: int = 1,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Self-sampling GVR V2: one launch for the whole batch via the per-row
    in-kernel varlen engine (TRT-LLM ``run_varlen`` port). ``row_starts``
    selects the windowed (prefill) engines (TRT-LLM #18702 port);
    ``max_window_len`` is the caller's bound on the ``seq_lens`` entries. In
    windowed mode it lets the host pick a register-resident engine for the
    launch; without it the streaming engine serves every row. In decode it
    replaces the logits width as the launch envelope, so a buffer allocated
    at serving capacity launches the engine of its live rows.

    The decode envelope defaults to the logits row width (in uncompressed
    token space, hence ``* compress_ratio``), which is capture-stable — the
    call performs NO host reads of device data and is CUDA-graph safe once
    the launcher for this shape has been compiled (warm up before capture).
    The kernel reads each request's ``seq_lens`` on device and re-derives its
    sampling ladder per row, so no LJF sort or prepare kernel is needed.
    ``pre_idx=None`` runs hint-free: distinct compiled engines with the hint
    loads compiled out (the identity sample is the anchor; TRT-LLM #18410) —
    exact, no host-side hint state, CUDA-graph safe once compiled by an eager
    hint-free call at the geometry (hint mode is a warm-up dimension).
    """
    from .kernels import gvr2_topk_host

    # The bound on seq_lens, clamped to what the logits width holds in its units
    # (decode: KV tokens, hence * compress_ratio). Without a caller bound,
    # windowed calls pass None (unbounded: the streaming engine) and decode
    # calls the width itself.
    windowed = row_starts is not None
    width = logits.shape[1] if windowed else logits.shape[1] * compress_ratio
    bound = None if windowed else width
    if max_window_len is not None:
        bound = min(int(max_window_len), width)
    gvr2_topk_host.run_varlen(
        logits,
        pre_idx,
        seq_lens,
        out_indices,
        next_n=next_n,
        compress_ratio=compress_ratio,
        values=out_values if return_output_values else None,
        max_seq_len=bound,
        workspace=workspace.get("gvr2_workspace") if workspace else None,
        top_k=top_k,
        row_starts=row_starts,
        absolute_indices=absolute_indices,
        page_table=page_table,
        page_size=page_size,
    )
    return out_indices, (out_values if return_output_values else None)


def release_gvr2_resources(device=None) -> int:
    """Release the ``gvr_2`` backend's lazily created per-device caches.

    ``top_k_varlen(backend="gvr_2")`` keeps, per device, one default workspace
    slab per raw CUDA stream handle it has run on (20,973,568 bytes each; as
    many as there are distinct stream handles that ran an eager slab-using
    launch). They are created by eager launches and live for the process. Returns 0
    without importing the kernel modules if the ``gvr_2`` host was never
    loaded in this process (nothing can be cached then). This call
    synchronizes ``device`` (default: the current device; an int, a
    ``torch.device`` or a device string — CUDA only, anything else raises
    ``ValueError``), drops them all and returns the number of bytes released
    to the torch caching allocator (``torch.cuda.empty_cache()`` returns that
    memory to the driver).

    The caller must be quiescent on ``device`` for the duration of the call:
    no ``gvr_2`` call in flight or being issued from any thread, eager or
    CUDA-graph replay — the same rule as ``torch.cuda.empty_cache()`` versus
    live tensors. The launch hot paths do not take the cache locks, so a
    launch issued concurrently could otherwise address a slab this call has
    just released.

    Any CUDA graph captured against a released slab would replay on
    freed memory: release only when no such graph will be replayed again, and
    re-capture after a fresh warm-up on the capturing stream (one eager
    ``gvr_2`` launch that uses the streaming engine, or for windowed graphs
    ``warmup_prefill``), the same rule as the first capture. Explicit
    ``workspace=`` buffers passed by the caller are never touched.
    """
    if device is not None:  # same argument contract whether or not the host is loaded
        dev = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        if dev.type != "cuda":
            raise ValueError(
                f"release_gvr2_resources: expected a CUDA device, got {dev!r}"
            )
    # The caches live in the gvr_2 host module; if it was never imported in
    # this process no gvr_2 launch has happened and nothing can be cached.
    # Looking it up in sys.modules (instead of importing it) keeps this a
    # true no-op: nothing is loaded and no device is synchronized.
    host = sys.modules.get(f"{__package__}.kernels.gvr2_topk_host")
    if host is None:
        return 0
    return host.release_cached_resources(device)


# ---------------------------------------------------------------------------
# Internal: radix_cutlass (masked-radix CUTLASS) backend implementation
# ---------------------------------------------------------------------------


def _run_radix_cutlass(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    top_k: int,
    next_n: int,
    compress_ratio: int,
    return_output_values: bool,
    out_indices: Optional[torch.Tensor],
    out_values: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Masked-radix fallback: uses radix_topk_ragged_transform to pass per-row
    lengths directly into the kernel, avoiding a full (num_rows, N) masked copy
    and a double-allocation for indices.
    """
    num_rows, N = logits.shape
    if next_n > 1:
        row_seq_lens = seq_lens.repeat_interleave(next_n)
        row_offsets = torch.arange(
            next_n, device=logits.device, dtype=torch.int32
        ).repeat(seq_lens.shape[0])
        row_seq_lens = (row_seq_lens - next_n + row_offsets + 1) // compress_ratio
    else:
        row_seq_lens = seq_lens // compress_ratio
    # min=0: a padded / evicted request (seq_len < next_n - nn) gives a negative
    # numerator; the kernel would reinterpret a negative length as unsigned.
    lengths = row_seq_lens.clamp(min=0, max=N).to(torch.int32)

    # offsets=zeros: output indices are local column indices (0..N-1), no shift.
    offsets = torch.zeros(num_rows, dtype=torch.int32, device=logits.device)

    row_states_buffer = _get_row_states_buffer("radix_topk_row_states", logits.device)
    # Write directly into out_indices — no second allocation or copy_ needed.
    get_topk_module().radix_topk_ragged_transform(
        logits,
        out_indices,
        offsets,
        lengths,
        row_states_buffer,
        top_k,
        False,  # deterministic
        0,  # tie_break = TopKTieBreak.NONE
        False,  # dsa_graph_safe
    )

    if return_output_values:
        # Gather values at selected indices — O(num_rows*top_k) vs O(num_rows*N).
        # radix_topk_ragged_transform writes the -1 sentinel into surplus slots
        # when a row's length <= top_k (topk.cuh Ragged branch), so clamp the
        # index before gathering — a raw -1 trips a device-side bounds assert —
        # then zero those sentinel slots so they don't carry column-0 values.
        # No-op for rows with seq_len >= top_k (no sentinels).
        sentinel = out_indices < 0
        gather_idx = out_indices.long().clamp_(min=0)
        out_values.copy_(torch.gather(logits, 1, gather_idx))
        out_values.masked_fill_(sentinel, 0)

    return out_indices, (out_values if return_output_values else None)


# ---------------------------------------------------------------------------
# Internal: CuTe DSL radix backend implementation
# ---------------------------------------------------------------------------


@supported_compute_capability(_BLACKWELL_PLUS_CCS)
def _radix_top_k_varlen_check(
    logits,
    seq_lens,
    top_k,
    *,
    row_starts=None,
    max_window_len=None,
    absolute_indices=False,
    page_table=None,
    page_size=None,
    compress_ratio=None,
    next_n=None,
    pre_idx=None,
    return_values=False,
    out_indices=None,
    out_values=None,
    backend="auto",
    load_balance=True,
    workspace=None,
):
    """CuTe DSL multi-CTA radix: Blackwell-plus only, no pre_idx required.
    The kernel is compiled for a compact row layout, so with more than one row
    both overlapping (stride(0) < shape[1]) and padded (stride(0) > shape[1])
    views fail its stride contract; they are gated here and ``auto`` falls
    through."""
    if row_starts is not None or page_table is not None:
        return False  # windowed (prefill) and paged modes are served by gvr_2 only
    if (
        logits.dim() == 2
        and logits.shape[0] > 1
        and logits.stride(0) != logits.shape[1]
    ):
        return False
    return _cute_dsl_ready(logits.device)


def _run_radix(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    top_k: int,
    next_n: int,
    compress_ratio: int,
    return_output_values: bool,
    out_indices: torch.Tensor,
    out_values: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """CuTe DSL multi-CTA radix top-k: native varlen, no logit masking needed."""
    cute_dtype = torch_to_cutlass_dtype(logits.dtype)
    num_rows, N = logits.shape
    # The kernel handles both the next_n per-row adjustment and compress_ratio
    # division internally (length = (seq_len - next_n + nn + 1) // compress_ratio),
    # so seq_lens is passed through unmodified in uncompressed (token) units.

    num_sms = get_device_sm_count(logits.device)
    # Opt-in dynamic SMEM capacity for this device (cached after the first
    # query per device). Used to bound chunk_size so each CTA's shared_ordered
    # buffer fits in SMEM; the correct value varies across SM100/SM120/SM121.
    smem_capacity = get_shared_bytes_per_block_optin(logits.device)
    # SM-aware chunk/CTA config: rows that fit in SMEM stay single-CTA
    # (ctas_per_group=1); longer rows split across a CTA group so each CTA's
    # chunk fits in shared memory. This both avoids the SMEM-overflow fault at
    # large N and activates the kernel's multi-CTA path (parallelism over one
    # long row) instead of serializing it on one CTA.
    ctas_per_group, chunk_size = _radix_get_chunk_config(
        N, logits.dtype, num_rows, num_sms, smem_capacity
    )

    compiled = _compile_radix(
        cute_dtype,
        top_k,
        next_n,
        compress_ratio,
        N,
        return_output_values,
        ctas_per_group,
        chunk_size,
        num_sms,
    )

    # row_states holds the global histograms + inter-CTA barrier counters used
    # when ctas_per_group > 1. max_num_groups must equal the compile-time value
    # (both = num_sms // ctas_per_group) so the buffer matches the grid.
    #
    # The single-CTA regime compiles every row_states access away (see
    # _compile_radix), so it passes no buffer at all. The multi-CTA regime takes
    # the worst-case num_sms rows once per stream and slices them to the grid, so
    # the buffer never has to grow between calls with different ctas_per_group.
    max_num_groups = max(1, num_sms // ctas_per_group)
    row_states = None
    if ctas_per_group > 1:
        state_nbytes = max_num_groups * _RADIX_STATE_SIZE * 4  # int32 -> 4 bytes
        row_states = (
            _get_row_states_buffer(
                "radix_varlen_row_states",
                logits.device,
                num_sms * _RADIX_STATE_SIZE * 4,
            )[:state_nbytes]
            .view(torch.int32)
            .view(max_num_groups, _RADIX_STATE_SIZE)
        )

    compiled(
        logits,
        row_states,
        seq_lens,
        out_indices,
        out_values if return_output_values else None,
    )
    return out_indices, (out_values if return_output_values else None)


# ---------------------------------------------------------------------------
# Internal: DKG filtered-radix (`radix_filter`) backend implementation
# ---------------------------------------------------------------------------

_RADIX_FILTER_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@functools.cache
def _radix_filter_kernel_dsl_ok() -> bool:
    """Whether the installed CuTe DSL has the APIs the vendored kernel uses.

    The vendored kernels require **nvidia-cutlass-dsl >= 4.8**. They use the
    ``cutlass.memory`` namespace (``SmemAllocator``,
    ``get_smem_capacity_in_bytes``); 4.7.x exposes those APIs under
    ``cutlass.utils`` instead, lacks the sm_107 architecture/capacity
    metadata the Rubin sizing needs, and predates the ``cutlass.block``
    namespace the TMA path uses -- so a 4.7 "compatibility alias" would not
    actually run these kernels, and this repo's minimum DSL pin is older
    still. On such environments the kernel would raise ``AttributeError``
    from inside ``cute.compile``. Unlike the arch probe above,
    this one fails CLOSED: without the module the kernel definitely cannot run,
    so reporting unsupported (clean fallback / clean dispatch error) is strictly
    better than the deferred crash.
    """
    try:
        import cutlass.memory  # noqa: F401, PLC0415

        return hasattr(cutlass.memory, "SmemAllocator") and hasattr(
            cutlass.memory, "get_smem_capacity_in_bytes"
        )
    except Exception:
        return False


@supported_compute_capability(_RADIX_FILTER_CCS)
def _radix_filter_top_k_varlen_check(
    logits,
    seq_lens,
    top_k,
    *,
    row_starts=None,
    max_window_len=None,
    absolute_indices=False,
    page_table=None,
    page_size=None,
    compress_ratio=None,
    next_n=None,
    pre_idx=None,
    return_values=False,
    out_indices=None,
    out_values=None,
    backend="auto",
    load_balance=True,
    workspace=None,
):
    """Return True only when the vendored DKG kernel covers this configuration.

    Upstream's decode wrapper has no ``compress_ratio`` parameter, so that is
    a hard exclusion rather than a tuning knob -- returning False here makes
    an explicit ``backend="radix_filter"`` call fail at backend validation
    instead of failing deep inside the kernel constructor. A ``pre_idx`` is
    accepted and ignored, exactly as ``radix`` and ``radix_cutlass`` treat it:
    the hint is optional steering for the GVR family, never a correctness
    input, so a hinted caller can use (or be routed by ``auto`` to) any
    hint-free backend.
    """
    if row_starts is not None or page_table is not None:
        return False  # windowed (prefill) and paged modes are served by gvr_2 only
    if not _cute_dsl_ready(logits.device):
        return False
    if not _radix_filter_kernel_dsl_ok():
        return False
    # Vendored kernel bound: FilteredTopKKernelVarlen rejects top_k outside
    # [1, 16384]; enforce it here so the failure is a backend-validation error.
    if not 1 <= top_k <= 16384:
        return False
    if _decode_defaults(next_n, compress_ratio)[1] != 1:
        return False
    if logits.dtype not in _RADIX_FILTER_DTYPES:
        return False
    return True


def _run_radix_filter(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    top_k: int,
    next_n: int,
    compress_ratio: int,
    return_output_values: bool,
    out_indices: torch.Tensor,
    out_values: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """DKG filtered-radix (coarse histogram -> filter -> refine) decode top-k.

    The upstream wrapper's contract already matches this API: it takes the
    ``(batch * next_n, N)`` logits and the ``(batch,)`` int32 ``seq_lens``, and
    returns row-relative indices padded with ``-1``.

    Integration boundary (vs. the fused sparse-attention interface): this
    backend produces ROW-RELATIVE TOP-K INDICES ONLY. It does not fuse the
    page-table translation, does not take ``row_starts`` /
    ``page_table_row_starts`` / ``row_to_batch``, offers no deterministic
    tie-breaking, and has no ``dsa_graph_safe`` mode -- all of which
    :func:`flashinfer.top_k_page_table_transform` provides in one fused
    launch. A consumer of that interface can substitute this backend for
    ordinary decode only by adding a separate index-transform launch, and
    cannot substitute it at all where ``row_starts``-based ragged/extend
    semantics or deterministic ties are required. It allocates its own
    outputs, so ``out_indices``/``out_values`` are filled by copy when the
    caller supplied them.
    """
    from .kernels.filtered_topk_decode import (  # noqa: PLC0415
        cute_dsl_radix_filter_topk_wrapper,
    )

    # The kernel ABI declares a symbolic leading stride (padded row views are
    # zero-copy) but requires a unit inner stride and a 32-byte-aligned base
    # for its vectorized loads; anything else previously failed late with an
    # opaque FFI alignment error. Materialize only the genuinely unsupported
    # layouts (rare: transposed/gathered views, or a base sliced off
    # alignment -- torch allocations themselves are 256-byte aligned).
    if logits.stride(-1) != 1 or (logits.data_ptr() % 32) != 0:
        logits = logits.contiguous()
        if (logits.data_ptr() % 32) != 0:
            logits = logits.clone()

    # Compile and launch under the input tensor's device: the persistent JIT
    # cache tags artifacts by the CURRENT device's architecture, and the
    # kernel launches on the current stream, so both must agree with where
    # the data lives on a multi-GPU host.
    with torch.cuda.device(logits.device):
        # Caller-supplied buffers are threaded through to the kernel launch, so
        # the kernel writes them directly: no per-call output allocation, no
        # num_rows x top_k device copy, and CUDA-graph users keep stable
        # destinations across replays.
        idx, val = cute_dsl_radix_filter_topk_wrapper(
            logits,
            seq_lens,
            top_k,
            next_n,
            return_val=return_output_values,
            out_indices=out_indices,
            out_values=out_values if return_output_values else None,
        )

    if out_indices is not None:
        idx = out_indices  # same storage; preserve the caller's shape/object
    if return_output_values and out_values is not None:
        val = out_values
    return idx, (val if return_output_values else None)


# ---------------------------------------------------------------------------
# Public API: top_k_varlen
# ---------------------------------------------------------------------------


@backend_requirement(
    {
        "radix": _radix_top_k_varlen_check,
        "gvr": _gvr_top_k_varlen_check,
        "gvr_2": _gvr2_top_k_varlen_check,
        "radix_cutlass": _radix_cutlass_top_k_varlen_check,
        "radix_filter": _radix_filter_top_k_varlen_check,
    },
    heuristic_func=_top_k_varlen_heuristic,
)
@flashinfer_api(trace=top_k_varlen_trace)
def top_k_varlen(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    top_k: int,
    *,
    row_starts: Optional[torch.Tensor] = None,
    max_window_len: Optional[int] = None,
    absolute_indices: bool = False,
    page_table: Optional[torch.Tensor] = None,
    page_size: Optional[int] = None,
    compress_ratio: Optional[int] = None,
    next_n: Optional[int] = None,
    pre_idx: Optional[torch.Tensor] = None,
    return_values: bool = False,
    out_indices: Optional[torch.Tensor] = None,
    out_values: Optional[torch.Tensor] = None,
    backend: Literal[
        "radix", "gvr", "gvr_2", "radix_cutlass", "radix_filter", "auto"
    ] = "auto",
    load_balance: bool = True,
    workspace: Optional[dict] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    r"""Top-k selection per row over rows of different valid lengths.

    ``logits`` holds one row per query token and one score per key column;
    ``num_cols`` is the width of that static buffer, the same for every row. In
    decode mode (the default), each row is a request's newest token (one row
    per request, or ``next_n`` rows with speculative tokens) and its valid
    columns are the request's cached keys, which start at column ``0``: with
    one row per request and no compression they are ``[0, seq_lens[i])``, and
    the ``seq_lens`` entry below gives their count under ``next_n > 1`` or
    ``compress_ratio > 1``. In windowed (prefill) mode (``row_starts`` given),
    each row is one prompt token of a packed chunk and its valid columns are
    its request's window ``[row_starts[r], row_starts[r] + seq_lens[r])``. The
    result is the ``top_k`` indices of every row's valid columns, ``-1`` padded
    where a row has fewer valid columns than ``top_k``, and with
    ``return_values=True`` also the selected scores. The set is the contract:
    the indices within a row come in no specified order, and which of several
    columns tied at the ``top_k``-th score is kept may differ between
    backends, launch shapes and runs. In decode mode, an index
    is the logits column, which is also the key's position in its request's
    cache, or the key's physical KV slot when ``page_table`` is given. In
    windowed (prefill) mode, an index is by default the position
    inside the window: ``0`` is ``row_starts[r]``, the request's first key, so
    a window position addresses the request's cache exactly like a decode
    index. With ``absolute_indices=True`` an index is instead the logits column
    ``row_starts[r] + position``, which addresses the chunk's packed key
    sequence directly.

    Backend selection
    -----------------
    ``backend="auto"`` (default) runs the highest-ranked backend among those
    whose admission checks pass for the call. The checks cover dtype,
    ``top_k``, layout and alignment, the mode arguments, the GPU and the
    installed CuTe DSL. The ranking is a static table over dtype, ``top_k``,
    ``num_cols``, logits row count, request count and whether a valid hint
    (``pre_idx``) is given. It never reads ``seq_lens`` values, which would cost
    a device synchronization. Every backend returns the exact top-k set of each row
    for finite and infinite scores (ties at the K-th value may be broken
    differently). Each selected backend's workspace and graph warm-up
    requirements apply to ``auto`` as well. The table is
    maintained from measurements, revised between releases, and not part of
    the contract. Force a backend with ``backend="radix"``, ``"gvr"``,
    ``"gvr_2"``, ``"radix_filter"`` or ``"radix_cutlass"``.
    ``top_k_varlen.is_backend_supported(name, compute_capability)`` tells
    whether a backend exists for a GPU.

    Windowed (prefill) mode
    -----------------------
    ``row_starts`` switches a call into windowed (prefill) mode.
    ``absolute_indices`` applies only there (a decode call refuses
    ``absolute_indices=True`` with ``ValueError``); ``next_n``,
    ``compress_ratio`` and ``pre_idx`` belong to decode mode (a windowed call
    refuses any value but ``None``, ``next_n=1`` and ``compress_ratio=1``
    included, with ``ValueError``).

    The mode exists for the DSA indexer's prefill layout, where two things
    move a row's keys away from column 0: several requests share one packed
    key axis, and chunked prefill or prefix caching puts a request's earlier
    keys on that axis without rows. In decode every row is one request whose
    keys start at column 0. In prefill the indexer scores one chunk of the
    batch in a single grouped GEMM: the keys of every request, including the
    prefix cached by earlier chunks, occupy consecutive column ranges of one
    packed key axis, while only the chunk's new tokens have rows. A row's
    valid keys therefore start at its request's column offset,
    ``row_starts[r]``, and span the cached prefix plus the causal part of the
    chunk, ``seq_lens[r]`` columns; cells outside that window belong to other
    requests or to later tokens and are never read.
    Toy chunk, request A (2 new tokens) and request B (1 cached token ``b0``,
    3 new tokens), ``top_k=2``::

                       col: 0   1  | 2   3   4   5       row_starts  seq_lens
                            a0  a1 | b0  b1  b2  b3
            row 0  a0     [ *   .  | .   .   .   .  ]       0           1
            row 1  a1     [ *   *  | .   .   .   .  ]       0           2
            row 2  b1     [ .   .  | *   *   .   .  ]       2           2
            row 3  b2     [ .   .  | *   *   *   .  ]       2           3
            row 4  b3     [ .   .  | *   *   *   *  ]       2           4

    ``*`` marks a key inside the row's window, ``.`` a cell outside it
    (garbage from the GEMM, never read as a candidate). ``row_starts`` says
    where the row's request begins; ``seq_lens`` becomes the window length
    (cached prefix + position + 1; the cached ``b0`` is a column, not a row).
    Row 4 selecting ``b0`` and ``b2`` as its two top-k indices (``top_k=2``
    here) is returned as the positions ``0`` and ``2`` inside B (the default:
    a paged consumer maps them through B's page table) or as the columns ``2``
    and ``4`` of ``logits`` (``absolute_indices=True``: the ragged consumer
    reads the packed KV buffer by column). ``max_window_len`` (here 4, the
    longest window) is only a bound the backend specializes on before the
    launch and defaults to ``num_cols``; while every window stays within the bound,
    it never changes which keys win.

    Rules of the mode: a window shorter than ``top_k`` returns all its
    positions; a window end past ``num_cols`` is clamped to ``num_cols``.
    Under a captured graph the contents of ``row_starts`` and ``seq_lens``
    may change between replays while every window stays within
    ``max_window_len``. The backends that serve the mode, with their limits
    and CUDA-graph warm-up rule, are listed under ``backend``.

    Parameters
    ----------
    logits : torch.Tensor
        2-D CUDA tensor of shape ``(num_rows, num_cols)`` in ``float32``,
        ``bfloat16`` or ``float16``; the dtypes, layouts and alignments each
        backend accepts are listed under ``backend``.
    seq_lens : torch.Tensor
        1-D ``int32`` tensor with one entry per request, shape
        ``(num_rows // next_n,)``: each request's KV-cache length. Units: in
        decode mode, KV tokens, before compression (the kernel divides by
        ``compress_ratio``); in windowed (prefill) mode, columns of ``logits``,
        after compression. Base case, ``next_n == 1`` and
        ``compress_ratio == 1``: request ``i`` is row ``i`` and ranks its
        first ``seq_lens[i]`` columns; columns at or beyond that count are not
        candidates. With speculative decoding, ``next_n > 1``: request ``i``
        owns rows ``i * next_n`` to ``i * next_n + next_n - 1``, and row ``t``
        of the request (``t`` from ``0`` to ``next_n - 1``) ranks its first
        ``seq_lens[i] - next_n + t + 1`` columns, so the last draft token sees
        the whole cache and each earlier one sees one token less. With KV
        compression, ``compress_ratio > 1``: every column stands for
        ``compress_ratio`` KV tokens and the token count is divided by it
        (floor). The general per-row count is therefore
        ``max(0, (seq_lens[i] - next_n + t + 1) // compress_ratio)``.
        ``seq_lens`` stays in tokens even with ``compress_ratio > 1``: the
        kernel converts tokens to columns itself, so a value erroneously given in columns
        would be converted twice and rank too few keys. A row with nothing to
        rank (its count is zero, as for an empty padding slot) comes back as
        ``-1`` in every slot. A row whose length is larger than the buffer is
        wide (count above ``num_cols``) is ranked over the ``num_cols`` keys
        the buffer holds; nothing is read beyond it. In windowed (prefill)
        mode there is one entry per row and ``seq_lens[r]`` is the window
        length of row ``r`` in columns, after compression (see ``row_starts``).
    top_k : int
        Number of top elements per row; the accepted values are
        backend-specific (see ``backend``).
    row_starts : torch.Tensor, optional
        Windowed (prefill) mode only; passing it switches the mode on (see
        "Windowed (prefill) mode" above). 1-D ``int32`` tensor, contiguous,
        one entry per row: the column where row ``r``'s window begins, so row
        ``r`` ranks ``logits[r, row_starts[r] : row_starts[r] + seq_lens[r]]``.
        Starts must lie within the row; they are device data and are not
        validated on the host. Default ``None``.
    max_window_len : int, optional
        An upper bound on every entry of ``seq_lens``, in its units: window
        columns in windowed (prefill) mode, KV tokens in decode mode. It
        defaults to what the buffer holds, ``num_cols`` (decode: ``num_cols *
        compress_ratio``), and a larger value counts as that default. The
        bound is consumed before the launch and fixed for a captured graph,
        so it must hold at every call and every replay. Pass it when the rows
        are known to be shorter than the buffer; the tighter the bound, the
        more the backend can specialize. In windowed mode the batch's longest
        entry (``seq_lens.max()``) serves. In decode, pass a constant per CUDA
        graph, the length bucket the graph is captured for while ``logits`` is
        allocated at the serving capacity: ``gvr_2`` plans (and, the first
        time, compiles) a launch for each distinct bound, and an explicit
        bound is not rounded up the way the envelope it derives without one
        is, so a bound that follows the batch would plan a new launch as the
        batch grows. Only ``gvr_2`` uses it; the other backends rank every row
        in full. A request whose ``seq_lens`` entry exceeds the bound breaks
        this contract: ``gvr_2`` still returns distinct indices of its rows'
        own columns (or ``-1``) and never reads past the bound or the buffer,
        but which indices is unspecified. A positive ``int``.
    absolute_indices : bool, optional
        Windowed (prefill) mode only: write each hit as its column of
        ``logits`` (``window-local index + row_starts[r]``) instead of the
        window-local position; ``-1`` padding is unchanged. In the DSA prefill
        layout the column axis is the chunk's packed key sequence, so this is
        the flattened-KV position a ragged sparse-attention kernel consumes
        directly; a paged consumer keeps the default and maps the local
        position through its page table. ``True`` without ``row_starts``
        raises ``ValueError``. Default ``False``.
    page_table : torch.Tensor, optional
        Decode mode only. The request's page map: an ``int32`` tensor,
        contiguous, with one row per request and at least
        ``ceil(num_cols / page_size)`` columns (one entry per page of the
        request's cache, so every column of ``logits`` maps through it);
        columns and ``page_size`` are in the units of ``logits``. When given,
        each selected column ``c`` of request ``q`` is written as the physical
        KV slot ``page_table[q, c // page_size] * page_size + c % page_size``
        instead of the column; ``-1`` padding is unchanged. The backends that
        serve it, and their limits, are listed under ``backend``. Default
        ``None``.
    page_size : int, optional
        Columns per ``page_table`` entry, a power of two up to ``2**30``. Any
        value but ``None`` without ``page_table`` raises ``ValueError``.
        Default ``None``, meaning ``1``.
    compress_ratio : int, optional
        Decode mode only: KV-index compression factor (``1`` for DSv3.2, ``4``
        for DSv4), every logit column standing for ``compress_ratio``
        consecutive KV tokens. It converts the token lengths in ``seq_lens``
        into per-row column counts, ``max(0, (seq_lens[i] - next_n + t + 1) //
        compress_ratio)`` (see ``seq_lens``); only the kernel can do that
        when one request length serves ``next_n`` rows. The accepted values
        are backend-specific (see ``backend``). Any value but ``None`` with
        ``row_starts`` raises ``ValueError``: windowed (prefill) mode has one
        length per row and takes it in columns already, so there is nothing
        to convert, and a compressed layer passes its windows in compressed
        columns. Default ``None``, meaning ``1``.
    next_n : int, optional
        Decode mode only: rows per request, the query tokens a request
        contributes to the current step (``1`` without speculative decoding);
        row ``r`` belongs to request ``r // next_n`` and the per-row column
        counts are given under ``seq_lens``. Any value but ``None`` with
        ``row_starts`` raises ``ValueError``: windowed (prefill) mode has one
        length per row, so a request's extra tokens are plain rows with their
        own windows. Default ``None``, meaning ``1``.
    pre_idx : torch.Tensor, optional
        Decode mode only: a hint of each request's top-k indices, a warm
        start for the backends that take one (how each backend consumes or
        ignores it is under ``backend``), as a contiguous, 16-byte-aligned
        ``int32`` tensor of shape ``[seq_lens.shape[0], top_k]``, one row
        per request. A hint that breaks this is discarded with a
        ``RuntimeWarning`` and the call runs hint-free (an explicit backend
        that requires one is refused). Any value but ``None`` with
        ``row_starts`` raises ``ValueError``. Default ``None``.
    return_values : bool, optional
        When ``True``, also return the selected logit values. Padded slots hold
        a backend-specific value (see ``backend``); test ``indices >= 0``
        rather than the value. Default ``False``.
    out_indices : torch.Tensor, optional
        Pre-allocated buffer for the indices: ``int32``, contiguous, 16-byte
        aligned, of shape ``(num_rows, top_k)`` or flat with
        ``num_rows * top_k`` elements. The result is written into it and
        returned as a ``(num_rows, top_k)`` view of it. Default ``None``: a
        new tensor is allocated.
    out_values : torch.Tensor, optional
        Pre-allocated buffer for the values, in the dtype of ``logits`` and
        under the layout rules of ``out_indices``; used only with
        ``return_values=True``. Default ``None``.
    backend : {"radix", "gvr", "gvr_2", "radix_cutlass", "radix_filter", "auto"}, optional
        Backend to use.  Default ``"auto"``.

        ``"radix"``         — CuTe DSL radix top-K.
                              SM100, SM103, SM107, SM110, SM120 and SM121 with
                              an installed CuTe DSL. fp32, bf16 or fp16;
                              contiguous ``logits``; no ``top_k`` limit; any
                              ``compress_ratio``; ``pre_idx`` accepted and
                              ignored; padded value slots are left unwritten.
                              Decode mode only.
        ``"gvr"``           — GVR (Guess-Verify-Refine) kernel.
                              SM100, SM103 or SM107 with an installed CuTe DSL.
                              fp32, bf16 or fp16; ``num_cols`` a multiple of
                              ``16 // itemsize`` (8 for fp16/bf16, 4 for fp32);
                              ``top_k`` in {512, 1024, 2048};
                              ``compress_ratio`` 1 or 4. Requires a well-formed
                              ``pre_idx``; its contents affect only the speed,
                              never the result. ``load_balance=True`` balances
                              rows of unequal length and caps the batch at 1024
                              requests; ``False`` has no cap and is the better
                              choice when all rows have similar lengths; both
                              are CUDA-graph safe. Padded value slots hold
                              ``-FLT_MAX`` converted to ``dtype``. Decode mode
                              only.
        ``"gvr_2"``         — Self-sampling GVR V2 kernel.
                              SM100, SM103 or SM107 with an installed CuTe DSL.
                              fp32 only; unit inner stride, row stride a
                              multiple of 4 elements (for a single row, the
                              width), 16-byte-aligned base, non-overlapping
                              rows (a row stride wider than ``num_cols`` is
                              fine); ``top_k`` in {512, 1024, 2048}, and in
                              decode mode also {4096, 8192, 16384} (streaming
                              engines, see ``"auto"`` below for the crossover);
                              ``compress_ratio`` 1 or 4; ``pre_idx`` optional,
                              affecting only the speed; ``load_balance``
                              ignored; padded value slots hold
                              ``finfo(float32).min``; NaN ordering is
                              implementation-specific. Decode mode, and the
                              only backend of windowed (prefill) mode. CUDA
                              graphs: a geometry must be compiled before it is
                              captured. Warm up each decode geometry (row
                              count, ``num_cols`` and row stride, ``top_k``,
                              ``next_n``, ``compress_ratio``, hinted or not,
                              and ``max_window_len`` when given)
                              with one eager call on the stream that will
                              capture, and each windowed geometry (row count,
                              ``top_k``, ``absolute_indices`` and the bound:
                              ``max_window_len``, else ``num_cols``) with an
                              eager call or
                              ``flashinfer.topk_varlen.warmup_prefill`` on that
                              stream; ``flashinfer.topk_varlen.prefill_ready``
                              tells whether a windowed geometry would launch
                              without compiling. The warm-up also creates the
                              backend's workspace slab (21 MB per device and
                              CUDA stream) that the graphs captured on that
                              stream share, so those graphs must not be
                              replayed concurrently with each other; graphs
                              captured on different streams never share one. A
                              capture whose geometry or slab is missing raises
                              ``RuntimeError``. Slabs live for the process
                              unless released with
                              ``flashinfer.topk_varlen.release_gvr2_resources(device)``,
                              which synchronizes the device, drops them and
                              returns the bytes freed; graphs captured against
                              them must then be re-captured after a fresh
                              warm-up. A caller-provided ``"gvr2_workspace"``
                              (see ``workspace``) replaces the slab. Paged
                              output (``page_table``) is decode mode only,
                              hint-free (no ``pre_idx``) and indices only (no
                              ``return_values``); ``page_size`` is part of its
                              warm-up key, so warm up each paged geometry with
                              one eager paged call on the capturing stream.
        ``"radix_cutlass"`` — Masked CUTLASS radix top-K.
                              Every GPU FlashInfer supports (SM75 and up).
                              fp32, bf16 or fp16; contiguous ``logits``; no
                              ``top_k`` limit; any ``compress_ratio``;
                              ``pre_idx`` accepted and ignored; padded value
                              slots hold ``0``. Decode mode only.
        ``"radix_filter"``  — Filtered-radix top-K.
                              SM100, SM103 or SM107 with nvidia-cutlass-dsl >=
                              4.8. fp32, bf16 or fp16; any layout (a non-unit
                              inner stride or a base not 32-byte aligned costs
                              a copy); ``1 <= top_k <= 16384``;
                              ``compress_ratio == 1`` only; ``pre_idx``
                              accepted and ignored; nondeterministic ties;
                              padded value slots hold ``-inf``. Decode mode
                              only.
        ``"auto"``          — Automatic selection.
                              Picks among the entries above as described
                              under "Backend selection". For eligible fp32
                              decode calls below 1024 logits rows, ``gvr_2``
                              is preferred from ``num_cols >= 4 * top_k`` for
                              ``top_k=4096`` and ``num_cols >= 5 * top_k`` for
                              ``top_k=8192``. At 1024 logits rows or more,
                              both require ``num_cols >= 8 * top_k`` for
                              priority. Below these thresholds and for
                              ``top_k=16384``, radix backends take priority
                              when available. Warm up each geometry on the stream
                              that will capture the CUDA graph. Warming up
                              on a different stream compiles the kernel but
                              does not create the capture stream's default
                              workspace slab. Alternatively, supply a
                              dedicated ``gvr2_workspace`` after compilation.
    load_balance : bool, optional
        ``"gvr"`` only: chooses between its two kernel paths (see
        ``backend``). Every other backend ignores it. Default ``True``.

    workspace : dict, optional
        Caller-provided scratch buffers, keyed by backend (the ``"gvr_2"``
        slab's lifetime is under ``backend``):

        * ``"gvr"`` with ``load_balance=True``: ``"gvr_order_row"``
          (``int32[M]``, ``M`` the smallest power of 2 in ``[64, 1024]`` that
          is ``>= seq_lens.shape[0]``) and ``"gvr_counters"`` (``int32[2]``);
          without them the path allocates per call, which is safe for any
          concurrency.
        * ``"gvr_2"``: ``"gvr2_workspace"``, a tensor of at least
          ``flashinfer.topk_varlen.kernels.gvr2_topk_host.workspace_bytes()``
          = 20,973,568 bytes, zero-initialized before first use and 16-byte
          aligned (a smaller or misaligned tensor raises ``RuntimeError``);
          it replaces the backend's cached per-stream slab, for decode and
          windowed calls alike.

        A workspace dict must not be shared by launches that can overlap
        (concurrent streams, or graphs replayed concurrently).
    Returns
    -------
    (indices, values) : Tuple[torch.Tensor, Optional[torch.Tensor]]
        Always a 2-tuple. ``indices`` is ``int32[num_rows, top_k]``.
        ``values`` holds the selected logits (same dtype as ``logits``) when
        ``return_values=True``, otherwise ``None``.

    Raises
    ------
    BackendSupportedError
        If ``backend="auto"`` finds no backend whose checks pass for the call
        (which backends serve each mode, and on which GPUs, is under
        ``backend``), or an explicit backend is not registered for the device.
        Admission runs before the argument checks below, so such a call raises
        this error even when a ``ValueError`` condition also holds.
        ``skip_check=True`` bypasses admission, not the argument checks, and
        keeps two refusals that prevent a silently wrong launch: ``row_starts``
        with a backend that does not serve windowed (prefill) mode, and an
        explicit ``"gvr"`` without a hint. With ``backend="auto"`` it still
        selects a backend, so a call that every backend's admission check
        refuses raises this error before the argument checks, as without
        ``skip_check``.
    ValueError
        If ``logits`` / ``seq_lens`` / ``next_n`` violate the shape, dtype or
        grouping contract; if an argument is used outside its mode
        (``next_n``, ``compress_ratio`` or ``pre_idx`` with ``row_starts``;
        ``absolute_indices=True`` without it); if
        ``row_starts`` is not a contiguous 1-D ``int32`` tensor with one entry
        per row, ``max_window_len`` not a positive ``int`` or
        ``absolute_indices`` not a ``bool``; if ``page_table`` comes with
        ``row_starts``, ``pre_idx`` or ``return_values``, is not a contiguous
        2-D ``int32`` tensor with one row per request covering the buffer
        width, or ``page_size`` is given without ``page_table`` or is not a
        power of two up to ``2**30``; if an
        ``out_indices`` /
        ``out_values`` buffer is outside the contract above; or if an explicit
        backend's checker rejects the problem (reported as "Problem size is
        not supported").
    RuntimeError
        Under CUDA-graph capture, when a backend's launcher for the geometry
        is not compiled yet or the capturing stream has no workspace slab
        (the warm-up and slab rules are in that backend's entry under
        ``backend``); or when a caller-passed ``workspace`` buffer fails its
        size or alignment check.

    Warns
    -----
    RuntimeWarning
        ``pre_idx`` was malformed and has been discarded; the call ran
        hint-free.

    Examples
    --------
    Decode mode (the default): one row per request, ``seq_lens`` in KV
    tokens, indices are logits columns.

    >>> import torch, flashinfer
    >>> _ = torch.manual_seed(42)
    >>> B, N, top_k = 32, 8192, 1024
    >>> logits = torch.randn(B, N, dtype=torch.float32, device="cuda")
    >>> seq_lens = torch.randint(top_k + 1, N, (B,), dtype=torch.int32, device="cuda")
    >>> indices, _ = flashinfer.top_k_varlen(logits, seq_lens, top_k)
    >>> for i in range(B):  # every hit is >= the K-th largest valid score
    ...     s = seq_lens[i].item()
    ...     kth = torch.topk(logits[i, :s], top_k).values[-1]
    ...     assert (logits[i, :s][indices[i].long()] < kth).sum() == 0
    >>> # the next step may pass the previous result as a hint
    >>> logits_next = torch.randn(B, N, dtype=torch.float32, device="cuda")
    >>> indices_next, _ = flashinfer.top_k_varlen(logits_next, seq_lens + 1, top_k, pre_idx=indices)

    Decode mode with speculative tokens and KV compression: ``next_n`` rows
    per request (row ``r`` belongs to request ``r // next_n``), one column
    per ``compress_ratio`` KV tokens; ``seq_lens`` stays in tokens and each
    row's column count follows from it (see ``seq_lens``).

    >>> next_n, compress_ratio = 2, 4
    >>> logits_s = torch.randn(B * next_n, N, dtype=torch.float32, device="cuda")
    >>> tokens = torch.randint((top_k + 1) * compress_ratio, N * compress_ratio, (B,), dtype=torch.int32, device="cuda")
    >>> indices_s, _ = flashinfer.top_k_varlen(logits_s, tokens, top_k, next_n=next_n, compress_ratio=compress_ratio)
    >>> for r in range(B * next_n):
    ...     i, t = divmod(r, next_n)
    ...     c = (tokens[i].item() - next_n + t + 1) // compress_ratio  # row r's valid columns
    ...     kth = torch.topk(logits_s[r, :c], top_k).values[-1]
    ...     assert (logits_s[r, :c][indices_s[r].long()] < kth).sum() == 0

    Windowed (prefill) mode: one row per query token of a packed chunk, each
    ranking its own window ``[row_starts[r], row_starts[r] + seq_lens[r])``
    given in columns; ``next_n``, ``compress_ratio`` and ``pre_idx`` are not
    passed (the backends that serve the mode are listed under ``backend``).

    >>> # two requests of L keys each on one packed key axis of 2 * L columns;
    >>> # a request's j-th token (0-based) ranks the request's first j + 1 keys
    >>> R, L, top_k = 2, 2048, 512
    >>> logits_p = torch.randn(R * L, R * L, dtype=torch.float32, device="cuda")
    >>> row_starts = torch.tensor([q * L for q in range(R) for _ in range(L)], dtype=torch.int32, device="cuda")
    >>> seq_lens_p = torch.tensor([j + 1 for _ in range(R) for j in range(L)], dtype=torch.int32, device="cuda")
    >>> local, _ = flashinfer.top_k_varlen(logits_p, seq_lens_p, top_k, row_starts=row_starts, max_window_len=L)
    >>> columns, _ = flashinfer.top_k_varlen(logits_p, seq_lens_p, top_k, row_starts=row_starts, max_window_len=L, absolute_indices=True)
    >>> # the two frames address the same hits: window position + row_starts[r]
    >>> # is the logits column (compared through the selected values: a row's
    >>> # slot order is not fixed, and a tie at the K-th value may go either way)
    >>> hit = local >= 0
    >>> assert torch.equal(hit, columns >= 0)
    >>> v_pos = logits_p.gather(1, torch.where(hit, local + row_starts[:, None], 0).long())
    >>> v_col = logits_p.gather(1, torch.where(hit, columns, 0).long())
    >>> assert torch.equal(v_pos.sort(dim=1).values, v_col.sort(dim=1).values)
    >>> assert local[0].max() == 0 and (local[0] >= 0).sum() == 1  # a 1-key window: one hit, -1 padded
    >>> r = R * L - 1  # the last token of request 1 ranks the request's whole window, columns [L, 2L)
    >>> w = logits_p[r, L : 2 * L]
    >>> assert (w[local[r].long()] < torch.topk(w, top_k).values[-1]).sum() == 0

    See Also
    --------
    flashinfer.top_k : General-purpose radix/clusters top-K (uniform lengths).
    """
    # Real exceptions (not asserts) so every contract below also holds under
    # `python -O`; the API body still runs under skip_check=True.
    if not (isinstance(logits, torch.Tensor) and logits.is_cuda and logits.dim() == 2):
        raise ValueError("logits must be a 2-D CUDA tensor")
    if not (
        isinstance(seq_lens, torch.Tensor)
        and seq_lens.is_cuda
        and seq_lens.dim() == 1
        and seq_lens.dtype == torch.int32
    ):
        raise ValueError(
            "seq_lens must be a 1-D int32 CUDA tensor"
            + (f", got {seq_lens.dtype}" if isinstance(seq_lens, torch.Tensor) else "")
        )
    if row_starts is not None:
        decode_only = [
            name
            for name, value in (
                ("next_n", next_n),
                ("compress_ratio", compress_ratio),
                ("pre_idx", pre_idx),
            )
            if value is not None
        ]
        if decode_only:
            raise ValueError(
                f"{', '.join(decode_only)}: decode-mode argument(s) passed with "
                "row_starts. Windowed (prefill) mode has one length per row, "
                "already in columns, and takes no hint, so next_n, "
                "compress_ratio and pre_idx have no meaning there; do not pass "
                "them, not even at their decode defaults."
            )
    # next_n / compress_ratio default to None so that the refusal above can
    # tell an explicit decode default from an omitted argument; from here on
    # they are the decode-mode ints (None means 1)
    next_n, compress_ratio = _decode_defaults(next_n, compress_ratio)
    # Grouped-row ABI, shared by every backend: row r belongs to sequence
    # r // next_n, so seq_lens must hold exactly one entry per group. Validated
    # here (not in the per-backend checkers) because a violation is a silent
    # device-side OOB read of seq_lens or a wrong grouping in every backend,
    # and the API body still runs under skip_check=True. Real exceptions, not
    # asserts: this must hold under `python -O` too.
    if next_n < 1:
        raise ValueError(f"next_n must be >= 1, got {next_n}")
    if logits.shape[0] != seq_lens.shape[0] * next_n:
        raise ValueError(
            f"logits has {logits.shape[0]} rows but seq_lens has "
            f"{seq_lens.shape[0]} entries with next_n={next_n}: expected "
            f"seq_lens.shape[0] * next_n == logits.shape[0] "
            f"(= {seq_lens.shape[0] * next_n}). Rows are grouped as "
            f"row // next_n -> sequence; for per-row lengths pass next_n=1 "
            f"with one seq_lens entry per row."
        )
    num_rows = logits.shape[0]
    if row_starts is not None:
        # windowed / prefill mode: validated here (every backend's checker
        # already refused it except gvr_2's; the API body still runs under
        # skip_check=True and a bad tensor is a device-side OOB read)
        if not (
            isinstance(row_starts, torch.Tensor)
            and row_starts.is_cuda
            and row_starts.device == logits.device
            and row_starts.dim() == 1
            and row_starts.dtype == torch.int32
            and row_starts.is_contiguous()
        ):
            raise ValueError(
                f"row_starts must be a contiguous 1-D int32 CUDA tensor on {logits.device}"
            )
        if row_starts.shape[0] != num_rows:
            raise ValueError(
                f"row_starts has {row_starts.shape[0]} entries, expected one per "
                f"logits row ({num_rows})"
            )
        if not isinstance(absolute_indices, bool):
            raise ValueError(
                f"absolute_indices must be a bool, got {absolute_indices!r}"
            )
    elif absolute_indices:
        raise ValueError(
            "absolute_indices=True requires row_starts: it selects the index "
            "frame of windowed (prefill) mode, and decode indices are already "
            "columns of logits"
        )
    if max_window_len is not None and (
        isinstance(max_window_len, bool)
        or not isinstance(max_window_len, int)
        or max_window_len < 1
    ):
        raise ValueError(
            f"max_window_len must be a positive int (bound on every seq_lens entry), got {max_window_len!r}"
        )
    if page_table is None and page_size is not None:
        raise ValueError(
            "page_size requires page_table: it is the page granularity of that "
            "table and has no meaning without it; do not pass it, not even 1"
        )
    if page_size is None:
        page_size = 1  # the paged default, resolved before the checks below
    if page_table is not None:
        if not (
            isinstance(page_table, torch.Tensor)
            and page_table.is_cuda
            and page_table.device == logits.device
            and page_table.dim() == 2
            and page_table.dtype == torch.int32
            and page_table.is_contiguous()
        ):
            raise ValueError(
                f"page_table must be a contiguous 2-D int32 CUDA tensor on {logits.device}"
            )
        if page_table.shape[0] * next_n != num_rows:
            raise ValueError(
                f"page_table has {page_table.shape[0]} rows, expected one per request "
                f"({num_rows} rows / next_n={next_n} = {num_rows // next_n})"
            )
        if row_starts is not None:
            raise ValueError(
                "page_table (paged decode output) cannot be combined with row_starts"
            )
        if pre_idx is not None:
            raise ValueError(
                "page_table requires pre_idx=None (hint-free gvr_2 engines)"
            )
        if return_values:
            raise ValueError("page_table cannot be combined with return_values")
        if (
            isinstance(page_size, bool)
            or not isinstance(page_size, int)
            or page_size < 1
            or page_size > (1 << 30)
            or page_size & (page_size - 1)
        ):
            raise ValueError(
                f"page_size must be a power of two in [1, 2**30], got {page_size!r}"
            )
        need = (logits.shape[1] + page_size - 1) // page_size
        if page_table.shape[1] < need:
            raise ValueError(
                f"page_table has {page_table.shape[1]} pages per request but the logits "
                f"width {logits.shape[1]} needs {need} at page_size={page_size}"
            )

    # A malformed hint is discarded, loudly: the call runs hint-free (the
    # checkers above already treated it as absent, so `auto` never selected a
    # hint-consuming backend for it) instead of failing inside a kernel. An
    # explicit backend="gvr"/"gvr_2" request with a malformed hint is refused
    # by its checker when checks run, and by the guard after backend
    # resolution below under skip_check=True.
    if pre_idx is not None:
        problem = _hint_problem(pre_idx, logits, seq_lens, top_k)
        if problem is not None:
            if backend in ("auto", "gvr_2"):
                tail = (
                    "Fix the caller: gvr_2 falls back to its hint-free engines "
                    "(exact, but slower than with a real previous-step hint) and "
                    "gvr cannot run at all without a well-formed hint."
                )
            else:
                tail = (
                    f"backend={backend!r} never consumes the hint; the result is "
                    "unaffected, but fix the caller."
                )
            warnings.warn(
                f"top_k_varlen: pre_idx is malformed ({problem}); the hint is "
                f"DISCARDED and this call runs hint-free (int32[{seq_lens.shape[0]}, "
                f"{top_k}] contiguous CUDA tensor on {logits.device} expected). {tail}",
                RuntimeWarning,
                stacklevel=2,  # attributed to the decorator wrapper; the text names the fix
            )
            pre_idx = None

    # Caller-provided output buffers: every DSL backend writes a compact,
    # 16-byte-aligned [num_rows, top_k] block. Accepted: exactly that shape,
    # or any contiguous buffer holding exactly num_rows * top_k elements
    # (e.g. a flat one), which is viewed to [num_rows, top_k] in place — same
    # storage, no copy, stable CUDA-graph destination. Anything else is a
    # contract violation here rather than a silent re-layout (the gvr_2 host
    # used to pack a wider buffer at stride top_k) or a DSL conversion error.
    def _check_out(name, buf, dt):
        if not (
            isinstance(buf, torch.Tensor)
            and buf.is_cuda
            and buf.device == logits.device
        ):
            raise ValueError(f"{name} must be a CUDA tensor on {logits.device}")
        if buf.dtype != dt:
            raise ValueError(f"{name} must have dtype {dt}, got {buf.dtype}")
        if not buf.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if buf.data_ptr() & 15:
            raise ValueError(f"{name} must be 16-byte aligned (not a shifted view)")
        if tuple(buf.shape) == (num_rows, top_k):
            return buf
        if buf.dim() != 1 or buf.numel() != num_rows * top_k:
            # any other 2-D shape with the right element count (e.g. the
            # transposed shape) would be a silent re-layout: refuse it
            raise ValueError(
                f"{name} must have shape ({num_rows}, {top_k}) or be a 1-D buffer "
                f"of exactly {num_rows * top_k} elements, got {tuple(buf.shape)}"
            )
        return buf.view(num_rows, top_k)

    if out_indices is not None:
        out_indices = _check_out("out_indices", out_indices, torch.int32)
    if return_values and out_values is not None:
        out_values = _check_out("out_values", out_values, logits.dtype)

    if backend == "auto":
        backend = top_k_varlen.suitable_auto_backends[0]
    if (row_starts is not None or page_table is not None) and backend != "gvr_2":
        # reachable under skip_check=True only (every other checker refuses
        # row_starts and page_table): refuse BEFORE dispatch -- a radix / gvr
        # run would silently rank the row prefix [0, seq_len) instead of the
        # window, or return raw columns where physical slots were requested
        raise BackendSupportedError(
            f"backend={backend!r} does not serve windowed (prefill) mode or "
            "paged output, which row_starts and page_table select; use "
            "backend='gvr_2' or 'auto'"
        )
    if pre_idx is None and backend == "gvr":
        # reachable under skip_check=True (the checkers did not run) with a
        # missing or just-discarded hint: refuse here instead of handing None
        # to a kernel host (gvr_2 runs hint-free, see _run_gvr2)
        raise BackendSupportedError(
            f"backend={backend!r} requires a well-formed pre_idx hint "
            f"(int32[{seq_lens.shape[0]}, {top_k}] contiguous CUDA tensor on "
            f"{logits.device}); none is usable for this call"
        )

    if out_indices is None:
        out_indices = torch.empty(
            (num_rows, top_k), dtype=torch.int32, device=logits.device
        )
    if return_values and out_values is None:
        out_values = torch.empty(
            (num_rows, top_k), dtype=logits.dtype, device=logits.device
        )

    if backend == "radix":
        out_i, out_v = _run_radix(
            logits,
            seq_lens,
            top_k,
            next_n,
            compress_ratio,
            return_values,
            out_indices,
            out_values,
        )
    elif backend == "gvr":
        use_lb = bool(load_balance)
        if use_lb:
            out_i, out_v = _run_gvr_lb(
                logits,
                pre_idx,
                seq_lens,
                top_k,
                next_n,
                compress_ratio,
                return_values,
                out_indices,
                out_values,
                order_row=workspace.get("gvr_order_row") if workspace else None,
                counters=workspace.get("gvr_counters") if workspace else None,
            )
        else:
            out_i, out_v = _run_gvr(
                logits,
                pre_idx,
                seq_lens,
                top_k,
                next_n,
                compress_ratio,
                return_values,
                out_indices,
                out_values,
            )
    elif backend == "gvr_2":
        out_i, out_v = _run_gvr2(
            logits,
            pre_idx,
            seq_lens,
            top_k,
            next_n,
            compress_ratio,
            return_values,
            out_indices,
            out_values,
            workspace=workspace,
            row_starts=row_starts,
            max_window_len=max_window_len,
            absolute_indices=absolute_indices,
            page_table=page_table,
            page_size=page_size,
        )
    elif backend == "radix_cutlass":
        out_i, out_v = _run_radix_cutlass(
            logits,
            seq_lens,
            top_k,
            next_n,
            compress_ratio,
            return_values,
            out_indices,
            out_values,
        )
    elif backend == "radix_filter":
        out_i, out_v = _run_radix_filter(
            logits,
            seq_lens,
            top_k,
            next_n,
            compress_ratio,
            return_values,
            out_indices,
            out_values,
        )
    else:
        raise ValueError(
            f"Unknown backend: {backend!r}. "
            f"Expected 'radix', 'gvr', 'gvr_2', 'radix_cutlass', or 'radix_filter'."
        )

    return out_i, out_v
