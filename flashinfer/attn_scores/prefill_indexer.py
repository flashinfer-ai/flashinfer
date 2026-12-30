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

"""Fused fp8 paged-MQA top-k sparse-prefill indexer (SM103).

One call scores and selects: for every prefill query row it scores all
causally visible compressed KV blocks with fp32
``sum_h relu(q_h . k_block)`` over 4 MQA heads of head_dim 128, selects the
top 512 blocks (ties broken by LOWER block index -- a deterministic part of
the contract, not a checker detail), expands each selected block to its 4
token indices, appends the causal tail of the open block, and emits one
packed int32 row per query: ascending valid token indices in columns
0..2050, -1 padding, valid count in column 2051. The output is bitwise
deterministic across runs of any given build.

The kernel is validated per CUDA toolkit, and dispatch refuses to serve
when the current toolkit (``torch.version.cuda``) is not in
``VALIDATED_CUDA_VERSIONS`` (fallback reason ``unvalidated_toolkit``):
behavior under other compilers is measured to differ and is not
guaranteed. On the validated toolkits (nvcc 13.0-13.4, each qualified by
the full per-toolkit validation) the selection matches an
fp32 reference bit-for-bit on every verified row. nvcc 13.0 is served
through a compiled-in workaround: its ptxas optimizer miscompiles the
kernel's warp-specialized tcgen05 UMMA loops (faults at -O3, silently
wrong at -O1, correct at -O0; fixed in 13.1+), so the kernel source
forces ``unroll 1`` on those loops when — and only when — the compiling
nvcc is 13.0. The 13.0 build was validated bit-exact on the full trigger
battery at a measured ~3.5% geomean perf cost on that toolkit only;
13.1+ builds keep the full-speed path and are byte-identical to the
pre-workaround source. Measured under nvcc 12.9 (not validated), the
top-512 set can differ from the reference by a score-TIED boundary block
at the selection threshold (set difference <= 1 block per row, packed
format/causal tail/ordering/count exact) — hence refusal there rather
than a weaker contract.

There is no other FlashInfer path serving this fused contract today:
``fp8_paged_mqa_logits`` + ``FP8MQATopKWrapper`` cover the decode-side
logits and prefill selection over a different (fused) cache layout. The
wrapper's ``backend="specialized"`` route serves aligned multi-request
full prefill through this entry.

Generated-kernel provenance: agent-generated kernel (search-campaign
winner), source-vetted (producer/consumer ordering via CUDA Programmatic
Dependent Launch; exact iterative selection fallback behind every
specialized route) and verified bit-exact against an fp32 reference
per workload row on GB300.
"""

import functools
import os as _os

import torch

from ..jit.fp8_paged_mqa_topk_indexer import (
    gen_fp8_paged_mqa_topk_indexer_module,
)

KILL_SWITCH_ENV = "FLASHINFER_SPECIALIZED_KERNEL_DISABLE"


def _jit_nvcc_release() -> str:
    """Probe the selected compiler, independently of torch's build release."""
    nvcc = _os.environ.get("FLASHINFER_NVCC")
    if nvcc is None:
        from ..jit.cpp_ext import get_cuda_path

        try:
            nvcc = _os.path.join(get_cuda_path(), "bin", "nvcc")
        except (OSError, RuntimeError):
            return ""
    # Default JIT compiler selections are absolute. Cache these stable
    # selections, while resolving relative/bare overrides afresh so PATH
    # precedence and CWD changes retain shutil.which semantics.
    if not _os.path.isabs(nvcc):
        import shutil

        path = shutil.which(nvcc)
        return _probe_nvcc(_os.path.abspath(path)) if path else ""
    try:
        return _probe_nvcc(_resolve_nvcc(nvcc))
    except FileNotFoundError:
        return ""


@functools.lru_cache(maxsize=16)
def _resolve_nvcc(nvcc: str) -> str:
    """Cache absolute selections; missing compilers may be installed later."""
    import shutil

    path = shutil.which(nvcc)
    if path is None:
        # Exceptions are not cached by lru_cache.
        raise FileNotFoundError(nvcc)
    return path


@functools.cache
def _probe_nvcc(path: str) -> str:
    import re
    import subprocess

    try:
        txt = subprocess.run(
            [path, "--version"], capture_output=True, text=True, timeout=30, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ""
    m = re.search(r"\brelease (\d+\.\d+)(?=[,\s]|$)", txt)
    return m.group(1) if m else ""


DISPATCH_STATS = {"specialized": 0, "rejected": 0}
LAST_FALLBACK_REASONS: list = []
_BUILT = {"ready": False}

PACKED_WIDTH = 2052  # 2048 expanded slots + 3 causal-tail slots + count col
BACKENDS = ("specialized",)
# Exact major.minor CUDA releases the kernel is validated on. Dispatch
# refuses off this list; extend it only after re-running the full
# per-toolkit validation (reference exactness + sanitizers on the scored
# regime), as was done for each entry here. 13.0 is validated WITH the
# compiled-in unroll-1 workaround for its ptxas optimizer defect (see the
# module docstring and the kernel source comment): exact on the full
# trigger battery, at ~3.5% geomean perf cost on that toolkit only.
VALIDATED_CUDA_VERSIONS = (
    "13.0",
    "13.1",
    "13.2",
    "13.3",
    "13.4",
)


def _is_validated_release(release) -> bool:
    """Exact major.minor membership in ``VALIDATED_CUDA_VERSIONS``.

    Prefix matching would also accept unmeasured future releases (a 13.10
    starts with "13.1"), so the comparison is on the exact value.
    """
    if not release:
        return False
    return ".".join(str(release).split(".")[:2]) in VALIDATED_CUDA_VERSIONS


def _toolkit_validation_reasons() -> list:
    """The toolkit gates dispatch applies, shared with the tests' skip
    logic: torch's CUDA build AND the nvcc the JIT build would select.
    Returns [] when validated, else the fallback reasons."""
    if not _is_validated_release(torch.version.cuda):
        return [
            "unvalidated_toolkit:cuda_"
            + str(torch.version.cuda)
            + ";validated="
            + ",".join(VALIDATED_CUDA_VERSIONS)
        ]
    _nvcc = _jit_nvcc_release()
    if not _is_validated_release(_nvcc):
        # the nvcc that compiles the JIT module differs from torch's CUDA
        # build and is not a validated toolkit
        return [
            "unvalidated_toolkit:nvcc_"
            + (_nvcc or "unknown")
            + ";validated="
            + ",".join(VALIDATED_CUDA_VERSIONS)
        ]
    return []


@functools.cache
def get_fp8_paged_mqa_topk_indexer_module():
    mod = gen_fp8_paged_mqa_topk_indexer_module().build_and_load()
    # Inspect the object actually returned, including on a disk-cache hit.
    # Missing exports on older objects must fail before publication.
    version = mod.compiled_nvcc_release()
    release = f"{version >> 32}.{version & 0xFFFFFFFF}"
    if release not in VALIDATED_CUDA_VERSIONS:
        raise ValueError(f"unvalidated_toolkit:artifact_nvcc_{release}")
    _BUILT["ready"] = True
    return mod


def _supported_with_reasons(
    qi, ck_cache, cpage_table, cu_seqlens, pos, visible, out, workspace=None
):
    """Guard order: GPU-free (kill switch, dtype, geometry) -> layout ->
    device. Returns [] when servable, else reasons. No device syncs."""
    if _os.environ.get(KILL_SWITCH_ENV, "0") == "1":
        return ["kill_switch:" + KILL_SWITCH_ENV + "=1"]
    _tk = _toolkit_validation_reasons()
    if _tk:
        return _tk
    r = []
    if (
        qi.dim() != 3
        or qi.shape[1] != 4
        or qi.shape[2] != 128
        or qi.dtype != torch.float8_e4m3fn
    ):
        r.append("qi_not_Tx4x128_fp8e4m3")
    if (
        ck_cache.dim() != 4
        or ck_cache.shape[1] != 64
        or ck_cache.shape[2] != 1
        or ck_cache.shape[3] != 128
        or ck_cache.dtype != torch.float8_e4m3fn
    ):
        r.append("ck_cache_not_Px64x1x128_fp8e4m3")
    if cpage_table.dim() != 2 or cpage_table.dtype != torch.int32:
        r.append("cpage_table_not_2d_int32")
    if (
        cu_seqlens.dim() != 1
        or cu_seqlens.dtype != torch.int32
        or (cpage_table.dim() == 2 and cu_seqlens.shape[0] != cpage_table.shape[0] + 1)
    ):
        r.append("cu_seqlens_not_Bplus1_int32")
    # qi.shape[0] is only meaningful once qi's rank is right: return the
    # geometry errors first instead of raising on the shape read.
    if r:
        return r
    if pos.dim() != 1 or pos.dtype != torch.int32 or pos.shape[0] != qi.shape[0]:
        r.append("pos_not_T_int32")
    if (
        visible.dim() != 1
        or visible.dtype != torch.int32
        or visible.shape[0] != qi.shape[0]
    ):
        r.append("visible_not_T_int32")
    if out is not None and (
        out.dtype != torch.int32
        or out.dim() != 2
        or out.shape[0] != qi.shape[0]
        or out.shape[1] != PACKED_WIDTH
        or not out.is_contiguous()
        or out.device != qi.device
    ):
        r.append("out_not_TxPW_int32_contiguous")
    if cpage_table.shape[0] == 0:
        r.append("batch_size_zero")
    for _name, _t in (
        ("qi", qi),
        ("ck_cache", ck_cache),
        ("cpage_table", cpage_table),
        ("cu_seqlens", cu_seqlens),
        ("pos", pos),
        ("visible", visible),
    ):
        if not _t.is_contiguous():
            r.append(_name + "_not_contiguous")
        if _t.device != qi.device:
            r.append(_name + "_device_mismatch")
    for _name, _t in (("qi", qi), ("ck_cache", ck_cache)):
        if _t.data_ptr() % 16:
            r.append(_name + "_not_16B_aligned")
    if out is not None and out.data_ptr() % 16:
        r.append("out_not_16B_aligned")
    if workspace is not None and (
        workspace.dtype != torch.float32
        or not workspace.is_contiguous()
        or workspace.device != qi.device
        or workspace.data_ptr() % 16
    ):
        r.append("workspace_not_fp32_contiguous_16B_aligned_on_qi_device")
    if out is not None:
        _o0 = out.data_ptr()
        _o1 = _o0 + out.numel() * out.element_size()
        for _nm, _t in (
            ("qi", qi),
            ("ck_cache", ck_cache),
            ("cpage_table", cpage_table),
            ("cu_seqlens", cu_seqlens),
            ("pos", pos),
            ("visible", visible),
        ):
            _t0 = _t.data_ptr()
            _t1 = _t0 + _t.numel() * _t.element_size()
            if out.device == _t.device and _o0 < _t1 and _t0 < _o1:
                r.append("out_overlaps_" + _nm)
    if workspace is not None and workspace.numel():
        _w0 = workspace.data_ptr()
        _w1 = _w0 + workspace.numel() * workspace.element_size()
        for _nm, _t in (
            ("qi", qi),
            ("ck_cache", ck_cache),
            ("cpage_table", cpage_table),
            ("cu_seqlens", cu_seqlens),
            ("pos", pos),
            ("visible", visible),
            ("out", out),
        ):
            if _t is None or _t.device != workspace.device:
                continue
            _t0 = _t.data_ptr()
            _t1 = _t0 + _t.numel() * _t.element_size()
            if _w0 < _t1 and _t0 < _w1:
                r.append("workspace_overlaps_" + _nm)
    if r:
        return r
    if qi.device.type != "cuda":
        return ["qi_not_cuda"]
    if torch.cuda.get_device_capability(qi.device) != (10, 3):
        return ["not_sm103"]
    with torch.cuda.device(qi.device):
        if torch.cuda.is_current_stream_capturing() and not _BUILT["ready"]:
            return ["module_not_built_before_graph_capture"]
    return []


def fp8_paged_mqa_topk_indexer_workspace_size(total_q: int, max_cpages: int) -> int:
    """Float32 elements of score workspace a batch uses, or 0.

    A batch whose widest request spans more than 2048 compressed blocks
    (33 pages or more: ``max_cpages * 64 > 2052``) scores into a buffer
    separate from the packed output. Without ``workspace=``
    :func:`fp8_paged_mqa_topk_indexer` takes that buffer from torch's
    allocator for the duration of the call; pass a tensor of this many
    elements to own it instead. Loads the kernel module (one-time build).
    """
    mod = get_fp8_paged_mqa_topk_indexer_module()
    return int(mod.fp8_paged_mqa_topk_indexer_workspace_bytes(total_q, max_cpages)) // 4


def _call_workspace(mod, qi, cpage_table):
    """Score buffer for one call that was given none, or None.

    A torch allocation on the current stream of ``qi``'s device, which is
    the stream the kernels launch on, so it follows torch's usual rule for
    temporaries: the block returns to the caching allocator when the call
    returns and is reused only by later work on the same stream. That
    replaces a stream-ordered allocation and release in the launch code on
    every call. If torch cannot provide the block the launch code is left
    to allocate, which also tolerates failure when no row needs the buffer.
    """
    # Narrow batches score in the packed output (see the size helper).
    if qi.shape[0] == 0 or cpage_table.shape[1] * 64 <= PACKED_WIDTH:
        return None
    elems = (
        int(
            mod.fp8_paged_mqa_topk_indexer_workspace_bytes(
                qi.shape[0], cpage_table.shape[1]
            )
        )
        // 4
    )
    if not elems:
        return None
    try:
        return torch.empty(elems, dtype=torch.float32, device=qi.device)
    except torch.cuda.OutOfMemoryError:
        return None


def fp8_paged_mqa_topk_indexer(
    qi: torch.Tensor,
    ck_cache: torch.Tensor,
    cpage_table: torch.Tensor,
    cu_seqlens: torch.Tensor,
    pos: torch.Tensor,
    visible: torch.Tensor,
    *,
    out: torch.Tensor = None,
    workspace: torch.Tensor = None,
    backend: str = "specialized",
):
    """Score + select + emit in one fused call (see module docstring).

    Parameters
    ----------
    qi : torch.Tensor
        ``(total_q, 4, 128)`` fp8 E4M3 indexer queries, varlen-packed over
        the batch.
    ck_cache : torch.Tensor
        ``(num_cpages, 64, 1, 128)`` fp8 E4M3 compressed keys, paged 64
        blocks per page.
    cpage_table : torch.Tensor
        ``(batch_size, max_cpages)`` int32: compressed block ``b`` of
        request ``r`` lives at paged row
        ``cpage_table[r, b // 64] * 64 + b % 64``.
    cu_seqlens : torch.Tensor
        ``(batch_size + 1,)`` int32 cumulative query lengths.
    pos : torch.Tensor
        ``(total_q,)`` int32. Full prefill only: for every row ``t`` of
        request ``r``, ``pos[t]`` must equal ``t - cu_seqlens[r]``. A
        query window over a cached KV prefix is unsupported: the scorer
        sizes the key extent from the query span. These metadata values
        are caller preconditions, not checked by the Python dispatcher.
    visible : torch.Tensor
        ``(total_q,)`` int32 causally visible compressed-block counts
        (``(pos + 1) // 4`` for standard causal prefill). The tail starts
        at four times the visible block count and ends at ``pos`` or when
        all 2051 token slots are filled, whichever comes first.
    out : torch.Tensor, optional
        ``(total_q, 2052)`` int32 contiguous destination; allocated when
        omitted.
    workspace : torch.Tensor, optional
        Contiguous float32 CUDA scratch on ``qi``'s device with at least
        :func:`fp8_paged_mqa_topk_indexer_workspace_size` elements, used for
        the block scores of batches too wide to score in the packed output.
        The caller keeps it alive, and unshared with any call or captured
        graph that can run at the same time, for as long as this call or a
        graph that captured it can run. When omitted, such a batch takes
        the buffer from torch's allocator for the call, like the ``out``
        allocated when that is omitted: an eager call reuses the cached
        block, and a call captured in a CUDA graph draws from that graph's
        own pool, which lives as long as the graph.
    backend : str
        Only ``"specialized"`` exists for this fused contract. A call the
        allowlist cannot serve raises ``ValueError`` with the fallback
        reasons (there is no stock path to swap to); the kill switch
        ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` makes every call raise.

    Returns
    -------
    torch.Tensor
        ``(total_q, 2052)`` int32 packed rows: ascending selected token
        indices, ``-1`` padding, valid count in column 2051.
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    reasons = _supported_with_reasons(
        qi, ck_cache, cpage_table, cu_seqlens, pos, visible, out, workspace
    )
    LAST_FALLBACK_REASONS[:] = reasons
    if reasons:
        DISPATCH_STATS["rejected"] += 1
        raise ValueError(
            "fp8_paged_mqa_topk_indexer cannot serve this call; "
            f"fallback_reasons={reasons}"
        )
    with torch.cuda.device(qi.device):
        try:
            mod = get_fp8_paged_mqa_topk_indexer_module()
        except Exception as e:
            DISPATCH_STATS["rejected"] += 1
            raise ValueError(
                f"fp8_paged_mqa_topk_indexer: specialized module unavailable ({e}) "
                "and no stock path exists"
            ) from e
        if out is None:
            out = torch.empty(
                (qi.shape[0], PACKED_WIDTH), dtype=torch.int32, device=qi.device
            )
        if workspace is None:
            workspace = _call_workspace(mod, qi, cpage_table)
        if workspace is None:
            mod.fp8_paged_mqa_topk_indexer_run(
                qi, ck_cache, cpage_table, cu_seqlens, pos, visible, out
            )
        else:
            mod.fp8_paged_mqa_topk_indexer_run_ws(
                qi, ck_cache, cpage_table, cu_seqlens, pos, visible, out, workspace
            )
    DISPATCH_STATS["specialized"] += 1
    return out
