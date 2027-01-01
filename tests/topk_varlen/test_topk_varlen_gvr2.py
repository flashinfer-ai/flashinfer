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
"""Tests for the ``gvr_2`` (self-sampling GVR V2) top_k_varlen backend.

Ported from TRT-LLM's ``test_gvr_selfsampling_topk.py`` (PR #17821) onto the
FlashInfer ``top_k_varlen(backend="gvr_2")`` API. The correctness contract is
tie-interchangeable EXACT top-K:

* selected indices unique and inside the row's valid prefix;
* the sorted multiset of gathered values bitwise-equals the sorted
  ``torch.topk`` values (signed zeros normalized via ``+ 0.0``);
* short rows (``n <= top_k``): identity indices ``{0..n-1}`` + ``-1`` tail
  (values tail = ``-FLT_MAX``);
* per-row tails beyond each row's valid prefix are poisoned with ``+3e38`` so
  any out-of-bounds read corrupts the multiset and fails loudly.

The route-dispatch fuzz tests are CPU-only (pure-Python host dispatch).
"""

import math
import threading

import pytest
import torch

try:
    import flashinfer
    from flashinfer.topk_varlen.kernels import gvr2_topk_host as _host
    from flashinfer.utils import get_compute_capability

    _FLASHINFER_AVAILABLE = True
except ImportError:
    _FLASHINFER_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _FLASHINFER_AVAILABLE, reason="flashinfer not importable"
)


def _cute_dsl_available() -> bool:
    import importlib.util

    return (
        importlib.util.find_spec("cutlass") is not None
        and importlib.util.find_spec("cutlass.cute") is not None
    )


def _gvr2_hw_supported() -> bool:
    if not (_FLASHINFER_AVAILABLE and torch.cuda.is_available()):
        return False
    major, minor = get_compute_capability(torch.device("cuda"))
    return (
        flashinfer.top_k_varlen.is_backend_supported("gvr_2", major * 10 + minor)
        and _cute_dsl_available()
    )


_IS_GVR2_CAPABLE = _gvr2_hw_supported()
requires_gvr2 = pytest.mark.skipif(
    not _IS_GVR2_CAPABLE,
    reason="gvr_2 requires datacenter Blackwell (sm_100/103, Rubin sm_107) "
    "+ nvidia-cutlass-dsl",
)

_DEV = "cuda"
_FMIN = -3.4028234663852886e38  # torch.finfo(torch.float32).min


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _round64(n: int) -> int:
    return (n + 63) // 64 * 64


def _row_valid_lens(seq_lens_host, rows, next_n, cr, n_cap):
    """Mirror of the per-row device formula (uncompressed seq_lens in)."""
    out = []
    for r in range(rows):
        n = (seq_lens_host[r // next_n] - next_n + (r % next_n) + 1) // cr
        out.append(min(max(n, 0), n_cap))
    return out


def _make_case(batch_size, n_valid, top_k, seed, hit_ratio=0.6):
    """Batch-uniform case: fp32 randn-2.0 logits, 64-rounded width, poisoned
    tail, hint = 60% true top-K prefix + random valid indices."""
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    npad = _round64(n_valid)
    logits = torch.randn(batch_size, npad, generator=gen, device=_DEV) - 2.0
    logits[:, n_valid:] = 3e38  # poison: an OOB read corrupts the multiset
    k_eff = min(top_k, n_valid)
    ref = torch.topk(logits[:, :n_valid], k_eff, dim=1)
    n_hit = int(k_eff * hit_ratio)
    pre_idx = torch.randint(
        0, n_valid, (batch_size, top_k), generator=gen, device=_DEV, dtype=torch.int32
    )
    pre_idx[:, :n_hit] = ref.indices[:, :n_hit].int()
    seq_lens = torch.full((batch_size,), n_valid, dtype=torch.int32, device=_DEV)
    return logits, seq_lens, pre_idx, ref.values


def _check_exact(logits, indices, n_valid, ref_vals):
    """Tie-aware exactness: unique in-range indices + bitwise value-multiset
    equality (signed zeros normalized)."""
    top_k = indices.shape[1]
    idx64 = indices.to(torch.int64)
    assert int(idx64.min()) >= 0, "negative output index"
    assert int(idx64.max()) < n_valid, "output index past n_valid"
    for row in range(indices.shape[0]):
        assert int(torch.unique(idx64[row]).numel()) == top_k, (
            f"row {row}: duplicate indices"
        )
    got = torch.gather(logits, 1, idx64)
    got_sorted = torch.sort(got + 0.0, dim=1, descending=True).values
    ref_sorted = torch.sort(ref_vals + 0.0, dim=1, descending=True).values
    assert torch.equal(got_sorted, ref_sorted), (
        "top-K value multiset mismatch (inexact or padding read)"
    )


def _check_varlen_rows(logits, indices, n_r, top_k, values=None):
    """Per-row varlen oracle: short rows = identity + -1 tail; long rows =
    tie-aware exact."""
    for r in range(indices.shape[0]):
        n = n_r[r]
        if n <= top_k:
            head = indices[r, :n].to(torch.int64) if n > 0 else None
            if n > 0:
                assert torch.equal(
                    torch.sort(head).values, torch.arange(n, device=_DEV)
                ), f"row {r}: short-path head not a permutation of arange({n})"
            assert bool((indices[r, n:] == -1).all()), f"row {r}: tail not -1"
            if values is not None:
                if n > 0:
                    assert torch.equal(values[r, :n], logits[r, :n]), (
                        f"row {r}: short-path values head"
                    )
                pad = torch.finfo(values.dtype).min  # -FLT_MAX for fp32 values
                assert bool((values[r, n:] == pad).all()), (
                    f"row {r}: values tail not the dtype's most negative finite value"
                )
        else:
            idx = indices[r].to(torch.int64)
            assert int(idx.min()) >= 0 and int(idx.max()) < n, f"row {r}: range"
            assert int(torch.unique(idx).numel()) == top_k, f"row {r}: dups"
            ref = torch.topk(logits[r, :n], top_k).values
            got = torch.sort(
                torch.gather(logits[r], 0, idx) + 0.0, descending=True
            ).values
            assert torch.equal(got, torch.sort(ref + 0.0, descending=True).values), (
                f"row {r} inexact"
            )
            if values is not None:
                assert torch.equal(values[r], torch.gather(logits[r], 0, idx)), (
                    f"row {r}: values mismatch"
                )


def _make_varlen_case(kv, next_n, cr, top_k, seed, msl_c=None):
    """Ragged case in the FlashInfer contract: uncompressed per-request
    seq_lens, compressed-space logits of width msl_c (4-aligned)."""
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    batch = len(kv)
    rows = batch * next_n
    if msl_c is None:
        msl_c = _round64(max(max(kv) // cr, top_k + 1))
    logits = torch.randn(rows, msl_c, generator=gen, device=_DEV) - 2.0
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    n_r = _row_valid_lens(kv, rows, next_n, cr, msl_c)
    for r in range(rows):
        logits[r, n_r[r] :] = 3e38  # per-row poison
    pre_idx = torch.zeros(batch, top_k, dtype=torch.int32, device=_DEV)
    for b in range(batch):
        lo = max(min(n_r[b * next_n : (b + 1) * next_n]), 1)
        pre_idx[b] = torch.randint(
            0, lo, (top_k,), generator=gen, device=_DEV, dtype=torch.int32
        )
    return logits, seq_lens, pre_idx, n_r, msl_c


def _run_gvr2(logits, seq_lens, top_k, pre_idx, **kw):
    """gvr_2 through the public API. Outputs the caller does not pass are
    poisoned first (indices -7, values NaN): the API allocates with torch.empty,
    which can hand back a block already holding a valid answer, so a slot the
    kernel leaves unwritten could otherwise pass the checks."""
    shape = (logits.shape[0], top_k)
    if "out_indices" not in kw:
        kw["out_indices"] = torch.full(
            shape, -7, dtype=torch.int32, device=logits.device
        )
    if kw.get("return_values") and "out_values" not in kw:
        kw["out_values"] = torch.full(
            shape, float("nan"), dtype=logits.dtype, device=logits.device
        )
    return flashinfer.top_k_varlen(
        logits, seq_lens, top_k, pre_idx=pre_idx, backend="gvr_2", **kw
    )


# ---------------------------------------------------------------------------
# batch-uniform exactness (via uniform seq_lens)
# ---------------------------------------------------------------------------

# gate-edge (131075/131076 straddle the K=2048 hint-band gate), small-N floor,
# mid band, deployment-envelope top — from the upstream suite.
_CASES = [
    (512, 4099),
    (512, 65536),
    (512, 262143),
    (1024, 16387),
    (1024, 131072),
    (2048, 4111),
    (2048, 131075),
    (2048, 131076),
    (2048, 262144),
]


@requires_gvr2
@pytest.mark.parametrize("top_k,n_valid", _CASES)
@pytest.mark.parametrize("batch_size", [1, 4])
def test_gvr2_exactness(top_k, n_valid, batch_size):
    seed = n_valid * 31 + top_k + batch_size
    logits, seq_lens, pre_idx, ref_vals = _make_case(batch_size, n_valid, top_k, seed)
    indices, _ = _run_gvr2(logits, seq_lens, top_k, pre_idx)
    _check_exact(logits, indices, n_valid, ref_vals)


_SHORT_CASES = [
    (512, 256),
    (512, 511),
    (512, 512),
    (1024, 64),
    (1024, 1024),
    (2048, 1000),
    (2048, 2047),
    (2048, 2048),
]


@requires_gvr2
@pytest.mark.parametrize("top_k,n_valid", _SHORT_CASES)
@pytest.mark.parametrize("batch_size", [1, 4])
def test_gvr2_short_path(top_k, n_valid, batch_size):
    seed = top_k + n_valid
    logits, seq_lens, pre_idx, _ = _make_case(batch_size, n_valid, top_k, seed)
    indices, values = _run_gvr2(logits, seq_lens, top_k, pre_idx, return_values=True)
    n_r = [n_valid] * batch_size
    _check_varlen_rows(logits, indices, n_r, top_k, values=values)


@requires_gvr2
@pytest.mark.parametrize("top_k,n_valid", [(512, 8192), (1024, 32768)])
def test_gvr2_values_output(top_k, n_valid):
    logits, seq_lens, pre_idx, ref_vals = _make_case(4, n_valid, top_k, seed=42)
    indices, values = _run_gvr2(logits, seq_lens, top_k, pre_idx, return_values=True)
    _check_exact(logits, indices, n_valid, ref_vals)
    assert values is not None and values.dtype == torch.float32
    idx64 = indices.to(torch.int64)
    assert torch.equal(values, torch.gather(logits, 1, idx64))


@requires_gvr2
@pytest.mark.parametrize(
    "hint_kind",
    ["all_zero", "all_same", "all_max", "half_dup", "minus_one_tail", "all_minus_one"],
)
@pytest.mark.parametrize("top_k,n_valid", [(512, 8192), (2048, 131075)])
def test_gvr2_degenerate_hints(hint_kind, top_k, n_valid):
    """Hints steer the sampling ladder but never exactness — degenerate hints
    must not affect the output contract."""
    logits, seq_lens, pre_idx, ref_vals = _make_case(2, n_valid, top_k, seed=7)
    if hint_kind == "all_zero":
        pre_idx.zero_()
    elif hint_kind == "all_same":
        pre_idx.fill_(1234)
    elif hint_kind == "all_max":
        pre_idx.fill_(n_valid - 1)
    elif hint_kind == "half_dup":
        pre_idx[:, top_k // 2 :] = pre_idx[:, : top_k // 2]
    elif hint_kind == "minus_one_tail":
        pre_idx[:, top_k // 2 :] = -1
    elif hint_kind == "all_minus_one":
        pre_idx.fill_(-1)
    indices, _ = _run_gvr2(logits, seq_lens, top_k, pre_idx)
    _check_exact(logits, indices, n_valid, ref_vals)


# ---------------------------------------------------------------------------
# varlen production contract
# ---------------------------------------------------------------------------

_VARLEN_CASES = [
    # (kv, next_n, cr, top_k)
    ([33000, 8200, 300], 1, 1, 512),  # cr1 hetero + short row
    ([131075, 32800, 2000], 1, 4, 512),  # cr4 hetero (compressed index space)
    ([9000, 5001], 2, 1, 512),  # cr1 MTP-2
    ([65540], 4, 4, 1024),  # cr4 MTP-4 (boundary-crossing rows)
    ([40000, 7003], 3, 4, 512),  # cr4 next_n=3 (formula must generalize)
]


@requires_gvr2
@pytest.mark.parametrize("kv,next_n,cr,top_k", _VARLEN_CASES)
@pytest.mark.parametrize("with_values", [False, True])
def test_gvr2_varlen(kv, next_n, cr, top_k, with_values):
    seed = sum(kv) + next_n + cr
    logits, seq_lens, pre_idx, n_r, _ = _make_varlen_case(kv, next_n, cr, top_k, seed)
    indices, values = _run_gvr2(
        logits,
        seq_lens,
        top_k,
        pre_idx,
        next_n=next_n,
        compress_ratio=cr,
        return_values=with_values,
    )
    _check_varlen_rows(logits, indices, n_r, top_k, values=values)


@requires_gvr2
def test_gvr2_zero_kv_slot():
    """kv_len = 0 (evicted CUDA-graph slot) and kv_len < next_n (zero-window)
    rows emit all -1; live rows in the same launch stay exact."""
    for kv, next_n in ([[0, 40000], 2], [[1, 33000], 2], [[3, 65540, 0], 4]):
        top_k = 512
        logits, seq_lens, pre_idx, n_r, _ = _make_varlen_case(
            kv, next_n, 1, top_k, seed=13
        )
        indices, _ = _run_gvr2(
            logits, seq_lens, top_k, pre_idx, next_n=next_n, compress_ratio=1
        )
        _check_varlen_rows(logits, indices, n_r, top_k)


@requires_gvr2
def test_gvr2_launch_modes():
    """Streaming-main SPLIT + TSH-floor domain (16 rows) and BLK=512 wide
    batch (200 rows)."""
    for rows, base, step, top_k in ((16, 40000, 977, 1024), (200, 6000, 64, 512)):
        kv = [base + step * i for i in range(rows)]
        logits, seq_lens, pre_idx, n_r, _ = _make_varlen_case(
            kv, 1, 1, top_k, seed=rows
        )
        indices, _ = _run_gvr2(logits, seq_lens, top_k, pre_idx)
        _check_varlen_rows(logits, indices, n_r, top_k)


@requires_gvr2
def test_gvr2_heterogeneous_lengths_main():
    """304 rows (BLK=256 non-split main) with random per-request lengths
    spanning long/mid/short/n<=k/zero-window; each row checked against its
    own prefix topk. Strongest single portable test from upstream."""
    rows, top_k, msl_c, cr, next_n = 304, 1024, 65536, 4, 1
    gen = torch.Generator(device=_DEV).manual_seed(1000 + rows)
    kv = []
    for i in range(rows):
        m = i % 5
        if m == 0:
            kv.append(
                int(
                    torch.randint(
                        msl_c * cr // 2, msl_c * cr, (1,), generator=gen, device=_DEV
                    )
                )
            )
        elif m == 1:
            kv.append(
                int(
                    torch.randint(
                        top_k * cr + 1,
                        msl_c * cr // 2,
                        (1,),
                        generator=gen,
                        device=_DEV,
                    )
                )
            )
        elif m == 2:
            kv.append(
                int(torch.randint(1, top_k * cr, (1,), generator=gen, device=_DEV))
            )
        elif m == 3:
            kv.append(top_k * cr)  # n == k boundary
        else:
            kv.append(0)  # zero-window
    logits, seq_lens, pre_idx, n_r, _ = _make_varlen_case(
        kv, next_n, cr, top_k, seed=rows, msl_c=msl_c
    )
    indices, _ = _run_gvr2(
        logits, seq_lens, top_k, pre_idx, next_n=next_n, compress_ratio=cr
    )
    _check_varlen_rows(logits, indices, n_r, top_k)


@requires_gvr2
def test_gvr2_noncontiguous_arena_view():
    """Column-sliced logits view (row stride > width, 256-rounded arena — the
    DSL paged-MQA layout) must stay exact; only stride(1)==1 is required."""
    rows, msl, top_k = 8, 8300, 512
    stride = (msl + 255) // 256 * 256
    gen = torch.Generator(device=_DEV).manual_seed(5)
    arena = torch.randn(rows, stride, generator=gen, device=_DEV) - 2.0
    logits = arena[:, :msl]
    assert not logits.is_contiguous()
    kv = [8300, 8000, 6000, 4000, 2000, 513, 512, 100]
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    n_r = _row_valid_lens(kv, rows, 1, 1, msl)
    for r in range(rows):
        logits[r, n_r[r] :] = 3e38
    pre_idx = torch.randint(
        0, 100, (rows, top_k), generator=gen, device=_DEV, dtype=torch.int32
    )
    indices, _ = _run_gvr2(logits, seq_lens, top_k, pre_idx)
    _check_varlen_rows(logits, indices, n_r, top_k)


@requires_gvr2
@pytest.mark.parametrize(
    "rows,msl",
    [
        (16, 131008),  # streaming main, R=9 split
        (256, 8128),  # streaming main, R=1
        (16, 8128),  # register-resident
        (16, 65472),  # clustered register-resident
        (64, 131008),  # cluster split
    ],
)
def test_gvr2_arena_view_oversized_seq_lens(rows, msl):
    """A kv length beyond the logical row width must clamp to the WIDTH, not
    to the arena row stride: on a 256-rounded arena view the columns in
    [width, stride) belong to other data and must never be classified (radix
    parity — ``seq_lens`` is clamped to ``logits.shape[1]``). The arena tail
    is poisoned with +3e38 so a stride-clamped family fails the multiset."""
    top_k = 1024
    stride = (msl + 255) // 256 * 256
    assert stride > msl
    gen = torch.Generator(device=_DEV).manual_seed(11)
    arena = torch.randn(rows, stride, generator=gen, device=_DEV) - 2.0
    arena[:, msl:] = 3e38  # arena tail: outside every row's logical width
    logits = arena[:, :msl]
    assert not logits.is_contiguous()
    kv = [stride + 777 if r % 2 == 0 else msl - 64 * (r % 5) for r in range(rows)]
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    n_r = _row_valid_lens(kv, rows, 1, 1, msl)  # clamps to the width
    for r in range(rows):
        logits[r, n_r[r] :] = 3e38
    pre_idx = torch.randint(
        0, top_k, (rows, top_k), generator=gen, device=_DEV, dtype=torch.int32
    )
    indices, _ = _run_gvr2(logits, seq_lens, top_k, pre_idx)
    _check_varlen_rows(logits, indices, n_r, top_k)


@pytest.mark.skipif(
    not (
        _FLASHINFER_AVAILABLE
        and torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
    ),
    reason="needs two CUDA devices",
)
def test_gvr2_logits_on_non_current_device():
    """Launch with logits on a device that is NOT torch.cuda.current_device():
    the launcher cache key, the DSL compile target and the launch itself must
    all follow the tensor's device — a heterogeneous multi-GPU process must
    never reuse or run an engine compiled for another architecture."""
    if not _cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl not installed")
    cur = torch.cuda.current_device()
    capable = []
    for i in range(torch.cuda.device_count()):
        if i == cur:
            continue
        major, minor = get_compute_capability(torch.device(f"cuda:{i}"))
        if flashinfer.top_k_varlen.is_backend_supported("gvr_2", major * 10 + minor):
            capable.append(i)
    if not capable:
        pytest.skip("no gvr_2-capable device other than the current one")
    dev = torch.device(f"cuda:{capable[0]}")
    rows, n_valid, top_k = 4, 16384, 1024
    gen = torch.Generator(device=dev).manual_seed(3)
    logits = torch.randn(rows, n_valid, generator=gen, device=dev) - 2.0
    seq_lens = torch.full((rows,), n_valid, dtype=torch.int32, device=dev)
    pre_idx = torch.randint(
        0, n_valid, (rows, top_k), generator=gen, device=dev, dtype=torch.int32
    )
    indices, _ = flashinfer.top_k_varlen(
        logits, seq_lens, top_k, pre_idx=pre_idx, backend="gvr_2"
    )
    torch.cuda.synchronize(dev)
    assert indices.device == logits.device
    assert torch.cuda.current_device() == cur, "entry must restore the current device"
    _check_exact(logits, indices, n_valid, torch.topk(logits, top_k, dim=1).values)


@requires_gvr2
def test_gvr2_workspace_override():
    """Caller-provided workspace (multi-stream escape hatch) must agree with
    the default per-(device, stream) slab."""
    kv, top_k = [131075, 32800, 2000], 512
    logits, seq_lens, pre_idx, n_r, _ = _make_varlen_case(kv, 1, 1, top_k, seed=17)
    idx_default, _ = _run_gvr2(logits, seq_lens, top_k, pre_idx)
    ws_bytes = _host.workspace_bytes()
    ws = torch.zeros(ws_bytes, dtype=torch.uint8, device=_DEV)
    idx_ws, _ = _run_gvr2(
        logits, seq_lens, top_k, pre_idx, workspace={"gvr2_workspace": ws}
    )
    _check_varlen_rows(logits, idx_ws, n_r, top_k)
    got_d = torch.sort(
        torch.gather(logits, 1, idx_default.long().clamp_min(0)), dim=1
    ).values
    got_w = torch.sort(
        torch.gather(logits, 1, idx_ws.long().clamp_min(0)), dim=1
    ).values
    assert torch.equal(got_d, got_w)


# ---------------------------------------------------------------------------
# kernel-family admission parity (dispatch tiers) + oracle
# ---------------------------------------------------------------------------


def _launcher_key(
    rows,
    msl_c,
    top_k,
    next_n,
    cr,
    hint_free=False,
    n_env=None,
    page_shift=None,
    bf16=False,
):
    """The varlen launcher cache key of a decode launch. ``n_env`` is the launch
    envelope in columns (default: the buffer width ``msl_c``; a decode
    ``max_window_len`` bound sets it below that); ``page_shift`` is log2 of the
    page size of paged output (None: unpaged); ``bf16`` marks a bf16-logits
    launch (its key carries the bf16 compile mode of the current toggles)."""
    key = (
        rows,
        msl_c,
        top_k,
        msl_c if n_env is None else n_env,
        next_n,
        cr,
        hint_free,
        page_shift,
        _host._arch_token(),
        _host._sm_count(),
        torch.cuda.current_device(),
    )
    if not bf16:
        return key
    return key + ("bf16", _host._v8_layout(_host._bf16_mode(), 0, msl_c))


def _forget_launcher(*key_args, **key_kw):
    """Drop the cached launcher of this key (``_launcher_key``'s arguments) right
    before a launch whose family the test asserts. The cache is process-wide:
    without this, a key an earlier test built would satisfy _assert_family even
    when this launch planned another."""
    _host._VARLEN_CACHE.pop(_launcher_key(*key_args, **key_kw), None)


def _b200_family(family):
    """``family`` on a 148-SM part, where the case tables' plans hold (B200);
    None elsewhere: another SM count may plan the case onto a different family
    that is just as exact, so _assert_family then checks the key only."""
    return family if _host._sm_count() == 148 else None


def _assert_family(
    rows,
    msl_c,
    top_k,
    next_n,
    cr,
    want,
    hint_free=False,
    n_env=None,
    page_shift=None,
    bf16=False,
):
    """The varlen launcher must admit the same family the free route picks.
    Call _forget_launcher with the same key first: the key must then be one
    the launch in between built. ``want`` None checks the key only."""
    key = _launcher_key(
        rows, msl_c, top_k, next_n, cr, hint_free, n_env, page_shift, bf16
    )
    lc = _host._VARLEN_CACHE.get(key)
    assert lc is not None, f"launcher not cached for {key}"
    if want is not None:
        assert lc[0] == want, f"family {lc[0]} != {want} for {key}"


@requires_gvr2
@pytest.mark.parametrize(
    "rows,msl_c,top_k,next_n,cr,family",
    [
        (8, 131072, 1024, 4, 4, "reg_clus"),  # clustered register-resident
        (8, 32768, 2048, 1, 1, "reg_clus"),  # K > BLKC admitted (local), CS=4
        (64, 32768, 2048, 1, 1, "reg_clus"),  # K > BLKC, CS=2, one wave
        (
            4,
            65536,
            2048,
            2,
            1,
            "reg_clus",
        ),  # K > BLKC above 32K, CS=8, next_n rows (one wave on every part)
        (
            100,
            65536,
            512,
            1,
            1,
            "main",
        ),  # unsplit 75-148 row slab: two-CTA (512, 8, 2) regime (local)
        (148, 32768, 2048, 1, 1, "main"),  # same regime, K > 1024 (KPT 4)
        (8, 6144, 512, 1, 4, "reg"),  # register-resident (local VPT=2 rung)
        (8, 8192, 512, 1, 1, "reg"),  # local VPT=2 rung, top of its band
        (256, 8192, 512, 1, 1, "reg"),  # local b > 148 BLK=512 rung (upstream: main)
        (8, 12288, 512, 1, 1, "reg"),  # upstream VPT=4 rung, unchanged
        (8, 3072, 512, 1, 4, "reg"),  # regimg flavor (cached as "reg")
        (64, 131072, 1024, 1, 1, "clus"),  # CS=2 cluster split
        (32, 131072, 1024, 1, 1, "clus"),  # CS=4 cluster split
        (304, 65536, 1024, 1, 1, "main"),  # BLK=256 wide-batch main
    ],
)
def test_gvr2_family_parity_and_oracle(rows, msl_c, top_k, next_n, cr, family):
    assert rows % next_n == 0
    batch = rows // next_n
    gen = torch.Generator(device=_DEV).manual_seed(rows + msl_c)
    kv = [
        int(torch.randint(1, msl_c * cr + 1, (1,), generator=gen, device=_DEV))
        for _ in range(batch)
    ]
    kv[0] = msl_c * cr  # pin the envelope so route sees the full width
    logits, seq_lens, pre_idx, n_r, _ = _make_varlen_case(
        kv, next_n, cr, top_k, seed=rows, msl_c=msl_c
    )
    _forget_launcher(rows, msl_c, top_k, next_n, cr)
    indices, _ = _run_gvr2(
        logits, seq_lens, top_k, pre_idx, next_n=next_n, compress_ratio=cr
    )
    _assert_family(rows, msl_c, top_k, next_n, cr, _b200_family(family))
    _check_varlen_rows(logits, indices, n_r, top_k)


# ---------------------------------------------------------------------------
# clus family: rows far below the launch envelope (solo rows)
# ---------------------------------------------------------------------------

# Live lengths (compressed columns) around the clus boundaries: the short path,
# single warp loads, the solo bound of one BLK * U chunk at U = 4 (16384) and at
# U = 8 (32768) with one float4 past each, ragged n % 4 tails, and rows of
# several chunks.
_CLUS_LIVE_COLS = [256, 512, 513, 1031, 4099]
_CLUS_LIVE_COLS += [16383, 16384, 16385, 32767, 32768, 32769, 32772, 40000, 65541]


@requires_gvr2
@pytest.mark.parametrize("hinted", [False, True], ids=["hint_free", "hinted"])
@pytest.mark.parametrize(
    "rows,msl_c,top_k,next_n,cr",
    [
        (32, 262144, 512, 1, 1),  # CS=4, U=8 (17-32 rows at 1M tokens, c4)
        (64, 262144, 1024, 1, 1),  # CS=2, U=8 (33-74 rows)
        (24, 98304, 512, 1, 1),  # CS=4, U=4
        (48, 131072, 512, 2, 4),  # CS=2, U=8, next_n rows, compressed lengths
    ],
)
def test_gvr2_clus_rows_far_below_envelope(rows, msl_c, top_k, next_n, cr, hinted):
    """The cluster family at a large envelope with EVERY row far below it (no
    row pinned to the envelope): rows of at most one chunk run on rank 0 alone
    (solo), longer rows on the whole cluster. Lengths straddle the solo bound,
    the n % 4 tail and the short path."""
    batch = rows // next_n
    cols = [c for c in _CLUS_LIVE_COLS if c <= msl_c // 2]
    kv = [cols[b % len(cols)] * cr for b in range(batch)]
    logits, seq_lens, pre_idx, n_r, _ = _make_varlen_case(
        kv, next_n, cr, top_k, seed=rows + top_k, msl_c=msl_c
    )
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    _forget_launcher(rows, msl_c, top_k, next_n, cr, hint_free=not hinted)
    _run_gvr2(
        logits,
        seq_lens,
        top_k,
        pre_idx if hinted else None,
        out_indices=out,
        next_n=next_n,
        compress_ratio=cr,
    )
    _assert_family(
        rows, msl_c, top_k, next_n, cr, _b200_family("clus"), hint_free=not hinted
    )
    _check_varlen_rows(logits, out, n_r, top_k)


@requires_gvr2
@pytest.mark.parametrize(
    "pattern",
    [
        "constant",
        "two_values",
        "huge_flood_gt_k",
        "huge_flood_lt_k",
        "quantized4",
        "ramp_up",
        "ramp_down",
    ],
)
@pytest.mark.parametrize("rows", [32, 64])
def test_gvr2_clus_adversarial_short_rows(pattern, rows):
    """Tie floods, two values, quantized levels and huge floods above and below
    K (the cluster family's whole-row degen path), and ramps that put the whole
    top-k at the live row's tail (the last chunk, the ragged n % 4 tail) or
    head, on every kind of clus row in one launch: register-path rows (2,049
    and 4,096 columns), solo rows (16,388 and 32,768: rank 0 alone, CTA
    barriers) and cluster rows (40,000 and 131,072: all ranks)."""
    top_k, msl_c = 1024, 262144
    gen = torch.Generator(device=_DEV).manual_seed(rows + len(pattern))
    logits = _adversarial_logits(pattern, rows, msl_c, top_k, gen)
    cols = [4096, 32768, 40000, 2049, 131072, 16388]
    n_r = [cols[r % len(cols)] for r in range(rows)]
    for r in range(rows):
        logits[r, n_r[r] :] = 3e38  # per-row poison
    seq_lens = torch.tensor(n_r, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    _forget_launcher(rows, msl_c, top_k, 1, 1, hint_free=True)
    _run_gvr2(logits, seq_lens, top_k, None, out_indices=out)
    _assert_family(rows, msl_c, top_k, 1, 1, _b200_family("clus"), hint_free=True)
    _check_varlen_rows(logits, out, n_r, top_k)


@requires_gvr2
@pytest.mark.parametrize("rows", [32, 64])
def test_gvr2_clus_graph_replay_lengths_change(rows):
    """A clus launch captured at a large envelope, replayed with lengths
    changed after capture: register-path rows at capture, then rows up to the
    envelope (every rank busy), then a mix of short, register-path, solo and
    cluster rows, then register-path rows again. Each row's path comes from
    seq_lens at replay time and is never frozen into the graph."""
    top_k, msl = 512, 262144
    gen = torch.Generator(device=_DEV).manual_seed(rows)
    logits = torch.randn(rows, msl, generator=gen, device=_DEV) - 2.0
    phases = [
        [2048 + 97 * r for r in range(rows)],  # capture: register-path rows
        [msl - 13 * r for r in range(rows)],  # up to the envelope: all cluster
        [[300, 513, 8192, 32768, 32772, 70001, msl, 0][r % 8] for r in range(rows)],
        [1000 + 31 * r for r in range(rows)],  # back to register-path rows
    ]
    seq_lens = torch.tensor(phases[0], dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    _forget_launcher(rows, msl, top_k, 1, 1, hint_free=True)
    with torch.cuda.stream(s):  # eager warm-up on the capturing stream
        _run_gvr2(logits, seq_lens, top_k, None, out_indices=out)
    torch.cuda.synchronize()
    _assert_family(rows, msl, top_k, 1, 1, _b200_family("clus"), hint_free=True)
    g = torch.cuda.CUDAGraph()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        _run_gvr2(logits, seq_lens, top_k, None, out_indices=out)
    torch.cuda.current_stream().wait_stream(s)
    for kv in phases:
        n_r = _row_valid_lens(kv, rows, 1, 1, msl)
        seq_lens.copy_(torch.tensor(kv, dtype=torch.int32, device=_DEV))
        logits.copy_(torch.randn(rows, msl, generator=gen, device=_DEV) - 2.0)
        for r in range(rows):
            logits[r, n_r[r] :] = 3e38
        out.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        _check_varlen_rows(logits, out, n_r, top_k)


# ---------------------------------------------------------------------------
# clus family: in-kernel register path (rows that fit one CTA's registers)
# ---------------------------------------------------------------------------


def _clus_reg_cap():
    """Row capacity (columns) of the clus engines' register path: BLK = 1024
    threads x VPT float4s."""
    return 1024 * 4 * _host._CLUS_REG_VPT


def _clus_reg_lengths(n, top_k, msl_c, gen):
    """n compressed row lengths cycling through the clus register band
    (top_k, cap]: k + 1, the cap and its neighbours (cap - 3 has n % 4 == 1),
    random band rows; then short rows (including 0), solo streaming rows and
    cluster rows. None is pinned to the envelope msl_c."""
    cap = _clus_reg_cap()

    def rnd(lo, hi):
        return int(torch.randint(lo, hi + 1, (1,), generator=gen))

    edges = [top_k + 1, top_k + 2, cap - 3, cap, cap + 1]
    kinds = [lambda e=e: e for e in edges] + [
        lambda: rnd(top_k + 1, cap),
        lambda: top_k,
        lambda: rnd(0, top_k - 1),
        lambda: rnd(cap + 2, min(4 * cap, msl_c)),
        lambda: rnd(cap + 2, msl_c),
    ]
    return [kinds[i % len(kinds)]() for i in range(n)]


@requires_gvr2
@pytest.mark.parametrize("hinted", [False, True], ids=["hint_free", "hinted"])
@pytest.mark.parametrize(
    "rows,msl_c,top_k,next_n,cr",
    [
        (32, 262144, 512, 1, 1),  # CS=4, U=8
        (64, 262144, 1024, 1, 1),  # CS=2, U=8
        (24, 98304, 512, 1, 1),  # CS=4, U=4
        (48, 131072, 512, 2, 4),  # CS=2, next_n rows, compressed lengths
    ],
)
def test_gvr2_clus_register_rows(rows, msl_c, top_k, next_n, cr, hinted):
    """Rows of k < n <= the register capacity on a clus launch run the register
    family's body on rank 0 while the other ranks leave; longer rows stream
    (solo or cluster), short rows take the identity path. Every row is exact,
    including the capacity's edges and k + 1."""
    gen = torch.Generator().manual_seed(rows * 7 + top_k)
    targets = _clus_reg_lengths(rows // next_n, top_k, msl_c, gen)
    # kv = t*cr + next_n - 1 gives every row of the request t columns
    kv = [t * cr + next_n - 1 for t in targets]
    logits, seq_lens, pre_idx, n_r, _ = _make_varlen_case(
        kv, next_n, cr, top_k, seed=rows + top_k, msl_c=msl_c
    )
    _forget_launcher(rows, msl_c, top_k, next_n, cr, hint_free=not hinted)
    indices, _ = _run_gvr2(
        logits,
        seq_lens,
        top_k,
        pre_idx if hinted else None,
        next_n=next_n,
        compress_ratio=cr,
    )
    _assert_family(
        rows, msl_c, top_k, next_n, cr, _b200_family("clus"), hint_free=not hinted
    )
    _check_varlen_rows(logits, indices, n_r, top_k)


@requires_gvr2
@pytest.mark.parametrize("rows", [32, 64], ids=["cs4", "cs2"])
@pytest.mark.parametrize(
    "pattern",
    [
        "constant",
        "two_values",
        "quantized4",
        "huge_flood_gt_k",
        "huge_flood_lt_k",
        "ramp_up",
        "ramp_down",
        "posinf",
        "neginf_tail",
    ],
)
def test_gvr2_clus_register_adversarial(rows, pattern):
    """Tie floods, monotone ramps, +inf and an in-window -inf tail inside
    register-path rows of a clus launch (the register body's escape and
    degenerate-bracket arms), hinted and hint-free. Lengths cycle through k + 1,
    half the capacity and the capacity - 3 (n % 4 == 1: the last column outside
    the float4 batch)."""
    top_k, msl_c = 1024, 262144
    cap = _clus_reg_cap()
    band = [top_k + 1, cap // 2 + 5, cap - 3]
    lens = [band[r % len(band)] for r in range(rows)]
    n = max(lens)
    gen = torch.Generator(device=_DEV).manual_seed(rows + len(pattern))
    if pattern == "posinf":
        x = torch.randn(rows, n, generator=gen, device=_DEV) * 2.0
        x[:, 1000] = float("inf")  # inside the first-k bracket window
        for r in range(rows):
            x[r, lens[r] - 2] = float("inf")  # outside it
        x[1::2, 0 : 4 * (top_k + 5) : 4] = float("inf")  # more +inf than K in long rows
    elif pattern == "neginf_tail":
        x = torch.randn(rows, n, generator=gen, device=_DEV)
        for r in range(rows):
            x[r, lens[r] - 1] = float(
                "-inf"
            )  # the tail column, outside the float4 batch
        x[1::2, 500:] = float("-inf")  # odd rows: fewer than K finite values
    else:
        x = _adversarial_logits(pattern, rows, n, top_k, gen)
    logits = torch.full((rows, msl_c), 3e38, device=_DEV)
    for r in range(rows):
        logits[r, : lens[r]] = x[r, : lens[r]]
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=_DEV)
    hint = torch.stack(
        [torch.randint(0, n_, (top_k,), generator=gen, device=_DEV) for n_ in lens]
    ).to(torch.int32)
    for pre_idx in (None, hint):
        out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        _forget_launcher(rows, msl_c, top_k, 1, 1, hint_free=pre_idx is None)
        _run_gvr2(logits, seq_lens, top_k, pre_idx, out_indices=out)
        torch.cuda.synchronize()
        _assert_family(
            rows, msl_c, top_k, 1, 1, _b200_family("clus"), hint_free=pre_idx is None
        )
        _check_varlen_rows(logits, out, lens, top_k)


@requires_gvr2
@pytest.mark.parametrize("rows", [32, 64], ids=["cs4", "cs2"])
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged64"])
def test_gvr2_clus_register_graph_replay(rows, paged):
    """One clus launch captured with every row on the register path, replayed
    after in-place length changes that move rows between the register path,
    solo and cluster streaming and the short path, both ways: the path is chosen
    per row on device, so the captured launch must stay exact for any mix."""
    top_k, msl_c = 512, 262144
    cap = _clus_reg_cap()
    gen = torch.Generator().manual_seed(rows + top_k)
    gdev = torch.Generator(device=_DEV).manual_seed(rows + top_k)
    logits = torch.randn(rows, msl_c, generator=gdev, device=_DEV)
    seq_lens = torch.full((rows,), cap, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    kw = {}
    pages = (msl_c + 63) // 64
    if paged:
        # injective per row, reversed page order, a distinct page range per row
        r_ = torch.arange(rows, device=_DEV).unsqueeze(1)
        p_ = torch.arange(pages, device=_DEV).unsqueeze(0)
        pt = ((pages - 1 - p_) + r_ * pages).to(torch.int32).contiguous()
        kw = dict(page_table=pt, page_size=64)

    def call():
        flashinfer.top_k_varlen(
            logits, seq_lens, top_k, out_indices=out, backend="gvr_2", **kw
        )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        call()  # compile outside capture
    torch.cuda.synchronize()
    assert (
        _host._varlen_launcher(
            rows, msl_c, top_k, msl_c, 1, 1, True, 6 if paged else None
        )[0]
        == "clus"
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        call()
    torch.cuda.synchronize()

    def rnd(lo, hi, m):
        return [int(v) for v in torch.randint(lo, hi + 1, (m,), generator=gen)]

    steps = [
        rnd(top_k + 1, cap, rows),  # register
        rnd(cap + 1, msl_c, rows),  # streaming: solo and cluster rows
        _clus_reg_lengths(rows, top_k, msl_c, gen),  # mixed
        rnd(0, top_k, rows),  # short
        rnd(top_k + 1, cap, rows),  # register again
        rnd(cap + 1, 32768, rows),  # solo streaming after a register step
    ]
    for lens in steps:
        seq_lens.copy_(torch.tensor(lens, dtype=torch.int32, device=_DEV))
        logits.normal_(generator=gdev)
        for r, n in enumerate(lens):
            logits[r, n:] = 3e38  # poison past each row
        out.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        got = out
        if paged:
            # invert the page map back to row-local columns (pads stay -1)
            q = (out.to(torch.int64) >> 6) - torch.arange(rows, device=_DEV).unsqueeze(
                1
            ) * pages
            col = (pages - 1 - q) * 64 + (out.to(torch.int64) & 63)
            got = torch.where(out >= 0, col, out.to(torch.int64)).to(torch.int32)
        _check_varlen_rows(logits, got, lens, top_k)


# ---------------------------------------------------------------------------
# CUDA graph capture / replay
# ---------------------------------------------------------------------------


@requires_gvr2
def test_gvr2_cuda_graph():
    """Warmup → capture → replay with in-place-growing seq_lens, including a
    row crossing the n<=k short-path boundary inside the graph."""
    batch, msl, top_k = 8, 131072, 1024
    gen = torch.Generator(device=_DEV).manual_seed(23)
    logits = torch.randn(batch, msl, generator=gen, device=_DEV) - 2.0
    kv0 = [100000, 65536, 40000, 8000, 2000, 1023, 1024, 131072]
    seq_lens = torch.tensor(kv0, dtype=torch.int32, device=_DEV)
    pre_idx = torch.randint(
        0, 1000, (batch, top_k), generator=gen, device=_DEV, dtype=torch.int32
    )
    out_i = torch.full((batch, top_k), -7, dtype=torch.int32, device=_DEV)

    # warmup on a side stream: JIT + workspace/launcher caches populate
    # outside capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _run_gvr2(logits, seq_lens, top_k, pre_idx, out_indices=out_i)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_gvr2(logits, seq_lens, top_k, pre_idx, out_indices=out_i)

    # Replays must survive BOTH directions of in-place length change (a
    # schedule valid only for growth is a classic replay hazard): grow for a
    # few steps, then shrink back below the short-path boundary.
    deltas = [0, 517, 1034, 1551, -400, -1200]
    for d in deltas:
        kv = [min(max(v + d, 0), msl) for v in kv0]
        seq_lens.copy_(torch.tensor(kv, dtype=torch.int32, device=_DEV))
        logits.copy_(torch.randn(batch, msl, generator=gen, device=_DEV) - 2.0)
        out_i.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        n_r = _row_valid_lens(kv, batch, 1, 1, msl)
        _check_varlen_rows(logits, out_i, n_r, top_k)


@requires_gvr2
def test_gvr2_sm107_verify_capture():
    rows, next_n, k, cr = 298, 2, 2048, 4
    if _host._arch_token() != "sm107" or _host._sm_count() != 212:
        pytest.skip("requires SM107 with 212 SMs")
    width = 1 << 20
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _host.warmup_varlen(
            k,
            width * cr,
            compress_ratio=cr,
            next_n=next_n,
            num_rows_list=(148, rows),
            row_stride=width,
        )
    # The larger batch should reuse the 1024-thread kernel used at 148 rows.
    wide = _launcher_key(148, width, k, next_n, cr, hint_free=True)
    actual = _launcher_key(rows, width, k, next_n, cr, hint_free=True)
    assert _host._VARLEN_CACHE[actual][1] is _host._VARLEN_CACHE[wide][1]
    kv = [width * cr, 123456 * cr, k * cr + 1, 128] * ((rows // next_n + 3) // 4)
    logits, lens, _, valid, _ = _make_varlen_case(
        kv[: rows // next_n], next_n, cr, k, seed=29, msl_c=width
    )
    out = torch.empty((rows, k), dtype=torch.int32, device=_DEV)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _run_gvr2(
            logits, lens, k, None, next_n=next_n, compress_ratio=cr, out_indices=out
        )
    graph.replay()
    _check_varlen_rows(logits, out, valid, k)


@requires_gvr2
def test_gvr2_warmup_then_capture():
    """warmup_varlen must pre-compile the launcher so capture works without an
    eager call at the captured geometry (row_stride pinned to the logits
    width, since FlashInfer's envelope is the logits row width)."""
    batch, msl, top_k = 4, 32768, 512
    _host.warmup_varlen(
        top_k, msl, compress_ratio=1, next_n=1, num_rows_list=(batch,), row_stride=msl
    )
    gen = torch.Generator(device=_DEV).manual_seed(29)
    logits = torch.randn(batch, msl, generator=gen, device=_DEV) - 2.0
    kv = [msl, 20000, 5000, 600]
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    pre_idx = torch.zeros(batch, top_k, dtype=torch.int32, device=_DEV)
    out_i = torch.empty(batch, top_k, dtype=torch.int32, device=_DEV)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_gvr2(logits, seq_lens, top_k, pre_idx, out_indices=out_i)
    g.replay()
    torch.cuda.synchronize()
    _check_varlen_rows(logits, out_i, _row_valid_lens(kv, batch, 1, 1, msl), top_k)


# ---------------------------------------------------------------------------
# rows far shorter than the launch envelope (capacity-sized buffers)
# ---------------------------------------------------------------------------
# A serving stack captures its CUDA graphs on a logits buffer as wide as the
# longest row it may ever hold (the capacity), while the rows of a replay are
# usually far shorter. The launch plan then comes from the capacity and every
# row runs it with its own length. The cases below reach each family's
# capacity plan; the row lengths walk the edges those plans branch on per row
# (top_k, the 2 * top_k small-row sample gate, the 4096 / 8192 / 16384 sample
# caps) and, unlike the family parity cases above, no row is pinned to the
# capacity.

_ENVELOPE_CASES = [
    # rows, capacity (columns), top_k, next_n, cr, family at the capacity
    (100, 131072, 512, 1, 1, "main"),  # one-wave 1024-thread slab
    (148, 262144, 1024, 1, 4, "main"),  # the same at cr=4 (1M-token graph)
    (40, 131072, 2048, 1, 1, "main"),  # K=2048 unsplit slab, 33-74 rows
    (4, 262144, 512, 1, 1, "main"),  # SPLIT slab, R=37
    (8, 1048576, 2048, 1, 1, "main"),  # SPLIT slab, R=18
    (16, 131072, 1024, 2, 1, "main"),  # SPLIT slab, R=9, next_n rows
    (64, 131072, 512, 1, 1, "clus"),  # 2-CTA cluster split
    (24, 262144, 1024, 1, 4, "clus"),  # 4-CTA cluster split
    (8, 65536, 512, 1, 1, "reg_clus"),  # clustered register-resident
    (200, 65536, 512, 1, 1, "main"),  # two-CTA (512, 8, 2) slab
    (320, 32768, 2048, 1, 1, "main"),  # (256, 8, 4) slab
]


def _envelope_cols(batch, cap_c, top_k, seed):
    """Live column counts far below ``cap_c``: the per-row branch edges of the
    streaming plans first, then random counts up to min(cap_c, 32768)."""
    edges = [
        2 * top_k + 1,  # the first count the small-row sample gate admits
        4100,  # just above each sample cap
        8196,
        16388,
        2 * top_k,
        top_k + 1,
        4096,
        8192,
        16384,
        2 * top_k + 4,
        top_k,
        1,
        0,
    ]
    gen = torch.Generator().manual_seed(seed)
    cols = edges[:batch]
    while len(cols) < batch:
        cols.append(int(torch.randint(1, min(cap_c, 32768) + 1, (1,), generator=gen)))
    return cols


def _refill(logits, n_r, gen):
    """New scores in every row, +3e38 poison past each row's live count."""
    logits.copy_(torch.randn(logits.shape, generator=gen, device=_DEV) - 2.0)
    for r, n in enumerate(n_r):
        logits[r, n:] = 3e38


@requires_gvr2
@pytest.mark.parametrize("rows,cap_c,top_k,next_n,cr,family", _ENVELOPE_CASES)
@pytest.mark.parametrize("hinted", [False, True], ids=["hint_free", "hinted"])
def test_gvr2_rows_far_shorter_than_envelope(
    rows, cap_c, top_k, next_n, cr, family, hinted
):
    batch = rows // next_n
    cols = _envelope_cols(batch, cap_c, top_k, seed=rows + cap_c + top_k)
    kv = [c * cr for c in cols]
    logits, seq_lens, pre_idx, n_r, _ = _make_varlen_case(
        kv, next_n, cr, top_k, seed=rows, msl_c=cap_c
    )
    _forget_launcher(rows, cap_c, top_k, next_n, cr, hint_free=not hinted)
    indices, _ = _run_gvr2(
        logits,
        seq_lens,
        top_k,
        pre_idx if hinted else None,
        next_n=next_n,
        compress_ratio=cr,
    )
    _assert_family(
        rows, cap_c, top_k, next_n, cr, _b200_family(family), hint_free=not hinted
    )
    _check_varlen_rows(logits, indices, n_r, top_k)


_REPLAY_CASES = [
    # rows, capacity (columns), top_k, decode bound (tokens), family of the launch
    (100, 131072, 512, None, "main"),  # one-wave 1024-thread slab
    (4, 262144, 1024, None, "main"),  # SPLIT slab, R=37
    (64, 131072, 512, None, "clus"),  # 2-CTA cluster split
    (8, 65536, 2048, None, "reg_clus"),  # clustered register-resident, K > 1024
    (200, 65536, 512, None, "main"),  # two-CTA (512, 8, 2) slab
    (64, 1048576, 512, 16384, "reg"),  # V4.1 c1 buffer, the <= 16K-token graphs
]


@requires_gvr2
@pytest.mark.parametrize("rows,cap_c,top_k,bound,family", _REPLAY_CASES)
@pytest.mark.parametrize("hinted", [False, True], ids=["hint_free", "hinted"])
def test_gvr2_graph_replay_lengths_change_after_capture(
    rows, cap_c, top_k, bound, family, hinted
):
    """One capture at the capacity (or under a decode bound, which plans the
    launch for the bound and which every replay keeps to), then replays whose
    lengths were rewritten in place: all far below the capacity, full-width
    rows mixed with short ones, every row short (identity path, empty rows
    included), and a random draw. Scores are redrawn and the output poisoned
    before each replay."""
    gen = torch.Generator(device=_DEV).manual_seed(rows + top_k)
    hgen = torch.Generator().manual_seed(rows)
    cap = cap_c if bound is None else bound  # the longest row a replay may hold

    def draw():
        return [
            int(torch.randint(0, cap + 1, (1,), generator=hgen)) for _ in range(rows)
        ]

    cols = draw()
    logits = torch.empty(rows, cap_c, device=_DEV)
    _refill(logits, cols, gen)
    seq_lens = torch.tensor(cols, dtype=torch.int32, device=_DEV)
    pre_idx = None
    if hinted:
        pre_idx = torch.randint(
            0, 1000, (rows, top_k), generator=gen, device=_DEV, dtype=torch.int32
        )
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    kw = dict(out_indices=out)
    if bound is not None:
        kw["max_window_len"] = bound
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    _forget_launcher(rows, cap_c, top_k, 1, 1, hint_free=not hinted, n_env=bound)
    with torch.cuda.stream(s):  # eager warm-up on the capturing stream
        _run_gvr2(logits, seq_lens, top_k, pre_idx, **kw)
    torch.cuda.synchronize()
    _assert_family(
        rows,
        cap_c,
        top_k,
        1,
        1,
        _b200_family(family),
        hint_free=not hinted,
        n_env=bound,
    )
    _check_varlen_rows(logits, out, cols, top_k)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        _run_gvr2(logits, seq_lens, top_k, pre_idx, **kw)
    torch.cuda.current_stream().wait_stream(s)
    short = [min(c, cap) for c in _envelope_cols(rows, cap, top_k, seed=rows)]
    mixed = [cap if r % 3 == 0 else c for r, c in enumerate(short)]
    tiny = [(r * 37) % (top_k + 1) for r in range(rows)]
    for cols in (short, mixed, tiny, draw()):
        seq_lens.copy_(torch.tensor(cols, dtype=torch.int32, device=_DEV))
        _refill(logits, cols, gen)
        out.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        _check_varlen_rows(logits, out, cols, top_k)


# ---------------------------------------------------------------------------
# hard rows on the per-row branches of the capacity-sized launches
# ---------------------------------------------------------------------------
# Rows on both edges of the branches a capacity-sized launch takes per row:
# the hint-free small-row sample of the one-CTA-per-row slabs (2k < n <=
# SCAP), the clus rows of at most one BLK * U chunk that run on rank 0 alone
# (n4 <= STEPC) and the first rows past them, and rows at, below and beyond a
# decode bound. The scores drive the sample, the retry ladder and the
# degenerate paths (tie floods, +inf floods and +inf in the sampled head,
# whole -inf rows and rows with fewer than top_k finite scores, denormals,
# ramps); paged output is mapped back through its injective page table and
# checked like the unpaged output. Floods of more +inf than top_k are covered
# separately (test_gvr2_streaming_flood*).
# The two runs patterns put the top scores in runs of 16 adjacent columns, the
# granularity the streaming samples read (8- and 16-value groups), so a few
# groups can land on runs and set a sample rung above the k-th score.

_HARD_PATTERNS = [
    "ties",
    "two_values",
    "posinf_k",
    "posinf_lt_k",
    "posinf_head",
    "neginf_row",
    "neginf_most",
    "denormal",
    "ramp_up",
    "quantized4",
    "runs",
    "runs_half",
]
_PAGED_PATTERNS = ["ties", "posinf_k", "neginf_most"]


def _with_patterns(cases):
    """Every pattern for unpaged output, one tie, +inf and -inf pattern for
    paged output (the last field of each case is its page size)."""
    return [
        (*case, pattern)
        for case in cases
        for pattern in (_HARD_PATTERNS if case[-1] is None else _PAGED_PATTERNS)
    ]


def _hard_logits(pattern, n_r, width, top_k, seed):
    """``pattern`` scores in each row's live prefix, +3e38 poison past it."""
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    x = torch.randn(len(n_r), width, generator=gen, device=_DEV)
    for r, n in enumerate(n_r):
        row = x[r, :n]
        pos = torch.randperm(n, generator=gen, device=_DEV)
        if pattern == "ties":
            row.fill_(1.5)
        elif pattern == "two_values":
            row.copy_((torch.rand(n, generator=gen, device=_DEV) < 0.3) * 3.0 - 1.0)
        elif pattern == "posinf_k":  # the top-k is exactly the +inf set
            row[pos[:top_k]] = float("inf")
        elif pattern == "posinf_lt_k":
            row[pos[: top_k // 4]] = float("inf")
        elif pattern == "posinf_head":  # in the sample's and identity's first lines
            row[:8] = float("inf")
        elif pattern == "neginf_row":
            row.fill_(float("-inf"))
        elif pattern == "neginf_most":  # fewer than top_k finite scores
            row[pos[top_k // 2 :]] = float("-inf")
        elif pattern == "denormal":
            row.mul_(1e-40)
            row[: top_k // 2] = 1e-38
        elif pattern == "ramp_up":  # the top-k is the row's last k columns
            row.copy_(torch.arange(n, device=_DEV, dtype=torch.float32) / max(n, 1))
        elif pattern == "quantized4":
            lv = torch.tensor([-2.0, -0.5, 0.5, 2.0], device=_DEV)
            row.copy_(lv[torch.randint(0, 4, (n,), generator=gen, device=_DEV)])
        elif pattern in ("runs", "runs_half"):  # 2k (k / 2) top scores in runs of 16
            row.mul_(0.1)
            for s in pos[: max(1, top_k // (8 if pattern == "runs" else 32))].tolist():
                e = min(s + 16, n)
                row[s:e] = 4.0 + torch.rand(e - s, generator=gen, device=_DEV)
        elif pattern in ("tail_win", "tail_tie"):
            # one finite score, so the register bodies' bracket (finite scores
            # only) collapses and the row takes their key-space escape; its tail
            # element (the last n % 4 columns, outside the float4 batch) is a
            # winner, or a tie that is kept
            t = n % 4
            body = pos[pos < n - t]
            if pattern == "tail_win":
                # +inf at the tail and at k - t more columns (odd rows k / 2 - t)
                row.fill_(1.5)
                row[n - t :] = float("inf")
                row[body[: (top_k if r % 2 == 0 else top_k // 2) - t]] = float("inf")
            else:
                # -inf except k / 2 +inf and k / 2 + 1 ties at 1.5 for the k / 2
                # slots left (one is dropped): the tail, column 124 (warp 0's lane
                # 31, ordered after the tail's lanes 0-2, so the dropped tie is
                # never the tail's) and random columns
                body = body[body != 124]
                row.fill_(float("-inf"))
                row[body[: top_k // 2]] = float("inf")
                row[body[top_k // 2 : top_k - t]] = 1.5
                row[124] = 1.5
                row[n - t :] = 1.5
        x[r, n:] = 3e38
    return x


def _injective_page_table(batch, width, page_size, which=0):
    """Page table q -> q * pages + (p * mult) % pages (injective per request,
    so paged output maps back to columns) and the inverse map; ``which``
    picks another multiplier coprime to the page count (another table)."""
    pages = (width + page_size - 1) // page_size
    mults = [m for m in (7, 5, 11, 13, 17, 19) if math.gcd(m, pages) == 1]
    mult = mults[which % len(mults)]
    p = torch.arange(pages, device=_DEV, dtype=torch.int64)
    base = torch.arange(batch, device=_DEV, dtype=torch.int64).unsqueeze(1) * pages
    pt = (base + (p * mult) % pages).to(torch.int32).contiguous()

    def unpage(out, next_n):
        shift = page_size.bit_length() - 1
        o = out.to(torch.int64)
        req = (torch.arange(out.shape[0], device=_DEV) // next_n).unsqueeze(1)
        # a slot mapped through another request's row differs from the right one
        # by a multiple of `pages`, which the modulo below would remove: every
        # slot must lie in its own request's pages first
        rel = (o >> shift) - req * pages
        stray = (out >= 0) & ((rel < 0) | (rel >= pages))
        assert not bool(stray.any()), (
            f"{int(stray.sum())} slots outside their request's pages"
        )
        page = rel * pow(mult, -1, pages) % pages
        col = (page << shift) | (o & (page_size - 1))
        return torch.where(out >= 0, col, o).to(torch.int32)

    return pt, unpage


def _run_hard(logits, kv, top_k, n_r, want, next_n=1, cr=1, page_size=None, **kw):
    """One hint-free launch (paged when ``page_size`` is given): family pin,
    then every row exact against its first ``n_r[r]`` columns. Returns the
    launch's cached launcher."""
    rows, width = logits.shape
    extra = {}
    unpage = None
    if page_size is not None:
        pt, unpage = _injective_page_table(rows // next_n, width, page_size)
        extra = dict(page_table=pt, page_size=page_size)
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    bound = kw.get("max_window_len")
    key_kw = dict(
        hint_free=True,
        n_env=None if bound is None else min(bound // cr, width),
        page_shift=None if page_size is None else page_size.bit_length() - 1,
    )
    _forget_launcher(rows, width, top_k, next_n, cr, **key_kw)
    _run_gvr2(
        logits,
        seq_lens,
        top_k,
        None,
        out_indices=out,
        next_n=next_n,
        compress_ratio=cr,
        **extra,
        **kw,
    )
    torch.cuda.synchronize()
    _assert_family(rows, width, top_k, next_n, cr, _b200_family(want), **key_kw)
    _check_varlen_rows(
        logits, out if unpage is None else unpage(out, next_n), n_r, top_k
    )
    return _host._VARLEN_CACHE[_launcher_key(rows, width, top_k, next_n, cr, **key_kw)]


_SAMPLE_GATE_CASES = [
    # rows, width, top_k, SCAP of the slab the width launches, page size; widths
    # below the register-path envelope gate (_MAIN_REG_ENV): from it on, these
    # rows take the in-kernel register path (test_gvr2_main_register_path_*)
    (148, 130944, 512, 16384, None),  # one-wave 1024-thread slab
    (75, 65540, 512, 16384, None),  # the same slab: first rows / first width
    (128, 130944, 1024, 16384, None),  # the same at K = 1024 (aim 7k/4: gate at 2k)
    (64, 130944, 2048, 16384, None),  # K = 2048: the slab from 33 rows on
    (128, 130944, 1024, 16384, 64),  # paged: DSv4 page size
    (149, 65472, 512, 4096, None),  # two-CTA (512, U 8, MINB 2) slab
    (296, 65472, 1024, 4096, None),  # the same at K = 1024 (aim 7k/4)
    (297, 32768, 1024, 4096, None),  # (256, U 8, MINB 4) slab
    (148, 130944, 512, 16384, 128),  # paged: V4.1 page size
    (296, 65472, 1024, 4096, 64),  # paged: DSv4 page size
    (297, 32768, 1024, 4096, 1),  # paged: one token per page
]


@requires_gvr2
@pytest.mark.parametrize(
    "rows,width,top_k,scap,page_size,pattern", _with_patterns(_SAMPLE_GATE_CASES)
)
def test_gvr2_small_row_sample_hard_rows(rows, width, top_k, scap, page_size, pattern):
    """Hint-free rows on both edges of the small-row sample (2k < n <= SCAP),
    of SCAP itself and on the 4k and 8k marks on every one-CTA-per-row slab
    that samples them."""
    assert _main_reg_cap(rows, width, top_k) == 0  # streamed, not register rows
    edges = [2 * top_k + d for d in range(-1, 6)] + [scap + d for d in (-1, 0, 1, 3, 4)]
    edges += [top_k, top_k + 1, 1, 0, scap // 2 + 3, 4 * top_k, 4 * top_k + 1]
    edges += [8192, 8196]
    gen = torch.Generator().manual_seed(rows + width + top_k)
    n_r = [
        edges[r]
        if r < len(edges)
        else int(torch.randint(2 * top_k + 1, scap + 1, (1,), generator=gen))
        for r in range(rows)
    ]
    logits = _hard_logits(pattern, n_r, width, top_k, seed=rows + top_k)
    lc = _run_hard(logits, n_r, top_k, n_r, "main", page_size=page_size)
    if _host._sm_count() == 148:  # the B200 plan samples these rows (sd_en > 0)
        assert lc[3][3] > 0, lc[3]


# Streaming rows whose crossing refine narrows a flood in key space: more than
# top_k copies of +inf, or of a finite score above 2^127, next to a few finite
# scores. The bracket is then infinite (+inf in it) or overflows (the sentinel
# bracket that replaces a collapsed one), so the candidates share one bin and the
# refine's key-space narrowing ranks the staged set from its least key. The bin
# holding the flood's keys could end past 0xFFFFFFFF; the wrapped upper bound
# stopped the descent below them and the row came back with every slot unwritten.
@requires_gvr2
@pytest.mark.parametrize("value", [float("inf"), 3.1e38], ids=["posinf", "huge"])
@pytest.mark.parametrize(
    "rows,width,top_k",
    [(148, 130944, 512), (160, 65472, 512), (75, 65540, 1024), (64, 65536, 2048)],
    ids=["onewave512", "cta512", "onewave1024", "onewave2048"],
)
def test_gvr2_streaming_flood(rows, width, top_k, value):
    """Rows of k + 2 .. 2k + 1 columns, n - 4 copies of the flood value and four
    randn scores, on the one-CTA streaming slabs below the register-path gate
    (1024 threads at K = 512 / 1024 / 2048, 512 threads at K = 512)."""
    gen = torch.Generator(device=_DEV).manual_seed(rows + top_k)
    k = top_k
    lens = [k + 2, 3 * k // 2 + 1, 3 * k // 2 + 7, 2 * k - 1, 2 * k + 1]
    n_r = [lens[r % len(lens)] for r in range(rows)]
    logits = torch.randn(rows, width, generator=gen, device=_DEV)
    for r, n in enumerate(n_r):
        pos = torch.randperm(n, generator=gen, device=_DEV)[: n - 4]
        logits[r, pos] = value
        logits[r, n:] = 3e38
    _run_hard(logits, n_r, top_k, n_r, "main")
    # on a 148-SM B200 these launches carry no register path: the rows streamed
    if _host._sm_count() == 148:
        assert _main_reg_cap(rows, width, top_k) == 0


@requires_gvr2
@pytest.mark.parametrize(
    "rows,width,top_k,lens,family",
    [
        (4, 262144, 512, (140001, 150002, 200003, 262143), "main"),
        (32, 262144, 512, (20001, 40002, 60003, 100003), "clus"),
        (64, 262144, 1024, (20001, 40002, 60003, 100003), "clus"),
    ],
    ids=["split", "clus4", "clus2"],
)
def test_gvr2_streaming_flood_neginf_rows(rows, width, top_k, lens, family):
    """The same refine on streaming rows of the SPLIT and clus engines (longer
    than their register paths): -inf except the first k columns (k - 4 copies of
    +inf and four randn scores, so the hint-free bracket is infinite) and k / 4
    more +inf further out, so the crossing set is the flood and the finite
    scores."""
    gen = torch.Generator(device=_DEV).manual_seed(rows + top_k)
    n_r = [lens[r % len(lens)] for r in range(rows)]
    logits = torch.full((rows, width), float("-inf"), device=_DEV)
    for r, n in enumerate(n_r):
        head = torch.full((top_k,), float("inf"), device=_DEV)
        fin = torch.randn(4, generator=gen, device=_DEV)
        head[torch.randperm(top_k, generator=gen, device=_DEV)[:4]] = fin
        logits[r, :top_k] = head
        far = torch.randperm(n - top_k, generator=gen, device=_DEV)[: top_k // 4]
        logits[r, top_k + far] = float("inf")
        logits[r, n:] = 3e38
    _run_hard(logits, n_r, top_k, n_r, family)


_SOLO_CASES = [
    # rows, width, top_k, next_n, page size; a row of n columns is solo while
    # n // 4 <= STEPC, i.e. up to 4 * STEPC + 3 columns
    (32, 262144, 512, 1, None),  # CS 4, U 8: STEPC 8192
    (64, 262144, 1024, 1, None),  # CS 2, U 8
    (24, 98304, 512, 1, None),  # CS 4, U 4: STEPC 4096
    (48, 131072, 512, 2, None),  # CS 2, U 8, two rows per request
    (32, 262144, 512, 1, 64),  # paged
    (24, 98304, 512, 1, 1),  # paged, one token per page
]


@requires_gvr2
@pytest.mark.parametrize(
    "rows,width,top_k,next_n,page_size,pattern", _with_patterns(_SOLO_CASES)
)
def test_gvr2_clus_solo_hard_rows(rows, width, top_k, next_n, page_size, pattern):
    """clus rows on both sides of the solo bound (rank 0 alone vs the whole
    cluster), short rows and multi-chunk rows, under hard scores."""
    blk, u = _host.route(rows, width, width, top_k, sms=_host._sm_count())["tpl"][:2]
    stepc4 = 4 * blk * u  # columns of one chunk
    cols = [stepc4 + d for d in (-1, 0, 1, 2, 3, 4, 5, 7)]
    cols += [top_k, top_k + 1, 2 * top_k + 1, 4099, 2 * stepc4 + 3, 2 * stepc4 + 4]
    cols += [3 * stepc4 + 1, width, 0]
    # with next_n = 2 the request's rows are one column apart: kv = c + 1
    # gives rows of c and c + 1 columns, straddling the bound at c = 4 STEPC + 3
    kv = [cols[b % len(cols)] + next_n - 1 for b in range(rows // next_n)]
    n_r = _row_valid_lens(kv, rows, next_n, 1, width)
    logits = _hard_logits(pattern, n_r, width, top_k, seed=rows + width)
    _run_hard(logits, kv, top_k, n_r, "clus", next_n=next_n, page_size=page_size)


_SPLIT_DENSE_CASES = [
    # rows, width, top_k, page size: SPLIT launches (K <= 1024 rows of up to 131,075
    # columns, n4 <= 32768, take the 4x denser sample; longer rows the plain one)
    (1, 1048576, 512, None),  # R 120 (B200: clusters of 8)
    (4, 262144, 1024, None),  # R 32 (clusters of 4)
    (16, 524288, 512, None),  # R 8 (clusters of 4)
    (8, 1048576, 512, 128),  # paged: V4.1 page size
    (4, 262144, 1024, 64),  # paged: DSv4 page size
]


@requires_gvr2
@pytest.mark.parametrize(
    "rows,width,top_k,page_size,pattern", _with_patterns(_SPLIT_DENSE_CASES)
)
def test_gvr2_split_dense_sample_rows(rows, width, top_k, page_size, pattern):
    """SPLIT rows on both sides of the dense-sample bound (n4 = 32768) and of
    the register path (16,384 columns), plus multi-tile rows, under hard scores."""
    cols = [131071, 131072, 131075, 131076, 131079, 32768, 16385, 98304, 262144, width]
    n_r = [min(cols[r % len(cols)], width) for r in range(rows)]
    if rows == 1:
        n_r = [131075]
    logits = _hard_logits(pattern, n_r, width, top_k, seed=rows + width + top_k)
    _run_hard(logits, n_r, top_k, n_r, "main", page_size=page_size)


_ONECTA_CASES = [
    # rows, width, top_k, page size: one-CTA-per-row slabs off the big regime
    # (aim 7k/4), at widths that compile the register path in (longer rows stream)
    (160, 262144, 512, None),  # 512 threads, two CTAs per SM
    (160, 262144, 1024, None),
    (160, 163840, 2048, None),  # KPT 4
    (300, 131072, 1024, None),  # 256 threads: no register path, every row streams
    (160, 262144, 512, 64),  # paged: DSv4 page size
    (300, 131072, 512, 128),  # paged: V4.1 page size
]


@requires_gvr2
@pytest.mark.parametrize(
    "rows,width,top_k,page_size,pattern", _with_patterns(_ONECTA_CASES)
)
def test_gvr2_onecta_streamed_rows(rows, width, top_k, page_size, pattern):
    """One-CTA slab rows off the big regime under hard scores: rows just past the
    register path, around the crossover of the 7k/4 aim with sqrt(6 n) (K = 512:
    133,803 columns), multi-tile and full-width rows, and short rows."""
    cols = [8193, 8195, 8199, 16385, 32771, 98304, 133802, 133804, 131075, width]
    cols += [top_k, top_k + 1, 2 * top_k + 1, 0]
    n_r = [min(cols[r % len(cols)], width) for r in range(rows)]
    logits = _hard_logits(pattern, n_r, width, top_k, seed=rows + width + top_k)
    _run_hard(logits, n_r, top_k, n_r, "main", page_size=page_size)


_ONECTA_WAVE_CASES = [
    # rows, width, top_k, page size: the one-wave 1024-thread slab (big regime,
    # R = 1) at K >= 1024 (aim 7k/4), at widths that compile the register path in
    (128, 262144, 1024, None),
    # past the aim's crossover with sqrt(6 n): 535,210 columns
    (80, 540672, 1024, None),
    (64, 262144, 2048, None),  # K = 2048: the slab from 33 rows on (KPT 2)
    (144, 163840, 2048, 64),  # paged: DSv4 page size
]


@requires_gvr2
@pytest.mark.parametrize(
    "rows,width,top_k,page_size,pattern", _with_patterns(_ONECTA_WAVE_CASES)
)
def test_gvr2_onecta_wave_slab_rows(rows, width, top_k, page_size, pattern):
    """The one-wave 1024-thread slab at K >= 1024 aims at 7k/4 (the launch's tail
    scalar) and ranks exactly under hard scores: rows just past the register path,
    32K-column rows and a few columns more, multi-tile and full-width rows, rows
    around the aim's crossover with sqrt(6 n) (K = 1024), and short rows."""
    cols = [16385, 16388, 32768, 32773, 65540, 131077, 535209, 535212, width]
    cols += [top_k, top_k + 1, 2 * top_k + 1, 0]
    n_r = [min(cols[r % len(cols)], width) for r in range(rows)]
    logits = _hard_logits(pattern, n_r, width, top_k, seed=rows + width + top_k)
    lc = _run_hard(logits, n_r, top_k, n_r, "main", page_size=page_size)
    if _host._sm_count() == 148:  # the B200 plan: the one-wave slab
        assert lc[2][5] == 1, lc  # one CTA per row
        assert lc[3][0] == (7 * top_k) // 4, lc[3]  # aim_base


def _r6(n):
    """round(sqrt(6 n)), as the streaming ladders compute it."""
    ri = math.isqrt(6 * n)
    return ri + 1 if 6 * n - ri * ri > ri else ri


def _sampled_runs(n, top_k, family, launcher, rows, cs):
    """Where a streaming family samples a row of n columns, from its in-kernel
    ladder: (start columns of the runs at the sample step and at its two
    neighbours, which absorb the kernel's approximate reciprocals; the starts at
    the step itself; run length; TGT). main reads runs of 8 adjacent values with
    the launcher's ladder scalars, clus runs of 16 with its own (sfac 32, amin
    3k, aim 2k while rows * CS fill at most one wave)."""
    n4 = n >> 2
    scap = launcher[2][3]
    if family == "main":
        aim_base, sfac, amin, _, tsh_en = launcher[3]
        aim = max(aim_base, _r6(n))
        if launcher[2][5] > 1:  # SPLIT parts
            aim = max(aim, amin)
            if tsh_en and n4 <= 32768:  # SPLIT rows of up to 131,075 columns
                sfac *= 4
        run, span = 8, max(n4 >> 1, 1)
    else:
        aim = 2 * top_k if rows * cs <= 148 else (3 * top_k) // 2
        aim = max(aim, _r6(n), 3 * top_k)
        sfac, run, span = 32, 16, max(n4 >> 2, 1)
    aim = max(min(aim, scap >> 1), top_k)
    sel = min(max(sfac * n // aim, 256), n >> 1)
    ss2 = max(span // min(max(sel // run, 1), span), 1)
    tgt = max(aim * (span // ss2) * run // n, 1)
    grid = {
        step: [run * j * step for j in range(span // step)]
        for step in (ss2 - 1, ss2, ss2 + 1)
        if step >= 1
    }
    starts = sorted({c for g in grid.values() for c in g if c < n})
    return starts, grid[ss2], run, tgt


def _run_columns(starts, run, n):
    """Columns of the runs of ``run`` adjacent values at ``starts``, below n."""
    base = torch.tensor(starts, device=_DEV).unsqueeze(1)
    cols = (base + torch.arange(run, device=_DEV)).reshape(-1)
    return cols[cols < n]


def _hint_free_launcher(rows, width, top_k):
    """The cached launcher of an unpaged hint-free decode launch (after a call)."""
    key = (rows, width, top_k, width, 1, 1, True, None)
    return _host._VARLEN_CACHE[
        key + (_host._arch_token(), _host._sm_count(), torch.cuda.current_device())
    ]


_MISS_CASES = [
    # rows, width, top_k, family, page size
    (160, 262144, 512, "main", None),  # one CTA per row, 512 threads
    (160, 163840, 2048, "main", None),
    (300, 131072, 1024, "main", None),  # one CTA per row, 256 threads
    (128, 262144, 1024, "main", None),  # one CTA per row, 1024 threads
    # SPLIT. On B200 both of its slab rows (131,075 and 65,543 columns) are
    # dense-sample rows; its 32,771- and 16,389-column rows take the cluster band.
    (4, 262144, 512, "main", None),
    (32, 262144, 512, "clus", None),  # CS 4: solo and multi-chunk rows
    (64, 262144, 1024, "clus", None),  # CS 2
    (32, 262144, 1024, "clus", 64),  # paged
]


@requires_gvr2
@pytest.mark.parametrize("rows,width,top_k,family,page_size", _MISS_CASES)
def test_gvr2_sampled_rung_misses(rows, width, top_k, family, page_size):
    """Rows whose sampled runs all land on planted high scores. The sample's
    rank-TGT rung then sits far above the k-th score (about 3 TGT values reach
    it) and so does the rank-2 TGT rung, so each streaming family walks its whole
    retry ladder (rung, TSH rung, GMIN floor; SPLIT: its degenerate path), which
    real rows now rarely reach. A self-check keeps the pattern honest if a ladder
    changes."""
    cols = [131075, 32771, 16389, 65543, 98307, width]
    n_r = [min(cols[r % len(cols)], width) for r in range(rows)]
    seq_lens = torch.tensor(n_r, dtype=torch.int32, device=_DEV)
    gen = torch.Generator(device=_DEV).manual_seed(rows + width + top_k)
    # build the launcher first (unpaged; the ladder does not depend on paging)
    warm = torch.randn(rows, width, generator=gen, device=_DEV)
    _run_gvr2(warm, seq_lens, top_k, None)
    launcher = _hint_free_launcher(rows, width, top_k)
    assert launcher[0] == family
    cs = _host.route(rows, width, width, top_k, sms=_host._sm_count())["tpl"][4]
    logits = torch.randn(rows, width, generator=gen, device=_DEV) * 0.1
    for r, n in enumerate(n_r):
        starts, central, run, tgt = _sampled_runs(n, top_k, family, launcher, rows, cs)
        hi = _run_columns(starts, run, n)
        logits[r, hi] = 4.0 + 100.0 * torch.rand(hi.numel(), generator=gen, device=_DEV)
        logits[r, n:] = 3e38
        # self-check at the sample step itself: its TGT-th value keeps < k values
        rung = logits[r, _run_columns(central, run, n)].topk(tgt).values[-1]
        assert int((logits[r, :n] >= rung).sum()) < top_k, f"row {r}: the rung keeps k"
    _run_hard(logits, n_r, top_k, n_r, family, page_size=page_size)


_BOUND_EDGE_CASES = [
    # rows, width, bound (tokens), top_k, cr, next_n, family at the bound
    (16, 1048576, 512, 512, 1, 1, "reg"),  # bound = top_k: every row is short
    (16, 1048576, 513, 512, 1, 1, "reg"),  # bound = top_k + 1
    (16, 262144, 16383, 512, 4, 1, "reg"),  # not a multiple of cr: 4095 columns
    (16, 262144, 16386, 1024, 4, 2, "reg"),  # ... with next_n rows
    (4, 262144, 65536, 1024, 4, 1, "reg"),  # cr 4 on a 1M-token buffer: 16K columns
    (8, 262144, 131072, 512, 4, 1, "reg_clus"),  # ... 32K columns
    (8, 1048576, 65536, 512, 1, 1, "reg_clus"),
    (32, 1048576, 262144, 512, 1, 1, "clus"),  # solo and cluster rows
    (48, 262144, 262147, 512, 4, 3, "clus"),  # 65536 columns, three rows per request
    (128, 1048576, 131072, 512, 1, 1, "main"),  # one-wave slab, sampled band
    (4, 1048576, 262144, 512, 1, 1, "main"),  # SPLIT slab
]


@requires_gvr2
@pytest.mark.parametrize("page_size", [None, 128], ids=["unpaged", "paged128"])
@pytest.mark.parametrize("rows,width,bound,top_k,cr,next_n,family", _BOUND_EDGE_CASES)
def test_gvr2_decode_bound_edges(
    rows, width, bound, top_k, cr, next_n, family, page_size
):
    """Rows at, just below and beyond a decode bound in every family the
    bound selects: requests within it rank in full; longer ones break the
    contract, which leaves their result unspecified, and this pins what gvr_2
    returns for them today (bound >= compress ratio here): the top-k of their
    first ``bound // cr`` columns, never read past the buffer, unpaged and
    paged. Only gvr_2 uses the bound: radix_cutlass ranks every request in
    full."""
    nb = bound // cr
    kv = [bound, bound - 1, bound + 1, 2 * bound, width * cr, bound - cr, 0, 1]
    kv += [(top_k + 1) * cr + next_n - 1, top_k * cr, (2 * top_k + 1) * cr + next_n]
    gen = torch.Generator().manual_seed(rows + bound)
    while len(kv) < rows // next_n:
        kv.append(int(torch.randint(0, bound + 1, (1,), generator=gen)))
    kv = kv[: rows // next_n]
    n_full = _row_valid_lens(kv, rows, next_n, cr, width)
    logits = _hard_logits(
        "two_values" if rows <= 16 else "ties", n_full, width, top_k, seed=bound
    )
    n_r = [min(n, nb) for n in n_full]
    _run_hard(
        logits,
        kv,
        top_k,
        n_r,
        family,
        next_n=next_n,
        cr=cr,
        page_size=page_size,
        max_window_len=bound,
    )
    if page_size is None and next_n == 1 and cr == 4:
        full, _ = flashinfer.top_k_varlen(
            logits,
            torch.tensor(kv, dtype=torch.int32, device=_DEV),
            top_k,
            compress_ratio=cr,
            max_window_len=bound,
            backend="radix_cutlass",
            out_indices=torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV),
        )
        _check_varlen_rows(logits, full, n_full, top_k)


_REPLAY_BOTH_CASES = [
    # rows, width, top_k, bound, page size, short / long live columns, family
    # (the first two below the register-path envelope gate, _MAIN_REG_ENV)
    (148, 130944, 512, None, 128, (513, 1024), (1025, 16388), "main"),  # sample gate
    (296, 65472, 1024, None, 64, (1025, 2048), (2049, 4100), "main"),
    # solo rows at capture, cluster rows at replay
    (32, 262144, 512, None, 1, (513, 32771), (32772, 262144), "clus"),
    (64, 1048576, 512, 16384, 128, (0, 512), (513, 16384), "reg"),  # 16K graph variant
    (32, 1048576, 512, None, 128, (0, 512), (513, 16384), "clus"),  # V4.1 c1 capacity
]


@requires_gvr2
@pytest.mark.parametrize("capture", ["short", "long"])
@pytest.mark.parametrize(
    "rows,width,top_k,bound,page_size,short,long,family", _REPLAY_BOTH_CASES
)
def test_gvr2_graph_replay_both_directions(
    rows, width, top_k, bound, page_size, short, long, family, capture
):
    """Paged output captured on short rows then replayed on long ones, and the
    other way round, then back again and on a mix: the per-row branches come
    from seq_lens at replay time, never from the capture. Each replay also
    rewrites the page table in place."""
    gen = torch.Generator().manual_seed(rows + width)

    def draw(lo_hi):
        return [
            int(torch.randint(lo_hi[0], lo_hi[1] + 1, (1,), generator=gen))
            for _ in range(rows)
        ]

    phases = {"short": draw(short), "long": draw(long)}
    mixed = [
        c if r % 3 else [0, top_k, top_k + 1][r % 9 // 3]
        for r, c in enumerate(draw(long))
    ]
    order = (
        ["long", "short", "mixed", "long"]
        if capture == "short"
        else ["short", "long", "mixed", "short"]
    )
    phases["mixed"] = mixed
    pt, unpage = _injective_page_table(rows, width, page_size)
    logits = torch.empty(rows, width, device=_DEV)
    seq_lens = torch.tensor(phases[capture], dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    kw = dict(out_indices=out, page_table=pt, page_size=page_size)
    if bound is not None:
        kw["max_window_len"] = bound
    logits.copy_(_hard_logits("two_values", phases[capture], width, top_k, seed=1))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    key_kw = dict(hint_free=True, n_env=bound, page_shift=page_size.bit_length() - 1)
    _forget_launcher(rows, width, top_k, 1, 1, **key_kw)
    with torch.cuda.stream(s):  # eager warm-up on the capturing stream
        _run_gvr2(logits, seq_lens, top_k, None, **kw)
    torch.cuda.synchronize()
    _assert_family(rows, width, top_k, 1, 1, _b200_family(family), **key_kw)
    _check_varlen_rows(logits, unpage(out, 1), phases[capture], top_k)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        _run_gvr2(logits, seq_lens, top_k, None, **kw)
    torch.cuda.current_stream().wait_stream(s)
    for i, name in enumerate(order):
        cols = phases[name]
        seq_lens.copy_(torch.tensor(cols, dtype=torch.int32, device=_DEV))
        logits.copy_(
            _hard_logits(_HARD_PATTERNS[i % 3], cols, width, top_k, seed=i + 2)
        )
        pt_i, unpage = _injective_page_table(rows, width, page_size, which=i + 1)
        pt.copy_(pt_i)
        out.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        _check_varlen_rows(logits, unpage(out, 1), cols, top_k)


# ---------------------------------------------------------------------------
# main engines: in-kernel register path for rows far shorter than the envelope
# ---------------------------------------------------------------------------

# (rows, msl_c, top_k, next_n, cr). The decode launch is planned for msl_c (the
# CUDA-graph capacity) and lands on a main engine, while the rows are much
# shorter: SPLIT (1024 threads, R CTAs per row in clusters of 8 or 4: R = 32 / 12
# / 8 / 4 here) or one CTA per row (1024 threads at 128 and 64 rows, 512 threads
# at 160 rows).
# Register rows are <= 16384 columns at 1024 threads and <= 8192 at 512; rows
# up to half that take the VPT 2 body.
_MAIN_REG_SHAPES = [
    (1, 131136, 512, 1, 1),
    (9, 131136, 512, 1, 1),
    (16, 131136, 512, 1, 1),  # every length kind of _band_lengths at K = 512
    (9, 131136, 2048, 1, 1),
    (16, 131136, 1024, 2, 4),
    (32, 131136, 2048, 1, 1),  # K = 2048 keeps SPLIT up to 32 rows
    (128, 131136, 512, 1, 1),
    (64, 131136, 2048, 1, 1),  # K = 2048: one CTA per row from 33 rows
    (160, 65600, 1024, 2, 4),
    (160, 65600, 2048, 1, 1),
]


def _main_reg_cap(rows, msl_c, top_k):
    """Register-path capacity (columns) of the main engine the launcher builds
    for this envelope, from the plan the launcher uses."""
    plan = _host.route_streaming(
        rows, max(msl_c, top_k + 1), msl_c, top_k, force_main=True
    )
    blk = plan["tpl"][0]
    return blk * _host._main_reg_vpt(blk, plan["tpl"][5], msl_c) * 4


# short register-path rows: top_k < n <= 2048 columns (1K-2K-column decode rows),
# which the VPT 2 body ranks like every row of up to BLK * 8 columns (no kernel
# bound sits at 2048)
_NAR_CAP = 2048


def _band_lengths(n, top_k, cap, msl_c, gen):
    """n compressed row lengths cycling through the register band (top_k, cap],
    its edges and the VPT 2 / VPT 4 boundary (cap / 2 and either side), short
    rows (including 0), streaming rows, and k + 2 .. k + 4 (with k + 1, every
    n % 4 of the VPT 2 body's scalar tail lane); none is pinned to the
    envelope msl_c."""

    def rnd(lo, hi):
        return int(torch.randint(lo, hi + 1, (1,), generator=gen))

    kinds = [
        lambda: rnd(top_k + 1, cap),
        lambda: cap,
        lambda: cap + 1,
        lambda: cap // 2,
        lambda: cap // 2 + 1,
        lambda: top_k + 1,
        lambda: top_k,
        lambda: rnd(0, top_k - 1),
        lambda: rnd(cap + 2, msl_c),
        lambda: 0,
        lambda: top_k + 2,
        lambda: top_k + 3,
        lambda: top_k + 4,
        lambda: cap // 2 - 1,
    ]
    return [kinds[i % len(kinds)]() for i in range(n)]


@requires_gvr2
@pytest.mark.parametrize("rows,msl_c,top_k,next_n,cr", _MAIN_REG_SHAPES)
def test_gvr2_main_register_path_short_rows(rows, msl_c, top_k, next_n, cr):
    """Rows far shorter than the launch envelope on the main engines, hinted
    and hint-free: rows that fit the CTA's registers (short and empty rows
    included) take the in-kernel register path, the others stream. Every row is
    exact, including the band edges (cap, cap + 1), the VPT 2 / VPT 4 edge
    (cap / 2 - 1 .. cap / 2 + 1) and k + 1 .. k + 4."""
    cap = _main_reg_cap(rows, msl_c, top_k)
    assert cap > 0
    gen = torch.Generator().manual_seed(rows * 7 + top_k)
    targets = _band_lengths(rows // next_n, top_k, cap, msl_c, gen)
    # kv = t*cr + next_n - 1 gives every row of the request t (or t + rr) columns
    kv = [t * cr + next_n - 1 for t in targets]
    logits, seq_lens, pre_idx, n_r, _ = _make_varlen_case(
        kv, next_n, cr, top_k, seed=rows + top_k, msl_c=msl_c
    )
    for hint_free in (False, True):
        _forget_launcher(rows, msl_c, top_k, next_n, cr, hint_free=hint_free)
        indices, _ = _run_gvr2(
            logits,
            seq_lens,
            top_k,
            None if hint_free else pre_idx,
            next_n=next_n,
            compress_ratio=cr,
        )
        _assert_family(
            rows, msl_c, top_k, next_n, cr, _b200_family("main"), hint_free=hint_free
        )
        _check_varlen_rows(logits, indices, n_r, top_k)


@requires_gvr2
@pytest.mark.parametrize(
    "rows,msl_c",
    [(3, 131136), (9, 131136), (16, 131136), (128, 131136), (160, 65600)],
    ids=["split3", "split9", "split16", "cta1024", "cta512"],
)
@pytest.mark.parametrize(
    "pattern", ["constant", "quantized4", "huge_flood_gt_k", "posinf", "neginf_tail"]
)
@pytest.mark.parametrize("band", ["vpt4", "vpt4_k2048", "narrow"])
def test_gvr2_main_register_path_adversarial(rows, msl_c, pattern, band):
    """Tie floods, +inf and an in-window -inf tail inside register-path rows of a
    main launch (the register body's escape, narrowing fallback and
    degenerate-bracket arms), hinted and hint-free, on the VPT 4 body (K = 1024
    and 2048) and on rows of top_k < n <= 2048 columns (the VPT 2 body), with
    SPLIT launches in clusters of 8 and of 4 (B200: 3 rows; 9 and 16 rows) and one
    CTA per row. Rows of cap - 3 columns put the last column outside the float4
    batch (n % 4 == 1)."""
    top_k = {"vpt4": 1024, "vpt4_k2048": 2048, "narrow": 512}[band]
    n = (_NAR_CAP if band == "narrow" else _main_reg_cap(rows, msl_c, top_k)) - 3
    gen = torch.Generator(device=_DEV).manual_seed(rows + len(pattern))
    if pattern == "posinf":
        x = torch.randn(rows, n, generator=gen, device=_DEV) * 2.0
        x[:, 1000] = float("inf")  # inside the first-k bracket window
        x[:, n - 2] = float("inf")  # outside it
        x[1::2, 0 : 4 * (top_k + 5) : 4] = float("inf")  # more +inf than K
    elif pattern == "neginf_tail":
        x = torch.randn(rows, n, generator=gen, device=_DEV)
        x[:, n - 1] = float("-inf")  # the tail column, outside the float4 batch
        x[1::2, 500:n] = float("-inf")  # odd rows: fewer than K finite values
    else:
        x = _adversarial_logits(pattern, rows, n, top_k, gen)
    logits = torch.full((rows, msl_c), 3e38, device=_DEV)
    logits[:, :n] = x
    seq_lens = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    hint = torch.randint(
        0, n, (rows, top_k), generator=gen, device=_DEV, dtype=torch.int32
    )
    for pre_idx in (None, hint):
        out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        _forget_launcher(rows, msl_c, top_k, 1, 1, hint_free=pre_idx is None)
        _run_gvr2(logits, seq_lens, top_k, pre_idx, out_indices=out)
        torch.cuda.synchronize()
        _assert_family(
            rows, msl_c, top_k, 1, 1, _b200_family("main"), hint_free=pre_idx is None
        )
        _check_varlen_rows(logits, out, [n] * rows, top_k)


@requires_gvr2
@pytest.mark.parametrize(
    "rows,msl_c,top_k",
    [(9, 131136, 512), (32, 131136, 2048), (128, 131136, 512), (160, 65600, 2048)],
    ids=["split9", "split32", "cta1024", "cta512"],
)
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged64"])
def test_gvr2_main_register_path_graph_replay(rows, msl_c, top_k, paged):
    """Capture once with every row on the register path, then replay after
    changing the lengths in place so rows move between the register, streaming
    and short paths in both directions: the path is chosen per row on device,
    so the one captured launch must stay exact for any mix. A register step
    never touches the SPLIT slab, so the streaming step after it must find the
    slab clean."""
    cap = _main_reg_cap(rows, msl_c, top_k)
    gen = torch.Generator().manual_seed(rows + top_k)
    gdev = torch.Generator(device=_DEV).manual_seed(rows + top_k)
    logits = torch.randn(rows, msl_c, generator=gdev, device=_DEV)
    seq_lens = torch.full((rows,), cap, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    kw = {}
    pages = (msl_c + 63) // 64
    if paged:
        # injective per row, reversed page order, a distinct page range per row
        r_ = torch.arange(rows, device=_DEV).unsqueeze(1)
        p_ = torch.arange(pages, device=_DEV).unsqueeze(0)
        pt = ((pages - 1 - p_) + r_ * pages).to(torch.int32).contiguous()
        kw = dict(page_table=pt, page_size=64)

    def call():
        flashinfer.top_k_varlen(
            logits, seq_lens, top_k, out_indices=out, backend="gvr_2", **kw
        )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    key_kw = dict(hint_free=True, page_shift=6 if paged else None)
    _forget_launcher(rows, msl_c, top_k, 1, 1, **key_kw)
    with torch.cuda.stream(s):
        call()  # compile + this stream's workspace slab, outside capture
    torch.cuda.synchronize()
    _assert_family(rows, msl_c, top_k, 1, 1, _b200_family("main"), **key_kw)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        call()
    torch.cuda.synchronize()

    def rnd(lo, hi, m):
        return [int(v) for v in torch.randint(lo, hi + 1, (m,), generator=gen)]

    steps = [
        rnd(top_k + 1, cap, rows),  # register
        rnd(cap + 1, msl_c, rows),  # streaming (the SPLIT slab)
        _band_lengths(rows, top_k, cap, msl_c, gen),  # mixed
        rnd(0, top_k, rows),  # short
        # short register rows (top_k < n <= 2048 columns; K < 2048)
        rnd(top_k + 1, max(top_k + 1, _NAR_CAP), rows),
        rnd(top_k + 1, cap, rows),  # register again
        rnd(cap + 1, msl_c, rows),  # streaming after a register step
        rnd(top_k + 1, _NAR_CAP + 1, rows),  # the same rows up to 2049 columns
    ]
    for lens in steps:
        seq_lens.copy_(torch.tensor(lens, dtype=torch.int32, device=_DEV))
        logits.normal_(generator=gdev)
        for r, n in enumerate(lens):
            logits[r, n:] = 3e38  # poison past each row
        out.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        got = out
        if paged:
            # invert the page map back to row-local columns (pads stay -1)
            q = (out.to(torch.int64) >> 6) - torch.arange(rows, device=_DEV).unsqueeze(
                1
            ) * pages
            col = (pages - 1 - q) * 64 + (out.to(torch.int64) & 63)
            got = torch.where(out >= 0, col, out.to(torch.int64)).to(torch.int32)
        _check_varlen_rows(logits, got, lens, top_k)


# (rows, width, top_k, row lengths, family): launches whose rows all run one
# register body: the 1024-thread VPT 4 body of the SPLIT and one-CTA main engines,
# the SPLIT engines' VPT 2 body, and the register kernel at 512 threads with
# VPT 1 and VPT 4. Each length leaves 1-3 columns past the float4 batch (the tail
# element of threads 0-2).
_TAIL_CASES = [
    (9, 131136, 1024, (16381, 16382, 16383), "main"),
    (128, 131136, 1024, (16381, 16382, 16383), "main"),
    (16, 131136, 512, (2045, 2046, 2047), "main"),
    (16, 2048, 512, (2045, 2046, 2047), "reg"),
    (160, 8192, 512, (8189, 8190, 8191), "reg"),
]


@requires_gvr2
@pytest.mark.parametrize("rows,width,top_k,lens,family", _TAIL_CASES)
@pytest.mark.parametrize("pattern", ["tail_win", "tail_tie"])
@pytest.mark.parametrize("page_size", [None, 64], ids=["unpaged", "paged64"])
def test_gvr2_register_escape_tail_element(
    rows, width, top_k, lens, family, pattern, page_size
):
    """The register bodies' key-space escape places a thread's winners and kept
    ties from two bit masks over its slots and its tail element: rows whose tail
    element is a winner (with exactly k winners on even rows, so no ties are
    placed) or a kept tie, hint-free and (unpaged) hinted."""
    n_r = [lens[r % len(lens)] for r in range(rows)]
    logits = _hard_logits(pattern, n_r, width, top_k, seed=rows + top_k)
    _run_hard(logits, n_r, top_k, n_r, family, page_size=page_size)
    if page_size is None:  # paged output is hint-free only
        gen = torch.Generator(device=_DEV).manual_seed(rows)
        hint = torch.randint(
            0, min(lens), (rows, top_k), generator=gen, device=_DEV, dtype=torch.int32
        )
        seq_lens = torch.tensor(n_r, dtype=torch.int32, device=_DEV)
        out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        _forget_launcher(rows, width, top_k, 1, 1)
        _run_gvr2(logits, seq_lens, top_k, hint, out_indices=out)
        torch.cuda.synchronize()
        _assert_family(rows, width, top_k, 1, 1, _b200_family(family))
        _check_varlen_rows(logits, out, n_r, top_k)


# ---------------------------------------------------------------------------
# rows of at most top_k columns, on every family
# ---------------------------------------------------------------------------

# (rows, width, top_k, next_n, cr, family): launches planned for `width` columns
# (a CUDA-graph capacity) on each engine family the decode launcher builds: the
# register kernel (256 and 512 threads, several output positions per thread), the
# clustered register kernel (8 and 2 ranks), clus (4 and 2 ranks), SPLIT main (16
# and 32 CTAs per row in clusters of 4; K = 2048: two positions per thread), and
# main with one CTA per row at 1024 threads (with the register path compiled in,
# and below its envelope gate), 512 and 256 threads.
_SHORT_SHAPES = [
    (4, 1024, 1024, 1, 1, "reg"),
    (4, 2048, 2048, 2, 1, "reg"),
    (8, 32768, 1024, 2, 4, "reg_clus"),
    (64, 32768, 2048, 1, 1, "reg_clus"),
    (32, 262144, 1024, 2, 4, "clus"),
    (64, 262144, 512, 1, 1, "clus"),
    (8, 262144, 1024, 1, 1, "main"),
    (4, 1048576, 2048, 2, 1, "main"),
    (128, 262144, 1024, 2, 4, "main"),
    (128, 130944, 512, 1, 1, "main"),
    (160, 262144, 1024, 1, 1, "main"),
    (300, 65536, 2048, 2, 1, "main"),
]


def _short_kv(batch, top_k, next_n, cr, gen):
    """Per-request kv lengths whose rows all have at most top_k columns: empty
    requests, one token, a last row of exactly top_k and of top_k - 1 columns,
    and random lengths below that."""
    hi = top_k * cr + cr - 1  # the request's last row gets exactly top_k columns
    kinds = [0, 1, hi, hi - cr, None]
    return [
        int(torch.randint(0, hi + 1, (1,), generator=gen))
        if kinds[q % len(kinds)] is None
        else kinds[q % len(kinds)]
        for q in range(batch)
    ]


def _short_expected(n_r, top_k, next_n, pt=None, page_size=None):
    """Rows of n <= top_k columns: columns 0..n-1 (paged: their KV slots
    page_table[q, c // page_size] * page_size + c % page_size), then -1."""
    rows = len(n_r)
    col = torch.arange(top_k, device=_DEV)
    exp = torch.full((rows, top_k), -1, dtype=torch.int64, device=_DEV)
    for r, n in enumerate(n_r):
        c = col[:n]
        if pt is not None:
            c = (
                pt[r // next_n].to(torch.int64)[c // page_size] * page_size
                + c % page_size
            )
        exp[r, :n] = c
    return exp.to(torch.int32)


def _short_case(rows, width, top_k, next_n, cr, page_size, seed):
    gen = torch.Generator().manual_seed(seed)
    kv = _short_kv(rows // next_n, top_k, next_n, cr, gen)
    logits, seq_lens, pre_idx, n_r, _ = _make_varlen_case(
        kv, next_n, cr, top_k, seed=seed, msl_c=width
    )
    assert max(n_r) <= top_k and min(n_r) == 0
    kw = {}
    pt = None
    if page_size is not None:
        # one distinct random physical page per (request, page)
        gdev = torch.Generator(device=_DEV).manual_seed(seed)
        pages = (width + page_size - 1) // page_size
        pt = torch.stack(
            [
                torch.randperm(4 * pages + 7, generator=gdev, device=_DEV)[:pages]
                for _ in range(rows // next_n)
            ]
        ).to(torch.int32)
        kw = dict(page_table=pt, page_size=page_size)
    return logits, seq_lens, pre_idx, n_r, pt, kw


def _sorted_rows(t):
    return torch.sort(t, dim=1).values


@requires_gvr2
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged64"])
@pytest.mark.parametrize("rows,width,top_k,next_n,cr,family", _SHORT_SHAPES)
def test_gvr2_short_rows_every_family(rows, width, top_k, next_n, cr, family, paged):
    """Every row at most top_k columns (empty, 1, top_k - 1 and top_k columns
    included), on every engine family: each row comes back as its columns
    (paged: their KV slots) and -1 padding, hinted and hint-free (paged:
    hint-free). The row's first CTA writes all top_k positions (the output
    starts poisoned) while its other CTAs (SPLIT parts, cluster ranks) leave."""
    page_size = 64 if paged else None
    logits, seq_lens, pre_idx, n_r, pt, kw = _short_case(
        rows, width, top_k, next_n, cr, page_size, seed=rows + top_k
    )
    exp = _short_expected(n_r, top_k, next_n, pt, page_size)
    for hint_free in (True, False) if not paged else (True,):
        out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        _forget_launcher(
            rows,
            width,
            top_k,
            next_n,
            cr,
            hint_free=hint_free,
            page_shift=6 if paged else None,
        )
        _run_gvr2(
            logits,
            seq_lens,
            top_k,
            None if hint_free else pre_idx,
            next_n=next_n,
            compress_ratio=cr,
            out_indices=out,
            **kw,
        )
        torch.cuda.synchronize()
        _assert_family(
            rows,
            width,
            top_k,
            next_n,
            cr,
            _b200_family(family),
            hint_free=hint_free,
            page_shift=6 if paged else None,
        )
        assert torch.equal(_sorted_rows(out), _sorted_rows(exp))


@requires_gvr2
@pytest.mark.parametrize("page_size", [1, 128])
@pytest.mark.parametrize(
    "rows,width,top_k,next_n,cr,family",
    [_SHORT_SHAPES[i] for i in (0, 4, 6, 8, 10)],
    ids=["reg", "clus", "split", "cta1024", "cta512"],
)
def test_gvr2_short_rows_page_sizes(rows, width, top_k, next_n, cr, family, page_size):
    """The paged short-row output with one column per page (every position its
    own table entry) and with pages wider than a warp's positions."""
    logits, seq_lens, _, n_r, pt, kw = _short_case(
        rows, width, top_k, next_n, cr, page_size, seed=rows + page_size
    )
    _forget_launcher(
        rows,
        width,
        top_k,
        next_n,
        cr,
        hint_free=True,
        page_shift=page_size.bit_length() - 1,
    )
    out, _ = _run_gvr2(
        logits, seq_lens, top_k, None, next_n=next_n, compress_ratio=cr, **kw
    )
    _assert_family(
        rows,
        width,
        top_k,
        next_n,
        cr,
        _b200_family(family),
        hint_free=True,
        page_shift=page_size.bit_length() - 1,
    )
    exp = _short_expected(n_r, top_k, next_n, pt, page_size)
    assert torch.equal(_sorted_rows(out), _sorted_rows(exp))


@requires_gvr2
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged64"])
@pytest.mark.parametrize(
    "rows,width,top_k,next_n,cr,family",
    # the register kernel at a width with room for rows longer than top_k
    # (1024 threads, two positions per thread), then the other families
    [(4, 8192, 2048, 2, 1, "reg")] + [_SHORT_SHAPES[i] for i in (2, 4, 7, 8, 9, 11)],
    ids=[
        "reg",
        "regclus",
        "clus",
        "split",
        "cta1024",
        "cta1024_streaming",
        "cta256",
    ],
)
def test_gvr2_short_rows_graph_replay(rows, width, top_k, next_n, cr, family, paged):
    """Capture with every row at most top_k columns, then rewrite the lengths in
    place and replay: longer rows, empty rows, short rows again, and a mix. The
    path is chosen per row on device, so the one captured launch must stay exact
    in both directions (and a SPLIT row that left at the top must leave its
    slab clean for the next long row)."""
    page_size = 64 if paged else None
    logits, seq_lens, _, n_r, pt, kw = _short_case(
        rows, width, top_k, next_n, cr, page_size, seed=rows + 3
    )
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)

    def call():
        _run_gvr2(
            logits,
            seq_lens,
            top_k,
            None,
            next_n=next_n,
            compress_ratio=cr,
            out_indices=out,
            **kw,
        )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    _forget_launcher(
        rows,
        width,
        top_k,
        next_n,
        cr,
        hint_free=True,
        page_shift=6 if paged else None,
    )
    with torch.cuda.stream(s):
        call()  # compile + this stream's workspace slab, outside capture
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        call()
    torch.cuda.synchronize()
    _assert_family(
        rows,
        width,
        top_k,
        next_n,
        cr,
        _b200_family(family),
        hint_free=True,
        page_shift=6 if paged else None,
    )

    gen = torch.Generator().manual_seed(rows)
    batch = rows // next_n
    hi = width * cr

    def rnd(lo, m):
        return [int(v) for v in torch.randint(lo, hi + 1, (m,), generator=gen)]

    steps = [
        _short_kv(batch, top_k, next_n, cr, gen),  # as captured: every row short
        rnd(top_k * cr + cr + next_n, batch),  # every row longer than top_k
        [0] * batch,  # every row empty
        _short_kv(batch, top_k, next_n, cr, gen),  # short again
        # a mix: every other request ends on a row of exactly top_k columns
        [kv if q % 2 else top_k * cr + cr - 1 for q, kv in enumerate(rnd(0, batch))],
        _short_kv(batch, top_k, next_n, cr, gen),  # short after a mix
    ]
    gdev = torch.Generator(device=_DEV).manual_seed(rows)
    for kv in steps:
        seq_lens.copy_(torch.tensor(kv, dtype=torch.int32, device=_DEV))
        n_r = _row_valid_lens(kv, rows, next_n, cr, width)
        logits.normal_(generator=gdev)
        for r, n in enumerate(n_r):
            logits[r, n:] = 3e38  # poison past each row
        out.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        got = out
        if paged:
            # map the KV slots back to row-local columns through the inverse table
            inv = torch.full(
                (rows // next_n, int(pt.max()) + 1), -1, dtype=torch.int64, device=_DEV
            )
            q_ = torch.arange(rows // next_n, device=_DEV).unsqueeze(1)
            inv[q_, pt.to(torch.int64)] = torch.arange(pt.shape[1], device=_DEV)
            o64 = out.to(torch.int64)
            req = (torch.arange(rows, device=_DEV) // next_n).unsqueeze(1)
            col = inv[req, (o64 >> 6).clamp_min(0)] * 64 + (o64 & 63)
            got = torch.where(out >= 0, col, o64).to(torch.int32)
        _check_varlen_rows(logits, got, n_r, top_k)


# ---------------------------------------------------------------------------
# main engines: cluster register path for rows between the register path and the
# cluster's registers
# ---------------------------------------------------------------------------

# (rows, msl_c, top_k, next_n, cr). SPLIT launches at capacity-sized envelopes;
# their parts run in clusters, R = 64 / 32 / 8 / 16 / 4 parts per row here.
_MAIN_CLUS_SHAPES = [
    (1, 262208, 1024, 1, 4),
    (4, 524416, 512, 1, 1),
    (16, 262208, 512, 1, 4),  # two clusters per row
    (8, 131136, 1024, 2, 4),
    (32, 1048640, 2048, 1, 1),  # K = 2048 keeps SPLIT up to 32 rows: one cluster
]


def _require_cluster_plan(clus):
    """The cluster size of a SPLIT plan (``_main_engine``'s cluster kwargs), or a
    skip: a part whose planner makes no cluster plan (no cluster occupancy, or
    the occupancy query failed) never runs the clustered paths these tests cover,
    and its non-cluster launches are covered by the other tests."""
    if not clus.get("clus_cs"):
        pytest.skip("no SPLIT cluster plan on this device")
    return clus["clus_cs"]


def _main_clus_caps(rows, msl_c, top_k):
    """(register-path cap, cluster size, cluster-path cap) in columns of the
    SPLIT engine the launcher builds for this envelope."""
    tpl, r, clus, _ = _host._main_engine(
        rows, max(msl_c, top_k + 1), msl_c, top_k, False
    )
    cs = _require_cluster_plan(clus)
    assert tpl[5] and r % max(cs, 1) == 0
    return tpl[0] * _host._main_reg_vpt(tpl[0], tpl[5], msl_c) * 4, cs, cs * tpl[0] * 16


def _clus_band_lengths(n, top_k, reg_cap, cs, cap, msl_c, gen):
    """n compressed row lengths cycling through the cluster band (reg_cap, cap]:
    its edges, both sides of every slots-per-thread step (cs * 4096 columns),
    n % 4 != 0 tails, and register, short, empty and streaming rows; none is
    pinned to the envelope msl_c."""

    def rnd(lo, hi):
        return int(torch.randint(lo, hi + 1, (1,), generator=gen))

    step = cs * 4096
    kinds = [lambda: rnd(reg_cap + 1, cap), lambda: reg_cap + 1, lambda: reg_cap + 4]
    for m in range(2, cap // step + 1):
        kinds += [
            lambda m=m: m * step,
            lambda m=m: m * step - 3,
            lambda m=m: m * step + 2,
        ]
    kinds += [
        lambda: cap - 1,
        lambda: cap + 1,
        lambda: rnd(cap + 2, msl_c),
        lambda: rnd(top_k + 1, reg_cap),
        lambda: top_k,
        lambda: 0,
    ]
    return [min(kinds[i % len(kinds)](), msl_c) for i in range(n)]


@requires_gvr2
@pytest.mark.parametrize("rows,msl_c,top_k,next_n,cr", _MAIN_CLUS_SHAPES)
def test_gvr2_main_cluster_path_rows(rows, msl_c, top_k, next_n, cr):
    """Rows far shorter than the launch envelope on clustered SPLIT launches,
    hinted and hint-free: rows of the cluster band take the clustered register
    body on their first cluster, the others the register path, the slab or the
    short path. Every row is exact; small batches cycle through several sets of
    lengths."""
    reg_cap, cs, cap = _main_clus_caps(rows, msl_c, top_k)
    assert cs >= 2 and cap > reg_cap
    gen = torch.Generator().manual_seed(rows * 7 + top_k)
    for t in range(max(1, 24 // rows)):
        targets = _clus_band_lengths(
            rows // next_n, top_k, reg_cap, cs, cap, msl_c, gen
        )
        targets = targets[t % len(targets) :] + targets[: t % len(targets)]
        kv = [x * cr + next_n - 1 for x in targets]
        logits, seq_lens, pre_idx, n_r, _ = _make_varlen_case(
            kv, next_n, cr, top_k, seed=rows + top_k + t, msl_c=msl_c
        )
        for hint_free in (False, True):
            _forget_launcher(rows, msl_c, top_k, next_n, cr, hint_free=hint_free)
            indices, _ = _run_gvr2(
                logits,
                seq_lens,
                top_k,
                None if hint_free else pre_idx,
                next_n=next_n,
                compress_ratio=cr,
            )
            _assert_family(
                rows,
                msl_c,
                top_k,
                next_n,
                cr,
                _b200_family("main"),
                hint_free=hint_free,
            )
            _check_varlen_rows(logits, indices, n_r, top_k)


@requires_gvr2
@pytest.mark.parametrize(
    "rows,msl_c,top_k,page_size",
    [
        (16, 262208, 1024, None),
        (32, 1048640, 2048, None),
        (3, 1048832, 512, None),
        (4, 524416, 512, None),
        (3, 1048832, 1024, None),
        (3, 1048640, 2048, None),
        (3, 1048640, 2048, 64),
        (8, 1048640, 2048, 64),
        (3, 262144, 2048, 256),
        (8, 262144, 2048, 256),
    ],
    ids=[
        "cs4_k1024",
        "cs4_k2048",
        "cs8_k512",
        "cs4_k512",
        "cs8_k1024",
        "cs8_k2048",
        "cs8_k2048_paged64",
        "cs4_k2048_paged64",
        "cs8_k2048_paged256",
        "cs4_k2048_paged256",
    ],
)
@pytest.mark.parametrize(
    "pattern",
    [
        "constant",
        "two_values",
        "quantized4",
        "huge_flood_gt_k",
        "huge_flood_lt_k",
        "ramp_up",
        "ramp_down",
        "posinf",
        "neginf_tail",
    ],
)
def test_gvr2_main_cluster_path_adversarial(rows, msl_c, top_k, page_size, pattern):
    """Tie floods, monotone ramps, +inf (in and out of the bracket window, more
    than K) and -inf tails (fewer than K finite values) in cluster-band rows of a
    clustered SPLIT launch (B200: clusters of 8 at 3 rows, of 4 at the others),
    hinted and hint-free: the clustered body's sentinel bracket, crossing
    refinement and whole-row fallback. Lengths: just above the register path (the
    VPT 2 body), a slot step and the cluster cap - 3 (n % 4 == 1; the VPT 4 body).
    Paged output is hint-free; at K = 2048 below 16 rows it is written by every
    rank through the page table instead of staged in rank 0, the table read from
    global (page 64) or staged in smem (page 256: 1024 entries)."""
    reg_cap, cs, cap = _main_clus_caps(rows, msl_c, top_k)
    band = [reg_cap + 1, cs * 4096 * 2 + 5, cap - 3]
    lens = [band[r % len(band)] for r in range(rows)]
    n = max(lens)
    gen = torch.Generator(device=_DEV).manual_seed(rows + len(pattern))
    if pattern == "posinf":
        x = torch.randn(rows, n, generator=gen, device=_DEV) * 2.0
        x[0::3, 700] = float("inf")  # inside the bracket window
        for r in range(rows):
            x[r, lens[r] - 2] = float("inf")  # outside it
        x[1::2, 0 : 4 * (top_k + 5) : 4] = float("inf")  # more +inf than K
    elif pattern == "neginf_tail":
        x = torch.randn(rows, n, generator=gen, device=_DEV)
        for r in range(rows):
            x[r, lens[r] - 1] = float("-inf")  # the tail column
        x[1::2, 900:] = float("-inf")  # odd rows: fewer than K finite values
    else:
        x = _adversarial_logits(pattern, rows, n, top_k, gen)
    logits = torch.full((rows, msl_c), 3e38, device=_DEV)
    for r in range(rows):
        logits[r, : lens[r]] = x[r, : lens[r]]
    if page_size is not None:  # paged output is hint-free only
        _run_hard(logits, lens, top_k, lens, "main", page_size=page_size)
        return
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=_DEV)
    hint = torch.stack(
        [torch.randint(0, n_, (top_k,), generator=gen, device=_DEV) for n_ in lens]
    ).to(torch.int32)
    for pre_idx in (None, hint):
        out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        _forget_launcher(rows, msl_c, top_k, 1, 1, hint_free=pre_idx is None)
        _run_gvr2(logits, seq_lens, top_k, pre_idx, out_indices=out)
        torch.cuda.synchronize()
        _assert_family(
            rows, msl_c, top_k, 1, 1, _b200_family("main"), hint_free=pre_idx is None
        )
        _check_varlen_rows(logits, out, lens, top_k)


@requires_gvr2
@pytest.mark.parametrize(
    "rows,msl_c,top_k",
    [(4, 524416, 512), (16, 262208, 1024)],
    ids=["r32", "r8"],
)
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged64"])
def test_gvr2_main_cluster_path_graph_replay(rows, msl_c, top_k, paged):
    """Capture a clustered SPLIT launch with every row in the cluster band, then
    replay after rewriting the lengths in place so rows move between the cluster,
    register, streaming and short paths in both directions. The path is chosen
    per row on device; a cluster step never touches the slab, so the streaming
    step after it must find the slab clean (its counters are zero after every
    replay)."""
    reg_cap, cs, cap = _main_clus_caps(rows, msl_c, top_k)
    gen = torch.Generator().manual_seed(rows + top_k)
    gdev = torch.Generator(device=_DEV).manual_seed(rows + top_k)
    logits = torch.randn(rows, msl_c, generator=gdev, device=_DEV)
    seq_lens = torch.full((rows,), cap, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ws = torch.zeros(_host.workspace_bytes(), dtype=torch.uint8, device=_DEV)
    kw = dict(workspace={"gvr2_workspace": ws})
    pages = (msl_c + 63) // 64
    if paged:
        # injective per row, reversed page order, a distinct page range per row
        r_ = torch.arange(rows, device=_DEV).unsqueeze(1)
        p_ = torch.arange(pages, device=_DEV).unsqueeze(0)
        pt = ((pages - 1 - p_) + r_ * pages).to(torch.int32).contiguous()
        kw.update(page_table=pt, page_size=64)

    def call():
        flashinfer.top_k_varlen(
            logits, seq_lens, top_k, out_indices=out, backend="gvr_2", **kw
        )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        call()  # compile outside capture
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        call()
    torch.cuda.synchronize()

    def rnd(lo, hi, m):
        return [int(v) for v in torch.randint(lo, hi + 1, (m,), generator=gen)]

    steps = [
        rnd(reg_cap + 1, cap, rows),  # cluster band
        rnd(cap + 1, msl_c, rows),  # streaming (the SPLIT slab)
        _clus_band_lengths(rows, top_k, reg_cap, cs, cap, msl_c, gen),  # mixed
        rnd(0, top_k, rows),  # short
        rnd(top_k + 1, reg_cap, rows),  # register path
        rnd(reg_cap + 1, cap, rows),  # cluster band again
        rnd(cap + 1, msl_c, rows),  # streaming after a cluster step
    ]
    for lens in steps:
        seq_lens.copy_(torch.tensor(lens, dtype=torch.int32, device=_DEV))
        logits.normal_(generator=gdev)
        for r, n in enumerate(lens):
            logits[r, n:] = 3e38  # poison past each row
        out.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        got = out
        if paged:
            # invert the page map back to row-local columns (pads stay -1)
            q = (out.to(torch.int64) >> 6) - torch.arange(rows, device=_DEV).unsqueeze(
                1
            ) * pages
            col = (pages - 1 - q) * 64 + (out.to(torch.int64) & 63)
            got = torch.where(out >= 0, col, out.to(torch.int64)).to(torch.int32)
        _check_varlen_rows(logits, got, lens, top_k)
        # the slab's arrival words and offsets (its first 2048 bytes) are zero again
        assert int(ws[:2048].sum()) == 0, "slab counters not restored"


@requires_gvr2
def test_gvr2_main_cluster_plan():
    """SPLIT launches group their parts into clusters that fit one wave (R a
    multiple of the cluster size, R * rows within the device's co-resident
    clusters); the other main engines keep route()'s plan."""
    for rows, msl_c, top_k in [
        (1, 1048832, 512),
        (2, 262208, 1024),
        (4, 1048832, 512),
        (8, 524416, 512),
        (16, 262208, 1024),
        (32, 1048640, 2048),
    ]:
        plan = _host.route_streaming(rows, msl_c, msl_c, top_k, force_main=True)
        tpl, r, clus, _ = _host._main_engine(rows, msl_c, msl_c, top_k, False)
        cs = _require_cluster_plan(clus)
        assert r % cs == 0 and cs <= r <= plan["rt"]["R"]
        assert (r // cs) * rows <= _host._max_clusters(cs)
        assert tpl[:1] + tpl[2:] == tuple(plan["tpl"][:1] + plan["tpl"][2:])
    for rows, msl_c, top_k in [(64, 262208, 2048), (160, 262208, 512)]:
        tpl, r, clus, _ = _host._main_engine(rows, msl_c, msl_c, top_k, False)
        assert not tpl[5] and r == 1 and clus == {}


@requires_gvr2
def test_gvr2_max_clusters_without_current_context(monkeypatch):
    """The cluster occupancy query loads a probe kernel into the calling
    thread's CUDA context. A thread that has made no CUDA call yet (a warmup
    thread; a process planning before its first allocation) has none: the
    query must still return the device's counts, not cache 0 for the process
    (every later SPLIT launch would then plan without clusters)."""
    monkeypatch.setattr(_host, "_MAX_CLUSTERS", {})
    got = {}
    t = threading.Thread(
        target=lambda: got.update({cs: _host._max_clusters(cs) for cs in (2, 4, 8)})
    )
    t.start()
    t.join()
    monkeypatch.setattr(_host, "_MAX_CLUSTERS", {})
    want = {cs: _host._max_clusters(cs) for cs in (2, 4, 8)}
    assert got == want and min(want.values()) > 0, (got, want)


# ---------------------------------------------------------------------------
# main engines: rows above the cluster band stream through the slab, and the
# row's last arrival ranks the staged candidates
# ---------------------------------------------------------------------------

# (rows, msl_c, top_k, next_n, cr): clustered SPLIT launches of every cluster size
# (B200: 8 parts at 1-3 rows, 4 at 4, 8-11, 16 and 25-32, 2 at 12, 13 and 17-24)
_MAIN_SLAB_SHAPES = [
    (1, 262208, 1024, 1, 4),
    (3, 1048832, 512, 1, 1),
    (8, 524416, 512, 2, 1),
    (12, 262208, 512, 1, 4),
    (16, 262208, 1024, 1, 4),
    (24, 1048640, 2048, 1, 1),
    (32, 1048640, 2048, 1, 1),
]


def _slab_lengths(n, top_k, reg_cap, cap, msl_c, gen):
    """n compressed row lengths, mostly above the cluster band (slab rows: the
    band edge, the envelope, n % 4 tails, random), plus a band, a register, a
    short and an empty row; none is pinned to the envelope but one."""

    def rnd(lo, hi):
        return int(torch.randint(lo, hi + 1, (1,), generator=gen))

    kinds = [
        lambda: rnd(cap + 1, msl_c),
        lambda: cap + 1,
        lambda: rnd(cap + 1, msl_c) | 3,
        lambda: msl_c,
        lambda: rnd(cap + 1, msl_c),
        lambda: cap,
        lambda: rnd(top_k + 1, reg_cap),
        lambda: top_k,
        lambda: 0,
    ]
    return [min(kinds[i % len(kinds)](), msl_c) for i in range(n)]


@requires_gvr2
@pytest.mark.parametrize("rows,msl_c,top_k,next_n,cr", _MAIN_SLAB_SHAPES)
def test_gvr2_main_slab_rows(rows, msl_c, top_k, next_n, cr):
    """Rows above the cluster band on clustered SPLIT launches of every cluster
    size, hinted and hint-free: every part publishes its candidates to the slab
    and the row's last arrival ranks them. Small batches cycle through several
    sets of lengths, so different parts (and clusters) arrive last."""
    reg_cap, cs, cap = _main_clus_caps(rows, msl_c, top_k)
    assert cs >= 2 and cap > reg_cap
    gen = torch.Generator().manual_seed(rows * 13 + top_k)
    for t in range(max(1, 12 // rows)):
        targets = _slab_lengths(rows // next_n, top_k, reg_cap, cap, msl_c, gen)
        targets = targets[t % len(targets) :] + targets[: t % len(targets)]
        kv = [x * cr + next_n - 1 for x in targets]
        logits, seq_lens, pre_idx, n_r, _ = _make_varlen_case(
            kv, next_n, cr, top_k, seed=rows + top_k + 17 * t, msl_c=msl_c
        )
        for hint_free in (False, True):
            _forget_launcher(rows, msl_c, top_k, next_n, cr, hint_free=hint_free)
            indices, _ = _run_gvr2(
                logits,
                seq_lens,
                top_k,
                None if hint_free else pre_idx,
                next_n=next_n,
                compress_ratio=cr,
            )
            _assert_family(
                rows,
                msl_c,
                top_k,
                next_n,
                cr,
                _b200_family("main"),
                hint_free=hint_free,
            )
            _check_varlen_rows(logits, indices, n_r, top_k)


@requires_gvr2
@pytest.mark.parametrize(
    "rows,msl_c,top_k",
    [(1, 262208, 1024), (4, 524416, 512), (12, 262208, 512), (32, 1048640, 2048)],
    ids=["cs8", "cs4", "cs2", "cs4_k2048"],
)
def test_gvr2_main_slab_hot_part(rows, msl_c, top_k):
    """Slab rows whose top scores all sit in one part's slice: that part stages
    nearly every candidate and tends to arrive last, so the part (and cluster)
    that ranks the row moves across rows and calls. Exact every time."""
    tpl, r_parts, clus, _ = _host._main_engine(rows, msl_c, msl_c, top_k, False)
    cap = _require_cluster_plan(clus) * tpl[0] * 16
    n = max(cap + 4, (3 * msl_c // 4) & ~3)
    q4 = (n // 4 + r_parts - 1) // r_parts  # float4s per part (the kernel's Q)
    gen = torch.Generator(device=_DEV).manual_seed(rows + top_k)
    logits = torch.full((rows, msl_c), 3e38, device=_DEV)
    lens = torch.full((rows,), n, dtype=torch.int32, device=_DEV)
    for t in range(4):
        for r in range(rows):
            p = (r * 5 + 3 * t + 1) % r_parts
            logits[r, :n] = torch.randn(n, generator=gen, device=_DEV)
            logits[r, p * q4 * 4 : min((p + 1) * q4 * 4, n)] += 4.0
        out, _ = _run_gvr2(logits, lens, top_k, None)
        _check_varlen_rows(logits, out, [n] * rows, top_k)


@requires_gvr2
@pytest.mark.parametrize(
    "rows,msl_c,top_k",
    [(1, 262208, 1024), (4, 524416, 512), (32, 1048640, 2048)],
    ids=["cs8_k1024", "cs4_k512", "cs4_k2048"],
)
@pytest.mark.parametrize(
    "pattern",
    [
        "constant",
        "two_values",
        "quantized4",
        "huge_flood_gt_k",
        "huge_flood_lt_k",
        "ramp_up",
        "ramp_down",
        "posinf",
        "neginf_tail",
    ],
)
def test_gvr2_main_slab_adversarial(rows, msl_c, top_k, pattern):
    """Tie floods (a crossing bin wider than the refine buffer; more staged
    candidates than the slab holds), monotone ramps, +inf (more than K) and -inf
    tails (fewer than K finite values) in rows above the cluster band, hinted and
    hint-free: the slab's degenerate paths and crossing refinement."""
    reg_cap, cs, cap = _main_clus_caps(rows, msl_c, top_k)
    lens = [min(msl_c, cap + 1 + 4099 * r) for r in range(rows)]
    n = max(lens)
    gen = torch.Generator(device=_DEV).manual_seed(rows + 3 * len(pattern))
    if pattern == "posinf":
        x = torch.randn(rows, n, generator=gen, device=_DEV) * 2.0
        x[0::3, 700] = float("inf")
        for r in range(rows):
            x[r, lens[r] - 2] = float("inf")
        x[1::2, 0 : 4 * (top_k + 5) : 4] = float("inf")  # more +inf than K
    elif pattern == "neginf_tail":
        x = torch.randn(rows, n, generator=gen, device=_DEV)
        for r in range(rows):
            x[r, lens[r] - 1] = float("-inf")
        x[1::2, 900:] = float("-inf")  # odd rows: fewer than K finite values
    else:
        x = _adversarial_logits(pattern, rows, n, top_k, gen)
    logits = torch.full((rows, msl_c), 3e38, device=_DEV)
    for r in range(rows):
        logits[r, : lens[r]] = x[r, : lens[r]]
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=_DEV)
    hint = torch.stack(
        [torch.randint(0, n_, (top_k,), generator=gen, device=_DEV) for n_ in lens]
    ).to(torch.int32)
    for pre_idx in (None, hint):
        out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
        _forget_launcher(rows, msl_c, top_k, 1, 1, hint_free=pre_idx is None)
        _run_gvr2(logits, seq_lens, top_k, pre_idx, out_indices=out)
        torch.cuda.synchronize()
        _assert_family(
            rows, msl_c, top_k, 1, 1, _b200_family("main"), hint_free=pre_idx is None
        )
        _check_varlen_rows(logits, out, lens, top_k)


@requires_gvr2
@pytest.mark.parametrize(
    "rows,msl_c,top_k",
    [(2, 1048832, 512), (16, 262208, 1024), (24, 1048640, 2048)],
    ids=["cs8", "cs4", "cs2"],
)
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged64"])
def test_gvr2_main_slab_graph_replay(rows, msl_c, top_k, paged):
    """Capture a clustered SPLIT launch on slab rows, then replay with the lengths
    rewritten in place so rows move between the slab, the cluster band, the
    register path and short rows in both directions. The slab's arrival words and
    offsets are zero after every replay."""
    reg_cap, cs, cap = _main_clus_caps(rows, msl_c, top_k)
    gen = torch.Generator().manual_seed(rows + top_k + 1)
    gdev = torch.Generator(device=_DEV).manual_seed(rows + top_k + 1)
    logits = torch.randn(rows, msl_c, generator=gdev, device=_DEV)
    seq_lens = torch.full((rows,), msl_c, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ws = torch.zeros(_host.workspace_bytes(), dtype=torch.uint8, device=_DEV)
    kw = dict(workspace={"gvr2_workspace": ws})
    pages = (msl_c + 63) // 64
    if paged:
        r_ = torch.arange(rows, device=_DEV).unsqueeze(1)
        p_ = torch.arange(pages, device=_DEV).unsqueeze(0)
        pt = ((pages - 1 - p_) + r_ * pages).to(torch.int32).contiguous()
        kw.update(page_table=pt, page_size=64)

    def call():
        flashinfer.top_k_varlen(
            logits, seq_lens, top_k, out_indices=out, backend="gvr_2", **kw
        )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        call()  # compile outside capture
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        call()
    torch.cuda.synchronize()

    def rnd(lo, hi, m):
        return [int(v) for v in torch.randint(lo, hi + 1, (m,), generator=gen)]

    steps = [
        rnd(cap + 1, msl_c, rows),  # slab
        rnd(reg_cap + 1, cap, rows),  # cluster band
        rnd(cap + 1, msl_c, rows),  # slab after a band step
        _slab_lengths(rows, top_k, reg_cap, cap, msl_c, gen),  # mixed
        rnd(0, top_k, rows),  # short
        rnd(cap + 1, cap + 4096, rows),  # just above the band
        rnd(top_k + 1, reg_cap, rows),  # register path
        rnd(cap + 1, msl_c, rows),  # slab again
    ]
    for lens in steps:
        seq_lens.copy_(torch.tensor(lens, dtype=torch.int32, device=_DEV))
        logits.normal_(generator=gdev)
        for r, n in enumerate(lens):
            logits[r, n:] = 3e38  # poison past each row
        out.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        got = out
        if paged:
            # invert the page map back to row-local columns (pads stay -1)
            q = (out.to(torch.int64) >> 6) - torch.arange(rows, device=_DEV).unsqueeze(
                1
            ) * pages
            col = (pages - 1 - q) * 64 + (out.to(torch.int64) & 63)
            got = torch.where(out >= 0, col, out.to(torch.int64)).to(torch.int32)
        _check_varlen_rows(logits, got, lens, top_k)
        assert int(ws[:2048].sum()) == 0, "slab counters not restored"


# ---------------------------------------------------------------------------
# backend registration / guards / cross-backend
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_next_n_row_relationship_validated_up_front():
    """The grouped next_n ABI (rows == batch * next_n, next_n >= 1) must be
    rejected by the public API's own validation for EVERY backend — kernels
    index seq_lens[row // next_n], so a mismatch reads the wrong request's
    length (or out of bounds) rather than failing loudly."""
    logits = torch.randn(4, 4096, dtype=torch.float32, device=_DEV)
    seq_lens = torch.full((4,), 4096, dtype=torch.int32, device=_DEV)  # != 4/2
    with pytest.raises(ValueError, match=r"seq_lens\.shape"):
        flashinfer.top_k_varlen(logits, seq_lens, 512, next_n=2)
    with pytest.raises(ValueError, match="next_n"):
        flashinfer.top_k_varlen(logits, seq_lens, 512, next_n=0)


@requires_gvr2
def test_gvr2_empty_batch():
    """B=0 must be a well-formed no-op through the public API (both the
    explicit backend and auto), returning a (0, top_k) result — not a crash
    in scheduling, compilation, or the heuristic."""
    logits = torch.empty(0, 8192, dtype=torch.float32, device=_DEV)
    seq_lens = torch.empty(0, dtype=torch.int32, device=_DEV)
    pre_idx = torch.empty(0, 512, dtype=torch.int32, device=_DEV)
    for backend in ("gvr_2", "auto"):
        indices, values = flashinfer.top_k_varlen(
            logits, seq_lens, 512, pre_idx=pre_idx, backend=backend
        )
        assert tuple(indices.shape) == (0, 512)
        assert values is None


@requires_gvr2
def test_gvr2_dtype_admission():
    """fp16 logits and bf16 windows (prefill mode) are refused; bf16 decode
    runs (its exactness is tested below)."""
    seq_lens = torch.full((4,), 8192, dtype=torch.int32, device=_DEV)
    pre_idx = torch.zeros(4, 512, dtype=torch.int32, device=_DEV)
    half = torch.randn(4, 8192, dtype=torch.float16, device=_DEV)
    with pytest.raises(Exception, match=r"not supported|Problem size"):
        flashinfer.top_k_varlen(half, seq_lens, 512, pre_idx=pre_idx, backend="gvr_2")
    bf = torch.randn(4, 8192, dtype=torch.bfloat16, device=_DEV)
    starts = torch.zeros(4, dtype=torch.int32, device=_DEV)
    with pytest.raises(Exception, match=r"not supported|Problem size"):
        flashinfer.top_k_varlen(bf, seq_lens, 512, row_starts=starts, backend="gvr_2")
    indices, _ = flashinfer.top_k_varlen(bf, seq_lens, 512, backend="gvr_2")
    _check_varlen_rows(bf, indices, [8192] * 4, 512)


# ---------------------------------------------------------------------------
# bf16 logits (decode mode): every engine loads them at half width and widens
# each value exactly to fp32 on chip, so it ranks the bf16 values exactly
# ---------------------------------------------------------------------------

# (rows, msl_c, top_k, next_n, cr, family on B200): the family-parity table,
# plus the BLK 512 VSTG slab (its survivor re-read rides the parked stride
# word), and SPLIT launches at serving capacity, whose rows of mixed lengths
# reach the in-kernel register path, the cluster register path and the slab
_BF16_SHAPES = [
    (8, 131072, 1024, 4, 4, "reg_clus"),
    (8, 32768, 2048, 1, 1, "reg_clus"),
    (64, 32768, 2048, 1, 1, "reg_clus"),
    (4, 65536, 2048, 2, 1, "reg_clus"),
    (100, 65536, 512, 1, 1, "main"),
    (148, 32768, 2048, 1, 1, "main"),
    (8, 6144, 512, 1, 4, "reg"),
    (8, 8192, 512, 1, 1, "reg"),
    (256, 8192, 512, 1, 1, "reg"),
    (8, 12288, 512, 1, 1, "reg"),
    (8, 3072, 512, 1, 4, "reg"),
    (64, 131072, 1024, 1, 1, "clus"),
    (32, 131072, 1024, 1, 1, "clus"),
    (304, 65536, 1024, 1, 1, "main"),
    (200, 65536, 512, 1, 1, "main"),
    (8, 1048576, 512, 1, 1, "main"),
    (4, 262144, 2048, 1, 1, "main"),
]


def _bf16_lengths(rows, msl_c, top_k, next_n, cr, gen):
    """Per-request kv lengths: the envelope (pinned, so route sees the full
    width), a short request (the identity path), lengths of every n % 4 and
    random ones."""
    batch = rows // next_n
    kv = [
        int(torch.randint(1, msl_c * cr + 1, (1,), generator=gen, device=_DEV))
        for _ in range(batch)
    ]
    kv[0] = msl_c * cr
    if batch > 1:
        kv[1] = (top_k // 2) * cr
    for j in range(2, min(batch, 6)):
        kv[j] = min(msl_c * cr, (top_k + 1 + j * 997) * cr + j)
    if batch > 6 and msl_c >= 1048576:
        kv[6:8] = [3000 * cr, 60000 * cr]  # register and cluster-path lengths
    return kv


def _bf16_logits(pattern, n_r, width, top_k, seed):
    """fp32 scores of the pattern rounded to bf16 last, poison 3e38 (2.99e38 in
    bf16) past each row's valid length: ``randn`` (rounding alone ties a few
    values at the K-th), ``ties`` (quarter steps: large tie classes), ``inf``
    (+inf and -inf scattered; one row with fewer than k finite scores)."""
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    rows = len(n_r)
    x = torch.randn(rows, width, generator=gen, device=_DEV) * 3.0
    if pattern == "ties":
        x = (x * 4).round() / 4
    elif pattern == "inf":
        for r, n in enumerate(n_r):
            if n > top_k:
                pos = torch.randperm(n, generator=gen, device=_DEV)
                x[r, pos[: top_k // 4]] = float("inf")
                x[r, pos[top_k // 4 : top_k // 2]] = -float("inf")
        r = next((r for r, n in enumerate(n_r) if n > 2 * top_k), None)
        if r is not None:
            x[r, : n_r[r]] = -float("inf")
            x[r, torch.randperm(n_r[r], generator=gen, device=_DEV)[: top_k // 2]] = 1.0
    for r, n in enumerate(n_r):
        x[r, n:] = 3e38
    return x.to(torch.bfloat16)


@requires_gvr2
@pytest.mark.parametrize("pattern", ["randn", "ties", "inf"])
@pytest.mark.parametrize("hinted", [False, True], ids=["hint_free", "hinted"])
@pytest.mark.parametrize(
    "rows,msl_c,top_k,next_n,cr,family",
    _BF16_SHAPES,
    ids=lambda v: str(v),
)
def test_gvr2_bf16_every_family(
    rows, msl_c, top_k, next_n, cr, family, hinted, pattern
):
    """bf16 logits on every engine family, hinted and hint-free, eagerly and
    under CUDA-graph replay with the outputs poisoned before every launch:
    exact over the bf16 values (a swapped half in the widening, a 4-byte
    factor left in a row base or a scalar re-read at the wrong width breaks the
    value multiset), values returned in bf16, value pads the most negative
    finite bf16."""
    assert rows % next_n == 0
    batch = rows // next_n
    gen = torch.Generator(device=_DEV).manual_seed(rows + msl_c + top_k)
    kv = _bf16_lengths(rows, msl_c, top_k, next_n, cr, gen)
    n_r = _row_valid_lens(kv, rows, next_n, cr, msl_c)
    logits = _bf16_logits(pattern, n_r, msl_c, top_k, seed=rows * 7 + msl_c)
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    pre_idx = None
    if hinted:
        pre_idx = torch.zeros(batch, top_k, dtype=torch.int32, device=_DEV)
        for b in range(batch):
            lo = max(min(n_r[b * next_n : (b + 1) * next_n]), 1)
            pre_idx[b] = torch.randint(
                0, lo, (top_k,), generator=gen, device=_DEV, dtype=torch.int32
            )
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    vals = torch.full((rows, top_k), float("nan"), dtype=torch.bfloat16, device=_DEV)
    # an explicit slab: the capture below runs on a stream no eager call used
    ws = torch.zeros(_host.workspace_bytes(), dtype=torch.uint8, device=_DEV)
    kw = dict(
        next_n=next_n,
        compress_ratio=cr,
        out_indices=out,
        out_values=vals,
        workspace={"gvr2_workspace": ws},
    )
    _forget_launcher(rows, msl_c, top_k, next_n, cr, not hinted, bf16=True)
    # indices alone first: a wrong index fails the range / multiset checks here,
    # before the values path gathers through it
    kw_idx = {key: v for key, v in kw.items() if key != "out_values"}
    _run_gvr2(logits, seq_lens, top_k, pre_idx, **kw_idx)
    torch.cuda.synchronize()
    _assert_family(
        rows, msl_c, top_k, next_n, cr, _b200_family(family), not hinted, bf16=True
    )
    _check_varlen_rows(logits, out, n_r, top_k)
    out.fill_(-7)
    _run_gvr2(logits, seq_lens, top_k, pre_idx, return_values=True, **kw)
    torch.cuda.synchronize()
    _check_varlen_rows(logits, out, n_r, top_k, values=vals)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        _run_gvr2(logits, seq_lens, top_k, pre_idx, return_values=True, **kw)
    torch.cuda.current_stream().wait_stream(s)
    for _ in range(2):
        out.fill_(-7)
        vals.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        _check_varlen_rows(logits, out, n_r, top_k, values=vals)


def _bf16_native_logits(pattern, n_r, width, top_k, seed):
    """bf16 rows aimed at the native 16-bit mechanisms (TensorRT-LLM #19285 design):

    - ``adjacent``: every value from 64 consecutive bf16 codes in [1, 2) with random
      multiplicities, plus 8 values of 1e4 that stretch the linear bins, so crossing bins
      hold several adjacent codes and the refine / degen narrowings must split codes one
      apart (BF16_K16: a key shift one bit too far merges them).
    - ``far_kth``: k - 10 values at 2^100, 40 at 2^50, the rest N(0, 1): the k-th lies far
      above the sampled threshold, so a one-code window's crossing is its top (clamped)
      bin, which must take the exact refine (BF16_DENSE: treating it as one value emits
      `need` arbitrary entries and drops some 2^100 values).
    - ``equal``: every value 1.0, so the crossing is the window's first bin.
    - ``ladder``: 300 consecutive codes from 0.5 up with geometric multiplicities and
      every sign (each code's negative too), so the crossing lands at varied distances
      from the threshold, both signs of the key mapping included.
    Columns past each row's length hold 3e38 (an over-read joins the top-k)."""
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    rows = len(n_r)
    x = torch.empty(rows, width, device=_DEV)
    base1 = torch.tensor(1.0, dtype=torch.bfloat16).view(torch.int16).item()
    base5 = torch.tensor(0.5, dtype=torch.bfloat16).view(torch.int16).item()
    for r, n in enumerate(n_r):
        if pattern == "adjacent":
            codes = base1 + torch.randint(0, 64, (width,), generator=gen, device=_DEV)
            row = codes.to(torch.int16).view(torch.bfloat16).float()
            if n > 16:
                row[torch.randperm(n, generator=gen, device=_DEV)[:8]] = 1e4
        elif pattern == "far_kth":
            row = torch.randn(width, generator=gen, device=_DEV)
            if n > top_k + 40:
                pos = torch.randperm(n, generator=gen, device=_DEV)
                row[pos[: top_k - 10]] = 2.0**100
                row[pos[top_k - 10 : top_k + 30]] = 2.0**50
        elif pattern == "equal":
            row = torch.ones(width, device=_DEV)
        elif pattern == "ladder":
            w = torch.pow(0.98, torch.arange(300, device=_DEV, dtype=torch.float32))
            pick = torch.multinomial(w, width, replacement=True, generator=gen)
            row = (base5 + pick).to(torch.int16).view(torch.bfloat16).float()
            sign = torch.randint(0, 2, (width,), generator=gen, device=_DEV) * 2 - 1
            row = row * sign.float()
        else:
            raise ValueError(pattern)
        row[n:] = 3e38
        x[r] = row
    return x.to(torch.bfloat16)


_BF16_DENSE_BIT = 4  # gvr2_topk_decode.BF16_DENSE


def _dense_main_compiled(rows, msl_c, top_k):
    """Whether a gvr_main engine of this launch's plan was compiled with one-code bins
    (the reach check of the BF16_DENSE rows: the plan's tuple with the bit in its mode)."""
    _dev = _host._device()  # the device module every compile goes through

    n_route = max(msl_c, top_k + 1)
    tpl, _, _, _ = _host._main_engine(rows, n_route, msl_c, top_k, False)
    return any(
        len(key) > 12
        and tuple(key[0][:6]) == tuple(tpl[:6])
        and isinstance(key[12], int)
        and key[12] & _BF16_DENSE_BIT
        for key in _dev._COMPILE_CACHE
    )


@requires_gvr2
@pytest.mark.parametrize("pattern", ["adjacent", "far_kth", "equal", "ladder"])
@pytest.mark.parametrize(
    "rows,msl_c,top_k,next_n,cr,family",
    _BF16_SHAPES,
    ids=lambda v: str(v),
)
def test_gvr2_bf16_native_rows(rows, msl_c, top_k, next_n, cr, family, pattern):
    """The native bf16 mechanisms on every engine family, hint-free (the serving form),
    eagerly and under CUDA-graph replay with poisoned outputs, on rows built for them
    (``_bf16_native_logits``): exact over the bf16 values. gvr_main launches at k >= 1024
    or on 256-thread slabs must have compiled the one-code-bin engine (reach)."""
    assert rows % next_n == 0
    gen = torch.Generator(device=_DEV).manual_seed(rows + msl_c + top_k + 11)
    kv = _bf16_lengths(rows, msl_c, top_k, next_n, cr, gen)
    n_r = _row_valid_lens(kv, rows, next_n, cr, msl_c)
    logits = _bf16_native_logits(pattern, n_r, msl_c, top_k, seed=rows * 13 + msl_c)
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ws = torch.zeros(_host.workspace_bytes(), dtype=torch.uint8, device=_DEV)
    kw = dict(
        next_n=next_n,
        compress_ratio=cr,
        out_indices=out,
        workspace={"gvr2_workspace": ws},
    )
    _forget_launcher(rows, msl_c, top_k, next_n, cr, True, bf16=True)
    _run_gvr2(logits, seq_lens, top_k, None, **kw)
    torch.cuda.synchronize()
    _assert_family(
        rows, msl_c, top_k, next_n, cr, _b200_family(family), True, bf16=True
    )
    _check_varlen_rows(logits, out, n_r, top_k)
    if family == "main" and _host._sm_count() == 148:
        tpl, _, _, _ = _host._main_engine(
            rows, max(msl_c, top_k + 1), msl_c, top_k, False
        )
        if top_k >= 1024 or tpl[0] == 256:
            assert _dense_main_compiled(rows, msl_c, top_k), (
                "one-code-bin engine not compiled"
            )
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        _run_gvr2(logits, seq_lens, top_k, None, **kw)
    torch.cuda.current_stream().wait_stream(s)
    out.fill_(-7)
    g.replay()
    torch.cuda.synchronize()
    _check_varlen_rows(logits, out, n_r, top_k)


@requires_gvr2
@pytest.mark.parametrize(
    "rows,msl_c,top_k,base",
    [
        (200, 65536, 512, 40000),  # one-CTA 512-thread slab
        (304, 65536, 1024, 30000),  # one-CTA slab, one-code bins
        (8, 1048576, 512, 600000),  # SPLIT slab: part slices on even float4s
        (16, 1048832, 512, 150000),  # SPLIT, the V4.1 c1 stride
        (8, 163904, 2048, 140001),  # SPLIT, k = 2048, two float4s (one octet) per tile
        (384, 524416, 512, 60000),  # one-CTA 256-thread slab, one-code bins
    ],
    ids=lambda v: str(v),
)
def test_gvr2_bf16_octet_tails(rows, msl_c, top_k, base):
    """Streaming rows of every length mod 8 (BF16_V8 reads eight values per 16-byte load):
    each row is long enough to stream, its last eight columns and the columns around the
    SPLIT part edges hold the row's largest values, so a lane masked wrongly at a partial
    octet, a part starting on an odd float4, or an element mapped to the wrong survivor bit
    loses or duplicates a top-k member. Exact over the bf16 values, eager and replayed."""
    lens = [base + r for r in range(rows)]
    gen = torch.Generator(device=_DEV).manual_seed(base + rows)
    x = torch.randn(rows, msl_c, generator=gen, device=_DEV)
    for r, n in enumerate(lens):
        x[r, n - 8 : n] = 50.0 + torch.arange(8, device=_DEV, dtype=torch.float32)
        for q in range(1, 9):  # around 1/8 .. 8/8 of the row (where SPLIT parts meet)
            c = (n * q) // 9
            x[r, max(c - 3, 0) : c + 3] = 40.0 + q
        x[r, n:] = 3e38
    logits = x.to(torch.bfloat16)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ws = torch.zeros(_host.workspace_bytes(), dtype=torch.uint8, device=_DEV)
    kw = dict(out_indices=out, workspace={"gvr2_workspace": ws})
    _run_gvr2(logits, seq_lens, top_k, None, **kw)
    torch.cuda.synchronize()
    _check_varlen_rows(logits, out, lens, top_k)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        _run_gvr2(logits, seq_lens, top_k, None, **kw)
    torch.cuda.current_stream().wait_stream(s)
    out.fill_(-7)
    g.replay()
    torch.cuda.synchronize()
    _check_varlen_rows(logits, out, lens, top_k)


def _unpage_rows(out, pt, page_size, next_n):
    """Window-local columns of paged output through the inverse of each
    request's injective page-table row; -1 stays -1. A slot outside the
    request's pages raises KeyError."""
    shift = page_size.bit_length() - 1
    cols = torch.full_like(out, -1)
    for r in range(out.shape[0]):
        inv = {int(p): j for j, p in enumerate(pt[r // next_n].tolist())}
        for c, slot in enumerate(out[r].tolist()):
            if slot >= 0:
                cols[r, c] = (inv[slot >> shift] << shift) | (slot & (page_size - 1))
    return cols


@requires_gvr2
@pytest.mark.parametrize(
    "rows,msl_c,top_k,next_n,cr,family",
    [
        (8, 8192, 512, 1, 1, "reg"),
        (8, 32768, 2048, 1, 1, "reg_clus"),
        (64, 131072, 1024, 1, 1, "clus"),
        (100, 65536, 512, 1, 1, "main"),
        (8, 1048576, 512, 1, 1, "main"),
    ],
    ids=lambda v: str(v),
)
def test_gvr2_bf16_paged(rows, msl_c, top_k, next_n, cr, family):
    """bf16 logits with page-table output, mapped back through a random
    injective table and checked against torch.topk of the bf16 values (tie-safe:
    two launches may keep different threshold ties)."""
    page_size = 64
    batch = rows // next_n
    gen = torch.Generator(device=_DEV).manual_seed(rows + msl_c)
    kv = _bf16_lengths(rows, msl_c, top_k, next_n, cr, gen)
    n_r = _row_valid_lens(kv, rows, next_n, cr, msl_c)
    logits = _bf16_logits("ties", n_r, msl_c, top_k, seed=msl_c + 3)
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    pages = msl_c // page_size
    pt = torch.stack(
        [
            torch.randperm(4 * pages + 7, generator=gen, device=_DEV)[:pages]
            for _ in range(batch)
        ]
    ).to(torch.int32)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    _forget_launcher(rows, msl_c, top_k, next_n, cr, True, page_shift=6, bf16=True)
    _run_gvr2(
        logits,
        seq_lens,
        top_k,
        None,
        next_n=next_n,
        compress_ratio=cr,
        out_indices=out,
        page_table=pt,
        page_size=page_size,
    )
    torch.cuda.synchronize()
    _assert_family(
        rows,
        msl_c,
        top_k,
        next_n,
        cr,
        _b200_family(family),
        True,
        page_shift=6,
        bf16=True,
    )
    _check_varlen_rows(logits, _unpage_rows(out, pt, page_size, next_n), n_r, top_k)


@requires_gvr2
@pytest.mark.parametrize(
    "rows,msl_c,top_k",
    [(8, 8192, 512), (8, 32768, 2048), (64, 131072, 1024), (100, 65536, 512)],
    ids=lambda v: str(v),
)
def test_gvr2_bf16_and_fp32_share_a_geometry(rows, msl_c, top_k):
    """fp32, then bf16, then fp32 again at one geometry, hinted and hint-free,
    in one process: each dtype must get its own launcher and compiled engine (a
    dtype missing from a launcher key, compile key or persist name would run one
    dtype's engine on the other's buffer and fail the value check). Then a
    bf16 warm-up followed by a bf16 capture at a new row count."""
    gen = torch.Generator(device=_DEV).manual_seed(rows + top_k)
    kv = _bf16_lengths(rows, msl_c, top_k, 1, 1, gen)
    n_r = _row_valid_lens(kv, rows, 1, 1, msl_c)
    bf = _bf16_logits("randn", n_r, msl_c, top_k, seed=5)
    f32 = bf.float() + torch.randn(rows, msl_c, generator=gen, device=_DEV) * 1e-3
    for r, n in enumerate(n_r):
        f32[r, n:] = 3e38
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    for logits in (f32, bf, f32, bf):
        for hint in (None, torch.zeros(rows, top_k, dtype=torch.int32, device=_DEV)):
            out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
            _run_gvr2(logits, seq_lens, top_k, hint, out_indices=out)
            torch.cuda.synchronize()
            _check_varlen_rows(logits, out, n_r, top_k)
    rows2 = rows + 1
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):  # warm up on the stream that captures
        _host.warmup_varlen(
            top_k, msl_c, num_rows_list=(rows2,), row_stride=msl_c, dtype=torch.bfloat16
        )
    kv2 = kv + [msl_c]
    n_r2 = n_r + [msl_c]
    bf2 = _bf16_logits("ties", n_r2, msl_c, top_k, seed=9)
    seq2 = torch.tensor(kv2, dtype=torch.int32, device=_DEV)
    out = torch.full((rows2, top_k), -7, dtype=torch.int32, device=_DEV)
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        _run_gvr2(bf2, seq2, top_k, None, out_indices=out)
    torch.cuda.current_stream().wait_stream(s)
    out.fill_(-7)
    g.replay()
    torch.cuda.synchronize()
    _check_varlen_rows(bf2, out, n_r2, top_k)


@requires_gvr2
@pytest.mark.parametrize("width,stride", [(8192, 8448), (65536, 65792)])
def test_gvr2_bf16_arena_view(width, stride):
    """A bf16 logits view whose row stride exceeds its width (a paged-MQA
    arena): every row past the first is read at the bf16 row pitch."""
    rows, top_k = 6, 512
    gen = torch.Generator(device=_DEV).manual_seed(width)
    arena = (torch.randn(rows, stride, generator=gen, device=_DEV) * 3.0).to(
        torch.bfloat16
    )
    logits = arena[:, :width]
    kv = [width, 4099, 513, width - 1, 7777, width - 2]
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    _run_gvr2(logits, seq_lens, top_k, None, out_indices=out)
    torch.cuda.synchronize()
    _check_varlen_rows(logits, out, kv, top_k)


@requires_gvr2
def test_gvr2_bf16_reference_engine():
    """The reference engine on bf16 logits (the fp32 kernels on the exact
    upcast) agrees with torch.topk of the bf16 values, values included."""
    rows, width, top_k = 4, 16384, 512
    kv = [width, 300, 9001, 16383]
    logits = _bf16_logits("ties", kv, width, top_k, seed=11)
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    vals = torch.full((rows, top_k), float("nan"), dtype=torch.bfloat16, device=_DEV)
    _host.run_varlen(
        logits, None, seq_lens, out, values=vals, top_k=top_k, engine="reference"
    )
    torch.cuda.synchronize()
    _check_varlen_rows(logits, out, kv, top_k, values=vals)


@requires_gvr2
def test_gvr2_auto_ranks_gvr2_last_for_bf16():
    """gvr_2 takes bf16 but auto has no bf16 measurements of it: with bf16
    logits it ranks last among the suitable backends."""
    logits = torch.randn(4, 8192, dtype=torch.bfloat16, device=_DEV)
    seq_lens = torch.full((4,), 8192, dtype=torch.int32, device=_DEV)
    indices, _ = flashinfer.top_k_varlen(logits, seq_lens, 512, backend="auto")
    order = flashinfer.top_k_varlen.suitable_auto_backends
    assert "gvr_2" in order and order[-1] == "gvr_2" and len(order) > 1, order


@requires_gvr2
def test_gvr2_rejects_bad_top_k():
    logits = torch.randn(4, 8192, dtype=torch.float32, device=_DEV)
    seq_lens = torch.full((4,), 8192, dtype=torch.int32, device=_DEV)
    pre_idx = torch.zeros(4, 768, dtype=torch.int32, device=_DEV)
    with pytest.raises(Exception, match=r"not supported|Problem size"):
        flashinfer.top_k_varlen(logits, seq_lens, 768, pre_idx=pre_idx, backend="gvr_2")


@requires_gvr2
def test_gvr2_auto_selects_gvr2():
    """With fp32 + pre_idx, auto must pick gvr_2 first (it won 211/213
    measured cells; see the heuristic's docstring)."""
    logits = torch.randn(4, 8192, dtype=torch.float32, device=_DEV)
    seq_lens = torch.full((4,), 8192, dtype=torch.int32, device=_DEV)
    pre_idx = torch.zeros(4, 512, dtype=torch.int32, device=_DEV)
    pre_idx[:, 0] = logits.argmax(dim=-1).int()
    indices, _ = flashinfer.top_k_varlen(
        logits, seq_lens, 512, pre_idx=pre_idx, backend="auto"
    )
    order = flashinfer.top_k_varlen.suitable_auto_backends
    assert order[0] == "gvr_2"
    assert "gvr" in order
    _check_varlen_rows(logits, indices, [8192] * 4, 512)


@requires_gvr2
def test_gvr2_auto_selects_gvr2_hint_free():
    """fp32 WITHOUT pre_idx: auto still picks gvr_2 (hint-free it beats every
    radix backend 1.5-5x on the measured grid) and never admits gvr (V1
    needs the hint); the one carved-out cell (K >= 2048, N <= 4096, one row)
    ranks radix_filter first where it is available, gvr_2 right behind, and a
    real hint puts gvr_2 back in front."""
    logits = torch.randn(4, 8192, dtype=torch.float32, device=_DEV)
    seq_lens = torch.full((4,), 8192, dtype=torch.int32, device=_DEV)
    indices, _ = flashinfer.top_k_varlen(logits, seq_lens, 512, backend="auto")
    order = flashinfer.top_k_varlen.suitable_auto_backends
    assert order[0] == "gvr_2" and "gvr" not in order
    _check_varlen_rows(logits, indices, [8192] * 4, 512)
    tiny = torch.randn(1, 4096, dtype=torch.float32, device=_DEV)
    one = torch.full((1,), 4096, dtype=torch.int32, device=_DEV)
    indices, _ = flashinfer.top_k_varlen(tiny, one, 2048, backend="auto")
    order = flashinfer.top_k_varlen.suitable_auto_backends
    if "radix_filter" in order:
        assert order[:2] == ["radix_filter", "gvr_2"]
    else:
        assert order[0] == "gvr_2"
    _check_varlen_rows(tiny, indices, [4096], 2048)
    hint = torch.zeros(1, 2048, dtype=torch.int32, device=_DEV)
    flashinfer.top_k_varlen(tiny, one, 2048, pre_idx=hint, backend="auto")
    assert flashinfer.top_k_varlen.suitable_auto_backends[0] == "gvr_2"


@requires_gvr2
def test_gvr2_cross_backend_value_consistency():
    """Sorted selected-value multisets must agree across gvr_2, gvr, radix,
    and radix_cutlass on the same fp32 inputs."""
    top_k, n_valid = 512, 32768
    logits, seq_lens, pre_idx, _ = _make_case(4, n_valid, top_k, seed=3)
    logits = logits[:, :n_valid].contiguous()  # drop the poison pad
    seq_lens = torch.full((4,), n_valid, dtype=torch.int32, device=_DEV)
    vals = {}
    for backend in ("gvr_2", "gvr", "radix", "radix_cutlass"):
        idx, _ = flashinfer.top_k_varlen(
            logits, seq_lens, top_k, pre_idx=pre_idx, backend=backend
        )
        vals[backend] = torch.sort(
            torch.gather(logits, 1, idx.long()), dim=1, descending=True
        ).values
    for backend in ("gvr", "radix", "radix_cutlass"):
        assert torch.equal(vals["gvr_2"], vals[backend]), f"gvr_2 vs {backend}"


# ---------------------------------------------------------------------------
# adversarial value patterns (mass ties / inf floods / denormals)
# ---------------------------------------------------------------------------
# Random-logits tests cannot see tie-handling or extreme-value bugs. The
# upstream contract: finite inputs INCLUDING +/-inf and denormals are
# tie-aware exact; only NaN ordering is implementation-specific (untested).


def _adversarial_logits(pattern, rows, N, top_k, gen):
    if pattern == "constant":
        return torch.full((rows, N), 1.5, device=_DEV)
    if pattern == "two_values":
        x = torch.full((rows, N), -1.0, device=_DEV)
        pick = torch.rand(rows, N, generator=gen, device=_DEV) < 0.3
        x[pick] = 2.0
        return x
    if pattern == "huge_flood_gt_k":
        # near-FLT_MAX flood (3.1e38 > the kernel's 3e38 pad sentinel):
        # more huge values than slots. Literal +inf is covered separately by
        # test_gvr2_posinf_completeness / test_gvr2_posinf_reg_clus.
        x = torch.randn(rows, N, generator=gen, device=_DEV)
        n_huge = top_k + top_k // 2
        for r in range(rows):
            pos = torch.randperm(N, generator=gen, device=_DEV)[:n_huge]
            x[r, pos] = 3.1e38
        return x
    if pattern == "huge_flood_lt_k":
        x = torch.randn(rows, N, generator=gen, device=_DEV)
        for r in range(rows):
            pos = torch.randperm(N, generator=gen, device=_DEV)[: top_k // 4]
            x[r, pos] = 3.1e38
        x[:, 0] = float("-inf")  # a -inf below everything (supported)
        return x
    if pattern == "quantized4":
        lv = torch.tensor([-2.0, -0.5, 0.5, 2.0], device=_DEV)
        return lv[torch.randint(0, 4, (rows, N), generator=gen, device=_DEV)]
    if pattern == "denormal":
        # magnitudes straddling the subnormal range
        x = torch.randn(rows, N, generator=gen, device=_DEV) * 1e-40
        x[:, : top_k // 2] = 1e-38  # some normals on top
        return x
    if pattern in ("ramp_up", "ramp_down"):
        # strictly monotone rows: the top-k is the live row's last (first) k
        # columns, all in one chunk of a streaming family
        x = torch.arange(N, device=_DEV, dtype=torch.float32).expand(rows, N) / N
        return (x if pattern == "ramp_up" else 1.0 - x).contiguous()
    raise ValueError(pattern)


@requires_gvr2
@pytest.mark.parametrize(
    "pattern",
    [
        "constant",
        "two_values",
        "huge_flood_gt_k",
        "huge_flood_lt_k",
        "quantized4",
        "denormal",
    ],
)
@pytest.mark.parametrize("n_valid,batch", [(32768, 4), (131072, 1)])
def test_gvr2_adversarial_patterns(pattern, n_valid, batch):
    top_k = 1024
    # Fixed per-pattern seeds (hash() is randomized per process; using it made
    # this test nondeterministic).
    seeds = {
        "constant": 101,
        "two_values": 202,
        "huge_flood_gt_k": 303,
        "huge_flood_lt_k": 404,
        "quantized4": 505,
        "denormal": 606,
    }
    gen = torch.Generator(device=_DEV).manual_seed(seeds[pattern])
    logits = _adversarial_logits(pattern, batch, n_valid, top_k, gen)
    seq_lens = torch.full((batch,), n_valid, dtype=torch.int32, device=_DEV)
    pre_idx = torch.randint(
        0, n_valid, (batch, top_k), generator=gen, device=_DEV, dtype=torch.int32
    )
    ref_vals = torch.topk(logits, top_k, dim=1).values
    indices, _ = _run_gvr2(logits, seq_lens, top_k, pre_idx)
    _check_exact(logits, indices, n_valid, ref_vals)


def _check_complete_exact(out, logits, n_valid, ref_vals, sentinel):
    """Every output slot written (no sentinel left), then tie-aware exact."""
    torch.cuda.synchronize()
    assert int((out == sentinel).sum()) == 0, "unwritten output slots"
    _check_exact(logits, out, n_valid, ref_vals)


@requires_gvr2
@pytest.mark.parametrize("n_valid", [3072, 4096], ids=["n3072", "n4096"])
def test_gvr2_high_anchor_hint_completeness(n_valid):
    """Port of TRT-LLM PR #18501's first regression (register family): anchor-only
    hints whose gathered values all sit ABOVE the true k-th value -- an argmax
    anchor over the all-zero cold-start hint buffer, with row[0] = second-max so
    the hint-derived bracket holds exactly two entries -- make the classify
    histogram total fall short of k. The kernel must then escape to the
    key-space ranking instead of stopping at the histogram total (pre-fix:
    out[tot:k) left unwritten, 130,304 of 131,072 slots per cell here). The
    shapes pin the vulnerable non-BRL reg variant (BRL classify clamps
    out-of-bracket values into bin 0 and cannot under-count)."""
    top_k, bs = 512, 256
    gen = torch.Generator(device=_DEV).manual_seed(top_k + n_valid)
    logits = torch.randn((bs, n_valid), generator=gen, dtype=torch.float32, device=_DEV)
    logits[:, 0] = torch.topk(logits, 2, dim=1).values[:, 1]  # bracket = [2nd max, max]
    ref_vals = torch.topk(logits, top_k, dim=1).values
    pre_idx = torch.zeros((bs, top_k), dtype=torch.int32, device=_DEV)
    pre_idx[:, 0] = logits.argmax(dim=1).to(torch.int32)
    seq_lens = torch.full((bs,), n_valid, dtype=torch.int32, device=_DEV)
    out = torch.full((bs, top_k), -7, dtype=torch.int32, device=_DEV)
    _run_gvr2(logits, seq_lens, top_k, pre_idx, out_indices=out)
    _check_complete_exact(out, logits, n_valid, ref_vals, -7)


@requires_gvr2
def test_gvr2_neginf_tail_completeness():
    """Port of TRT-LLM PR #18501's second regression: an in-window -inf in the
    row's tail column (n_valid % 4 == 1, so that column lives outside the
    float4 register batch) drags the hint-free DEG bracket to -inf, every
    classify product becomes NaN and the histogram total is zero (pre-fix:
    whole rows unwritten). Odd rows keep fewer than top_k finite entries so the
    -inf tie class exercises the escape's fill-lane bound (pre-fix: duplicate
    indices from the -inf fill lanes of the last partial float4)."""
    top_k, bs, npad, n_valid = 1024, 256, 4096, 4093
    gen = torch.Generator(device=_DEV).manual_seed(top_k + n_valid)
    logits = torch.randn((bs, npad), generator=gen, dtype=torch.float32, device=_DEV)
    logits[:, n_valid:] = 3e38  # poison past the window
    logits[:, n_valid - 1] = float("-inf")  # in-window -inf in the tail column
    logits[1::2, 500:n_valid] = float("-inf")  # odd rows: n_finite < top_k
    masked = logits.clone()
    masked[:, n_valid:] = float("-inf")
    ref_vals = torch.topk(masked, top_k, dim=1).values
    pre_idx = torch.zeros((bs, top_k), dtype=torch.int32, device=_DEV)
    seq_lens = torch.full((bs,), n_valid, dtype=torch.int32, device=_DEV)
    out = torch.full((bs, top_k), -7, dtype=torch.int32, device=_DEV)
    _run_gvr2(logits, seq_lens, top_k, pre_idx, out_indices=out)
    _check_complete_exact(out, logits, n_valid, ref_vals, -7)


@requires_gvr2
@pytest.mark.parametrize(
    "n_valid,top_k,positions",
    [
        (4096, 1024, [1000]),  # in the register fold window (DKG issue #58 case A)
        (4096, 1024, [3000]),  # outside the window
        (4096, 512, [1000]),  # regimg flavor
        (4096, 2048, [1000]),  # plain reg (no img)
        (
            4096,
            1024,
            list(range(0, 4096, 4))[:1029],
        ),  # more +inf than K: every slot +inf
    ],
    ids=["in_window", "out_of_window", "k512", "k2048", "ties_gt_k"],
)
def test_gvr2_posinf_completeness(n_valid, top_k, positions):
    """Port of TRT-LLM PR #18625's regression (register family, DKG issue #58):
    a +inf inside the row drives the hint-free bracket maximum to +inf, the
    bracket width becomes infinite, the classify scale rcp(width) becomes 0
    and every value folds into bin 0, so the whole-bin emit dropped the +inf.
    The infinite width must now fail the collapse guard and take the
    key-space escape, where fkey(+inf) is the maximum key. In-window and
    out-of-window +inf, the regimg / plain-reg flavors and a more-than-K-ties
    row are pinned; N=4096 keeps the register families."""
    gen = torch.Generator(device=_DEV).manual_seed(top_k + n_valid)
    logits = torch.randn((1, n_valid), generator=gen, device=_DEV) * 2.0
    logits[0, positions] = float("inf")
    seq_lens = torch.full((1,), n_valid, dtype=torch.int32, device=_DEV)
    ref_vals = torch.topk(logits, top_k, dim=1).values
    for pre_idx in (
        torch.topk(logits, top_k, dim=1).indices.int().contiguous(),
        torch.full((1, top_k), -1, dtype=torch.int32, device=_DEV),
    ):
        out = torch.full((1, top_k), -7, dtype=torch.int32, device=_DEV)
        _run_gvr2(logits, seq_lens, top_k, pre_idx, out_indices=out)
        torch.cuda.synchronize()
        assert int((out == -7).sum()) == 0, "unwritten output slots"
        n_inf = int(torch.isinf(logits[0][out[0].long()]).sum())
        assert n_inf == min(top_k, len(positions)), "+inf dropped from the top-k"
        _check_exact(logits, out, n_valid, ref_vals)


@requires_gvr2
@pytest.mark.parametrize(
    "batch,n_valid,mode",
    [
        (4, 32768, "in_sample"),  # +inf among the first K columns (hint-free sample)
        (4, 32768, "out_of_sample"),  # +inf at column 30000
        (4, 65536, "in_sample"),  # crossing bin > CS*CMPC: degen path already exact
        (4, 32768, "quarter_random"),  # K/4 random +inf per row, random hint
    ],
    ids=["in_sample_32k", "out_of_sample_32k", "in_sample_64k", "quarter_random_32k"],
)
def test_gvr2_posinf_reg_clus(batch, n_valid, mode):
    """Port of TRT-LLM PR #18625's second commit (clustered-register family,
    DKG issue #58): a sampled +inf made the reg_clus bracket width infinite,
    the pre-fix guard accepted it, the classify scale became 0, every finite
    value landed in bin 1 and the +inf became NaN in the trash bin and was
    never staged, so the output was the true top-K with the +inf replaced by
    the (K+1)-th value (all slots valid). Rows above CS*CMPC = 32K columns took
    the whole-row ``degen`` path and were already exact; the fix routes an
    infinite-width bracket there too. With a hint the +inf is in the sample
    (oracle) or the sentinel bracket is installed (-1), so every variant must
    now be exact for both hints. 4 x 32K, K=1024 is the reg_clus route."""
    top_k = 1024
    gen = torch.Generator(device=_DEV).manual_seed(n_valid + batch)
    logits = torch.randn(batch, n_valid, generator=gen, device=_DEV) * 2.0
    if mode == "quarter_random":
        for r in range(batch):
            pos = torch.randperm(n_valid, generator=gen, device=_DEV)[: top_k // 4]
            logits[r, pos] = float("inf")
    else:
        logits[:, 1000 if mode == "in_sample" else 30000] = float("inf")
    n_inf = int(torch.isinf(logits[0]).sum())
    seq_lens = torch.full((batch,), n_valid, dtype=torch.int32, device=_DEV)
    ref = torch.sort(
        torch.topk(logits, top_k, dim=1).values, dim=1, descending=True
    ).values
    hints = [
        torch.topk(logits, top_k, dim=1).indices.int().contiguous(),
        torch.full((batch, top_k), -1, dtype=torch.int32, device=_DEV),
    ]
    if mode == "quarter_random":
        hints.append(
            torch.randint(
                0,
                n_valid,
                (batch, top_k),
                generator=gen,
                device=_DEV,
                dtype=torch.int32,
            )
        )
    for pre_idx in hints:
        out = torch.full((batch, top_k), -7, dtype=torch.int32, device=_DEV)
        _run_gvr2(logits, seq_lens, top_k, pre_idx, out_indices=out)
        torch.cuda.synchronize()
        assert int((out == -7).sum()) == 0, "unwritten output slots"
        assert bool(((out >= 0) & (out < n_valid)).all()), "index out of range"
        for r in range(batch):
            assert torch.unique(out[r]).numel() == top_k, (
                f"duplicate indices in row {r}"
            )
        sel = logits.gather(1, out.long())
        assert torch.equal(
            torch.isinf(sel).sum(dim=1),
            torch.full((batch,), min(top_k, n_inf), device=_DEV),
        ), "+inf dropped from the top-k"
        got = torch.sort(sel, dim=1, descending=True).values
        assert torch.equal(got, ref), "selected value multiset differs from torch.topk"


# +inf and -inf among finite scores on every family. DeepSeek-V4.1's block top-k
# forces each row's newest key (column n - 1) to +inf; these cases also put +inf
# and -inf at the row head, in the scalar tail lane (n % 4 != 0), at K and more
# than K random columns, and leave fewer than K finite scores. Hint-free and
# hinted (the hinted register arms bracket on the hinted columns' scores),
# unpaged; the ids name the launch each shape gets on a 148-SM B200.
_INF_SHAPES = [
    # rows, logits width (launch envelope), live length, top_k, family
    # DEG rung (bracket = the whole row); the first is the v41block 4K-block launch
    pytest.param(1, 4160, 4101, 2048, "reg", id="reg_deg_vpt2"),
    pytest.param(160, 4160, 4100, 2048, "reg", id="reg_deg_vpt4"),
    pytest.param(4, 1024, 1021, 512, "reg", id="reg_deg_vpt1"),
    pytest.param(256, 4096, 4093, 1024, "reg", id="reg_deg_nonbrl"),
    # rows > SMs with n < 2K: ballot emit (CUR off)
    pytest.param(160, 4000, 3997, 2048, "reg", id="reg_deg_ballot"),
    pytest.param(160, 1000, 997, 512, "reg", id="reg_deg_ballot_vpt1"),
    # bracket = the first K values (register fold, identity gather)
    pytest.param(1, 4096, 4093, 512, "reg", id="reg_fold_vpt1"),
    pytest.param(1, 12288, 12001, 2048, "reg", id="reg_gather_vpt4"),
    # K = 2048 rows of 4k - 3 columns: with fewer than K finite scores, upstream
    # returned repeated indices here, hinted and hint-free
    pytest.param(8, 8192, 8189, 2048, "reg", id="reg_k2048_4k_m3"),
    pytest.param(256, 4096, 4093, 512, "reg", id="reg_gather_nonbrl"),
    pytest.param(2, 32832, 32773, 2048, "reg_clus", id="reg_clus_cs8"),
    pytest.param(16, 32832, 32773, 2048, "reg_clus", id="reg_clus_cs4"),
    pytest.param(32, 131072, 32773, 1024, "clus", id="clus_cs4"),
    # main at the v41block serving width (SPLIT), big, and 512-thread slabs; the
    # SPLIT engines rank rows of up to 16384 columns with the register body, and
    # so do the one-CTA engines from an envelope of _MAIN_REG_ENV register rows
    # (main_big_reg; main_b512: 512 threads, rows of up to 8192 columns)
    pytest.param(1, 131104, 4101, 2048, "main", id="main_split"),
    pytest.param(1, 131104, 32773, 2048, "main", id="main_split_stream"),
    # clustered SPLIT: rows of the cluster band take the clustered register body
    pytest.param(1, 262208, 32773, 1024, "main", id="main_split_cluster"),
    pytest.param(16, 1048640, 60001, 2048, "main", id="main_split_cluster_k2048"),
    pytest.param(1, 131104, 2045, 512, "main", id="main_split_narrow"),
    pytest.param(64, 131072, 32773, 2048, "main", id="main_big"),
    pytest.param(64, 131104, 4101, 2048, "main", id="main_big_reg"),
    pytest.param(160, 131072, 4101, 2048, "main", id="main_b512"),
    pytest.param(160, 65472, 4101, 2048, "main", id="main_b512_stream"),
    # ragged v41block rows at the serving width, cycled over the batch: register
    # rows, a streaming row and rows of n <= K (identity path) in one launch
    pytest.param(
        160, 131104, (4101, 4100, 32773, 2049, 2048, 7), 2048, "main", id="v41_ragged"
    ),
]

_INF_PATTERNS = [
    "pos_newest",  # one +inf at column n - 1
    "pos_first",
    "pos_16",
    "pos_k",  # exactly K +inf
    "pos_gt_k",  # 1.5 K +inf: the selection is all +inf
    "pos_head_run",  # +inf at columns 0 .. K - 2
    "neg_newest",
    "neg_64",
    "neg_most",  # K / 2 finite scores left (newest one finite): -inf ties are selected
    "neg_most_tail",  # the same with the newest column -inf
    "mixed",  # +inf newest + K / 4 random +inf, 64 random -inf
    "mixed_neg_most",  # 16 +inf, K / 2 - 16 finite, the rest -inf
]


def _inf_columns(pattern, n, top_k, gen):
    """(+inf columns, -inf columns) for one row of live length n."""

    def rand(count):
        return torch.randperm(n, generator=gen, device=_DEV)[:count]

    def at(*cols):
        return torch.tensor(cols, dtype=torch.int64, device=_DEV)

    none = at()
    if pattern == "pos_newest":
        return at(n - 1), none
    if pattern == "pos_first":
        return at(0), none
    if pattern == "pos_16":
        return rand(16), none
    if pattern == "pos_k":
        return rand(top_k), none
    if pattern == "pos_gt_k":
        return rand(top_k + top_k // 2), none
    if pattern == "pos_head_run":
        return torch.arange(top_k - 1, device=_DEV), none
    if pattern == "neg_newest":
        return none, at(n - 1)
    if pattern == "neg_64":
        return none, rand(64)
    if pattern == "neg_most":  # columns 0 .. n - 2
        return none, torch.randperm(n - 1, generator=gen, device=_DEV)[: n - top_k // 2]
    if pattern == "neg_most_tail":
        head = torch.randperm(n - 1, generator=gen, device=_DEV)[: n - top_k // 2 - 1]
        return none, torch.cat([at(n - 1), head])
    if pattern == "mixed":
        perm = rand(top_k // 4 + 64)
        neg = perm[top_k // 4 :]
        return torch.cat([at(n - 1), perm[: top_k // 4]]), neg[neg != n - 1]
    if pattern == "mixed_neg_most":
        perm = rand(n - top_k // 2 + 16)
        return perm[:16], perm[16:]
    raise ValueError(pattern)


@requires_gvr2
@pytest.mark.parametrize("hinted", [False, True], ids=["hint_free", "hinted"])
@pytest.mark.parametrize("pattern", _INF_PATTERNS)
@pytest.mark.parametrize("rows,width,n_valid,top_k,family", _INF_SHAPES)
def test_gvr2_inf_scores_every_family(
    rows, width, n_valid, top_k, family, pattern, hinted
):
    """Rows holding +inf and -inf among finite scores are exact on every family:
    every output slot written, distinct in-row indices, and the selected values
    equal torch.topk's as a multiset (ties at the K-th value may pick other
    columns). The live length stays below the envelope and the columns past it
    are poisoned, so an out-of-row read fails the value check. A tuple of live
    lengths gives ragged rows (rows of n <= top_k: identity + -1 tail). Hinted
    launches pass top_k random in-row columns per row (so they hold +inf, -inf
    and finite scores as the pattern does), distinct in every row of at least
    top_k columns; a shorter row repeats columns, which is harmless because
    such a row takes the identity path and reads no hints. The family is
    checked after the values, so a wrong value fails as such."""
    seed = rows * 7 + width + top_k + _INF_PATTERNS.index(pattern)
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    ragged = isinstance(n_valid, tuple)
    n_r = [n_valid[r % len(n_valid)] if ragged else n_valid for r in range(rows)]
    logits = torch.randn(rows, width, generator=gen, device=_DEV) * 2.0
    for r, n in enumerate(n_r):
        logits[r, n:] = 3e38
        pos, neg = _inf_columns(pattern, n, top_k, gen)
        logits[r, pos] = float("inf")
        logits[r, neg] = float("-inf")
    seq_lens = torch.tensor(n_r, dtype=torch.int32, device=_DEV)
    pre_idx = None
    if hinted:  # its own generator: the scores match the hint-free case's
        hgen = torch.Generator(device=_DEV).manual_seed(seed + 1)
        pre_idx = torch.stack(
            [
                torch.randperm(max(n, top_k), generator=hgen, device=_DEV)[:top_k] % n
                for n in n_r
            ]
        ).to(torch.int32)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    _forget_launcher(rows, width, top_k, 1, 1, hint_free=not hinted)
    _run_gvr2(logits, seq_lens, top_k, pre_idx, out_indices=out)
    if ragged:
        torch.cuda.synchronize()
        assert int((out == -7).sum()) == 0, "unwritten output slots"
        _check_varlen_rows(logits, out, n_r, top_k)
    else:
        ref_vals = torch.topk(logits[:, :n_valid], top_k, dim=1).values
        _check_complete_exact(out, logits, n_valid, ref_vals, -7)
    _assert_family(rows, width, top_k, 1, 1, _b200_family(family), hint_free=not hinted)


@requires_gvr2
@pytest.mark.parametrize(
    "kv", [200, 256, 100000], ids=["in_range", "equal_width", "oversized"]
)
def test_gvr2_width_below_k(kv):
    """Logits narrower than top_k + 1: every row is short and must come back
    as identity + -1 tail whatever seq_lens says. The launcher used to hand
    the register families max(N, top_k + 1) as the row-read bound, so an
    oversized kv length made them read top_k + 1 elements at a 256-element
    row stride (into the next row, then past the tensor) and rank the
    garbage; row 2 is poisoned so a cross-row read from row 1 shows up."""
    rows, n, top_k = 3, 256, 512
    gen = torch.Generator(device=_DEV).manual_seed(7)
    logits = torch.randn(rows, n, generator=gen, device=_DEV)
    logits[2] = 3e38
    seq_lens = torch.full((rows,), kv, dtype=torch.int32, device=_DEV)
    pre_idx = torch.full((rows, top_k), -1, dtype=torch.int32, device=_DEV)
    indices, values = _run_gvr2(logits, seq_lens, top_k, pre_idx, return_values=True)
    _check_varlen_rows(logits, indices, [min(kv, n)] * rows, top_k, values=values)


@requires_gvr2
def test_gvr2_sequential_warmup_populates_exact_launchers():
    """warmup_varlen keyed its completion on the per-engine representative
    rows, so a second call adding a row count that maps to an already-warmed
    engine returned before that row count's launcher existed, and a CUDA-graph
    capture at that row count failed with the launcher-cache-miss error."""
    top_k, msl = 512, 8192
    npad = _round64(msl)
    rows = 61  # a row count no other test warms, so the precondition below holds

    def has_launcher(r):
        return any(
            k[0] == r and k[1] == npad and k[2] == top_k for k in _host._VARLEN_CACHE
        )

    _host.warmup_varlen(top_k, msl, num_rows_list=[64])
    assert not has_launcher(rows), (
        "precondition: the 61-row launcher must not exist yet"
    )
    _host.warmup_varlen(top_k, msl, num_rows_list=[rows, 64])
    assert has_launcher(rows), "61-row launcher missing after sequential warmup"
    logits = torch.zeros(rows, npad, device=_DEV)
    kv_lens = torch.full((rows,), msl, dtype=torch.int32, device=_DEV)
    pre_idx = torch.zeros(rows, top_k, dtype=torch.int32, device=_DEV)
    out = torch.empty(rows, top_k, dtype=torch.int32, device=_DEV)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            _host.run_varlen(logits, pre_idx, kv_lens, out, max_seq_len=msl)
    torch.cuda.synchronize()


@requires_gvr2
@pytest.mark.parametrize("page_size", [None, 64], ids=["unpaged", "paged64"])
def test_gvr2_warmup_launches_both_staged_output_variants(page_size):
    """The register family's staged-output emit is a compile dimension picked
    by the row count (one wave, rows <= SMs, stages; deeper grids emit
    directly), so one register band holds two kernel objects. warmup_varlen's
    band key did not include it: for a band spanning the SM count (N = 2048,
    K = 512 covers every row count) only the one-wave variant got an eager
    launch, and the many-wave variant was compiled by the final launcher
    population without ever being called, leaving its first-call gate cold
    for the capture that follows. next_n = 3 gives this test compile keys no
    other test warms, so the objects are cold beforehand."""
    top_k, msl, nn = 512, 2048, 3
    sms = _host._sm_count()
    rows = nn * sms  # past the SM count: the many-wave (direct-emit) variant
    npad = _round64(msl)
    page_shift = None if page_size is None else page_size.bit_length() - 1
    modes = [(False, None), (True, None)]  # (hint_free, page_shift)
    if page_shift is not None:
        modes.append((True, page_shift))

    def launcher(r, hf, ps):
        hits = [
            lc
            for key, lc in _host._VARLEN_CACHE.items()
            if key[:5] == (r, npad, top_k, msl, nn) and key[6:8] == (hf, ps)
        ]
        assert len(hits) == 1, (
            f"{len(hits)} launchers: rows={r} hint_free={hf} page_shift={ps}"
        )
        return hits[0]

    _host.warmup_varlen(
        top_k, msl, next_n=nn, num_rows_list=(rows,), page_size=page_size
    )
    torch.cuda.synchronize()
    for hf, ps in modes:
        many = launcher(rows, hf, ps)  # the requested geometry (many waves)
        one = launcher(nn, hf, ps)  # the band's first-row representative (one wave)
        assert many[0] == one[0] == "reg", (many[0], one[0])
        assert many[1] is not one[1], "the two row counts must compile distinct objects"
        assert _host._first_call_done(one[1]), (
            f"one-wave variant cold: hint_free={hf} page_shift={ps}"
        )
        assert _host._first_call_done(many[1]), (
            f"many-wave variant cold: hint_free={hf} page_shift={ps}"
        )
    # the capture the warmup is for, at the requested geometry (hint-free, and
    # paged through an identity table so slots are columns)
    gen = torch.Generator(device=_DEV).manual_seed(31)
    logits = torch.randn(rows, npad, generator=gen, device=_DEV) - 2.0
    batch = rows // nn
    seq_lens = torch.full((batch,), msl, dtype=torch.int32, device=_DEV)
    out = torch.empty(rows, top_k, dtype=torch.int32, device=_DEV)
    kw = {}
    if page_size is not None:
        pt = torch.arange(npad // page_size, dtype=torch.int32, device=_DEV)
        kw = dict(page_table=pt.repeat(batch, 1).contiguous(), page_size=page_size)
    s = torch.cuda.Stream()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        _run_gvr2(logits, seq_lens, top_k, None, out_indices=out, next_n=nn, **kw)
    torch.cuda.current_stream().wait_stream(s)
    g.replay()
    torch.cuda.synchronize()
    _check_varlen_rows(
        logits, out, _row_valid_lens([msl] * batch, rows, nn, 1, msl), top_k
    )


@requires_gvr2
def test_gvr2_rejects_overlapping_rows():
    """stride(0) < shape[1] (an expand view) is not a row-major layout the
    kernel can address; the checker used to derive npad = 0 from it and
    auto ranked gvr_2 first for the call."""
    from flashinfer.topk_varlen import topk_varlen as tv
    from flashinfer.utils import BackendSupportedError

    base = torch.randn(1, 8192, device=_DEV)
    x = base.expand(2, -1)
    seq_lens = torch.full((2,), 8192, dtype=torch.int32, device=_DEV)
    pre_idx = torch.full((2, 1024), -1, dtype=torch.int32, device=_DEV)
    assert not tv._gvr2_top_k_varlen_check(x, seq_lens, 1024, pre_idx=pre_idx)
    # a failed explicit-backend check surfaces as the decorator's
    # ValueError("Problem size is not supported ...")
    with pytest.raises((BackendSupportedError, ValueError), match="not supported"):
        _run_gvr2(x, seq_lens, 1024, pre_idx)
    out = torch.empty(2, 1024, dtype=torch.int32, device=_DEV)
    with pytest.raises(RuntimeError, match="overlap"):
        _host.run_varlen(x, pre_idx, seq_lens, out, max_seq_len=8192)
    # auto skips gvr_2 and radix (both gated) and lands on a backend that
    # handles the view (gvr or radix_filter): the result is exact
    indices, _ = flashinfer.top_k_varlen(x, seq_lens, 1024, pre_idx=pre_idx)
    ref = torch.sort(torch.topk(base[0], 1024).values).values
    for r in range(2):
        assert torch.equal(torch.sort(base[0][indices[r].long()]).values, ref)


@requires_gvr2
def test_gvr2_workspace_must_be_16_byte_aligned():
    """The compiled workspace ABI assumes 16-byte alignment; the host check
    used to accept 8 and let the DSL refuse the launch."""
    logits = torch.zeros(1, 4096, device=_DEV)
    buf = torch.zeros(_host.WS_BYTES + 16, dtype=torch.uint8, device=_DEV)
    _host.validate_run_ws(buf[16 : 16 + _host.WS_BYTES], logits)
    with pytest.raises(RuntimeError, match="16-byte"):
        _host.validate_run_ws(buf[8 : 8 + _host.WS_BYTES], logits)
    # pre_idx / indices declare the same 16-byte ABI: a shifted contiguous view
    # is refused by the host with a FlashInfer message (was a DSL error)
    seq_lens = torch.full((1,), 4096, dtype=torch.int32, device=_DEV)
    good = torch.zeros(1, 1024, dtype=torch.int32, device=_DEV)
    shifted = torch.zeros(1024 + 4, dtype=torch.int32, device=_DEV)[1:1025].view(
        1, 1024
    )
    with pytest.raises(RuntimeError, match="16-byte"):
        _host.run_varlen(logits, shifted, seq_lens, good.clone(), max_seq_len=4096)
    with pytest.raises(RuntimeError, match="16-byte"):
        _host.run_varlen(logits, good, seq_lens, shifted, max_seq_len=4096)


# ---------------------------------------------------------------------------
# route dispatch: pure-Python fuzz (CPU-only, no GPU required)
# ---------------------------------------------------------------------------


def test_gvr2_route_factorization_fuzz():
    """route_split(b,n,npad,k) must reproduce route() exactly — the lossless
    static/dynamic factorization the varlen engine's per-row re-derivation
    relies on."""
    checked = 0
    npad = 1 << 20
    for k in (512, 1024, 2048):
        bases = (
            2 * k,
            3 * k,
            4 * k + 64,
            2560,
            4096,
            8192,
            16384,
            4 * 1024,
            4 * 4096,
            4 * 32768,
            65536,
            131072,
            262144,
        )
        for b in (1, 8, 16, 64, 148, 296, 1024):
            ns = set()
            for base in bases:
                for d in range(-4, 5):
                    n = base + d
                    if k < n <= npad:
                        ns.add(n)
            ns.update(range(k + 1, npad, 4999))
            s = (b * 2654435761 + k) % (1 << 31)
            for _ in range(400):
                s = (s * 1103515245 + 12345) % (1 << 31)
                ns.add(k + 1 + s % (npad - k - 1))
            for n in sorted(ns):
                assert _host.route_split(b, n, npad, k) == _host.route(b, n, npad, k), (
                    b,
                    n,
                    npad,
                    k,
                )
                checked += 1
    assert checked > 10_000


def test_gvr2_route_bands_contiguous():
    bands = _host.route_bands(8, 262144, 1024)
    lo_expect = 1024 + 1
    for lo, hi, st in bands:
        assert lo == lo_expect, (lo, lo_expect)
        assert hi >= lo
        lo_expect = hi + 1
        for f in _host._DYN_RT[st["kernel"]]:
            assert f not in st["rt"], (st["kernel"], f)
    assert lo_expect == 262144 + 1


def test_gvr2_route_pure_and_total():
    for k in (512, 1024, 2048):
        for b in (1, 4, 16, 64, 148, 296, 512, 1024, 4096, 8192):
            for n in (k + 1, 4096, 65536, 262144, 1 << 20):
                if n <= k:
                    continue
                plan = _host.route(b, n, (n + 63) // 64 * 64, k)
                assert plan["kernel"] in ("main", "reg", "regimg", "clus", "reg_clus")
                assert plan["block"] >= 128
                assert plan["grid"][0] >= 1


# ---------------------------------------------------------------------------
# hint-free gvr_2 (FlashInfer-local: pre_idx=None runs on a cached arange
# anchor) + the FlashInfer-local route() rungs in the 4K < n <= 8K band
# ---------------------------------------------------------------------------


@requires_gvr2
@pytest.mark.parametrize(
    "kv,next_n,cr,top_k",
    [
        ([8192, 5000, 300, 1], 1, 1, 512),  # reg VPT=2 rung + short rows
        ([8192 * 4, 6000 * 4, 2048 * 4], 2, 4, 512),  # MTP rows, cr=4
        ([65536, 40000, 1000], 1, 1, 1024),  # reg_clus band
        (
            [32768, 20000, 2049, 2048, 1500, 1],
            1,
            1,
            2048,
        ),  # reg_clus, K > BLKC: short rows stride the identity write
        ([262144, 100000, 2047], 1, 1, 2048),  # main/clus band, K=2048
        ([8192] * 200 + [100] * 56, 1, 1, 512),  # b > sms BLK=512/VPT=4 rung
    ],
)
def test_gvr2_hint_free_exact(kv, next_n, cr, top_k):
    """pre_idx=None is exact on every family (the hint only steers sampling);
    short rows take the identity path, tails are -1, poisoned padding is
    never read. The 256-row case must land on the FlashInfer-local BLK=512
    rung (asserted through the launcher cache), not the pre-existing
    n4 <= 1024 branch."""
    logits, seq_lens, _, n_r, msl_c = _make_varlen_case(kv, next_n, cr, top_k, seed=7)
    if len(kv) == 256:
        want = _host.route(256, msl_c, msl_c, top_k, sms=_host._sm_count())
        assert want["kernel"] == "reg" and want["tpl"][:3] == (512, 4, 2), want["tpl"]
    indices, values = _run_gvr2(
        logits,
        seq_lens,
        top_k,
        None,
        next_n=next_n,
        compress_ratio=cr,
        return_values=True,
    )
    _check_varlen_rows(logits, indices, n_r, top_k, values)


@requires_gvr2
@pytest.mark.parametrize("hinted", [True, False], ids=["hinted", "hint_free"])
@pytest.mark.parametrize("n", [4160, 8192])
@pytest.mark.parametrize("rows", [600, 1024])
def test_gvr2_k2048_register_rung_oracle(rows, n, hinted):
    """GPU oracle for the FlashInfer-local K = 2048 register rung (BLK=512,
    VPT=4, MINB=2), admitted through 1024 rows over the whole 4K < n <= 8K
    band (upstream: 592 rows); the route tests pin only the selection. Mixed
    lengths (short rows, rows at K and K + 1, full rows), hinted and
    hint-free, at the newly admitted 600 / 1024 row counts and both band
    edges."""
    from flashinfer.topk_varlen.kernels import gvr2_topk_host as _host

    top_k = 2048
    gen = torch.Generator(device=_DEV).manual_seed(rows + n)
    kv = torch.randint(1, n + 1, (rows,), generator=gen, device=_DEV).tolist()
    kv[0] = n  # pin the envelope so route sees the full width
    kv[1], kv[2], kv[3] = (
        top_k,
        top_k + 1,
        1,
    )  # identity edge, first real row, 1-token row
    logits, seq_lens, pre_idx, n_r, msl_c = _make_varlen_case(
        kv, 1, 1, top_k, seed=rows, msl_c=_round64(n)
    )
    plan = _host.route(rows, msl_c, msl_c, top_k, sms=_host._sm_count())
    assert plan["kernel"] == "reg" and plan["tpl"][:3] == (512, 4, 2), plan["tpl"]
    indices, values = _run_gvr2(
        logits, seq_lens, top_k, pre_idx if hinted else None, return_values=True
    )
    _check_varlen_rows(logits, indices, n_r, top_k, values)


@requires_gvr2
def test_gvr2_hint_free_cuda_graph_replay():
    """Hint-free calls replay under CUDA graphs: the hint-free engines are
    distinct compiled objects (hint-gather sites compiled out, TRT-LLM #18410),
    so hint mode IS a warm-up dimension — a hinted eager call does not warm a
    hint-free capture of the same geometry (raises loudly under capture), an
    eager hint-free call or ``warmup_varlen`` does; seq_lens contents may
    change between replays."""
    from flashinfer.topk_varlen.kernels import gvr2_topk_host as _host

    top_k, n = 512, 8192
    kv_a = [8192, 4096, 700, 8192]
    logits, seq_lens, _, n_r_a, _ = _make_varlen_case(
        kv_a, 1, 1, top_k, seed=3, msl_c=n
    )
    out = torch.empty(len(kv_a), top_k, dtype=torch.int32, device=_DEV)
    s = torch.cuda.Stream()  # every eager warm-up below runs on the capturing stream
    # eager hint-free call: compiles the hint-free launcher
    with torch.cuda.stream(s):
        _run_gvr2(logits, seq_lens, top_k, None, out_indices=out)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        _run_gvr2(logits, seq_lens, top_k, None, out_indices=out)
    torch.cuda.current_stream().wait_stream(s)
    g.replay()
    torch.cuda.synchronize()
    _check_varlen_rows(logits, out, n_r_a, top_k)
    # grow / shrink rows between replays
    kv_b = [3000, 8192, 8192, 100]
    seq_lens.copy_(torch.tensor(kv_b, dtype=torch.int32, device=_DEV))
    n_r_b = _row_valid_lens(kv_b, len(kv_b), 1, 1, n)
    for r in range(len(kv_b)):
        logits[r, n_r_b[r] :] = 3e38
        logits[r, : n_r_b[r]] = torch.randn(n_r_b[r], device=_DEV) - 2.0
    g.replay()
    torch.cuda.synchronize()
    _check_varlen_rows(logits, out, n_r_b, top_k)
    # hint mode IS a warm-up dimension: a HINTED eager call at a new batch
    # compiles only the hinted launcher, so a hint-free capture of the same
    # geometry is refused; one eager hint-free call then makes it succeed
    big = 4 * len(kv_a) + 3
    logits_b = torch.randn(big, n, device=_DEV)
    seq_b = torch.full((big,), n, dtype=torch.int32, device=_DEV)
    hint = torch.zeros(big, top_k, dtype=torch.int32, device=_DEV)
    out_b = torch.empty(big, top_k, dtype=torch.int32, device=_DEV)
    with torch.cuda.stream(s):  # hinted eager warm-up, on the capturing stream
        _run_gvr2(logits_b, seq_b, top_k, hint, out_indices=out_b)
    torch.cuda.synchronize()
    g2 = torch.cuda.CUDAGraph()
    s.wait_stream(torch.cuda.current_stream())
    with (
        pytest.raises(RuntimeError, match="varlen launcher not compiled"),
        torch.cuda.stream(s),
        torch.cuda.graph(g2, stream=s),
    ):
        _run_gvr2(logits_b, seq_b, top_k, None, out_indices=out_b)
    torch.cuda.synchronize()
    with torch.cuda.stream(s):
        _run_gvr2(logits_b, seq_b, top_k, None, out_indices=out_b)
    torch.cuda.synchronize()
    g2 = torch.cuda.CUDAGraph()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(g2, stream=s):
        _run_gvr2(logits_b, seq_b, top_k, None, out_indices=out_b)
    torch.cuda.current_stream().wait_stream(s)
    g2.replay()
    torch.cuda.synchronize()
    _check_varlen_rows(logits_b, out_b, [n] * big, top_k)
    # a batch no eager call has seen is refused under capture ...
    huge = 4 * big + 8
    logits_h = torch.randn(huge, n, device=_DEV)
    seq_h = torch.full((huge,), n, dtype=torch.int32, device=_DEV)
    out_h = torch.empty(huge, top_k, dtype=torch.int32, device=_DEV)
    g3 = torch.cuda.CUDAGraph()
    s.wait_stream(torch.cuda.current_stream())
    with (
        pytest.raises(RuntimeError, match="varlen launcher not compiled"),
        torch.cuda.stream(s),
        torch.cuda.graph(g3, stream=s),
    ):
        _run_gvr2(logits_h, seq_h, top_k, None, out_indices=out_h)
    torch.cuda.synchronize()
    # ... and warmup_varlen compiles BOTH hint modes for its row counts, so
    # the same capture then succeeds
    with torch.cuda.stream(s):
        _host.warmup_varlen(top_k, n, num_rows_list=(huge,))
    torch.cuda.synchronize()
    g4 = torch.cuda.CUDAGraph()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(g4, stream=s):
        _run_gvr2(logits_h, seq_h, top_k, None, out_indices=out_h)
    torch.cuda.current_stream().wait_stream(s)
    g4.replay()
    torch.cuda.synchronize()
    _check_varlen_rows(logits_h, out_h, [n] * huge, top_k)


@requires_gvr2
def test_gvr2_hint_free_host_requires_top_k():
    from flashinfer.topk_varlen.kernels import gvr2_topk_host as _host

    logits = torch.randn(2, 4096, device=_DEV)
    kv = torch.full((2,), 4096, dtype=torch.int32, device=_DEV)
    out = torch.empty(2, 512, dtype=torch.int32, device=_DEV)
    with pytest.raises(RuntimeError, match="top_k is required"):
        _host.run_varlen(logits, None, kv, out)
    hint = torch.zeros(2, 1024, dtype=torch.int32, device=_DEV)
    with pytest.raises(RuntimeError, match="top_k=512 != pre_idx"):
        _host.run_varlen(logits, hint, kv, out, top_k=512)


def test_gvr2_route_local_rungs():
    """The FlashInfer-local rungs (4K < n <= 8K): VPT=2 for b <= 148,
    BLK=512/VPT=4/MINB=2 for 148 < b <= 296 (one wave) — with NBH == IMGOFF
    (asserted at launch) — a second wave (b <= 592) for n >= 6144, the same
    kernel up to 1024 rows for K = 2048 at every n of the band, the main slab
    beyond, and the upstream VPT=4 rung untouched above 8K."""
    from flashinfer.topk_varlen.kernels import gvr2_topk_host as _host

    for k in (512, 1024, 2048):
        for n in (4100, 6144, 8192):
            p = _host.route(8, n, _round64(n), k)
            assert p["kernel"] == "reg" and p["tpl"][:3] == (1024, 2, 1), (
                n,
                k,
                p["tpl"],
            )
            assert p["rt"]["IMGOFF"] == p["tpl"][7]
            p = _host.route(256, n, _round64(n), k)
            assert p["kernel"] == "reg" and p["tpl"][:3] == (512, 4, 2), (
                n,
                k,
                p["tpl"],
            )
            assert p["rt"]["IMGOFF"] == p["tpl"][7] == _host.NB
            assert _host.route(296, n, _round64(n), k)["tpl"][:3] == (512, 4, 2)
            # second wave only for the upper half of the band (n4 >= 1536);
            # K = 2048 keeps the register kernel up to 1024 rows at every n
            second = "reg" if (n >= 6144 or k == 2048) else "main"
            beyond = "reg" if k == 2048 else "main"
            assert _host.route(297, n, _round64(n), k)["kernel"] == second
            assert _host.route(512, n, _round64(n), k)["kernel"] == second
            assert _host.route(592, n, _round64(n), k)["kernel"] == second
            assert _host.route(593, n, _round64(n), k)["kernel"] == beyond
            p = _host.route(1024, n, _round64(n), k)
            assert p["kernel"] == beyond
            if k == 2048:
                assert p["tpl"][:3] == (512, 4, 2) and p["rt"]["IMGOFF"] == _host.NB
            assert _host.route(1025, n, _round64(n), k)["kernel"] == "main"
        p = _host.route(8, 12288, 12288, k)
        assert p["kernel"] == "reg" and p["tpl"][:3] == (1024, 4, 1)
        p = _host.route(256, 12288, 12288, k)
        assert p["kernel"] == "main"
    # the lossless static/dynamic factorization must still hold on the new rungs
    for b, n in ((8, 8192), (256, 8192), (149, 5000), (148, 5000)):
        assert _host.route_split(b, n, _round64(n), 512) == _host.route(
            b, n, _round64(n), 512
        )


def test_gvr2_route_sm_count_aware():
    """FlashInfer-local: the register band is sized by the device SM count
    (`sms`; B200 148, B300 160, Rubin 208) — rows in (148, sms] are one wave
    of 1024-thread CTAs there — while the streaming constants stay at
    upstream's 148, so plans outside the register band are identical for
    every sms. Default sms=148 reproduces the B200 dispatch exactly."""
    from flashinfer.topk_varlen.kernels import gvr2_topk_host as _host

    for k in (512, 1024, 2048):
        for sms in (160, 208):
            # rows between 148 and sms: wide on this part -> register rungs
            p = _host.route(sms, 8192, 8192, k, sms=sms)
            assert p["kernel"] == "reg" and p["tpl"][:3] == (1024, 2, 1), (
                k,
                sms,
                p["tpl"],
            )
            assert p["rt"]["QC"] == _host.QUADC  # the b > sms flag follows sms too
            p = _host.route(sms, 12288, 12288, k, sms=sms)
            assert p["kernel"] == "reg" and p["tpl"][:3] == (1024, 4, 1), (
                k,
                sms,
                p["tpl"],
            )
            assert (
                _host.route(sms, 12288, 12288, k)["kernel"] == "main"
            )  # default 148: slab
            # wave cutoffs of the BLK=512 rung scale with sms: one wave for the
            # whole band, a second wave (<= 4*sms) only from n=6144 up; K=2048
            # keeps the register kernel up to 1024 rows regardless of sms
            beyond = "reg" if k == 2048 else "main"
            for n_, b_, want in (
                (8192, 2 * sms, "reg"),
                (6140, 2 * sms, "reg"),
                (8192, 4 * sms, "reg"),
                (6144, 4 * sms, "reg"),
                (8192, 4 * sms + 1, beyond if 4 * sms + 1 <= 1024 else "main"),
                (6140, 2 * sms + 1, beyond),
                (8192, 1025, "main"),
            ):
                p = _host.route(b_, n_, n_, k, sms=sms)
                assert p["kernel"] == want, (k, sms, n_, b_, p["kernel"])
                if want == "reg":
                    assert p["tpl"][:3] == (512, 4, 2)
            # streaming half untouched by sms (b > sms, n outside the register band)
            for b, n in ((sms + 1, 131072), (192, 131072), (256, 32768), (400, 65536)):
                assert _host.route(b, n, n, k, sms=sms) == _host.route(b, n, n, k)
            # the lossless static/dynamic factorization holds for every sms
            for b, n in ((sms, 8192), (sms + 8, 8192), (2 * sms, 6144), (192, 131072)):
                assert _host.route_split(b, n, _round64(n), k, sms=sms) == _host.route(
                    b, n, _round64(n), k, sms=sms
                )
    # sms is part of the launcher cache key (a heterogeneous process must not
    # reuse a plan sized for another part's SM count)
    assert (
        _host._sm_count()
        == torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        if torch.cuda.is_available()
        else True
    )


@requires_gvr2
def test_gvr2_hint_free_concurrent_first_calls_on_many_streams_are_exact():
    """Hint-free cold start from several threads on several streams at several
    batches: the hint-free engines hold no per-batch host state (no anchor
    table since TRT-LLM #18410 was ported), so every call is exact and no
    thread sees an error."""
    import threading

    top_k, n = 1024, 8192
    batches = [8, 200, 64, 512, 16, 300, 128, 40]
    streams = [torch.cuda.Stream() for _ in batches]
    logits = torch.randn(max(batches), n, device=_DEV)
    seq = torch.full((max(batches),), n, dtype=torch.int32, device=_DEV)
    outs = [torch.full((b, top_k), -7, dtype=torch.int32, device=_DEV) for b in batches]
    torch.cuda.synchronize()
    errors = []
    barrier = threading.Barrier(len(batches), timeout=120)

    def run(i, b):
        try:
            with torch.cuda.stream(streams[i]):
                barrier.wait()
                _run_gvr2(logits[:b], seq[:b], top_k, None, out_indices=outs[i])
                streams[i].synchronize()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i, b)) for i, b in enumerate(batches)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    for b, out in zip(batches, outs, strict=True):
        _check_varlen_rows(logits[:b], out, [n] * b, top_k)


def test_gvr2_route_reg_clus_k2048():
    """K = 2048 is admitted to the clustered register family (FlashInfer-local;
    upstream gates it at k <= BLKC): every admitted row count up to 32K, and
    above 32K only while the cluster grid fits one GPC wave (b * cs <= 7/8 of
    the SM count: 129 on B200, 182 on Rubin)."""
    r = _host.route
    for n in (20480, 32768):
        assert r(1, n, _round64(n), 2048)["kernel"] == "reg_clus"
        assert (
            r(37, n, _round64(n), 2048)["kernel"] == "reg_clus"
        )  # 148 CTAs, still beats the slab here
        assert r(64, n, _round64(n), 2048)["tpl"] == (1024, 4, 2)
        assert (
            r(75, n, _round64(n), 2048)["kernel"] == "main"
        )  # no cluster fits (av == 1)
    for n in (49152, 65536):
        assert r(1, n, _round64(n), 2048)["kernel"] == "reg_clus"
        assert r(32, n, _round64(n), 2048)["tpl"] == (
            1024,
            4,
            4,
        )  # 128 CTAs: one wave on B200
        assert (
            r(37, n, _round64(n), 2048)["kernel"] == "main"
        )  # 148 CTAs of 4-clusters: two waves on B200
        assert r(44, n, _round64(n), 2048, sms=208)["tpl"] == (
            1024,
            4,
            4,
        )  # Rubin: 176 CTAs fit
        assert (
            r(52, n, _round64(n), 2048, sms=208)["kernel"] == "main"
        )  # Rubin: 208 CTAs do not
    # K <= BLKC admission unchanged by the wave gate
    assert r(37, 65536, 65536, 1024)["kernel"] == "reg_clus"
    assert (
        r(1, 16384, 16384, 2048)["kernel"] == "reg"
    )  # below the band: register rung as before


def test_gvr2_route_unsplit_slab_regime():
    """Unsplit slab rows (R == 1) in the 75-148 row band with rows of <= 64K
    columns take the b > 148 configuration ((512, 8, 2): 512 threads, two CTAs
    per SM) instead of upstream's one-wave 1024-thread slab; the split slab
    (R > 1), 33-74 rows and rows above 64K keep the big regime (FlashInfer-
    local, see _big_regime)."""
    r = _host.route
    for k in (512, 1024, 2048):
        for b in (75, 104, 148):
            for n in (32768, 49152, 65536):
                p = r(b, n, _round64(n), k)
                # tpl = (BLK, U, MINB, ...)
                assert p["kernel"] == "main" and p["tpl"][:3] == (512, 8, 2), (
                    k,
                    b,
                    n,
                    p["tpl"],
                )
                assert p["rt"]["R"] == 1 and p["rt"]["SCAP_"] == (
                    8192 if k > 1024 else 4096
                )
            # above 64K the band keeps the 1024-thread configuration
            p = r(b, 65540, _round64(65540), k)
            assert p["kernel"] == "main" and (p["tpl"][0], p["tpl"][2]) == (1024, 1)
            assert p["rt"]["SCAP_"] == 16384
    # 33-74 unsplit rows (K = 2048 above 32K) keep the big configuration
    p = r(37, 65536, 65536, 2048)
    assert p["kernel"] == "main" and p["tpl"][0] == 1024 and p["rt"]["R"] == 1
    # split slab at <= 74 rows keeps the 1024-thread big configuration
    p = r(16, 262144, 262144, 2048)
    assert p["kernel"] == "main" and (p["tpl"][0], p["tpl"][2]) == (1024, 1)
    assert p["rt"]["R"] > 1 and p["rt"]["SCAP_"] == 8192
    p = r(1, 1 << 20, 1 << 20, 1024)
    assert p["kernel"] == "main" and p["tpl"][0] == 1024 and p["rt"]["R"] == 148
    # b > 148 unchanged
    assert r(200, 65536, 65536, 512)["tpl"][:3] == (512, 8, 2)
    assert r(304, 65536, 65536, 1024)["tpl"][:3] == (256, 8, 4)
    assert _host._big_regime(148, 1, 16384) is False
    assert _host._big_regime(148, 1, 16385) is True
    assert (
        _host._big_regime(74, 1, 16384) is True
        and _host._big_regime(74, 2, 8192) is True
    )
    assert _host._big_regime(149, 1, 8192) is False  # b > 148: never big


def test_gvr2_route_split_rows_bound(monkeypatch):
    """The workspace holds the SPLIT arrival words of _MAXC rows (row _MAXC's word
    would be row 0's slab offset), so route() and route_streaming() refuse a SPLIT
    launch of more rows. Reachable plans split only up to 74 rows, so the bound
    is lowered to show the refusal."""
    assert _host.route(16, 1048640, 1048640, 1024)["tpl"][5]
    monkeypatch.setattr(_host, "_MAXC", 15)
    with pytest.raises(RuntimeError, match="at most 15 rows"):
        _host.route(16, 1048640, 1048640, 1024)
    with pytest.raises(RuntimeError, match="at most 15 rows"):
        _host.route_streaming(16, 1048640, 1048640, 1024, force_main=True)
    assert _host.route(15, 1048640, 1048640, 1024)["tpl"][5]  # the bound itself


def test_gvr2_route_reg_clus_sm_count_aware():
    """The clustered-register admission (`av`) follows the SM count on parts with
    >= 148 SMs (Rubin/B300: bigger clusters, reg_clus where B200 falls to the
    slab) and keeps upstream's 148 below it (DRIVE P2021 measured mixed)."""
    r = _host.route
    # Rubin: 4-CTA clusters instead of 2-CTA at b 38-48, 16K-32K
    for n in (16388, 24576, 32768):
        assert r(40, n, _round64(n), 512)["tpl"] == (1024, 4, 2)
        assert r(40, n, _round64(n), 512, sms=208)["tpl"] == (1024, 2, 4)
        # reg_clus instead of main at b 80-104
        assert r(96, n, _round64(n), 512)["kernel"] == "main"
        assert r(96, n, _round64(n), 512, sms=208)["kernel"] == "reg_clus"
    # Rubin/B300: reg_clus instead of main/clus at 48K-64K, b 38-48
    for sms in (158, 160, 208):
        assert r(38, 49152, 49152, 512, sms=sms)["kernel"] == "reg_clus"
        assert r(38, 65536, 65536, 1024, sms=sms)["kernel"] == "reg_clus"
    assert r(38, 49152, 49152, 512)["kernel"] == "main"
    assert r(38, 65536, 65536, 1024)["kernel"] == "clus"
    # below 148 SMs the upstream admission is kept
    for n in (16388, 65536, 131072):
        for b in (9, 12, 24, 48):
            assert r(b, n, _round64(n), 512, sms=68) == r(b, n, _round64(n), 512)
    # the factorization stays lossless with the extra rung selections
    for b, n, sms in ((40, 16388, 208), (96, 32768, 208), (38, 65536, 160)):
        assert _host.route_split(b, n, _round64(n), 512, sms=sms) == r(
            b, n, _round64(n), 512, sms=sms
        )


def test_gvr2_route_bands_follow_sm_count():
    """route_bands(sms=...) enumerates the bands of the part it is given: at
    b=160 the 148-SM bands put 8K<n<=16K on the slab (one BLK=512 wave covers
    only n<=8K there), the 208-SM bands keep all of 4K<n<=16K on the register
    kernels (b=160 is `wide`), and every band's plan equals route_static at
    both ends."""
    b, npad, k = 160, 16384, 512
    for sms in (148, 208):
        bands = _host.route_bands(b, npad, k, n_lo=4097, n_hi=16384, sms=sms)
        assert bands and bands[0][0] == 4097 and bands[-1][1] == 16384
        for lo, hi, plan in bands:
            assert plan == _host.route_static(b, lo, npad, k, sms=sms)
            assert plan == _host.route_static(b, hi, npad, k, sms=sms)
    kinds_148 = {
        p["kernel"] for _, _, p in _host.route_bands(b, npad, k, 4097, 16384, sms=148)
    }
    kinds_208 = {
        p["kernel"] for _, _, p in _host.route_bands(b, npad, k, 4097, 16384, sms=208)
    }
    # (n=4097..4099 still has n4 == 1024: the regimg flavour where b=160 is
    # `wide`, i.e. on the 208-SM part only)
    assert kinds_148 == {"reg", "main"} and kinds_208 == {"reg", "regimg"}
    # the 148-SM slab band starts at the first n with n4 = n >> 2 > 2048
    slab = [
        (lo, hi)
        for lo, hi, p in _host.route_bands(b, npad, k, 4097, 16384, sms=148)
        if p["kernel"] == "main"
    ]
    assert slab and slab[0][0] == 8196 and slab[-1][1] == 16384
    assert _host.route_bands(b, npad, k, 4097, 16384) == _host.route_bands(
        b, npad, k, 4097, 16384, sms=148
    )


@requires_gvr2
def test_gvr2_release_cached_resources():
    """flashinfer.topk_varlen.release_gvr2_resources(): drops every default
    workspace slab of the device, returns the bytes released (at least one
    slab), and the allocator's footprint falls by that much; the next eager
    launch recreates its stream's slab, and a slab-using capture right after a
    release (no warm-up on that stream) raises the documented error instead of
    allocating — hinted or hint-free."""
    from flashinfer.topk_varlen import release_gvr2_resources

    rows, n, k = 16, 131072, 512
    lc = _host._varlen_launcher(rows, n, k, n, 1, 1)
    if not (lc[0] == "main" and lc[2][5] > 1):
        pytest.skip(f"shape routes to {lc[0]} (no workspace use) on this device")
    dev = torch.cuda.current_device()
    gen = torch.Generator(device=_DEV).manual_seed(91)
    logits = torch.randn(rows, n, generator=gen, device=_DEV)
    seq = torch.randint(
        50000, n, (rows,), generator=gen, device=_DEV, dtype=torch.int32
    )
    out = torch.empty(rows, k, dtype=torch.int32, device=_DEV)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):  # creates s's slab (hint-free launch)
        _run_gvr2(logits, seq, k, None, out_indices=out)
    torch.cuda.synchronize()
    assert (dev, s.cuda_stream) in _host._ws_keep
    slab_bytes = _host.workspace_bytes()
    before = torch.cuda.memory_allocated(dev)
    freed = release_gvr2_resources()
    assert freed >= slab_bytes, (freed, slab_bytes)
    assert not any(key[0] == dev for key in _host._ws_keep)
    assert before - torch.cuda.memory_allocated(dev) >= freed - 1024, (
        before,
        torch.cuda.memory_allocated(dev),
        freed,
    )
    # capture without a fresh warm-up on s: loud, not a silent allocation.
    # Hinted capture: the WORKSPACE guard must be the one that raises, and it
    # must not have allocated a slab from the graph pool.
    pre = (
        torch.arange(k, dtype=torch.int32, device=_DEV)
        .unsqueeze(0)
        .expand(rows, k)
        .contiguous()
    )
    g = torch.cuda.CUDAGraph()
    with (
        pytest.raises(RuntimeError, match="no slab for this stream"),
        torch.cuda.stream(s),
        torch.cuda.graph(g, stream=s),
    ):
        _run_gvr2(logits, seq, k, pre, out_indices=out)
    torch.cuda.synchronize()
    assert not any(key[0] == dev for key in _host._ws_keep), "capture allocated a slab"
    # hint-free capture after release: the same workspace guard (the launcher
    # itself is still compiled; only the slab was released)
    g = torch.cuda.CUDAGraph()
    with (
        pytest.raises(RuntimeError, match="no slab for this stream"),
        torch.cuda.stream(s),
        torch.cuda.graph(g, stream=s),
    ):
        _run_gvr2(logits, seq, k, None, out_indices=out)
    torch.cuda.synchronize()
    assert not any(key[0] == dev for key in _host._ws_keep), "capture allocated a slab"
    # eager launch recreates the slab, and the result is exact
    with torch.cuda.stream(s):
        _run_gvr2(logits, seq, k, None, out_indices=out)
    torch.cuda.synchronize()
    assert (dev, s.cuda_stream) in _host._ws_keep
    _check_varlen_rows(logits, out, seq.tolist(), k)
    # releasing when nothing is cached is a no-op returning 0; int / device /
    # string spellings of the same CUDA device are all accepted
    release_gvr2_resources(torch.device(_DEV, dev))
    assert release_gvr2_resources(dev) == 0
    assert release_gvr2_resources(f"cuda:{dev}") == 0
    assert release_gvr2_resources() == 0


def test_gvr2_release_without_loaded_host_is_a_no_op():
    """`release_gvr2_resources` in a process that never ran gvr_2: returns 0
    without importing the gvr_2 host module (and so without importing the
    optional CuTe-DSL kernel modules on installations that lack them), while
    the device-argument contract still holds ("cpu" raises). Runs in a fresh
    interpreter because this process has the host loaded."""
    import os
    import subprocess
    import sys

    import flashinfer

    code = (
        "import sys; import flashinfer.topk_varlen as t\n"
        "H = 'flashinfer.topk_varlen.kernels.gvr2_topk_host'\n"
        "assert H not in sys.modules\n"
        "assert t.release_gvr2_resources() == 0\n"
        "assert t.release_gvr2_resources(0) == 0\n"
        "assert H not in sys.modules, 'release imported the gvr_2 host'\n"
        "try:\n    t.release_gvr2_resources('cpu')\nexcept ValueError as e:\n"
        "    assert 'expected a CUDA device' in str(e)\nelse:\n    raise SystemExit('cpu accepted')\n"
        "print('OK')\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(flashinfer.__file__)))
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "PYTHONPATH": root},
    )
    assert r.returncode == 0 and r.stdout.strip().endswith("OK"), (
        r.stdout,
        r.stderr[-2000:],
    )


@requires_gvr2
def test_gvr2_release_rejects_non_cuda_device():
    """A non-CUDA device argument must raise, never redirect the cleanup to a
    CUDA device: "cpu" is not "the current CUDA device" and "cpu:1" is not
    CUDA device 1. The caches stay intact."""
    from flashinfer.topk_varlen import release_gvr2_resources

    rows, n, k = 16, 131072, 512
    lc = _host._varlen_launcher(rows, n, k, n, 1, 1)
    if not (lc[0] == "main" and lc[2][5] > 1):
        pytest.skip(f"shape routes to {lc[0]} (no workspace use) on this device")
    dev = torch.cuda.current_device()
    gen = torch.Generator(device=_DEV).manual_seed(92)
    logits = torch.randn(rows, n, generator=gen, device=_DEV)
    seq = torch.randint(
        50000, n, (rows,), generator=gen, device=_DEV, dtype=torch.int32
    )
    out = torch.empty(rows, k, dtype=torch.int32, device=_DEV)
    _run_gvr2(logits, seq, k, None, out_indices=out)
    torch.cuda.synchronize()
    slabs = sum(1 for key in _host._ws_keep if key[0] == dev)
    assert slabs
    for bad in ("cpu", "cpu:1", torch.device("cpu"), torch.device("cpu", 1)):
        with pytest.raises(ValueError, match="expected a CUDA device"):
            release_gvr2_resources(bad)
        assert sum(1 for key in _host._ws_keep if key[0] == dev) == slabs


@requires_gvr2
def test_gvr2_release_is_per_device():
    """Releasing one device leaves the other device's slabs untouched (two
    GPUs; on one GPU the test only checks the single-device path)."""
    from flashinfer.topk_varlen import release_gvr2_resources

    dev = torch.cuda.current_device()
    devices = [dev]
    if torch.cuda.device_count() > 1:
        devices.append((dev + 1) % torch.cuda.device_count())
    for d in devices:
        with torch.device("cuda", d):
            _host.default_workspace(
                torch.empty(0, dtype=torch.uint8, device=f"cuda:{d}")
            )
    torch.cuda.synchronize()
    before = {d: sum(1 for key in _host._ws_keep if key[0] == d) for d in devices}
    assert all(v >= 1 for v in before.values()), before
    freed = release_gvr2_resources(torch.device("cuda", dev))
    assert freed >= _host.workspace_bytes()
    assert not any(key[0] == dev for key in _host._ws_keep)
    for d in devices[1:]:  # the other device's entries are untouched
        assert sum(1 for key in _host._ws_keep if key[0] == d) == before[d]
        release_gvr2_resources(d)
        assert not any(key[0] == d for key in _host._ws_keep)


def test_gvr2_first_call_gate_serializes_only_the_first_call():
    """`_gate_first_call` wraps a compiled kernel object so concurrent FIRST
    calls are exclusive (the CuTe DSL runtime's once-init lock leak,
    nvidia-cutlass-dsl <= 4.7.1, needs two threads inside the first call of one
    kernel to trigger) and later calls run unserialized; a failed first call
    does not mark the object warm; the same object gets the same wrapper."""
    import threading
    import time

    inside = [0]
    peak = [0]
    calls = [0]
    guard = threading.Lock()

    def raw(*args):
        with guard:
            inside[0] += 1
            peak[0] = max(peak[0], inside[0])
            calls[0] += 1
            n = calls[0]
        if n == 1:
            raise RuntimeError("first attempt fails")
        time.sleep(0.05)
        with guard:
            inside[0] -= 1
        return n

    gated = _host._gate_first_call(raw)
    assert _host._gate_first_call(raw) is gated
    with pytest.raises(RuntimeError, match="first attempt fails"):
        gated()
    with guard:
        inside[0] = 0  # the failed attempt never decremented
    barrier = threading.Barrier(8, timeout=30)
    results = []

    def worker():
        barrier.wait()
        results.append(gated("a", 1))

    ts = [threading.Thread(target=worker) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert len(results) == 8 and not any(t.is_alive() for t in ts)
    # the first completed call ran alone (peak 1 while it was the only one
    # allowed in); after it returned the remaining callers were released
    first_peak = peak[0]
    assert first_peak >= 1
    # warm now: another concurrent round is NOT serialized (several inside at once)
    inside[0] = 0
    peak[0] = 0
    barrier = threading.Barrier(8, timeout=30)
    ts = [threading.Thread(target=worker) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert peak[0] > 1, "warm calls must not be serialized"


def _bf16_code(v):
    """The bf16 bit pattern (int) of the float ``v``."""
    return torch.tensor(v, dtype=torch.bfloat16).view(torch.int16).item() & 0xFFFF


def _bf16_of_codes(codes):
    """Float tensor of the bf16 values with the given bit patterns."""
    c = torch.as_tensor(codes, device=_DEV).to(torch.int32)
    c = torch.where(c >= 0x8000, c - 0x10000, c)
    return c.to(torch.int16).view(torch.bfloat16).float()


def _bf16_reg_logits(pattern, n_r, width, top_k, seed):
    """bf16 rows aimed at the register bodies' crossing and tie handling (16-bit order keys:
    a tie class of one bf16 code, codes one apart, digit boundaries of the key):

    - ``digit_edge``: k - 5 values on codes 0x4000-0x4003 (2.0 and up; order-key high
      byte 0xC0) and 50 values on 0x3FFF (just below 2.0; high byte 0xBF, low byte 0xFF),
      the rest small: the k-th is 0x3FFF, the first pass crosses one digit below every
      winner and the second pass at its top bin, with 5 of 50 ties to cut (a top bin
      clamped into its neighbour, or a pass that drops the count above, mis-ranks it).
    - ``tie_spread``: k // 2 values of 3.0 and 3k of 2.0 at random columns, the rest
      negative: the k-th is 2.0 with need = k - k // 2 copies among 3k spread over every
      warp (a counted cut that keeps one copy too many or too few breaks the multiset).
    - ``need_eq``: k - 100 values of 4.0, 100 distinct codes inside the digit of 1.0-2.0
      and the rest at most 2^-30: the first pass's crossing digit is needed whole (the
      descent's early exit with the threshold just below that digit).
    - ``zeros_inf``: k // 4 values of +inf, k // 4 of 1.0, the rest -0.0 and +0.0 in equal
      parts: the k-th is zero with both signs present (any of them is a valid pick).
    - ``few_finite``: k // 2 finite values, the rest -inf: the k-th is -inf.
    Columns past each row's length hold 3e38 (an over-read joins the top-k)."""
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    rows = len(n_r)
    x = torch.empty(rows, width, device=_DEV)
    for r, n in enumerate(n_r):
        row = torch.rand(width, generator=gen, device=_DEV) * 0.5
        if n > top_k:
            pos = torch.randperm(n, generator=gen, device=_DEV)
            if pattern == "digit_edge":
                if n >= top_k + 45:
                    hi = 0x4000 + torch.randint(
                        0, 4, (top_k - 5,), generator=gen, device=_DEV
                    )
                    row[pos[: top_k - 5]] = _bf16_of_codes(hi)
                    row[pos[top_k - 5 : top_k + 45]] = _bf16_of_codes([0x3FFF] * 50)
            elif pattern == "tie_spread":
                row = -1.0 - torch.rand(width, generator=gen, device=_DEV)
                nh = top_k // 2
                row[pos[:nh]] = 3.0
                row[pos[nh : nh + 3 * top_k]] = 2.0
            elif pattern == "need_eq":
                if n >= top_k + 100:
                    row = torch.rand(width, generator=gen, device=_DEV) * 2.0**-30
                    row[pos[: top_k - 100]] = 4.0
                    c1 = _bf16_code(1.0)
                    mid = c1 + torch.randperm(127, generator=gen, device=_DEV)[:100]
                    row[pos[top_k - 100 : top_k]] = _bf16_of_codes(mid)
            elif pattern == "zeros_inf":
                row = torch.zeros(width, device=_DEV)
                row[pos[: n // 2]] = -0.0
                q = top_k // 4
                row[pos[n // 2 : n // 2 + q]] = float("inf")
                row[pos[n // 2 + q : n // 2 + 2 * q]] = 1.0
            elif pattern == "few_finite":
                row = torch.full((width,), float("-inf"), device=_DEV)
                row[pos[: top_k // 2]] = torch.randn(
                    top_k // 2, generator=gen, device=_DEV
                )
            else:
                raise ValueError(pattern)
        row[n:] = 3e38
        x[r] = row
    return x.to(torch.bfloat16)


@requires_gvr2
@pytest.mark.parametrize(
    "pattern", ["digit_edge", "tie_spread", "need_eq", "zeros_inf", "few_finite"]
)
@pytest.mark.parametrize(
    "rows,msl_c,top_k,family,lens",
    [
        (8, 2100, 512, "reg", (513, 1000, 2100, 2099)),  # DEG rung (n <= 4k + 64)
        (8, 3072, 512, "reg", (600, 3072, 2049, 3071)),
        (8, 8192, 512, "reg", (8192, 4098, 8191, 5000)),
        (256, 8192, 512, "reg", (8192, 6000, 700, 8189)),
        (8, 12288, 512, "reg", (12288, 9000, 12285, 4100)),
        (8, 8192, 2048, "reg", (8192, 4101, 2049, 6000)),
        # rows that fit a register body embedded in streaming launches: SPLIT main
        # (1024 threads, VPT 2 / 4), the 512-thread one-CTA slab, clus rank 0
        (8, 1048576, 512, "main", (8197, 4098, 16384, 16000, 600, 12001, 8192)),
        (200, 65536, 512, "main", (8192, 4096, 6001, 513)),
        (64, 131072, 1024, "clus", (8192, 5000, 1025, 7999)),
        (16, 163904, 2048, "main", (4101, 16384, 9000, 2049)),
    ],
    ids=lambda v: str(v),
)
def test_gvr2_bf16_register_rows(rows, msl_c, top_k, family, lens, pattern):
    """The code-radix register selection (BF16_CR) on the standalone register family and
    on register bodies embedded in streaming launches, hint-free (the serving form),
    eagerly and under CUDA-graph replay with changed row lengths and poisoned outputs, on
    rows built for it (``_bf16_reg_logits``): exact over the bf16 values. Row 0 keeps the
    envelope so route sees the full width; the other rows take ``lens`` in turn (each a
    row a register body ranks). Reach: the register engine (standalone) or the streaming
    engine embedding it was compiled with the code-radix bit."""
    kv = [msl_c] + [min(lens[(r - 1) % len(lens)], msl_c) for r in range(1, rows)]
    n_r = _row_valid_lens(kv, rows, 1, 1, msl_c)
    logits = _bf16_reg_logits(
        pattern, n_r, msl_c, top_k, seed=rows * 17 + msl_c + top_k
    )
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ws = torch.zeros(_host.workspace_bytes(), dtype=torch.uint8, device=_DEV)
    kw = dict(
        next_n=1, compress_ratio=1, out_indices=out, workspace={"gvr2_workspace": ws}
    )
    _forget_launcher(rows, msl_c, top_k, 1, 1, True, bf16=True)
    _run_gvr2(logits, seq_lens, top_k, None, **kw)
    torch.cuda.synchronize()
    _assert_family(rows, msl_c, top_k, 1, 1, _b200_family(family), True, bf16=True)
    _check_varlen_rows(logits, out, n_r, top_k)
    # graph replay with the row lengths rotated (the plan must not be baked in)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        _run_gvr2(logits, seq_lens, top_k, None, **kw)
    torch.cuda.current_stream().wait_stream(s)
    kv2 = [kv[0]] + kv[2:] + kv[1:2] if rows > 2 else kv
    n_r2 = _row_valid_lens(kv2, rows, 1, 1, msl_c)
    logits.copy_(_bf16_reg_logits(pattern, n_r2, msl_c, top_k, seed=rows * 19 + msl_c))
    seq_lens.copy_(torch.tensor(kv2, dtype=torch.int32, device=_DEV))
    out.fill_(-7)
    g.replay()
    torch.cuda.synchronize()
    _check_varlen_rows(logits, out, n_r2, top_k)


@requires_gvr2
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize(
    "rows,msl_c,top_k,lens",
    [
        # SPLIT main at the V4.1 c1 width: in-kernel register rows (VPT 2 / 4 caps 8,192 /
        # 16,384) and cluster register rows (cs 4 x 16,384 at 16 rows). A body holds its cap
        # plus up to 3 columns in its scalar tail, so each cap is probed at -1, 0, +1, +3
        # (still held) and +4, +5 (the first lengths it cannot hold)
        (
            16,
            1048832,
            512,
            (
                8191,
                8192,
                8193,
                8195,
                8196,
                16383,
                16384,
                16385,
                16387,
                16388,
                65535,
                65536,
                65537,
                65539,
                65540,
            ),
        ),
        (2, 1048832, 512, (131071,)),  # cs 8 cluster cap at 1-2 rows
        (2, 1048832, 512, (131072,)),
        (2, 1048832, 512, (131073,)),
        (2, 1048832, 512, (131075,)),
        (2, 1048832, 512, (131076,)),
        (
            64,
            131072,
            1024,
            (8191, 8192, 8193, 8195, 8196, 8197, 1025),
        ),  # clus rank-0 register rows
        (
            200,
            65536,
            512,
            (8191, 8192, 8193, 8195, 8196, 8197, 600),
        ),  # 512-thread slab register rows
        (
            8,
            8192,
            512,
            (8191, 8192, 4095, 4096, 4097),
        ),  # standalone reg at its envelope
        (8, 32768, 2048, (32767, 32768, 16384, 16385)),  # standalone reg_clus
    ],
    ids=lambda v: str(v),
)
def test_gvr2_register_window_edges(rows, msl_c, top_k, lens, dtype):
    """A +inf at each row's last valid score, on rows one short of, at and one past every
    register-plan capacity (TensorRT-LLM #22184's test: a register plan whose window
    stops short of the row loses exactly that score). Exact, eager and replayed."""
    assert len(lens) <= rows - 1, "every probed length needs a row of its own"
    kv = [msl_c] + [lens[(r - 1) % len(lens)] for r in range(1, rows)]
    n_r = _row_valid_lens(kv, rows, 1, 1, msl_c)
    gen = torch.Generator(device=_DEV).manual_seed(rows + msl_c)
    x = torch.randn(rows, msl_c, generator=gen, device=_DEV)
    for r, n in enumerate(n_r):
        x[r, n - 1] = float("inf")
        x[r, n:] = 3e38
    logits = x.to(dtype)
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ws = torch.zeros(_host.workspace_bytes(), dtype=torch.uint8, device=_DEV)
    kw = dict(
        next_n=1, compress_ratio=1, out_indices=out, workspace={"gvr2_workspace": ws}
    )
    _run_gvr2(logits, seq_lens, top_k, None, **kw)
    torch.cuda.synchronize()
    _check_varlen_rows(logits, out, n_r, top_k)
    for r, n in enumerate(n_r):
        if n > top_k:
            assert bool((out[r] == n - 1).any()), (
                f"row {r} (n={n}): last score +inf dropped"
            )
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        _run_gvr2(logits, seq_lens, top_k, None, **kw)
    torch.cuda.current_stream().wait_stream(s)
    out.fill_(-7)
    g.replay()
    torch.cuda.synchronize()
    _check_varlen_rows(logits, out, n_r, top_k)


def _bf16_proof_logits(pattern, n_r, width, top_k, seed):
    """bf16 rows aimed at the register body's one-value crossing proof (BF16_PROOF). The
    bracket is the first k values of the row (columns 0 and 1 set its ends where a
    pattern needs a wide one); the k-th value's class needs only part of its copies.

    - ``ties_pos`` / ``ties_neg``: winners in [3, 4) (or [-0.5, -0.3]) and 200 copies of
      2.0 (or -1.0) with 30 needed; the bins are much narrower than the bf16 spacing
      there, so the crossing bin holds one value and the proof takes it whole, capped.
    - ``wide_bin``: -1000 and 1000 in columns 0 and 1 (bins about 1.0 wide), winners in
      [5, 6) and 400 values on random bf16 values in [1, 1.9]: the crossing bin holds
      many values and the proof must refuse it.
    - ``dense2`` / ``dense2_neg``: -10 and 14 (or -14 and 10) in columns 0 and 1, so a
      bin is about 1.5 bf16 steps wide near 1.5 (or -1.5); winners in [3, 4) (or
      [-0.5, -0.3]) and 600 values on random bf16 values in [1, 2) (or (-2, -1]): the
      crossing bin holds one or two values, and only the one-value bins may be emitted
      whole.
    Rows too short for a pattern keep uniform scores. Columns past each row's length
    hold 3e38 (an over-read joins the top-k)."""
    gen = torch.Generator(device=_DEV).manual_seed(seed)
    rows = len(n_r)
    x = torch.empty(rows, width, device=_DEV)
    for r, n in enumerate(n_r):
        u = torch.rand(width, generator=gen, device=_DEV)
        row = u * 0.5
        nw = top_k - 30
        need_n = {
            "ties_pos": 200,
            "ties_neg": 200,
            "wide_bin": 400,
            "dense2": 600,
            "dense2_neg": 600,
        }[pattern]
        if n >= nw + need_n + 2:
            pos = 2 + torch.randperm(n - 2, generator=gen, device=_DEV)
            w_, t_ = pos[:nw], pos[nw : nw + need_n]
            r_ = torch.rand(nw, generator=gen, device=_DEV)
            if pattern == "ties_pos":
                row[w_] = 3.0 + r_
                row[t_] = 2.0
            elif pattern == "ties_neg":
                row = -3.0 - u
                row[w_] = -0.3 - 0.2 * r_
                row[t_] = -1.0
            elif pattern == "wide_bin":
                row[w_] = 5.0 + r_
                row[t_] = 1.0 + 0.9 * torch.rand(need_n, generator=gen, device=_DEV)
                row[0], row[1] = -1000.0, 1000.0
            elif pattern == "dense2":
                row[w_] = 3.0 + r_
                row[t_] = 1.0 + torch.rand(need_n, generator=gen, device=_DEV)
                row[0], row[1] = -10.0, 14.0
            elif pattern == "dense2_neg":
                row = -3.0 - u
                row[w_] = -0.3 - 0.2 * r_
                row[t_] = -1.0 - torch.rand(need_n, generator=gen, device=_DEV)
                row[0], row[1] = -14.0, 10.0
            else:
                raise ValueError(pattern)
        row[n:] = 3e38
        x[r] = row
    return x.to(torch.bfloat16)


@requires_gvr2
@pytest.mark.parametrize(
    "pattern", ["ties_pos", "ties_neg", "wide_bin", "dense2", "dense2_neg"]
)
@pytest.mark.parametrize(
    "rows,msl_c,top_k,family,lens",
    [
        (8, 3072, 512, "reg", (3072, 2049, 3071, 1500)),
        (8, 8192, 512, "reg", (8192, 4098, 8191, 5000)),
        (256, 8192, 512, "reg", (8192, 6000, 1500, 8189)),
        (8, 12288, 512, "reg", (12288, 9000, 12285, 4100)),
        (8, 8192, 2048, "reg", (8192, 4101, 4500, 6000)),
        # register bodies embedded in streaming launches: SPLIT main (1024 threads, VPT 2 /
        # 4), the 512-thread one-CTA slab, clus rank 0
        (8, 1048576, 512, "main", (8197, 4098, 16384, 16000, 1500, 12001, 8192)),
        (200, 65536, 512, "main", (8192, 4096, 6001, 1300)),
        (64, 131072, 1024, "clus", (8192, 5000, 2300, 7999)),
        (16, 163904, 2048, "main", (4101, 16384, 9000, 4500)),
    ],
    ids=lambda v: str(v),
)
def test_gvr2_bf16_onecode_proof_rows(rows, msl_c, top_k, family, lens, pattern):
    """The register body's one-value crossing proof (BF16_PROOF, after TensorRT-LLM
    #19285's `binproof`) on rows built for it (``_bf16_proof_logits``): a one-value
    crossing class emitted whole and capped at k, crossing bins of many values or of two
    values that it must refuse, both signs; exact over the bf16 values, eagerly and under
    CUDA-graph replay with rotated row lengths and poisoned outputs, on the standalone
    register family and on the bodies embedded in main and clus launches."""
    kv = [msl_c] + [min(lens[(r - 1) % len(lens)], msl_c) for r in range(1, rows)]
    n_r = _row_valid_lens(kv, rows, 1, 1, msl_c)
    logits = _bf16_proof_logits(
        pattern, n_r, msl_c, top_k, seed=rows * 31 + msl_c + top_k
    )
    seq_lens = torch.tensor(kv, dtype=torch.int32, device=_DEV)
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=_DEV)
    ws = torch.zeros(_host.workspace_bytes(), dtype=torch.uint8, device=_DEV)
    kw = dict(
        next_n=1, compress_ratio=1, out_indices=out, workspace={"gvr2_workspace": ws}
    )
    _forget_launcher(rows, msl_c, top_k, 1, 1, True, bf16=True)
    _run_gvr2(logits, seq_lens, top_k, None, **kw)
    torch.cuda.synchronize()
    _assert_family(rows, msl_c, top_k, 1, 1, _b200_family(family), True, bf16=True)
    _check_varlen_rows(logits, out, n_r, top_k)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        _run_gvr2(logits, seq_lens, top_k, None, **kw)
    torch.cuda.current_stream().wait_stream(s)
    kv2 = [kv[0]] + kv[2:] + kv[1:2] if rows > 2 else kv
    n_r2 = _row_valid_lens(kv2, rows, 1, 1, msl_c)
    logits.copy_(
        _bf16_proof_logits(pattern, n_r2, msl_c, top_k, seed=rows * 37 + msl_c)
    )
    seq_lens.copy_(torch.tensor(kv2, dtype=torch.int32, device=_DEV))
    out.fill_(-7)
    g.replay()
    torch.cuda.synchronize()
    _check_varlen_rows(logits, out, n_r2, top_k)
