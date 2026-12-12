"""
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
"""

"""Backend selection under ``backend="auto"`` for ragged prefill.

``determine_attention_backend`` only ever answers ``"fa3"`` or ``"fa2"``, and
FA3 is gated on ``is_sm90a_supported()``, so on Blackwell ``auto`` lands on FA2.
``plan()`` then upgrades that answer where a faster kernel is known to be
equivalent -- ``fmha_v2`` on SM120, ``cutlass`` on SM100a/SM110a.

Those upgrades are the only place a caller's backend is chosen for them, and
the CUTLASS run path (``fmha_varlen``) silently ignores ``window_left``,
``logits_soft_cap``, custom masks and the multi-item-scoring pointers -- it
receives only ``causal`` and the scales. An upgrade that fired on any of those
would return quietly wrong numbers, so the negative cases below matter more
than the positive one and are tested first-class rather than as an afterthought.
"""

import math

import pytest
import torch

import flashinfer
from flashinfer.cudnn.prefill import _cudnn_supports_direct_seqlens
from flashinfer.utils import is_sm100a_supported, is_sm110a_supported


@pytest.fixture(autouse=True)
def _without_the_trtllm_gen_auto_route(monkeypatch):
    """These tests pin auto's cuDNN / CUTLASS ragged order. On SM100 / SM103, auto
    runs DeepSeek MLA prefill (192 / 128) on trtllm-gen ahead of both; that route is
    covered in test_sm10x_auto_trtllm_gen.py."""
    monkeypatch.setattr(
        flashinfer.prefill, "_blackwell_ragged_auto_trtllm_gen", lambda *a, **kw: False
    )


DTYPE = torch.bfloat16


@pytest.mark.parametrize(
    "order,cudnn_available,work_items,graph,expected,expected_counts",
    [
        ("cudnn,cutlass", True, 131073, False, "cudnn", 0),
        ("cutlass,cudnn", True, 131072, False, "cutlass", 1),
        ("cutlass,cudnn", True, 131073, False, "cudnn", 1),
        ("cudnn,cutlass", False, 131072, False, "cutlass", 1),
        ("cudnn,cutlass", False, 131073, False, None, 1),
        ("cutlass", False, 1, True, None, 0),
        ("cutlass,cudnn", True, 1, True, "cudnn", 0),
        ("cutlass,cutlass", False, 131073, False, None, 1),
    ],
)
def test_lazy_cutlass_work_count_preserves_eligibility(
    monkeypatch, order, cudnn_available, work_items, graph, expected, expected_counts
):
    import flashinfer.prefill as prefill_mod

    monkeypatch.setenv("FLASHINFER_RAGGED_AUTO_BACKEND_ORDER", order)
    monkeypatch.setattr(prefill_mod, "is_sm100a_supported", lambda _: True)
    monkeypatch.setattr(
        prefill_mod, "_cudnn_supports_direct_seqlens", lambda _: cudnn_available
    )
    counts = []

    def count_work():
        counts.append(work_items)
        return work_items

    options = dict(
        has_custom_mask=False,
        window_left=-1,
        logits_soft_cap=0.0,
        has_multi_item_scoring=False,
        has_sinks=False,
        cudnn_indptr_is_int32=True,
        cuda_graph_enabled=graph,
        cutlass_indptr_is_int32=True,
    )
    args = (torch.device("cuda"), "NHD", 128, 128, DTYPE, DTYPE, DTYPE, 0)
    assert (
        prefill_mod._blackwell_ragged_auto_upgrade(
            *args, cutlass_work_items=work_items, **options
        )
        == expected
    )
    assert (
        prefill_mod._blackwell_ragged_auto_upgrade(
            *args, cutlass_work_items=count_work, **options
        )
        == expected
    )
    assert len(counts) == expected_counts


def _cutlass_upgrade_arch() -> bool:
    if not torch.cuda.is_available():
        return False
    dev = torch.device("cuda")
    return is_sm100a_supported(dev) or is_sm110a_supported(dev)


def _cudnn_upgrade_available() -> bool:
    """cuDNN is preferred over CUTLASS on SM100a when it can take token indptrs directly."""
    if not torch.cuda.is_available():
        return False
    return is_sm100a_supported(torch.device("cuda")) and _cudnn_supports_direct_seqlens(
        DTYPE
    )


requires_cutlass_arch = pytest.mark.skipif(
    not _cutlass_upgrade_arch(),
    reason="the auto->cutlass upgrade targets SM100a/SM110a",
)

requires_cudnn_upgrade = pytest.mark.skipif(
    not _cudnn_upgrade_available(),
    reason="the auto->cudnn upgrade needs SM100a and cuDNN 9.24+/frontend 1.25+",
)

# What `auto` should land on for a shape both kernels serve.
BLACKWELL_DEFAULT = "cudnn" if _cudnn_upgrade_available() else "cutlass"


def _expected_auto_backend(d_qk, d_vo):
    """What `auto` should resolve to for this shape on this machine.

    Mirrors ``flashinfer.prefill``'s per-shape preference so these tests assert
    the *selection policy* rather than a frozen backend name: the order is a
    measured property (CUTLASS wins 128-head d192/128 on B200, cuDNN wins the
    d128/d256 cells), and it is expected to change as hardware is measured.
    """
    from flashinfer.prefill import _blackwell_ragged_auto_order

    cudnn_ok = _cudnn_upgrade_available()
    for backend in _blackwell_ragged_auto_order(d_qk, d_vo):
        if (
            backend == "cudnn"
            and cudnn_ok
            and (d_qk, d_vo) in {(128, 128), (192, 128), (256, 256)}
        ):
            return "cudnn"
        if (
            backend == "cutlass"
            and _cutlass_upgrade_arch()
            and (d_qk, d_vo) in {(128, 128), (192, 128)}
        ):
            return "cutlass"
    return "fa2"


def _inputs(batch, s_q, s_kv, h_qo, h_kv, d_qk, d_vo, seed=1234):
    """Seeded so two backends can be compared over byte-identical inputs."""
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    q = torch.randn(batch * s_q, h_qo, d_qk, dtype=DTYPE, device=dev)
    k = torch.randn(batch * s_kv, h_kv, d_qk, dtype=DTYPE, device=dev)
    v = torch.randn(batch * s_kv, h_kv, d_vo, dtype=DTYPE, device=dev)
    qo_indptr = torch.arange(0, batch + 1, dtype=torch.int32, device=dev) * s_q
    kv_indptr = torch.arange(0, batch + 1, dtype=torch.int32, device=dev) * s_kv
    return q, k, v, qo_indptr, kv_indptr


def _plan_only(
    backend, batch, s_q, s_kv, h_qo, h_kv, d_qk, d_vo, kv_layout="NHD", **plan_kwargs
):
    """Resolve the backend without launching a kernel.

    The choice is made in ``plan()``, so the selection tests stop there. That
    keeps a negative case from passing for the wrong reason -- e.g. an HND
    layout would make ``run()`` fail on tensor shapes, which would look like a
    pass while telling us nothing about which backend was picked.
    """
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace, kv_layout, backend=backend
    )
    _, _, _, qo_indptr, kv_indptr = _inputs(batch, s_q, s_kv, h_qo, h_kv, d_qk, d_vo)
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        h_qo,
        h_kv,
        d_qk,
        head_dim_vo=d_vo,
        causal=True,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
        **plan_kwargs,
    )
    return wrapper._backend


def _plan_and_run(
    backend, batch, s_q, s_kv, h_qo, h_kv, d_qk, d_vo, kv_layout="NHD", **plan_kwargs
):
    """Returns ``(resolved_backend, output)``."""
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace, kv_layout, backend=backend
    )
    q, k, v, qo_indptr, kv_indptr = _inputs(batch, s_q, s_kv, h_qo, h_kv, d_qk, d_vo)
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        h_qo,
        h_kv,
        d_qk,
        head_dim_vo=d_vo,
        causal=True,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
        **plan_kwargs,
    )
    out = wrapper.run(q, k, v)
    torch.cuda.synchronize()
    return wrapper._backend, out


# ---------------------------------------------------------------------------
# The upgrade fires where it should
# ---------------------------------------------------------------------------


@requires_cutlass_arch
@pytest.mark.parametrize(
    "h_qo,h_kv,d_qk,d_vo",
    [
        (64, 8, 128, 128),  # GQA, square d128
        (32, 32, 128, 128),  # MHA, square d128
        (128, 128, 192, 128),  # MLA-style rectangular (DeepSeek-V3 prefill dims)
    ],
)
def test_auto_upgrades_on_blackwell(h_qo, h_kv, d_qk, d_vo):
    """On SM100a/SM110a, ``auto`` must leave FA2: cuDNN where it can take token
    indptrs directly, CUTLASS otherwise."""
    resolved = _plan_only("auto", 4, 1024, 1024, h_qo, h_kv, d_qk, d_vo)
    expected = _expected_auto_backend(d_qk, d_vo)
    assert resolved == expected, (
        f"auto resolved to {resolved!r}; expected {expected!r} for "
        f"h_qo={h_qo} h_kv={h_kv} d_qk={d_qk} d_vo={d_vo}"
    )
    assert resolved != "fa2", "auto must leave FA2 on Blackwell for this shape"


# ---------------------------------------------------------------------------
# The upgrade must NOT fire where CUTLASS would drop semantics
# ---------------------------------------------------------------------------


@requires_cutlass_arch
@pytest.mark.parametrize(
    "tag,plan_kwargs",
    [
        # Neither run path receives a logits soft cap.
        ("logits_soft_cap", {"logits_soft_cap": 30.0}),
    ],
)
def test_auto_declines_when_semantics_would_be_dropped(tag, plan_kwargs):
    resolved = _plan_only("auto", 4, 1024, 1024, 64, 8, 128, 128, **plan_kwargs)
    assert resolved == "fa2", (
        f"auto upgraded to {resolved!r} with {tag} requested; neither the CUTLASS "
        f"nor the cuDNN run path receives it, so the result would be silently wrong"
    )


@requires_cutlass_arch
@pytest.mark.parametrize(
    "tag,plan_kwargs",
    [
        ("sliding_window", {"window_left": 256}),
    ],
)
def test_auto_keeps_window_off_cutlass(tag, plan_kwargs):
    """cuDNN builds the band into its mask; CUTLASS would ignore it.

    ``fmha_varlen`` receives only ``causal`` and the scales, so a window that
    reached it would silently compute full attention. cuDNN maps the window onto
    ``diagonal_band_left_bound``, so it is a legal target.
    """
    resolved = _plan_only("auto", 4, 1024, 1024, 64, 8, 128, 128, **plan_kwargs)
    assert resolved != "cutlass", (
        f"auto upgraded to cutlass with {tag} requested; fmha_varlen never "
        f"receives it, so the window would be silently dropped"
    )
    expected = "cudnn" if _cudnn_upgrade_available() else "fa2"
    assert resolved == expected


@requires_cutlass_arch
@pytest.mark.parametrize("d_qk,d_vo", [(256, 256), (64, 64), (192, 192)])
def test_auto_declines_outside_cutlass_head_dims(d_qk, d_vo):
    """`auto` routes to CUTLASS only at (128,128) and (192,128).

    ``DISPATCH_head_dim`` accepts (192,128), (128,128) and (64,64), so 192/192
    is outside the kernel and d64 is inside it but outside `auto`'s measured
    domain. Both must stay off the CUTLASS path.
    """
    resolved = _plan_only("auto", 4, 1024, 1024, 32, 32, d_qk, d_vo)
    assert resolved != "cutlass", (
        f"auto upgraded to cutlass at d_qk={d_qk}/d_vo={d_vo}, which "
        f"get_fmha_module does not serve"
    )


@pytest.mark.parametrize("d", [64, 512])
def test_auto_takes_cudnn_for_wide_head_dims(d):
    """D64 / D512 ride cuDNN on SM10x (and D512 on SM120) once cuDNN is 9.29+."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from flashinfer.cudnn.prefill import _cudnn_ragged_auto_wide_head_dims

    dev = torch.device("cuda")
    eligible = _cudnn_supports_direct_seqlens(DTYPE) and (
        is_sm100a_supported(dev)
        or (d == 512 and torch.cuda.get_device_capability() == (12, 0))
    )
    if not (eligible and _cudnn_ragged_auto_wide_head_dims()):
        pytest.skip("needs SM10x (D512: or SM120) and cuDNN 9.29+")
    assert _plan_only("auto", 4, 1024, 1024, 16, 2, d, d) == "cudnn"


def _varlen_reference(q, k, v, lens, causal, window_left, sinks):
    """fp32 output and base-2 LSE per token from the definitions (self-attention, bottom-right)."""
    h_qo, h_kv, d = q.shape[1], k.shape[1], q.shape[2]
    group = h_qo // h_kv
    outs, lses = [], []
    start = 0
    for n in lens.tolist():
        qs = q[start : start + n].float().transpose(0, 1)
        ks = k[start : start + n].float().repeat_interleave(group, 1).transpose(0, 1)
        vs = v[start : start + n].float().repeat_interleave(group, 1).transpose(0, 1)
        sc = qs @ ks.transpose(1, 2) / d**0.5
        pos = torch.arange(n, device=q.device)
        rel = pos.view(1, -1) - pos.view(-1, 1)
        mask = torch.ones(n, n, dtype=torch.bool, device=q.device)
        if causal:
            mask &= rel <= 0
        if window_left >= 0:
            mask &= rel >= -window_left
        sc = sc.masked_fill(~mask, float("-inf"))
        if sinks is not None:
            # The sink logit joins the softmax denominator, and so the LSE.
            sc = torch.cat([sc, sinks.float().view(-1, 1, 1).expand(-1, n, 1)], -1)
        lse = torch.logsumexp(sc, -1)
        pr = torch.softmax(sc, -1)[..., :n]
        outs.append((pr @ vs).transpose(0, 1))
        lses.append((lse / math.log(2)).transpose(0, 1))
        start += n
    return torch.cat(outs), torch.cat(lses)


@pytest.mark.parametrize("d", [64, 512])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("h_qo,h_kv", [(16, 2), (8, 8)])
@pytest.mark.parametrize("mask", ["causal", "noncausal", "window", "sinks"])
def test_auto_wide_head_dims_match_reference(d, dtype, h_qo, h_kv, mask):
    """Numerical qualification of the D64 / D512 routes: auto must pick cuDNN and run() must match an fp32
    reference in output and base-2 LSE over random lengths, for every admitted dtype and mask."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from flashinfer.cudnn.prefill import _cudnn_ragged_auto_wide_head_dims

    dev = torch.device("cuda")
    eligible = _cudnn_supports_direct_seqlens(dtype) and (
        is_sm100a_supported(dev)
        or (d == 512 and torch.cuda.get_device_capability() == (12, 0))
    )
    if not (eligible and _cudnn_ragged_auto_wide_head_dims()):
        pytest.skip("needs SM10x (D512: or SM120) and cuDNN 9.29+")
    g = torch.Generator().manual_seed(d + h_kv)
    lens = torch.randint(33, 257, (3,), generator=g)
    indptr = torch.zeros(4, dtype=torch.int32)
    indptr[1:] = torch.cumsum(lens, 0)
    total = int(indptr[-1])
    torch.manual_seed(d + h_kv)
    q = torch.randn(total, h_qo, d, dtype=dtype, device=dev)
    k = torch.randn(total, h_kv, d, dtype=dtype, device=dev)
    v = torch.randn(total, h_kv, d, dtype=dtype, device=dev)
    causal = mask != "noncausal"
    window_left = 48 if mask == "window" else -1
    sinks = torch.randn(h_qo, device=dev) if mask == "sinks" else None
    wrapper = _new_wrapper("auto")
    if sinks is not None:
        wrapper._sinks = sinks
    indptr = indptr.to(dev)
    wrapper.plan(
        indptr,
        indptr,
        h_qo,
        h_kv,
        d,
        head_dim_vo=d,
        causal=causal,
        window_left=window_left,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    assert wrapper._backend == "cudnn"
    out, lse = wrapper.run(q, k, v, return_lse=True)
    exp_out, exp_lse = _varlen_reference(q, k, v, lens, causal, window_left, sinks)
    rel = ((out.float() - exp_out).abs().max() / exp_out.abs().max()).item()
    assert rel < 2e-2, f"output rel_max={rel:.3e}"
    lse_diff = (lse.float() - exp_lse).abs().max().item()
    assert lse_diff < 2e-2, f"base-2 LSE max_abs={lse_diff:.3e}"


@requires_cutlass_arch
def test_auto_declines_on_hnd_layout():
    """The CUTLASS path is only wired for NHD here."""
    resolved = _plan_only("auto", 4, 1024, 1024, 64, 8, 128, 128, kv_layout="HND")
    assert resolved != "cutlass"


# ---------------------------------------------------------------------------
# Numerics: the upgrade must not change the answer
# ---------------------------------------------------------------------------


@requires_cutlass_arch
@pytest.mark.parametrize(
    "h_qo,h_kv,d_qk,d_vo", [(64, 8, 128, 128), (128, 128, 192, 128)]
)
def test_auto_matches_fa2_numerically(h_qo, h_kv, d_qk, d_vo):
    """What ``auto`` returns now must match what it returned before (FA2).

    Compared over byte-identical seeded inputs; the tolerance is the usual bf16
    accumulation slack between two independent kernels, not an exactness claim.
    """
    resolved, out_auto = _plan_and_run("auto", 4, 1024, 1024, h_qo, h_kv, d_qk, d_vo)
    _, out_fa2 = _plan_and_run("fa2", 4, 1024, 1024, h_qo, h_kv, d_qk, d_vo)
    assert resolved != "fa2", "precondition: this shape should have upgraded"

    diff = (out_auto.float() - out_fa2.float()).abs()
    denom = out_fa2.float().abs().max().clamp_min(1e-6)
    rel_max = (diff.max() / denom).item()
    assert rel_max < 2e-2, (
        f"auto({resolved}) diverges from fa2: rel_max={rel_max:.3e}, "
        f"max_abs={diff.max().item():.3e}, mean_abs={diff.mean().item():.3e}"
    )


# ---------------------------------------------------------------------------
# An explicit backend is never second-guessed
# ---------------------------------------------------------------------------


@requires_cutlass_arch
@pytest.mark.parametrize("backend", ["fa2", "cutlass"])
def test_explicit_backend_is_respected(backend):
    """The upgrade is scoped to ``auto``; it must not rewrite an explicit choice.

    Pinning this matters because the gate lives inside ``plan()`` next to the
    resolver call rather than inside ``determine_attention_backend``.
    """
    resolved = _plan_only(backend, 4, 1024, 1024, 64, 8, 128, 128)
    assert resolved == backend


# ---------------------------------------------------------------------------
# cuDNN: `auto` hands the caller's token indptrs straight to cuDNN
# ---------------------------------------------------------------------------


def _varlen_inputs(batch, s_max, h_qo, h_kv, d_qk, d_vo, seed=4321):
    """Random per-request lengths, so the padding mask (driven by the indptrs
    on the cuDNN direct path) is actually exercised."""
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(max(1, s_max // 4), s_max + 1, (batch,), generator=g)
    indptr = torch.zeros(batch + 1, dtype=torch.int32)
    indptr[1:] = torch.cumsum(lens, 0)
    total = int(indptr[-1])
    torch.manual_seed(seed)
    q = torch.randn(total, h_qo, d_qk, dtype=DTYPE, device=dev)
    k = torch.randn(total, h_kv, d_qk, dtype=DTYPE, device=dev)
    v = torch.randn(total, h_kv, d_vo, dtype=DTYPE, device=dev)
    return q, k, v, indptr.to(dev), lens


@requires_cutlass_arch
def test_auto_falls_back_to_cutlass_without_cudnn_direct_path(monkeypatch):
    """The preference list is cudnn -> cutlass: when cuDNN cannot take token
    indptrs directly (old cuDNN, or no cuDNN), `auto` must land on cutlass,
    never on the host-side element conversion."""
    import flashinfer.prefill as prefill_mod

    monkeypatch.setattr(prefill_mod, "_cudnn_supports_direct_seqlens", lambda *_: False)
    resolved = _plan_only("auto", 4, 1024, 1024, 64, 8, 128, 128)
    assert resolved == "cutlass"
    # d256: cutlass declines too -> fa2
    resolved = _plan_only("auto", 4, 1024, 1024, 32, 8, 256, 256)
    assert resolved == "fa2"


def _run_varlen(backend, q, k, v, indptr, h_qo, h_kv, d_qk, d_vo, **plan_kwargs):
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace, "NHD", backend=backend
    )
    wrapper.plan(
        indptr,
        indptr,
        h_qo,
        h_kv,
        d_qk,
        head_dim_vo=d_vo,
        causal=True,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
        **plan_kwargs,
    )
    out, lse = wrapper.run(q, k, v, return_lse=True)
    torch.cuda.synchronize()
    return wrapper._backend, out, lse


def _assert_close_to_fa2(out, lse, out_fa2, lse_fa2, tag):
    diff = (out.float() - out_fa2.float()).abs()
    rel_max = (diff.max() / out_fa2.float().abs().max().clamp_min(1e-6)).item()
    assert rel_max < 2e-2, f"{tag}: output diverges from fa2, rel_max={rel_max:.3e}"
    lse_diff = (lse - lse_fa2).abs().max().item()
    assert lse_diff < 2e-2, (
        f"{tag}: base-2 LSE diverges from fa2, max_abs={lse_diff:.3e}"
    )


@requires_cudnn_upgrade
@pytest.mark.parametrize(
    "h_qo,h_kv,d_qk,d_vo",
    [
        (64, 8, 128, 128),
        (128, 128, 192, 128),
        (32, 8, 256, 256),  # CUTLASS declines d256; only cuDNN serves it
    ],
)
def test_auto_prefers_cudnn_on_sm100a(h_qo, h_kv, d_qk, d_vo):
    resolved = _plan_only("auto", 4, 1024, 1024, h_qo, h_kv, d_qk, d_vo)
    assert resolved == "cudnn", f"auto resolved to {resolved!r}, expected cudnn"


@requires_cudnn_upgrade
@pytest.mark.parametrize(
    "h_qo,h_kv,d_qk,d_vo",
    [(64, 8, 128, 128), (128, 128, 192, 128), (32, 8, 256, 256)],
)
def test_auto_cudnn_matches_fa2_varlen_with_lse(h_qo, h_kv, d_qk, d_vo):
    """Same token-unit indptrs to both backends; output AND packed base-2 LSE
    must agree. Random lengths exercise the cu_seq_len-driven padding mask."""
    q, k, v, indptr, _ = _varlen_inputs(6, 1024, h_qo, h_kv, d_qk, d_vo)
    resolved, out, lse = _run_varlen("auto", q, k, v, indptr, h_qo, h_kv, d_qk, d_vo)
    assert resolved == "cudnn", "precondition: this shape should have upgraded"
    _, out_fa2, lse_fa2 = _run_varlen("fa2", q, k, v, indptr, h_qo, h_kv, d_qk, d_vo)
    assert lse.shape == (q.shape[0], h_qo)
    _assert_close_to_fa2(out, lse, out_fa2, lse_fa2, "auto(cudnn)")


@requires_cudnn_upgrade
def test_auto_cudnn_keeps_int32_token_indptr_untouched():
    """The indptr the caller passed is what reaches cuDNN: no element rescale."""
    q, k, v, indptr, _ = _varlen_inputs(4, 512, 64, 8, 128, 128)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace, "NHD", backend="auto"
    )
    wrapper.plan(indptr, indptr, 64, 8, 128, causal=True, q_data_type=DTYPE)
    assert wrapper._backend == "cudnn"
    assert torch.equal(wrapper._qo_indptr_buf, indptr)
    assert wrapper._qo_indptr_buf.dtype == torch.int32
    wrapper.run(q, k, v)


@requires_cudnn_upgrade
def test_explicit_cudnn_token_indptr_return_lse():
    """Explicit backend="cudnn" takes the same token-unit indptrs as `auto`
    (no seq_lens / max_* needed: plan() derives them), and return_lse=True
    works (the wrapper's packed [tokens, heads] LSE is addressed through a
    stats ragged offset)."""
    h_qo, h_kv, d = 64, 8, 128
    q, k, v, indptr, _ = _varlen_inputs(6, 1024, h_qo, h_kv, d, d)
    _, out_fa2, lse_fa2 = _run_varlen("fa2", q, k, v, indptr, h_qo, h_kv, d, d)
    resolved, out, lse = _run_varlen("cudnn", q, k, v, indptr, h_qo, h_kv, d, d)
    assert resolved == "cudnn"
    assert lse.shape == (q.shape[0], h_qo)
    _assert_close_to_fa2(out, lse, out_fa2, lse_fa2, "explicit cudnn")


@requires_cutlass_arch
def test_auto_is_reresolved_on_replan():
    """`auto` is decided per plan(), not once per wrapper.

    A re-plan that adds a logits soft cap must fall back to fa2 (no upgraded
    kernel receives it), and a later re-plan without it must upgrade again.
    """
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace, "NHD", backend="auto"
    )
    _, _, _, qo_indptr, kv_indptr = _inputs(4, 1024, 1024, 64, 8, 128, 128)
    plan_args = (qo_indptr, kv_indptr, 64, 8, 128)
    plan_kwargs = dict(causal=True, q_data_type=DTYPE, kv_data_type=DTYPE)
    wrapper.plan(*plan_args, **plan_kwargs)
    assert wrapper._backend == BLACKWELL_DEFAULT
    wrapper.plan(*plan_args, logits_soft_cap=30.0, **plan_kwargs)
    assert wrapper._backend == "fa2"
    wrapper.plan(*plan_args, **plan_kwargs)
    assert wrapper._backend == BLACKWELL_DEFAULT


# ---------------------------------------------------------------------------
# Eligibility conditions that exist so `auto` never picks a backend which then
# fails. Each mirrors a constraint the backend enforces later, at a point where
# raising would strand a caller who only ever asked for "auto".
# ---------------------------------------------------------------------------


def _plan_only_indptr(backend, batch, s_q, s_kv, h_qo, h_kv, d_qk, d_vo, **plan_kwargs):
    """Resolve the backend from indptrs alone.

    ``plan()`` never touches q/k/v, so skipping them lets the capacity case use
    a token count whose real tensors would not fit in memory.
    """
    dev = torch.device("cuda")
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace, "NHD", backend=backend
    )
    qo_indptr = torch.arange(0, batch + 1, dtype=torch.int32, device=dev) * s_q
    kv_indptr = torch.arange(0, batch + 1, dtype=torch.int32, device=dev) * s_kv
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        h_qo,
        h_kv,
        d_qk,
        head_dim_vo=d_vo,
        causal=True,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
        **plan_kwargs,
    )
    return wrapper._backend


@requires_cutlass_arch
def test_auto_declines_cutlass_on_output_dtype_mismatch(monkeypatch):
    """bf16 in / fp16 out is outside the CUTLASS dispatch, not a slow path.

    ``DISPATCH_DTYPE_IN_OUT`` only handles ``out == in`` for fp16/bf16; anything
    else lands in its FP8 branch, which a bf16 input does not match, and the
    call dies reporting unsupported *head dimensions*. Pinned to cutlass so the
    assertion is about cutlass rather than about cuDNN taking the shape first.
    """
    monkeypatch.setenv("FLASHINFER_RAGGED_AUTO_BACKEND_ORDER", "cutlass")

    assert (
        _plan_only_indptr("auto", 2, 512, 512, 32, 32, 128, 128, o_data_type=DTYPE)
        == "cutlass"
    )
    assert (
        _plan_only_indptr(
            "auto", 2, 512, 512, 32, 32, 128, 128, o_data_type=torch.float16
        )
        == "fa2"
    )


@requires_cutlass_arch
def test_auto_declines_cutlass_beyond_plan_work_capacity(monkeypatch):
    """`fmha_varlen_plan`'s work-index buffers are a fixed 131072 entries.

    ``plan_kernel`` writes one entry per (qo_tile, head, batch) with no bounds
    check, so `auto` must not route an oversized problem there. The pair below
    straddles the limit on head count alone, which keeps the two cases identical
    in every other respect.
    """
    monkeypatch.setenv("FLASHINFER_RAGGED_AUTO_BACKEND_ORDER", "cutlass")
    batch, s_q = 64, 8192  # ceil(8192/256) = 32 tiles per request

    # 32 * 64 * 16 = 32768 work items -- inside capacity.
    assert (
        _plan_only_indptr("auto", batch, s_q, s_q, 16, 16, 128, 128, o_data_type=DTYPE)
        == "cutlass"
    )
    # 32 * 64 * 128 = 262144 work items -- would overrun the buffers.
    assert (
        _plan_only_indptr(
            "auto", batch, s_q, s_q, 128, 128, 128, 128, o_data_type=DTYPE
        )
        == "fa2"
    )


@requires_cudnn_upgrade
def test_auto_declines_cudnn_on_non_int32_indptr_under_cuda_graph():
    """Under capture, cuDNN's int32 indptr requirement is unsatisfiable.

    Outside graph mode ``plan()`` re-dtypes the buffers in place, so cuDNN stays
    eligible; with buffers registered to a graph it raises instead. `auto` has
    to route around that rather than resolve to a backend that cannot run.
    """
    dev = torch.device("cuda")
    batch, s_q, s_kv = 2, 512, 512
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    qo_indptr_buf = torch.arange(0, batch + 1, dtype=torch.int64, device=dev) * s_q
    kv_indptr_buf = torch.arange(0, batch + 1, dtype=torch.int64, device=dev) * s_kv

    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace,
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=qo_indptr_buf,
        kv_indptr_buf=kv_indptr_buf,
        backend="auto",
    )
    wrapper.plan(
        qo_indptr_buf.to(torch.int32),
        kv_indptr_buf.to(torch.int32),
        32,
        32,
        128,
        head_dim_vo=128,
        causal=True,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
    )
    # Anything but cudnn: the point is that plan() resolved instead of raising.
    assert wrapper._backend != "cudnn"


@requires_cutlass_arch
def test_auto_declines_cutlass_under_cuda_graph(monkeypatch):
    """`fmha_varlen_plan` reallocates its work buffers per plan() call.

    A captured graph would keep pointing at the previous allocation, so CUTLASS
    is not graph-safe; `auto` must route elsewhere rather than hand back a
    backend that replays a stale plan.
    """
    monkeypatch.setenv("FLASHINFER_RAGGED_AUTO_BACKEND_ORDER", "cutlass")
    dev = torch.device("cuda")
    batch, s_q, s_kv = 2, 512, 512
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    qo_indptr = torch.arange(0, batch + 1, dtype=torch.int32, device=dev) * s_q
    kv_indptr = torch.arange(0, batch + 1, dtype=torch.int32, device=dev) * s_kv

    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace,
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=qo_indptr.clone(),
        kv_indptr_buf=kv_indptr.clone(),
        backend="auto",
    )
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        32,
        32,
        128,
        head_dim_vo=128,
        causal=True,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
    )
    assert wrapper._backend == "fa2"


def _graph_cutlass_wrapper(qo_indptr, kv_indptr):
    workspace = torch.empty(
        128 * 1024 * 1024, dtype=torch.uint8, device=qo_indptr.device
    )
    return flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace,
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=qo_indptr.clone(),
        kv_indptr_buf=kv_indptr.clone(),
        backend="cutlass",
    )


@requires_cutlass_arch
def test_explicit_cutlass_plan_once_then_capture_under_cuda_graph():
    """Plan once, capture, replay: legal with `use_cuda_graph=True` (as in v0.7.0).

    Nothing has been captured when the first plan() runs, so the buffers it
    allocates are the ones the graph records. Replays over fresh input values
    must match an eager CUTLASS run and FA2.
    """
    dev = torch.device("cuda")
    h_qo, h_kv, d = 32, 8, 128
    # Ragged, uneven lengths so the work list is not trivially uniform.
    qo_indptr = torch.tensor([0, 300, 812], dtype=torch.int32, device=dev)
    kv_indptr = torch.tensor([0, 400, 1024], dtype=torch.int32, device=dev)
    nnz_qo, nnz_kv = int(qo_indptr[-1]), int(kv_indptr[-1])
    plan_args = (qo_indptr, kv_indptr, h_qo, h_kv, d)
    plan_kwargs = dict(
        head_dim_vo=d, causal=True, q_data_type=DTYPE, kv_data_type=DTYPE
    )

    wrapper = _graph_cutlass_wrapper(qo_indptr, kv_indptr)
    wrapper.plan(*plan_args, **plan_kwargs)
    assert wrapper._backend == "cutlass"

    q = torch.empty(nnz_qo, h_qo, d, dtype=DTYPE, device=dev)
    k = torch.empty(nnz_kv, h_kv, d, dtype=DTYPE, device=dev)
    v = torch.empty(nnz_kv, h_kv, d, dtype=DTYPE, device=dev)

    def fill(seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        for t in (q, k, v):
            t.copy_(torch.randn(t.shape, generator=g, device=dev, dtype=DTYPE))

    # Warm up (JIT load, first launch) on a side stream before capture.
    fill(0)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        wrapper.run(q, k, v)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_static = wrapper.run(q, k, v)

    eager = _new_wrapper("cutlass")
    eager.plan(*plan_args, **plan_kwargs)
    ref_fa2 = _new_wrapper("fa2")
    ref_fa2.plan(*plan_args, **plan_kwargs)
    for seed in (1, 2):
        fill(seed)
        graph.replay()
        torch.cuda.synchronize()
        out_eager = eager.run(q, k, v)
        out_ref = ref_fa2.run(q, k, v)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_static, out_eager, rtol=0, atol=0)
        diff = (out_static.float() - out_ref.float()).abs()
        rel_max = (diff.max() / out_ref.float().abs().max().clamp_min(1e-6)).item()
        assert rel_max < 2e-2, f"graph replay diverges from fa2: {rel_max:.3e}"


@requires_cutlass_arch
@pytest.mark.parametrize("new_qo_offsets", [(0, 256, 1024), (0, 256, 768)])
def test_explicit_cutlass_refuses_replan_under_cuda_graph(new_qo_offsets):
    """Re-planning would strand a captured graph on the previous plan buffers.

    The refusal preserves the original plan's cached state and registered
    indptr buffers, including when the rejected query total differs.
    """
    dev = torch.device("cuda")
    batch, s_q, s_kv = 2, 512, 512
    qo_indptr = torch.arange(0, batch + 1, dtype=torch.int32, device=dev) * s_q
    kv_indptr = torch.arange(0, batch + 1, dtype=torch.int32, device=dev) * s_kv
    plan_kwargs = dict(
        head_dim_vo=128, causal=True, q_data_type=DTYPE, kv_data_type=DTYPE
    )

    wrapper = _graph_cutlass_wrapper(qo_indptr, kv_indptr)
    wrapper.plan(qo_indptr, kv_indptr, 32, 32, 128, **plan_kwargs)
    plan_info = wrapper._plan_info

    q = torch.randn(batch * s_q, 32, 128, dtype=DTYPE, device=dev)
    k = torch.randn(batch * s_kv, 32, 128, dtype=DTYPE, device=dev)
    v = torch.randn_like(k)
    out_before = wrapper.run(q, k, v)

    new_qo_indptr = torch.tensor(new_qo_offsets, dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="re-planning in CUDA-graph mode"):
        wrapper.plan(new_qo_indptr, kv_indptr, 32, 32, 128, **plan_kwargs)
    assert torch.equal(wrapper._qo_indptr_buf, qo_indptr)
    assert torch.equal(wrapper._kv_indptr_buf, kv_indptr)
    assert wrapper._plan_info is plan_info
    assert wrapper._qo_indptr_last == batch * s_q
    torch.testing.assert_close(wrapper.run(q, k, v), out_before, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Follow-ups from review: sinks, fp8, int64 indptrs, non-contiguous q/k/v
# ---------------------------------------------------------------------------


def _new_wrapper(backend):
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    return flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace, "NHD", backend=backend
    )


@requires_cutlass_arch
def test_auto_declines_with_wrapper_sinks():
    """vLLM's metadata builder stashes attention sinks on the wrapper (``_sinks``).

    cuDNN consumes them via its SDPA ``sink_token`` input, so `auto` may route
    there; CUTLASS never receives them and must stay out of the running.
    """
    wrapper = _new_wrapper("auto")
    wrapper._sinks = torch.zeros(64, dtype=torch.float32, device="cuda")
    _, _, _, qo_indptr, kv_indptr = _inputs(4, 1024, 1024, 64, 8, 128, 128)
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        64,
        8,
        128,
        causal=True,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
    )
    assert wrapper._backend == ("cudnn" if _cudnn_upgrade_available() else "fa2")
    assert wrapper._backend != "cutlass"
    del wrapper._sinks
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        64,
        8,
        128,
        causal=True,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
    )
    assert wrapper._backend == BLACKWELL_DEFAULT


@requires_cutlass_arch
def test_cutlass_refuses_sinks_set_after_plan(monkeypatch):
    """Sinks appearing between plan() and run() (the vLLM order) must not be
    silently dropped by CUTLASS.

    cuDNN is excluded here because it now consumes sinks at run() and so has
    nothing to refuse; pinning the order isolates the CUTLASS contract.
    """
    monkeypatch.setenv("FLASHINFER_RAGGED_AUTO_BACKEND_ORDER", "cutlass")
    q, k, v, qo_indptr, kv_indptr = _inputs(4, 512, 512, 64, 8, 128, 128)
    wrapper = _new_wrapper("auto")
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        64,
        8,
        128,
        causal=True,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
    )
    assert wrapper._backend == "cutlass"
    wrapper._sinks = torch.zeros(64, dtype=torch.float32, device="cuda")
    with pytest.raises(NotImplementedError, match="attention sinks"):
        wrapper.run(q, k, v)


@requires_cudnn_upgrade
def test_auto_keeps_fp8_off_cudnn():
    """`_cudnn_supports_direct_seqlens` is True for fp8 on recent cuDNN, but the
    wrapper's cuDNN run branch takes the tensors as they are and the fp8 scale
    handling lives on the paths after it: fp8 q/k/v must not resolve to cudnn.
    Checked on the eligibility function itself -- a full fp8 plan() has no
    Blackwell ragged backend to land on (fa2 rejects fp8 q at JIT time)."""
    from flashinfer.prefill import _blackwell_ragged_auto_upgrade

    dev = torch.device("cuda")
    common = dict(
        pos_encoding_mode=0,
        has_custom_mask=False,
        window_left=-1,
        logits_soft_cap=0.0,
        has_multi_item_scoring=False,
        has_sinks=False,
        cudnn_indptr_is_int32=True,
        cutlass_work_items=1,
        cuda_graph_enabled=False,
    )
    assert (
        _blackwell_ragged_auto_upgrade(
            dev, "NHD", 128, 128, DTYPE, DTYPE, DTYPE, **common
        )
        == "cudnn"
    )
    fp8 = torch.float8_e4m3fn
    assert (
        _blackwell_ragged_auto_upgrade(dev, "NHD", 128, 128, fp8, fp8, fp8, **common)
        is None
    )
    assert (
        _blackwell_ragged_auto_upgrade(
            dev, "NHD", 128, 128, fp8, fp8, torch.bfloat16, **common
        )
        is None
    )


@requires_cudnn_upgrade
def test_explicit_cudnn_int64_indptr_converts_all_four_buffers():
    """int64 token indptrs outside graph mode: plan() re-dtypes q/kv AND the o/v
    buffers that default to aliases of them, so cuDNN never sees mixed dtypes."""
    h_qo, h_kv, d = 64, 8, 128
    q, k, v, indptr, _ = _varlen_inputs(6, 1024, h_qo, h_kv, d, d)
    indptr64 = indptr.to(torch.int64)
    _, out_fa2, lse_fa2 = _run_varlen("fa2", q, k, v, indptr, h_qo, h_kv, d, d)
    wrapper = _new_wrapper("cudnn")
    wrapper.plan(
        indptr64,
        indptr64,
        h_qo,
        h_kv,
        d,
        causal=True,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
    )
    for name in ("_qo_indptr_buf", "_kv_indptr_buf", "_o_indptr_buf", "_v_indptr_buf"):
        assert getattr(wrapper, name).dtype == torch.int32, name
    out, lse = wrapper.run(q, k, v, return_lse=True)
    torch.cuda.synchronize()
    _assert_close_to_fa2(out, lse, out_fa2, lse_fa2, "explicit cudnn, int64 indptr")


def _t3hd_views(batch, s_max, h, d, seed=777):
    """q/k/v as views into one packed [tokens, 3, h, d] buffer (token stride 3*h*d)."""
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(max(1, s_max // 4), s_max + 1, (batch,), generator=g)
    indptr = torch.zeros(batch + 1, dtype=torch.int32)
    indptr[1:] = torch.cumsum(lens, 0)
    total = int(indptr[-1])
    torch.manual_seed(seed)
    qkv = torch.randn(total, 3, h, d, dtype=DTYPE, device=dev)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    assert not q.is_contiguous() and q.stride(0) == 3 * h * d
    return q, k, v, indptr.to(dev)


@requires_cudnn_upgrade
def test_cudnn_ragged_handles_packed_t3hd_views():
    """cuDNN follows the tensors' strides; the token-unit ragged offsets are
    scaled by each tensor's real token stride (3*h*d here), and the graph cache
    keys on strides, so a contiguous call of the same shape first does not
    replay its graph for the packed views."""
    h, d = 8, 128
    q, k, v, indptr = _t3hd_views(6, 512, h, d)
    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    # contiguous graph first, same shapes -- must not be reused for the views
    _, out_c, lse_c = _run_varlen("cudnn", qc, kc, vc, indptr, h, h, d, d)
    _, out_fa2, lse_fa2 = _run_varlen("fa2", q, k, v, indptr, h, h, d, d)
    resolved, out, lse = _run_varlen("cudnn", q, k, v, indptr, h, h, d, d)
    assert resolved == "cudnn"
    _assert_close_to_fa2(out, lse, out_fa2, lse_fa2, "cudnn on packed T3HD views")
    _assert_close_to_fa2(out_c, lse_c, out_fa2, lse_fa2, "cudnn on contiguous copies")


def _single_token_rows(h_qo, h_kv, d, batch=8, seed=99):
    """Every request contributes one query token (a chunked-prefill remainder
    step) against a longer kv range: qo_indptr = arange, kv_indptr ragged."""
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(seed)
    kv_lens = torch.randint(1, 1024, (batch,), generator=g)
    kv_indptr = torch.zeros(batch + 1, dtype=torch.int32)
    kv_indptr[1:] = torch.cumsum(kv_lens, 0)
    qo_indptr = torch.arange(batch + 1, dtype=torch.int32)
    torch.manual_seed(seed)
    q = torch.randn(batch, h_qo, d, dtype=DTYPE, device=dev)
    k = torch.randn(int(kv_indptr[-1]), h_kv, d, dtype=DTYPE, device=dev)
    v = torch.randn(int(kv_indptr[-1]), h_kv, d, dtype=DTYPE, device=dev)
    return q, k, v, qo_indptr.to(dev), kv_indptr.to(dev)


def _plan_single_token(backend, qo_indptr, kv_indptr, h_qo, h_kv, d):
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace, "NHD", backend=backend
    )
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        h_qo,
        h_kv,
        d,
        head_dim_vo=d,
        causal=False,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
    )
    return wrapper


def _single_token_rows_with_empty(h_qo, h_kv, d, batch=8, seed=99):
    """Like _single_token_rows, but the third request has no query tokens."""
    q, k, v, qo_indptr, kv_indptr = _single_token_rows(h_qo, h_kv, d, batch, seed)
    qo_indptr = qo_indptr.clone()
    qo_indptr[3:] -= 1  # request 2 contributes zero tokens
    return q[: batch - 1], k, v, qo_indptr, kv_indptr


@requires_cudnn_upgrade
def test_auto_takes_cudnn_for_single_token_gqa_rows():
    """cuDNN < 9.27 mis-stores a ragged Stats tensor for s_q == 1 GQA (NVBug
    6783545), but the plan serves the packed LSE through the unragged
    (b, h, 1, 1) declaration when every request has exactly one token, so
    `auto` keeps cuDNN for these rows and the LSE matches fa2. MHA likewise."""
    h_qo, h_kv, d = 32, 8, 128
    q, k, v, qo_indptr, kv_indptr = _single_token_rows(h_qo, h_kv, d)
    w = _plan_single_token("auto", qo_indptr, kv_indptr, h_qo, h_kv, d)
    assert w._backend == "cudnn"
    out, lse = w.run(q, k, v, return_lse=True)
    wf = _plan_single_token("fa2", qo_indptr, kv_indptr, h_qo, h_kv, d)
    out_fa2, lse_fa2 = wf.run(q, k, v, return_lse=True)
    _assert_close_to_fa2(out, lse, out_fa2, lse_fa2, "auto on single-token GQA rows")
    # MHA: the kernel is correct, cuDNN stays eligible
    q, k, v, qo_indptr, kv_indptr = _single_token_rows(h_qo, h_qo, d)
    w = _plan_single_token("auto", qo_indptr, kv_indptr, h_qo, h_qo, d)
    assert w._backend == "cudnn"
    out, lse = w.run(q, k, v, return_lse=True)
    wf = _plan_single_token("fa2", qo_indptr, kv_indptr, h_qo, h_qo, d)
    out_fa2, lse_fa2 = wf.run(q, k, v, return_lse=True)
    _assert_close_to_fa2(out, lse, out_fa2, lse_fa2, "cudnn on single-token MHA rows")


@requires_cudnn_upgrade
def test_single_token_gqa_with_empty_rows_stays_off_cudnn_lse():
    """The one single-token GQA shape cuDNN < 9.27 cannot serve with an LSE is
    a batch mixing zero-length and one-token requests (the unragged (b, h, 1, 1)
    Stats form is no longer the packed layout). `auto` keeps those steps off
    cuDNN, and explicit cudnn refuses the LSE while still serving the output."""
    from flashinfer.cudnn.prefill import _cudnn_single_token_gqa_ragged_stats_broken

    if not _cudnn_single_token_gqa_ragged_stats_broken():
        pytest.skip("cuDNN >= 9.27 stores the ragged Stats correctly")
    h_qo, h_kv, d = 32, 8, 128
    q, k, v, qo_indptr, kv_indptr = _single_token_rows_with_empty(h_qo, h_kv, d)
    w = _plan_single_token("auto", qo_indptr, kv_indptr, h_qo, h_kv, d)
    assert w._backend != "cudnn"
    out, lse = w.run(q, k, v, return_lse=True)
    wf = _plan_single_token("fa2", qo_indptr, kv_indptr, h_qo, h_kv, d)
    out_fa2, lse_fa2 = wf.run(q, k, v, return_lse=True)
    _assert_close_to_fa2(out, lse, out_fa2, lse_fa2, "auto on single-token GQA + empty")
    w = _plan_single_token("cudnn", qo_indptr, kv_indptr, h_qo, h_kv, d)
    with pytest.raises(NotImplementedError, match="zero-length"):
        w.run(q, k, v, return_lse=True)
    # the output itself is correct, so the no-LSE call is allowed
    out = w.run(q, k, v)
    out_fa2 = wf.run(q, k, v)
    torch.testing.assert_close(out.float(), out_fa2.float(), atol=2e-2, rtol=2e-2)


@requires_cudnn_upgrade
def test_cudnn_single_token_gqa_lse_is_correct():
    """The low-level packed LSE is correct for single-token GQA rows on every
    supported cuDNN: below 9.27 the ragged Stats store is broken for this
    kernel (NVBug 6783545), so the packed buffer is bound as the unragged
    (b, h, 1, 1) Stats form instead (byte-identical when every request has
    one token); 9.27+ stores the ragged form correctly."""
    from flashinfer.cudnn import cudnn_batch_prefill_with_kv_cache

    h_qo, h_kv, d = 32, 8, 128
    q, k, v, qo_indptr, kv_indptr = _single_token_rows(h_qo, h_kv, d)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    _, lse = cudnn_batch_prefill_with_kv_cache(
        q,
        k,
        v,
        float(1.0 / d**0.5),
        workspace,
        max_token_per_sequence=1,
        max_sequence_kv=int((kv_indptr[1:] - kv_indptr[:-1]).max()),
        causal=False,
        return_lse=True,
        batch_offsets_q=qo_indptr,
        batch_offsets_o=qo_indptr,
        batch_offsets_k=kv_indptr,
        batch_offsets_v=kv_indptr,
        batch_offsets_stats=qo_indptr,
        batch_offsets_units="tokens",
        lse=torch.empty(q.shape[0], h_qo, dtype=torch.float32, device="cuda"),
    )
    wf = _plan_single_token("fa2", qo_indptr, kv_indptr, h_qo, h_kv, d)
    _, lse_fa2 = wf.run(q, k, v, return_lse=True)
    assert torch.isfinite(lse).all()
    torch.testing.assert_close(lse, lse_fa2, atol=1e-2, rtol=1e-2)


@requires_cudnn_upgrade
def test_cudnn_auto_plan_does_not_count_cutlass_work(monkeypatch):
    import flashinfer.prefill as prefill_mod

    monkeypatch.setenv("FLASHINFER_RAGGED_AUTO_BACKEND_ORDER", "cudnn,cutlass")

    def unexpected_count(*args):
        raise AssertionError("cuDNN auto plan counted CUTLASS work")

    monkeypatch.setattr(prefill_mod, "_cutlass_plan_work_items", unexpected_count)
    assert _plan_only("auto", 2, 32, 128, 8, 8, 128, 128) == "cudnn"


# ---------------------------------------------------------------------------
# cuDNN sliding window and attention sinks. FA2 in this wrapper consumes
# neither (only fmha_v2 reads `_sinks`), so these check against a PyTorch
# reference written from the definitions rather than against another kernel.
# ---------------------------------------------------------------------------


def _masked_reference(q, k, v, b, s, h_qo, h_kv, d, window_left=None, sinks=None):
    """Bottom-right causal attention, optionally banded and/or with sinks."""
    dev = torch.device("cuda")
    scale = 1.0 / (d**0.5)
    out = torch.empty(b * s, h_qo, d, dtype=torch.float32, device=dev)
    group = h_qo // h_kv
    qi = torch.arange(s, device=dev).unsqueeze(1)
    kj = torch.arange(s, device=dev).unsqueeze(0)
    pos = kj - qi
    mask = pos <= 0
    if window_left is not None:
        mask = mask & (pos >= -window_left)
    for bi in range(b):
        sl = slice(bi * s, (bi + 1) * s)
        for h in range(h_qo):
            sc = (q[sl][:, h].float() @ k[sl][:, h // group].float().T) * scale
            sc = sc.masked_fill(~mask, float("-inf"))
            if sinks is not None:
                sc = torch.cat([sc, sinks[h].float().reshape(1, 1).expand(s, 1)], -1)
            pr = torch.softmax(sc, -1)
            if sinks is not None:
                pr = pr[:, :s]
            out[sl][:, h] = pr @ v[sl][:, h // group].float()
    return out


@requires_cudnn_upgrade
@pytest.mark.parametrize("window_left", [16, 64])
def test_cudnn_sliding_window_matches_reference(window_left):
    """The band conventions differ by one and the mapping was measured.

    FlashInfer's ``window_left = W`` admits W + 1 keys including the diagonal;
    cuDNN's ``diagonal_band_left_bound = L`` admits L. Passing W straight
    through silently drops the oldest key of every window, which this pins.
    """
    b, s, h_qo, h_kv, d = 2, 256, 8, 8, 128
    q, k, v, qo_indptr, kv_indptr = _inputs(b, s, s, h_qo, h_kv, d, d)
    wrapper = _new_wrapper("cudnn")
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        h_qo,
        h_kv,
        d,
        head_dim_vo=d,
        causal=True,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
        window_left=window_left,
    )
    got = wrapper.run(q, k, v).float()
    exp = _masked_reference(q, k, v, b, s, h_qo, h_kv, d, window_left=window_left)
    rel = ((got - exp).abs().max() / exp.abs().max()).item()
    assert rel < 2e-2, f"window_left={window_left}: relative error {rel:.4f}"


@requires_cudnn_upgrade
def test_cudnn_attention_sinks_match_reference():
    """A sink adds one logit per head to the softmax denominator only."""
    b, s, h_qo, h_kv, d = 2, 256, 8, 8, 128
    q, k, v, qo_indptr, kv_indptr = _inputs(b, s, s, h_qo, h_kv, d, d)
    sinks = torch.randn(h_qo, dtype=torch.float32, device="cuda")
    wrapper = _new_wrapper("cudnn")
    wrapper._sinks = sinks
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        h_qo,
        h_kv,
        d,
        head_dim_vo=d,
        causal=True,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
    )
    got = wrapper.run(q, k, v).float()
    exp = _masked_reference(q, k, v, b, s, h_qo, h_kv, d, sinks=sinks)
    rel = ((got - exp).abs().max() / exp.abs().max()).item()
    assert rel < 2e-2, f"sinks: relative error {rel:.4f}"


@requires_cudnn_upgrade
def test_cudnn_accepts_scalar_scales():
    """`run()` advertises float scales; cuDNN's variant pack needs tensors.

    Forwarding the float unchanged failed with "Object does not have the
    __dlpack__() method", so scalars are normalised on the way in.
    """
    b, s, h_qo, h_kv, d = 2, 128, 8, 8, 128
    q, k, v, qo_indptr, kv_indptr = _inputs(b, s, s, h_qo, h_kv, d, d)
    wrapper = _new_wrapper("cudnn")
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        h_qo,
        h_kv,
        d,
        head_dim_vo=d,
        causal=True,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
    )
    out = wrapper.run(q, k, v, q_scale=1.0, k_scale=1.0, v_scale=1.0)
    assert out.shape == (b * s, h_qo, d)
