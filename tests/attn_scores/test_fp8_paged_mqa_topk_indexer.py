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

Tests for fp8_paged_mqa_topk_indexer (SM103): EXACT integer equality vs an
fp32 reference (the contract is deterministic, tie-break included), repeat
determinism, rejection semantics (off-allowlist + kill switch raise), out=
handling, and CUDA-graph replay == eager.
"""

import os

import pytest
import torch

import flashinfer.attn_scores.prefill_indexer as pi
from flashinfer.attn_scores import fp8_paged_mqa_topk_indexer

requires_sm103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the fused fp8 paged-MQA top-k indexer kernel is SM103-only",
)

IH, ID, CR, BTOPK = 4, 128, 4, 512
TOPK, WIDTH, PW, CPAGE = 2048, 2051, 2052, 64
ROW_CHUNK = 2048


def _req_lens(T, B):
    base = T // B
    return [base + (1 if i < T - base * B else 0) for i in range(B)]


def _make_inputs(T, B, seed=0):
    dev = torch.device("cuda")
    lens = _req_lens(T, B)
    cu = [0]
    for ln in lens:
        cu.append(cu[-1] + ln)
    pos = torch.cat([torch.arange(ln, device=dev) for ln in lens]).to(torch.int32)
    visible = ((pos.to(torch.int64) + 1) // CR).to(torch.int32)
    nblk = [ln // CR for ln in lens]
    cpages = [max((n + CPAGE - 1) // CPAGE, 1) for n in nblk]
    ncp, maxcp = sum(cpages), max(cpages)
    table = torch.zeros(B, maxcp, dtype=torch.int32, device=dev)
    s = 0
    for r in range(B):
        table[r, : cpages[r]] = torch.arange(
            s, s + cpages[r], dtype=torch.int32, device=dev
        )
        s += cpages[r]
    g = torch.Generator(device=dev).manual_seed(seed)
    # SIGNED data: the per-head relu in the scoring rule is live code.
    qi = (torch.randn(T, IH, ID, generator=g, device=dev) * 0.5).to(torch.float8_e4m3fn)
    ck = (
        (torch.randn(ncp * CPAGE, ID, generator=g, device=dev) * 0.5)
        .to(torch.float8_e4m3fn)
        .reshape(ncp, CPAGE, 1, ID)
    )
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=dev)
    return dict(
        qi=qi,
        ck_cache=ck,
        cpage_table=table,
        cu_seqlens=cu_seqlens,
        pos=pos,
        visible=visible,
    )


def _reference(inp):
    """fp32 indexer reference with the deterministic lower-index tie-break:
    score visible blocks with sum_h relu(q_h . k_b), take the top-512 by
    (score, -block) order, expand x4, append the causal tail, emit packed
    ascending int32 rows with the count in the last column."""
    dev = inp["qi"].device
    T = inp["qi"].shape[0]
    B = inp["cpage_table"].shape[0]
    cu = inp["cu_seqlens"].to(torch.int64).tolist()
    flat_ck = inp["ck_cache"].reshape(-1, ID).to(torch.float32)
    packed = torch.full((T, PW), -1, dtype=torch.int32, device=dev)
    arange_cr = torch.arange(CR, device=dev, dtype=torch.int64)
    for r in range(B):
        t0, t1 = cu[r], cu[r + 1]
        ln = t1 - t0
        nblk = ln // CR
        if nblk > 0:
            n_pages = (nblk + CPAGE - 1) // CPAGE
            rows = (
                inp["cpage_table"][r, :n_pages].to(torch.int64).unsqueeze(1) * CPAGE
                + torch.arange(CPAGE, device=dev).unsqueeze(0)
            ).reshape(-1)[:nblk]
            ck_r = flat_ck[rows]
        for c0 in range(t0, t1, ROW_CHUNK):
            c1 = min(c0 + ROW_CHUNK, t1)
            n = c1 - c0
            pos_c = inp["pos"][c0:c1].to(torch.int64)
            vis_c = inp["visible"][c0:c1].to(torch.int64)
            if nblk > 0:
                qf = inp["qi"][c0:c1].to(torch.float32)
                logits = torch.einsum("thd,bd->thb", qf, ck_r).clamp_min(0).sum(1)
                blk_idx = torch.arange(nblk, device=dev)
                vis_mask = blk_idx.view(1, -1) < vis_c.view(-1, 1)
                logits = logits.masked_fill(~vis_mask, float("-inf"))
                # stable descending sort keeps ascending block order among
                # equal scores — exactly the lower-index-wins tie-break.
                order = torch.argsort(logits, dim=1, descending=True, stable=True)
                for i in range(n):
                    v = int(vis_c[i])
                    sel = order[i, : min(BTOPK, v)]
                    sel, _ = torch.sort(sel)
                    toks = (sel.unsqueeze(1) * CR + arange_cr.view(1, -1)).reshape(-1)
                    tail0 = v * CR
                    end = min(int(pos_c[i]) + 1, tail0 + WIDTH - toks.numel())
                    tail = torch.arange(tail0, max(tail0, end), device=dev)
                    row = torch.cat([toks, tail])
                    packed[c0 + i, : row.numel()] = row.to(torch.int32)
                    packed[c0 + i, PW - 1] = row.numel()
            else:
                for i in range(n):
                    tail = torch.arange(0, int(pos_c[i]) + 1, device=dev)
                    packed[c0 + i, : tail.numel()] = tail.to(torch.int32)
                    packed[c0 + i, PW - 1] = tail.numel()
    return packed


def _api(inp, out=None, **kw):
    return fp8_paged_mqa_topk_indexer(
        inp["qi"],
        inp["ck_cache"],
        inp["cpage_table"],
        inp["cu_seqlens"],
        inp["pos"],
        inp["visible"],
        out=out,
        **kw,
    )


# The kernel is bitwise deterministic across runs of any given build, and
# dispatch refuses toolkits it was not validated on (single source of truth:
# pi.VALIDATED_CUDA_VERSIONS, applied through pi._toolkit_validation_reasons,
# which also gates on the nvcc the JIT build selects). Functional tests
# therefore run only on validated toolkits, where selection is
# reference-exact; the refusal itself is asserted everywhere else.
VALIDATED_CUDA_VERSIONS = pi.VALIDATED_CUDA_VERSIONS
TOOLKIT_VALIDATED = not pi._toolkit_validation_reasons()
requires_validated_toolkit = pytest.mark.skipif(
    not TOOLKIT_VALIDATED
    and not any("nvcc_unknown;" in r for r in pi._toolkit_validation_reasons()),
    reason="dispatch refuses unvalidated CUDA toolkits "
    f"(cuda={torch.version.cuda}, validated={VALIDATED_CUDA_VERSIONS}); "
    "the refusal is covered by test_unvalidated_toolkit_refusal",
)


def _build_launch_fault_module(tmp_path):
    import shutil
    from uuid import uuid4

    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import gen_jit_spec, sm103a_nvcc_flags

    stem = "fp8_paged_mqa_topk_indexer_sm103"
    src = tmp_path / f"{stem}.cu"
    shutil.copyfile(jit_env.FLASHINFER_CSRC_DIR / src.name, src)
    headers = jit_env.FLASHINFER_INCLUDE_DIR / "flashinfer" / "attention" / stem
    shutil.copytree(headers, tmp_path / stem)
    text = src.read_text()

    def replace(old, new):
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new)

    for header in ("device.cuh", "device_legacy.cuh"):
        replace(f"<flashinfer/attention/{stem}/{header}>", f'"{stem}/{header}"')
    replace(
        "struct CheckedLaunch {",
        """// Test-local, on the calling host thread. Stages: 1 score, 2 select, 3 direct.
thread_local int64_t fault_stage, attempts, frees;
void ArmFault(int64_t stage) {
  fault_stage = stage;
  attempts = frees = 0;
}
int64_t Attempts() { return attempts; }
int64_t Frees() { return frees; }
int64_t PendingError() { return static_cast<int64_t>(cudaPeekAtLastError()); }
dim3 DirectGrid(int rows) {
  attempts = attempts * 10 + 3;
  return dim3(fault_stage == 3 ? 0 : rows);
}
struct CheckedLaunch {""",
    )
    replace(
        "Check(cudaLaunchKernelEx(cfg, kernel, args...));",
        """auto actual = *cfg;
    const int stage = actual.numAttrs ? 2 : 1;
    attempts = attempts * 10 + stage;
    if (fault_stage == stage) actual.gridDim.x = 0;
    Check(cudaLaunchKernelEx(&actual, kernel, args...));""",
    )
    replace(
        "if (workspace) cudaFreeAsync(workspace, stream);",
        "if (workspace && cudaFreeAsync(workspace, stream) == cudaSuccess) ++frees;",
    )
    replace(
        "select_trivial_256<1, 64><<<T, 256, 0, stream>>>(p_cu, p_pos, p_vis, p_out, min_req_nblk);",
        "select_trivial_256<1, 64><<<DirectGrid(T), 256, 0, stream>>>(p_cu, p_pos, p_vis, p_out, min_req_nblk);",
    )
    src.write_text(
        text
        + """
TVM_FFI_DLL_EXPORT_TYPED_FUNC(arm_fault, ArmFault);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attempts, Attempts);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(frees, Frees);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pending_error, PendingError);
"""
    )
    return gen_jit_spec(
        f"{stem}_fault_{uuid4().hex}",
        [src],
        extra_cuda_cflags=sm103a_nvcc_flags + ["--use_fast_math", "-lineinfo"],
    ).build_and_load()


@requires_sm103
@requires_validated_toolkit
def test_native_launch_rejection_and_recovery(tmp_path, monkeypatch):
    mod = _build_launch_fault_module(tmp_path)
    release = mod.compiled_nvcc_release()
    assert f"{release >> 32}.{release & 0xFFFFFFFF}" in VALIDATED_CUDA_VERSIONS
    monkeypatch.setattr(pi, "get_fp8_paged_mqa_topk_indexer_module", lambda: mod)
    monkeypatch.setattr(pi, "DISPATCH_STATS", pi.DISPATCH_STATS.copy())
    direct = _make_inputs(122, 1)
    scored = _make_inputs(2060, 1)
    # Pad only unused page-table capacity: 33 * 64 > PW forces private ws.
    scored["cpage_table"] = torch.nn.functional.pad(
        scored["cpage_table"], (0, 33 - scored["cpage_table"].shape[1])
    )
    direct_gold, scored_gold = _reference(direct), _reference(scored)
    # The default call scores into a torch-owned buffer, so a rejected launch
    # has nothing to release in the launch code. Without one (torch could not
    # provide it) the launch code allocates on the stream and must release.
    for native_ws in (False, True):
        with monkeypatch.context() as patch:
            if native_ws:
                patch.setattr(pi, "_call_workspace", lambda *args: None)
            for stage, inp, gold, trace, frees in (
                (1, scored, scored_gold, 1, int(native_ws)),
                (2, scored, scored_gold, 12, int(native_ws)),
                (3, direct, direct_gold, 3, 0),
            ):
                buf = torch.full_like(gold, -7)
                torch.cuda.current_stream().synchronize()
                before = pi.DISPATCH_STATS.copy()
                mod.arm_fault(stage)
                with pytest.raises(
                    RuntimeError, match=r"invalid (?:configuration )?argument"
                ):
                    _api(inp, out=buf)
                assert mod.pending_error() == 0
                assert (mod.attempts(), mod.frees()) == (trace, frees)
                assert before == pi.DISPATCH_STATS
                # retire accepted work and any async free
                torch.cuda.current_stream().synchronize()
                assert (buf == -7).all().item()

                mod.arm_fault(0)
                assert _api(inp, out=buf) is buf
                assert torch.equal(buf, gold)
                assert mod.attempts() == (3 if stage == 3 else 12)
                assert {
                    **before,
                    "specialized": before["specialized"] + 1,
                } == pi.DISPATCH_STATS


def test_cuda_130_admitted_with_workaround():
    """CPU-reachable: CUDA 13.0 is a validated toolkit — served through the
    compiled-in unroll-1 workaround for its ptxas optimizer defect (see the
    kernel source comment), validated exact at a small perf cost on that
    toolkit only — so the exact-membership gate must admit it while still
    rejecting the never-validated neighbors."""
    assert "13.0" in pi.VALIDATED_CUDA_VERSIONS
    assert pi._is_validated_release("13.0")
    assert pi._is_validated_release("13.0.1")  # major.minor extraction
    assert not pi._is_validated_release("12.9")
    assert not pi._is_validated_release("13.00")  # exact membership, no prefixes


def test_nvcc_override_without_cuda_home(tmp_path, monkeypatch):
    from flashinfer.jit import cpp_ext

    monkeypatch.setattr(
        cpp_ext, "get_cuda_path", lambda: pytest.fail("unexpected CUDA home lookup")
    )
    monkeypatch.setattr(torch.version, "cuda", "13.3")
    for name, output, status, expected in [
        ("good", "release 13.3,", 0, "13.3"),
        ("older", "release 12.9,", 0, "12.9"),
        ("newer", "release 13.10,", 0, "13.10"),
        ("unknown", "no release", 0, ""),
        ("failed", "release 13.3,", 1, ""),
    ]:
        compiler = tmp_path / name
        compiler.write_text(f"#!/bin/sh\necho '{output}'\nexit {status}\n")
        compiler.chmod(0o755)
        monkeypatch.setenv("FLASHINFER_NVCC", str(compiler))
        assert pi._jit_nvcc_release() == expected
        if name == "good":
            assert pi._toolkit_validation_reasons() == []
        else:
            with pytest.raises(
                ValueError, match=f"unvalidated_toolkit:nvcc_{expected or 'unknown'};"
            ):
                # Admission precedes even the input geometry checks.
                fp8_paged_mqa_topk_indexer(*([None] * 6))


@pytest.mark.parametrize("release", [None, (12 << 32) | 9, (13 << 32) | 10])
def test_loaded_artifact_must_attest_validated_release(release, monkeypatch):
    from types import SimpleNamespace

    mod = SimpleNamespace()
    if release is not None:
        mod.compiled_nvcc_release = lambda: release
    monkeypatch.setattr(
        pi,
        "gen_fp8_paged_mqa_topk_indexer_module",
        lambda: SimpleNamespace(build_and_load=lambda: mod),
    )
    monkeypatch.setattr(pi, "_BUILT", {"ready": False})
    # Exercise the loader body, not a module admitted by an earlier test.
    with pytest.raises(AttributeError if release is None else ValueError):
        pi.get_fp8_paged_mqa_topk_indexer_module.__wrapped__()
    assert not pi._BUILT["ready"]


def _row_scores(inp, r, blocks):
    """fp32 reference scores of the given block indices for request r."""
    cu = inp["cu_seqlens"].to(torch.int64).tolist()
    ln = cu[r + 1] - cu[r]
    nblk = ln // CR
    n_pages = (nblk + CPAGE - 1) // CPAGE
    rows = (
        inp["cpage_table"][r, :n_pages].to(torch.int64).unsqueeze(1) * CPAGE
        + torch.arange(CPAGE, device=inp["qi"].device).unsqueeze(0)
    ).reshape(-1)[:nblk]
    ck_r = inp["ck_cache"].reshape(-1, ID).to(torch.float32)[rows]
    return ck_r[blocks]


def _assert_selection_invariants(inp, out, gold):
    """Cross-toolkit contract: per differing row, the selected sets differ
    by <= 1 block, the swapped blocks are score-tied, and tail/count/order
    are exact."""
    if torch.equal(out, gold):
        return
    cu = inp["cu_seqlens"].to(torch.int64).tolist()
    bad = (out != gold).any(dim=1).nonzero().flatten().tolist()
    for t in bad:
        got_row, want_row = out[t], gold[t]
        # count column exact
        assert int(got_row[PW - 1]) == int(want_row[PW - 1]), t
        n = int(want_row[PW - 1])
        got_tok = got_row[:n].tolist()
        want_tok = want_row[:n].tolist()
        assert got_tok == sorted(got_tok), t  # ascending order exact
        # token sets differ only by whole blocks; <= 1 block swapped
        got_blk = sorted({v // CR for v in got_tok})
        want_blk = sorted({v // CR for v in want_tok})
        only_got = sorted(set(got_blk) - set(want_blk))
        only_want = sorted(set(want_blk) - set(got_blk))
        assert len(only_got) <= 1 and len(only_want) <= 1, (t, only_got)
        assert len(only_got) == len(only_want), t
        if only_got:
            # the swapped-in and swapped-out blocks must be score-TIED
            r = next(i for i in range(len(cu) - 1) if cu[i] <= t < cu[i + 1])
            qf = inp["qi"][t].to(torch.float32)
            ck = _row_scores(
                inp, r, torch.tensor([only_got[0], only_want[0]], device=qf.device)
            )
            sc = torch.einsum("hd,bd->hb", qf, ck).clamp_min(0).sum(0)
            s_in, s_out = float(sc[0]), float(sc[1])
            tie = abs(s_in - s_out) <= 1e-5 * max(abs(s_out), 1.0)
            assert tie, (t, s_in, s_out)


@requires_sm103
@requires_validated_toolkit
@pytest.mark.parametrize(
    "T,B",
    [
        (122, 1),  # direct regime (visible <= 512 blocks)
        (949, 2),  # multi-request, still direct
        (2930, 1),  # scored selection regime (nblk > 512)
        (16161, 6),  # multi-request scored regime
    ],
)
def test_selection_contract_and_determinism(T, B):
    inp = _make_inputs(T, B, seed=13)
    gold = _reference(inp)
    out = _api(inp)
    # selection invariants (set/tie/format checks give a sharper failure
    # message than raw equality)
    _assert_selection_invariants(inp, out, gold)
    # strict reference exactness (this test only runs on validated toolkits)
    assert torch.equal(out, gold)
    # bitwise determinism per build, always
    for _ in range(3):
        assert torch.equal(_api(inp), out)
    buf = torch.empty(T, PW, dtype=torch.int32, device="cuda")
    out2 = _api(inp, out=buf)
    assert out2 is buf
    assert torch.equal(out2, out)


@requires_sm103
@requires_validated_toolkit
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_capture_uses_input_device(monkeypatch):
    dev = torch.cuda.current_device()
    other = (dev + 1) % torch.cuda.device_count()
    inp = _make_inputs(122, 1)
    buf = inp["pos"].new_empty(122, PW)
    gold = _reference(inp)
    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with monkeypatch.context() as m:
        m.setitem(pi._BUILT, "ready", False)
        m.setattr(
            pi,
            "get_fp8_paged_mqa_topk_indexer_module",
            lambda: pytest.fail("cold capture loaded module"),
        )
        cold = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(cold, stream=stream),
            torch.cuda.device(other),
            pytest.raises(ValueError, match="module_not_built_before_graph_capture"),
        ):
            _api(inp, out=buf)
    with torch.cuda.device(other):
        _api(inp, out=buf)
    stream.wait_stream(torch.cuda.current_stream(dev))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream), torch.cuda.device(other):
        _api(inp, out=buf)
    buf.fill_(-2)
    graph.replay()
    assert torch.equal(buf, gold)


@requires_sm103
def test_unvalidated_toolkit_refusal():
    if TOOLKIT_VALIDATED:
        pytest.skip("validated toolkit: dispatch serves; refusal not reachable")
    inp = _make_inputs(122, 1, seed=3)
    with pytest.raises(ValueError, match="unvalidated_toolkit"):
        _api(inp)


@requires_sm103
@requires_validated_toolkit
def test_visible_tail_and_low_index_ties():
    inp = _make_inputs(2060, 1)
    inp["qi"].zero_()  # every candidate ties, so only the first 512 survive
    inp["visible"][2055] = 511
    inp["visible"][2056] = 513
    got = _api(inp)
    assert torch.equal(got, _reference(inp))
    # Independent closed-form rows: canonical rows with padding, and
    # noncanonical rows on either side of the scoring threshold at capacity.
    for pos, blocks, tail in [
        (2044, 511, [2044]),
        (2052, 512, [2052]),
        (2055, 511, list(range(2044, 2051))),
        (2056, 512, [2052, 2053, 2054]),
    ]:
        valid = list(range(4 * blocks)) + tail
        assert got[pos].tolist() == valid + [-1] * (WIDTH - len(valid)) + [len(valid)]


@requires_sm103
@requires_validated_toolkit
def test_rejection_semantics():
    inp = _make_inputs(949, 2, seed=3)
    with pytest.raises(ValueError, match="qi_not_Tx4x128_fp8e4m3"):
        _api({**inp, "qi": inp["qi"][0, 0, 0]})
    with pytest.raises(ValueError, match="batch_size_zero"):
        _api(
            {
                **inp,
                "cpage_table": inp["cpage_table"][:0],
                "cu_seqlens": inp["cu_seqlens"][:1],
            }
        )
    with pytest.raises(ValueError, match="pos_not_contiguous"):
        _api({**inp, "pos": inp["pos"].repeat_interleave(2)[::2]})
    qi = inp["qi"]
    offset = qi.new_empty(qi.numel() + 1)[1:].view_as(qi)
    with pytest.raises(ValueError, match="qi_not_16B_aligned"):
        _api({**inp, "qi": offset})
    buf = inp["pos"].new_empty(949, PW)
    with pytest.raises(ValueError, match="out_overlaps_pos"):
        _api({**inp, "pos": buf.view(-1)[:949]}, out=buf)
    # off-allowlist raises with the fallback reasons (no stock path exists)
    with pytest.raises(ValueError, match="qi_not_Tx4x128_fp8e4m3"):
        _api({**inp, "qi": inp["qi"].to(torch.bfloat16)})
    # only the "specialized" backend exists
    with pytest.raises(ValueError, match="backend must be one of"):
        _api(inp, backend="auto")
    # kill switch: every call raises
    os.environ[pi.KILL_SWITCH_ENV] = "1"
    try:
        with pytest.raises(ValueError, match="kill_switch"):
            _api(inp)
    finally:
        os.environ.pop(pi.KILL_SWITCH_ENV, None)


@requires_sm103
@requires_validated_toolkit
@pytest.mark.parametrize("T,B", [(949, 2), (2930, 1), (8448, 1)])
def test_cuda_graph_replay_matches_eager(T, B):
    inp = _make_inputs(T, B, seed=5)
    buf = torch.empty(T, PW, dtype=torch.int32, device="cuda")
    _api(inp, out=buf)  # eager warmup builds the module before capture
    eager = buf.clone()
    g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())  # order after allocator work
    with torch.cuda.stream(stream):
        _api(inp, out=buf)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(g):
        _api(inp, out=buf)
    for _ in range(3):
        buf.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(buf, eager)


@requires_sm103
@requires_validated_toolkit
def test_caller_workspace_matches_private_allocation():
    """A batch too wide to score in the packed row gives the same rows with
    a caller-owned score workspace as with the default call's own buffer,
    eagerly and under graph replay; narrow batches need none."""
    assert pi.fp8_paged_mqa_topk_indexer_workspace_size(949, 2) == 0
    assert pi.fp8_paged_mqa_topk_indexer_workspace_size(8192, 32) == 0
    T = 8448
    inp = _make_inputs(T, 1, seed=6)
    cols = inp["cpage_table"].shape[1] * CPAGE
    size = pi.fp8_paged_mqa_topk_indexer_workspace_size(T, cols // CPAGE)
    assert cols > PW and size == T * cols
    gold = _api(inp).clone()
    ws = torch.empty(size, dtype=torch.float32, device="cuda")
    buf = torch.empty(T, PW, dtype=torch.int32, device="cuda")
    assert _api(inp, out=buf, workspace=ws) is buf and torch.equal(buf, gold)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _api(inp, out=buf, workspace=ws)
    buf.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(buf, gold)
    # an unused workspace is accepted; a short or mistyped one is refused
    small = _make_inputs(949, 2, seed=3)
    assert torch.equal(_api(small, workspace=ws), _api(small))
    with pytest.raises(Exception, match="score workspace too small"):
        _api(inp, out=buf, workspace=ws[: size - 1])
    with pytest.raises(ValueError, match="workspace_not_fp32"):
        _api(inp, out=buf, workspace=ws.to(torch.float64))
    with pytest.raises(ValueError, match="workspace_overlaps_out"):
        _api(inp, out=buf, workspace=buf.view(-1).view(torch.float32))


@requires_sm103
@requires_validated_toolkit
def test_default_call_takes_score_workspace_from_torch(monkeypatch):
    """Without workspace= a wide batch scores into a torch allocation made
    for the call: no allocation and release in the launch code per call, the
    block is reused from torch's cache by the next eager call, and each
    captured graph draws its own. If torch cannot provide the block the
    launch code allocates, with the same rows."""
    T = 8448
    inputs = [_make_inputs(T, 1, seed=s) for s in (7, 8)]
    size = pi.fp8_paged_mqa_topk_indexer_workspace_size(
        T, inputs[0]["cpage_table"].shape[1]
    )
    assert size
    mod = pi.get_fp8_paged_mqa_topk_indexer_module()
    seen = []

    class Recording:
        def __getattr__(self, name):
            return getattr(mod, name)

        def fp8_paged_mqa_topk_indexer_run(self, *args):
            seen.append(None)
            return mod.fp8_paged_mqa_topk_indexer_run(*args)

        def fp8_paged_mqa_topk_indexer_run_ws(self, *args):
            seen.append((args[-1].numel(), args[-1].data_ptr()))
            return mod.fp8_paged_mqa_topk_indexer_run_ws(*args)

    monkeypatch.setattr(pi, "get_fp8_paged_mqa_topk_indexer_module", Recording)
    bufs = [torch.empty(T, PW, dtype=torch.int32, device="cuda") for _ in inputs]
    gold = [_reference(inp) for inp in inputs]
    for _ in range(3):
        for inp, buf, ref in zip(inputs, bufs, gold, strict=True):
            _api(inp, out=buf)
            assert torch.equal(buf, ref)
    # every call was handed a buffer of the helper's size, and further eager
    # calls are served from torch's cache without growing the allocator
    assert len(seen) == 6 and all(call[0] == size for call in seen)
    reserved = torch.cuda.memory_reserved()
    for inp, buf in zip(inputs, bufs, strict=True):
        _api(inp, out=buf)
    assert torch.cuda.memory_reserved() == reserved
    # a narrow batch asks for none
    del seen[:]
    _api(_make_inputs(949, 2, seed=3))
    assert seen == [None]
    # two graphs captured from default calls each own their buffer: replays
    # in either order, back to back, reproduce the eager rows
    graphs = []
    for inp, buf in zip(inputs, bufs, strict=True):
        del seen[:]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _api(inp, out=buf)
        graphs.append((g, seen[0][1]))
    assert graphs[0][1] != graphs[1][1]
    for order in ((0, 1), (1, 0), (0, 0, 1, 1)):
        for buf in bufs:
            buf.zero_()
        for i in order:
            graphs[i][0].replay()
        torch.cuda.synchronize()
        for buf, ref in zip(bufs, gold, strict=True):
            assert torch.equal(buf, ref)
    del graphs
    # torch cannot provide the block: the launch code allocates instead
    real_empty = torch.empty

    def no_memory(*args, **kwargs):
        if kwargs.get("dtype") == torch.float32:
            raise torch.cuda.OutOfMemoryError("injected")
        return real_empty(*args, **kwargs)

    del seen[:]
    monkeypatch.setattr(torch, "empty", no_memory)
    bufs[0].zero_()
    _api(inputs[0], out=bufs[0])
    monkeypatch.setattr(torch, "empty", real_empty)
    assert seen == [None] and torch.equal(bufs[0], gold[0])
