# SM12x CUTLASS FP4 GEMM tests: FLASHINFER_FP4_GEMM_DISABLE_STREAM_K under
# backend="auto", the SM12x CUTLASS input requirements, and alpha=None.

import functools

import pytest
import torch
import torch.nn.functional as F

from flashinfer import autotune, mm_fp4
from flashinfer.autotuner import AutoTuner
from flashinfer.utils import (
    BackendSupportedError,
    get_compute_capability,
    is_sm12x_supported,
)

# The operand helpers come from test_mm_fp4.py. A copy in a helper module would
# duplicate them; many test files in this repo import from a sibling test module
# the same way.
from tests.gemm.test_mm_fp4 import _nvfp4_operands, _nvfp4_operands_wide_range

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="These tests need a CUDA GPU."
)


def _fresh_autotuner(monkeypatch, tmp_path):
    # A new AutoTuner with an empty cache: set before it is built, it reads no
    # bundled configs and keeps its file cache in tmp_path.
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())


def _cutlass_runner_inputs(a_fp4, b_fp4, a_s, b_s, alpha, out, workspace):
    # The inputs list CutlassFp4GemmRunner.forward unpacks (gemm_base.py), with
    # b and b's scales as the transposed views mm_fp4 takes. The tests call the
    # runner directly to run one given tactic.
    return [a_fp4, b_fp4.T, a_s, b_s.T, alpha, None, out, None, None, workspace]


def _assert_untuned_cutlass_outputs_match(got, ref):
    # Both outputs come from untuned CUTLASS calls (tactic -1). On SM12x that
    # tactic is data-parallel (see
    # test_mm_fp4_cutlass_sm120_untuned_tactic_is_data_parallel), so the outputs
    # are compared bit for bit there; on other GPUs, with a tolerance.
    if is_sm12x_supported(torch.device("cuda")):
        assert torch.equal(got, ref)
    else:
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)


def test_mm_fp4_auto_sm12x_disable_stream_k_matches_cutlass(monkeypatch, tmp_path):
    # With FLASHINFER_FP4_GEMM_DISABLE_STREAM_K=1 on SM12x, mm_fp4(backend="auto")
    # must offer the autotuner the same runner classes as backend="cutlass", so
    # no b12x or cuDNN runner is in the list a tuning run measures.
    if not is_sm12x_supported(torch.device("cuda")):
        pytest.skip("The flag narrows auto on SM12x only.")
    m, n, k = 16, 4096, 4096
    _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    offered = []
    # Wrap AutoTuner.choose_one to record which runner classes each call offers.
    choose_one = AutoTuner.choose_one

    def spy(self, custom_op, runners, *args, **kwargs):
        runner, tactic = choose_one(self, custom_op, runners, *args, **kwargs)
        offered.append([type(r) for r in runners])
        return runner, tactic

    # A fresh AutoTuner (restored by monkeypatch) has an empty cache, so the calls
    # outside autotune(True) are untuned, and other tests' entries stay.
    _fresh_autotuner(monkeypatch, tmp_path)
    monkeypatch.setattr(AutoTuner, "choose_one", spy)

    def run(backend):
        out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
        mm_fp4(a_fp4, b_fp4.T, a_s, b_s.T, alpha, torch.bfloat16, out, backend=backend)
        torch.cuda.synchronize()
        assert len(offered) == 1  # one autotuner choice per mm_fp4 call
        return out, offered.pop()

    monkeypatch.setenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", "1")
    _, auto_runners = run("auto")
    _, cutlass_runners = run("cutlass")
    assert auto_runners == cutlass_runners
    # Under autotune(True) the tuner profiles every runner it is offered, so check
    # the lists there too.
    with autotune(True):
        _, auto_runners = run("auto")
        _, cutlass_runners = run("cutlass")
    assert auto_runners == cutlass_runners


def test_mm_fp4_cutlass_sm120_untuned_tactic_is_data_parallel(monkeypatch, tmp_path):
    # An untuned CUTLASS call runs the runner's fallback tactic -1, which the docs
    # call data-parallel. The module's own fp4_gemm_tactic_is_stream_k sorts the
    # tactics into data-parallel and stream-K. The flag must drop exactly the
    # stream-K ones. The untuned output must match a data-parallel tactic bit for
    # bit on every seed. On some seed it must differ from a stream-K tactic.
    from flashinfer.gemm import gemm_base

    if not is_sm12x_supported(torch.device("cuda")):
        pytest.skip("The SM120 CUTLASS FP4 GEMM needs SM12x.")
    m, n, k = 128, 4096, 4096
    workspace = torch.empty(
        gemm_base.DEFAULT_WORKSPACE_SIZE, device="cuda", dtype=torch.uint8
    )
    module = gemm_base.gen_gemm_sm120_module_cutlass_fp4().build_and_load()
    runner = gemm_base.get_gemm_sm120_module_cutlass_fp4().cutlass_fp4_gemm_runner()
    monkeypatch.delenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", raising=False)
    all_tactics = runner.get_valid_tactics([], None)
    stream_k = [t for t in all_tactics if module.fp4_gemm_tactic_is_stream_k(t)]
    data_parallel = [t for t in all_tactics if t not in stream_k]
    if not stream_k:
        pytest.skip("This GPU's SM120 CUTLASS FP4 module has no stream-K tactic.")
    assert data_parallel
    monkeypatch.setenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", "1")
    assert runner.get_valid_tactics([], None) == data_parallel
    monkeypatch.delenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K")
    # A fresh AutoTuner (restored by monkeypatch) has an empty cache, so the
    # mm_fp4 calls below are untuned, and other tests' entries stay.
    _fresh_autotuner(monkeypatch, tmp_path)

    def run(operands, tactic=None):
        a_fp4, a_s, b_fp4, b_s, alpha = operands
        alpha = torch.tensor([alpha], device="cuda", dtype=torch.float32)
        out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
        if tactic is None:
            mm_fp4(
                a_fp4,
                b_fp4.T,
                a_s,
                b_s.T,
                alpha,
                torch.bfloat16,
                out,
                backend="cutlass",
            )
        else:
            inputs = _cutlass_runner_inputs(
                a_fp4, b_fp4, a_s, b_s, alpha, out, workspace
            )
            runner(inputs=inputs, tactic=tactic)
        torch.cuda.synchronize()
        return out

    # All 8 seeds run, so the data-parallel match is checked on each of them. The
    # negative control needs, for each stream-K tactic, one seed where it differs
    # from the untuned call, or the operands could not tell that tactic from it.
    stream_k_never_differed = set(stream_k)
    for seed in range(20261029, 20261029 + 8):
        operands = _nvfp4_operands_wide_range(m, n, k, seed)
        untuned = run(operands)
        assert torch.equal(run(operands, -1), untuned)
        assert any(torch.equal(run(operands, t), untuned) for t in data_parallel), (
            f"no data-parallel tactic matched the untuned call (seed {seed})"
        )
        stream_k_never_differed -= {
            t
            for t in stream_k_never_differed
            if not torch.equal(run(operands, t), untuned)
        }
    if stream_k_never_differed:
        pytest.xfail(
            f"stream-K tactics {sorted(stream_k_never_differed)} matched the untuned "
            "call on all 8 seeds on this GPU, so the operands could not tell them "
            "from it"
        )


def test_mm_fp4_cutlass_sm12x_flag_tuned_entry_kept_after_unset(monkeypatch, tmp_path):
    # An entry tuned with FLASHINFER_FP4_GEMM_DISABLE_STREAM_K=1 holds a
    # data-parallel tactic. After the flag is unset, an untuned call must still
    # find that entry and run the same tactic, for as long as it stays cached.
    from flashinfer.gemm import gemm_base

    if not is_sm12x_supported(torch.device("cuda")):
        pytest.skip("The flag applies to the SM12x CUTLASS runner only.")
    m, n, k = 16, 4096, 4096
    _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    chosen = []
    choose_one = AutoTuner.choose_one

    def spy(self, *args, **kwargs):
        runner, tactic = choose_one(self, *args, **kwargs)
        chosen.append((type(runner).__name__, tactic))
        return runner, tactic

    def run():
        out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
        before = len(chosen)
        mm_fp4(
            a_fp4, b_fp4.T, a_s, b_s.T, alpha, torch.bfloat16, out, backend="cutlass"
        )
        torch.cuda.synchronize()
        assert len(chosen) == before + 1  # one autotuner choice per mm_fp4 call
        return chosen[-1]

    # A fresh AutoTuner (restored by monkeypatch) starts with an empty cache and
    # leaves other tests' entries in place.
    _fresh_autotuner(monkeypatch, tmp_path)
    monkeypatch.setattr(AutoTuner, "choose_one", spy)
    monkeypatch.setenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", "1")
    with autotune(True):
        tuned = run()
    if tuned[1] == -1:
        # Tuning races the default tactic -1 too. When it wins, the tuned entry and
        # an untuned call both run -1, so this test cannot tell them apart.
        pytest.skip("the default tactic -1 won tuning; a kept entry is not observable")
    runner = gemm_base.get_gemm_sm120_module_cutlass_fp4().cutlass_fp4_gemm_runner()
    assert tuned[1] in runner.get_valid_tactics([], None)  # data-parallel
    assert run() == tuned
    monkeypatch.delenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K")
    assert run() == tuned


def test_mm_fp4_cutlass_without_alpha(monkeypatch, tmp_path):
    # alpha is optional for mm_fp4, but the CUTLASS C++ op needs a tensor, so the
    # runner passes 1.0 for None: a call without alpha must give the same output
    # as one with alpha = 1.0. With FLASHINFER_FP4_GEMM_DISABLE_STREAM_K=1, auto on
    # SM12x offers CUTLASS alone, so this must hold through auto too.
    major, minor = get_compute_capability(torch.device("cuda"))
    if not mm_fp4.is_backend_supported("cutlass", major * 10 + minor):
        pytest.skip("No CUTLASS FP4 GEMM on this GPU.")
    # A fresh AutoTuner (restored by monkeypatch) has an empty cache, so every
    # compared call runs the same untuned tactic, and other tests' entries stay.
    _fresh_autotuner(monkeypatch, tmp_path)
    m, n, k = 16, 4096, 4096
    _, _, a_fp4, a_s, b_fp4, b_s, _ = _nvfp4_operands(m, n, k)
    one = torch.ones(1, device="cuda", dtype=torch.float32)
    # This shape (N = 4096, K = 4096, uint8 operands) passes the SM12x CUTLASS
    # checks, so with the flag auto on SM12x runs CUTLASS. On SM12x its output is
    # therefore also compared with the backend="cutlass" reference.
    monkeypatch.setenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", "1")

    def run(alpha, backend):
        out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
        mm_fp4(a_fp4, b_fp4.T, a_s, b_s.T, alpha, torch.bfloat16, out, backend=backend)
        torch.cuda.synchronize()
        return out

    ref = run(one, "cutlass")
    _assert_untuned_cutlass_outputs_match(run(None, "cutlass"), ref)
    if is_sm12x_supported(torch.device("cuda")):
        assert torch.equal(run(None, "auto"), ref)
    # Under autotune(True) the tactics are profiled with alpha=None too. The tuned
    # tactic may differ from the untuned one, so compare with a tolerance.
    with autotune(True):
        tuned = run(None, "cutlass")
    torch.testing.assert_close(tuned, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("n, k", [(8, 4096), (72, 4096), (4096, 32), (4096, 96)])
def test_mm_fp4_cutlass_sm12x_runs_aligned_edge_shapes(monkeypatch, tmp_path, n, k):
    # _cutlass_gemm_fp4_requirement accepts N a multiple of 8 and K a multiple of 32
    # on SM12x. Run N = 8 and N = 72 with K = 4096, and K = 32 and K = 96 with
    # N = 4096: small accepted values, well below the usual tile sizes. If the
    # kernel's real limit is stricter than the check, this test fails instead of a
    # later auto call. An untuned call runs only the default tactic, so every
    # tactic the runner offers is also run once. It stays here as a regression
    # anchor: the fuzzer calls mm_fp4 only and cannot run each runner tactic.
    _fresh_autotuner(monkeypatch, tmp_path)
    if not is_sm12x_supported(torch.device("cuda")):
        pytest.skip("The CUTLASS shape checks apply on SM12x only.")
    # With the flag set in the environment the runner would leave out its
    # stream-K tactics, and the loop below would not run them.
    monkeypatch.delenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", raising=False)
    m = 16
    a, b, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    alpha = torch.tensor([alpha], device="cuda", dtype=torch.float32)
    out = mm_fp4(a_fp4, b_fp4.T, a_s, b_s.T, alpha, torch.bfloat16, backend="cutlass")
    torch.cuda.synchronize()
    ref = torch.mm(a.float(), b.float().T)
    cos_sim = F.cosine_similarity(ref.reshape(-1), out.float().reshape(-1), dim=0)
    assert cos_sim > 0.97
    # The cosine check accepts any positive multiple of the result. The norm ratio
    # also catches a wrong scale, such as alpha applied twice.
    assert 0.9 < (out.float().norm() / ref.norm()).item() < 1.1

    from flashinfer.gemm import gemm_base

    major, minor = get_compute_capability(torch.device("cuda"))
    runner = gemm_base.get_cutlass_fp4_gemm_module(
        major, minor
    ).cutlass_fp4_gemm_runner()
    workspace = torch.empty(
        gemm_base.DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device="cuda"
    )
    for tactic in runner.get_valid_tactics([], None):
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        inputs = _cutlass_runner_inputs(a_fp4, b_fp4, a_s, b_s, alpha, out, workspace)
        runner.forward(inputs, tactic=tactic)
        torch.cuda.synchronize()
        cos_sim = F.cosine_similarity(ref.reshape(-1), out.float().reshape(-1), dim=0)
        assert cos_sim > 0.97, f"tactic {tactic}"
        assert 0.9 < (out.float().norm() / ref.norm()).item() < 1.1, f"tactic {tactic}"


def test_mm_fp4_cutlass_without_alpha_in_cuda_graph(monkeypatch, tmp_path):
    # With the cached 1.0 of _prepare_alpha_for_launch (one per device) cleared,
    # each call under capture must create a 1.0 inside its graph. Creating the
    # cached tensor during capture would fail on stream.synchronize(), and a fill
    # recorded into the graph would run only when that graph replays.
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl

    major, minor = get_compute_capability(torch.device("cuda"))
    if not mm_fp4.is_backend_supported("cutlass", major * 10 + minor):
        pytest.skip("No CUTLASS FP4 GEMM on this GPU.")
    # A fresh AutoTuner (restored by monkeypatch) has an empty cache, so the captured
    # calls and the eager reference run the same untuned tactic, and other tests'
    # entries stay.
    _fresh_autotuner(monkeypatch, tmp_path)
    m, n, k = 16, 4096, 4096
    _, _, a_fp4, a_s, b_fp4, b_s, _ = _nvfp4_operands(m, n, k)
    one = torch.ones(1, device="cuda", dtype=torch.float32)
    ref = mm_fp4(a_fp4, b_fp4.T, a_s, b_s.T, one, torch.bfloat16, backend="cutlass")
    monkeypatch.setattr(gemm_mm_fp4_cute_dsl, "_CUTE_DSL_ALPHA_ONE_CACHE", {})
    outs, graphs = [], []
    for _ in range(2):
        out = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
        graph = torch.cuda.CUDAGraph()
        # The 1.0 for alpha=None is filled when the graph replays. The SM12x
        # CUTLASS launch uses PDL and can read alpha before that fill
        # (NVIDIA/cutlass#3786); flashinfer-ai/flashinfer#10807 removes PDL there.
        with torch.cuda.graph(graph):
            mm_fp4(
                a_fp4, b_fp4.T, a_s, b_s.T, None, torch.bfloat16, out, backend="cutlass"
            )
        # The 1.0 made during capture stays in the graph, not in the cache, so
        # the next capture cannot share it.
        assert not gemm_mm_fp4_cute_dsl._CUTE_DSL_ALPHA_ONE_CACHE
        outs.append(out)
        graphs.append(graph)
    # Replay the second graph first. If it shared the 1.0 filled by the first
    # graph, it would read that tensor before the first graph's replay fills it.
    graphs[1].replay()
    graphs[0].replay()
    torch.cuda.synchronize()
    # Measured on a GB10 (SM121): only the first replay after the captures was
    # wrong, whichever graph replayed first. It was wrong in up to half the
    # elements, not in the last bits, and not on every run. The replay after it
    # matched every time, so the second replay, of graphs[0], is checked strictly.
    _assert_untuned_cutlass_outputs_match(outs[0], ref)
    try:
        _assert_untuned_cutlass_outputs_match(outs[1], ref)
    except AssertionError:
        # SM120 runs the same PDL launch but has not shown the mismatch (RTX 5090,
        # RTX Pro 6000), so it stays strict: a mismatch there fails the test.
        if (major, minor) != (12, 1):
            raise
        # Only this output mismatch is expected on SM121; capture and launch
        # errors, and a wrong second replay, still fail.
        pytest.xfail(
            "SM121: the SM12x CUTLASS FP4 kernel launches with PDL and its "
            "epilogue reads alpha before the PDL wait, so a replay can read the 1.0 "
            "before the fill recorded just ahead of it has written it "
            "(NVIDIA/cutlass#3786; fixed by flashinfer-ai/flashinfer#10807)"
        )


def test_mm_fp4_cutlass_without_alpha_on_two_streams(monkeypatch, tmp_path):
    # The cached 1.0 of _prepare_alpha_for_launch is created by a call on stream A
    # and read by a call on stream B. This test delays the fill. Without the
    # stream.synchronize() in _prepare_alpha_for_launch, the call on stream B
    # would read the tensor before it is filled.
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl

    major, minor = get_compute_capability(torch.device("cuda"))
    if not mm_fp4.is_backend_supported("cutlass", major * 10 + minor):
        pytest.skip("No CUTLASS FP4 GEMM on this GPU.")
    if not hasattr(torch.cuda, "_sleep"):
        pytest.skip("Needs the private torch.cuda._sleep to delay the fill.")
    # A fresh AutoTuner (restored by monkeypatch) has an empty cache, so every
    # compared call runs the same untuned tactic, and other tests' entries stay.
    _fresh_autotuner(monkeypatch, tmp_path)
    m, n, k = 16, 4096, 4096
    _, _, a_fp4, a_s, b_fp4, b_s, _ = _nvfp4_operands(m, n, k)
    one = torch.ones(1, device="cuda", dtype=torch.float32)
    # With the fresh AutoTuner every call below is untuned; on SM12x the flag
    # also keeps the SM12x runner on data-parallel tactics.
    monkeypatch.setenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", "1")
    ref = mm_fp4(a_fp4, b_fp4.T, a_s, b_s.T, one, torch.bfloat16, backend="cutlass")
    stream_a, stream_b = torch.cuda.Stream(), torch.cuda.Stream()
    out_a = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    out_b = torch.empty([m, n], device="cuda", dtype=torch.bfloat16)
    # Warm both streams first, so the calls below allocate nothing new: a miss in
    # the caching allocator calls cudaMalloc, which can synchronize and hide a
    # missing wait.
    for stream, out in ((stream_a, out_a), (stream_b, out_b)):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            mm_fp4(
                a_fp4, b_fp4.T, a_s, b_s.T, one, torch.bfloat16, out, backend="cutlass"
            )
    # Overwrite the warmup results, so a call below that skipped its launch
    # would not leave the expected output in place. The warmups run on the side
    # streams, so wait for them before the fills.
    torch.cuda.synchronize()
    out_a.fill_(float("nan"))
    out_b.fill_(float("nan"))
    # The hook below hands out this scalar, allocated now and holding 0.0 until
    # its delayed fill. An allocation inside the hook could call cudaMalloc,
    # which can wait for the sleep and so hide a missing wait.
    scalar = torch.zeros(1, device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    monkeypatch.setattr(gemm_mm_fp4_cute_dsl, "_CUTE_DSL_ALPHA_ONE_CACHE", {})
    real_ones = torch.ones
    delayed = []

    def slow_ones(*args, **kwargs):
        # Delay the fill of the 1.0 on the stream that creates it, by 200M GPU
        # cycles (about 0.1 s at 2 GHz) with the private torch.cuda._sleep.
        delayed.append(args)
        torch.cuda._sleep(200_000_000)
        return scalar.fill_(1.0)

    monkeypatch.setattr(torch, "ones", slow_ones)
    with torch.cuda.stream(stream_a):
        mm_fp4(
            a_fp4, b_fp4.T, a_s, b_s.T, None, torch.bfloat16, out_a, backend="cutlass"
        )
    monkeypatch.setattr(torch, "ones", real_ones)
    # Without the delay the race is not exercised and the test would pass anyway.
    assert delayed, (
        "_prepare_alpha_for_launch did not call torch.ones; the fill was not delayed"
    )
    with torch.cuda.stream(stream_b):
        mm_fp4(
            a_fp4, b_fp4.T, a_s, b_s.T, None, torch.bfloat16, out_b, backend="cutlass"
        )
    torch.cuda.synchronize()
    _assert_untuned_cutlass_outputs_match(out_b, ref)
    _assert_untuned_cutlass_outputs_match(out_a, ref)


@pytest.mark.parametrize("flag", [None, "1"])
def test_mm_fp4_cutlass_with_host_alpha(monkeypatch, tmp_path, flag):
    # A float32 alpha on the host, or with no dimension, must give the same output
    # as the same alpha on the GPU. With the flag set, auto on SM12x runs CUTLASS
    # alone, so the CUTLASS runner must accept such an alpha as b12x does.
    major, minor = get_compute_capability(torch.device("cuda"))
    if not mm_fp4.is_backend_supported("cutlass", major * 10 + minor):
        pytest.skip("No CUTLASS FP4 GEMM on this GPU.")
    if flag is not None and not is_sm12x_supported(torch.device("cuda")):
        pytest.skip("The flag narrows auto on SM12x only.")
    # A fresh AutoTuner (restored by monkeypatch) has an empty cache, so every
    # call runs the same untuned tactic, and other tests' entries stay.
    _fresh_autotuner(monkeypatch, tmp_path)
    if flag is None:
        monkeypatch.delenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", raising=False)
    else:
        monkeypatch.setenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", flag)
    backend = "cutlass" if flag is None else "auto"
    m, n, k = 16, 4096, 4096
    _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    alpha = torch.as_tensor(alpha, dtype=torch.float32, device="cuda").reshape(1)

    def run(al):
        return mm_fp4(a_fp4, b_fp4.T, a_s, b_s.T, al, torch.bfloat16, backend=backend)

    ref = run(alpha)
    for host_alpha in (alpha.cpu(), alpha.cpu().reshape(())):
        assert torch.equal(run(host_alpha), ref)


@pytest.mark.parametrize(
    "backend, flag", [("cutlass", None), ("auto", "1"), ("auto", None)]
)
def test_mm_fp4_cutlass_tunes_with_host_alpha(monkeypatch, tmp_path, backend, flag):
    # Under autotune(True) the tuner profiles each tactic inside CUDA graph
    # capture, where a host alpha cannot be copied to the GPU. A host alpha must
    # still be tuned: no tactic may fail profiling, and the tuner caches a choice.
    # Without the flag, auto on SM12x also tunes b12x and cuDNN. The host alpha
    # must also be offered the same runners as the same alpha on the GPU.
    major, minor = get_compute_capability(torch.device("cuda"))
    if not mm_fp4.is_backend_supported("cutlass", major * 10 + minor):
        pytest.skip("No CUTLASS FP4 GEMM on this GPU.")
    if backend == "auto" and not is_sm12x_supported(torch.device("cuda")):
        pytest.skip("The auto cases check the SM12x candidate lists.")
    if flag is None:
        monkeypatch.delenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", raising=False)
    else:
        monkeypatch.setenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", flag)
    m, n, k = 16, 4096, 4096
    _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    host_alpha = torch.as_tensor(alpha, dtype=torch.float32).reshape(1).cpu()
    offered = []
    # Wrap AutoTuner.choose_one to record which runners each call offers, by
    # class name: the runner factories define their classes per call.
    choose_one = AutoTuner.choose_one

    def spy(self, custom_op, runners, *args, **kwargs):
        offered.append([type(r).__qualname__ for r in runners])
        return choose_one(self, custom_op, runners, *args, **kwargs)

    monkeypatch.setattr(AutoTuner, "choose_one", spy)

    def tune(al):
        # A fresh AutoTuner (restored by monkeypatch) starts with an empty cache
        # and empty statistics, so each call profiles; other tests' entries stay.
        _fresh_autotuner(monkeypatch, tmp_path)
        with autotune(True):
            mm_fp4(a_fp4, b_fp4.T, a_s, b_s.T, al, torch.bfloat16, backend=backend)
        torch.cuda.synchronize()
        assert len(offered) == 1  # one autotuner choice per mm_fp4 call
        return offered.pop()

    device_runners = tune(host_alpha.cuda())
    assert tune(host_alpha) == device_runners
    tuner = AutoTuner.get()
    assert not tuner.stats.failed_profiling_count.get("fp4_gemm")
    assert tuner.stats.tuned_op_successful_configs.get("fp4_gemm", 0) > 0
    assert tuner.profiling_cache


@pytest.mark.parametrize(
    "n, k, match",
    [(65, 4096, "N to be a multiple of 8"), (4096, 112, "multiple of 32")],
)
def test_mm_fp4_auto_sm12x_flag_with_unaligned_shape(
    monkeypatch, n, k, match, tmp_path
):
    from flashinfer.gemm import gemm_base

    fresh = functools.cache(gemm_base._warn_fp4_flag_no_effect.__wrapped__)
    monkeypatch.setattr(gemm_base, "_warn_fp4_flag_no_effect", fresh)
    _fresh_autotuner(monkeypatch, tmp_path)
    # The SM12x CUTLASS kernel cannot run an N that is not a multiple of 8 or a K
    # that is not a multiple of 32. So the explicit backend="cutlass" call raises
    # ValueError. With FLASHINFER_FP4_GEMM_DISABLE_STREAM_K=1, auto must not offer
    # CUTLASS alone for such a shape: it must offer the runners it offers without
    # the flag, and its output must equal the output without the flag.
    if not is_sm12x_supported(torch.device("cuda")):
        pytest.skip("The CUTLASS shape checks apply on SM12x only.")
    m = 16
    _, _, a_fp4, a_s, b_fp4, b_s, alpha = _nvfp4_operands(m, n, k)
    alpha = torch.tensor([alpha], device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match=match):
        mm_fp4(a_fp4, b_fp4.T, a_s, b_s.T, alpha, torch.bfloat16, backend="cutlass")
    offered = []
    # Wrap AutoTuner.choose_one to record which runners each call offers, by
    # class name: the runner factories define their classes per call.
    choose_one = AutoTuner.choose_one

    def spy(self, custom_op, runners, *args, **kwargs):
        offered.append([type(r).__qualname__ for r in runners])
        return choose_one(self, custom_op, runners, *args, **kwargs)

    monkeypatch.setattr(AutoTuner, "choose_one", spy)
    monkeypatch.delenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", raising=False)
    try:
        ref = mm_fp4(a_fp4, b_fp4.T, a_s, b_s.T, alpha, torch.bfloat16, backend="auto")
    except BackendSupportedError:
        # auto found no backend for this shape on this host without the flag.
        # With the flag it must find none either, not fall back to CUTLASS.
        monkeypatch.setenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", "1")
        with pytest.raises(BackendSupportedError):
            mm_fp4(a_fp4, b_fp4.T, a_s, b_s.T, alpha, torch.bfloat16, backend="auto")
        return
    monkeypatch.setenv("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K", "1")
    out = mm_fp4(a_fp4, b_fp4.T, a_s, b_s.T, alpha, torch.bfloat16, backend="auto")
    torch.cuda.synchronize()
    assert torch.equal(out, ref)
    assert len(offered) == 2  # one autotuner choice per mm_fp4 call
    assert offered[1] == offered[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
