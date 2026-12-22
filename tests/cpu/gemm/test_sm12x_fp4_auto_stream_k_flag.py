"""CPU checks: FLASHINFER_FP4_GEMM_DISABLE_STREAM_K narrows mm_fp4 auto on SM12x."""

import functools

import pytest
import torch
from packaging.version import Version

import flashinfer.gemm.gemm_base as gemm_base

FLAG = "FLASHINFER_FP4_GEMM_DISABLE_STREAM_K"
ALL = ["cudnn", "cutlass", "b12x"]
# Block scales as mm_fp4 passes them: a_descale contiguous, b_descale the
# transpose of a contiguous tensor.
SCALES = (
    torch.empty(128, 8, dtype=torch.uint8),
    torch.empty(128, 8, dtype=torch.uint8).T,
)


# 13.0 turns on b12x for NVFP4 and MXFP4. The MXFP4 minimum is written inline
# in gemm_base (no constant to read or patch). The tests compare with the flag
# unset, so they still hold if a higher minimum sends MXFP4 to the other branch.
def _auto(
    monkeypatch, cc, cuda="13.0", suitable=ALL, flag=None, use_nvfp4=True, scales=SCALES
):
    if flag is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, flag)
    monkeypatch.setattr(gemm_base, "get_cuda_version", lambda *a, **k: Version(cuda))
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    # Mock cuDNN as unavailable, so the result does not depend on whether cuDNN is
    # installed.
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", False)
    a = torch.empty(16, 64, dtype=torch.uint8)
    b = torch.empty(128, 64, dtype=torch.uint8).T
    return gemm_base._heuristic_func_mm_fp4(
        list(suitable), a, b, *scales, backend="auto", use_nvfp4=use_nvfp4
    )


def _fresh_flag_log(monkeypatch):
    # A new cached log function for this test; monkeypatch restores the old one.
    fresh = functools.cache(gemm_base._warn_fp4_flag_no_effect.__wrapped__)
    monkeypatch.setattr(gemm_base, "_warn_fp4_flag_no_effect", fresh)


def _flag_log_spent():
    return gemm_base._warn_fp4_flag_no_effect.cache_info().currsize > 0


def _record_flag_warnings(monkeypatch, logged):
    # Record only the warnings that name the flag, so a warning logged by other
    # code on the same path does not change the count.
    def warning(msg, *args, **kwargs):
        text = msg % args if args else str(msg)
        if FLAG in text:
            logged.append(text)

    monkeypatch.setattr(gemm_base.logger, "warning", warning)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
def test_flag_set_restricts_auto_to_cutlass_on_sm12x(monkeypatch, cc):
    # The flag does not cover b12x or cuDNN, whose results can differ from
    # CUTLASS in the last bits, so with it set auto must offer CUTLASS alone.
    assert _auto(monkeypatch, cc, flag="1") == ["cutlass"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize("flag", ["0", "true"])
def test_flag_not_set_keeps_auto_unchanged(monkeypatch, cc, flag):
    # Only "1" turns the flag on, so "0" and "true" must match an unset flag.
    # Comparing with the unset result avoids hard-coding auto's default order.
    assert _auto(monkeypatch, cc, flag=flag) == _auto(monkeypatch, cc, flag=None)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
def test_flag_set_without_cutlass_keeps_auto_unchanged(monkeypatch, cc):
    # With MXFP4, CUTLASS cannot run the call, so "cutlass" is not among the
    # suitable backends passed to the heuristic. The flag must then leave auto
    # unchanged (not return an empty list) and log once that it had no effect.
    kw = dict(suitable=["cudnn", "b12x"], use_nvfp4=False)
    logged = []
    _fresh_flag_log(monkeypatch)
    _record_flag_warnings(monkeypatch, logged)
    got = _auto(monkeypatch, cc, flag="1", **kw)
    _auto(monkeypatch, cc, flag="1", **kw)
    assert got and got == _auto(monkeypatch, cc, flag=None, **kw)
    assert len(logged) == 1  # logged once, though the flag missed two calls


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize("which", ["a", "b"])
def test_flag_set_with_transposed_copy_scales_keeps_auto_unchanged(
    monkeypatch, cc, which
):
    # A transposed copy of the quantizer's scales holds them in another byte
    # order, which the SM12x CUTLASS kernel reads wrongly.
    # _fp4_scale_byte_order_problem makes _cutlass_gemm_fp4_requirement return
    # False for it in auto, so "cutlass" is not suitable and the flag does not
    # narrow auto to it.
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    # A CUDA version b12x supports, so b12x is decided by its scale check.
    monkeypatch.setattr(
        gemm_base,
        "get_cuda_version",
        lambda *a, **k: gemm_base._MIN_B12X_CUDA_VERSION,
    )
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", False)
    a = torch.empty(16, 64, dtype=torch.uint8)
    b = torch.empty(128, 64, dtype=torch.uint8).T
    if which == "a":
        scales = (SCALES[0].T.contiguous().T, SCALES[1])
    else:
        scales = (SCALES[0], SCALES[1].contiguous())
    assert gemm_base._cutlass_gemm_fp4_requirement(a, b, *SCALES)
    assert not gemm_base._cutlass_gemm_fp4_requirement(a, b, *scales)
    # The other candidates come from their own requirement functions. b12x
    # rejects such scales too (#8083's scale check) and cuDNN is mocked
    # unavailable, so the list is empty with and without the flag. The flag
    # must not put CUTLASS back.
    others = {
        "cudnn": gemm_base._cudnn_gemm_fp4_requirement,
        "b12x": gemm_base._b12x_gemm_fp4_requirement,
    }
    suitable = [name for name, req in others.items() if req(a, b, *scales)]
    kw = dict(suitable=suitable, scales=scales)
    got = _auto(monkeypatch, cc, flag="1", **kw)
    assert got == _auto(monkeypatch, cc, flag=None, **kw)
    assert "cutlass" not in got


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize("which", ["a", "b"])
@pytest.mark.parametrize("offset", [1, 8])
def test_cutlass_requirement_rejects_misaligned_scales_on_sm12x(
    monkeypatch, cc, which, offset
):
    # On the RTX 5090 the SM12x CUTLASS kernel raised an illegal-instruction
    # CUDA error for a contiguous a_descale or b_descale offset by 1 or 8
    # bytes. So _cutlass_gemm_fp4_requirement must reject it, which removes
    # CUTLASS from auto's candidates with or without the flag.
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    a = torch.empty(16, 64, dtype=torch.uint8)
    b = torch.empty(128, 64, dtype=torch.uint8).T
    buf = torch.empty(128 * 8 + 16, dtype=torch.uint8)
    aligned = buf[16:].view(128, 8)
    scale = buf[offset : offset + 128 * 8].view(128, 8)
    if which == "a":
        good, bad = (aligned, SCALES[1]), (scale, SCALES[1])
    else:
        good, bad = (SCALES[0], aligned.T), (SCALES[0], scale.T)
    assert gemm_base._cutlass_gemm_fp4_requirement(a, b, *good)
    with pytest.raises(ValueError):
        gemm_base._cutlass_gemm_fp4_requirement(a, b, *bad)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
def test_flag_set_without_any_candidate_does_not_log(monkeypatch, cc):
    # A call no backend can run gets an empty list and then raises. It must not
    # log that auto chose as it does without the flag, nor spend the
    # cached log, so a later call the flag misses is still logged.
    logged = []
    _fresh_flag_log(monkeypatch)
    _record_flag_warnings(monkeypatch, logged)
    assert _auto(monkeypatch, cc, flag="1", suitable=[], use_nvfp4=False) == []
    assert not logged and not _flag_log_spent()
    assert _auto(monkeypatch, cc, flag="1", suitable=["cudnn", "b12x"], use_nvfp4=False)
    assert len(logged) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize("suitable", [["cutlass"], ALL])
def test_flag_set_narrowed_to_cutlass_does_not_log(monkeypatch, cc, suitable):
    # When "cutlass" is suitable, alone or with other backends, the flag
    # narrows auto to CUTLASS. It must then not log that the flag did not
    # narrow auto, nor spend the cached log, so a later call the
    # flag misses is still logged.
    logged = []
    _fresh_flag_log(monkeypatch)
    _record_flag_warnings(monkeypatch, logged)
    assert _auto(monkeypatch, cc, flag="1", suitable=suitable) == ["cutlass"]
    assert not logged and not _flag_log_spent()
    assert _auto(monkeypatch, cc, flag="1", suitable=["cudnn", "b12x"], use_nvfp4=False)
    assert len(logged) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("older_module", [False, True])
def test_flag_set_makes_cached_stream_k_tactic_a_strict_replay_miss(
    tmp_path, monkeypatch, older_module
):
    # A stream-K tactic tuned before the flag was set fails validate_tactic once it
    # is set. Under autotune_v2 strict replay that is a miss, so the call raises;
    # under non-strict replay the call gets the untuned default tactic -1. A
    # module built before fp4_gemm_tactic_is_stream_k existed makes
    # validate_tactic raise instead, which the autotuner also treats as a miss.
    from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2
    from flashinfer.autotuner import TuningConfig

    from tests.autotuner.utils import make_scoped_tuner

    stream_k = 5

    class Module:
        fp4_gemm = None

        @staticmethod
        def fp4_gemm_tactic_num():
            return 8

        @staticmethod
        def fp4_gemm_tactic_is_stream_k(tactic):
            return tactic == stream_k

    if older_module:
        del Module.fp4_gemm_tactic_is_stream_k

    class Spec:
        @staticmethod
        def build_and_load():
            return Module()

    monkeypatch.setattr(gemm_base, "gen_gemm_sm120_module_cutlass_fp4", Spec)
    module = gemm_base.get_gemm_sm120_module_cutlass_fp4.__wrapped__()
    runner = module.cutlass_fp4_gemm_runner()
    # The fake module has no kernel, so the tuning run's preparation call must not
    # launch one.
    monkeypatch.setattr(runner, "forward", lambda inputs, **kw: inputs[0])
    tuner, _ = make_scoped_tuner(tmp_path, monkeypatch)
    # The fake timing makes the stream-K tactic win the tuning run.
    monkeypatch.setattr(
        tuner,
        "_profile_single_kernel",
        lambda r, inputs, tactic, config, **kw: 1.0 if tactic == stream_k else 2.0,
    )
    policy = MeasurementPolicy(execution_mode="eager", cold_l2=False)
    config = TuningConfig()
    # get_cache_key_extras reads out (inputs[6]) for its dtype.
    inputs = [torch.ones(2)] * 6 + [torch.empty(0, dtype=torch.bfloat16)]

    def choose():
        return tuner.choose_one("fp4_gemm", [runner], config, inputs)[1]

    def strict():
        return autotune_v2(
            mode="replay",
            cache_scope="context",
            measurement_policy=policy,
            strict_replay=True,
        )

    def replay():
        return autotune_v2(
            mode="replay", cache_scope="context", measurement_policy=policy
        )

    monkeypatch.delenv(FLAG, raising=False)
    with autotune_v2(cache_scope="context", measurement_policy=policy):
        assert choose() == stream_k
    with strict():
        assert choose() == stream_k
    with replay():
        assert choose() == stream_k
    monkeypatch.setenv(FLAG, "1")
    # Strict replay raises on the miss; the report shows it was a miss.
    with strict() as report, pytest.raises(RuntimeError):
        choose()
    assert (report.hits, report.misses) == (0, 1)
    # Outside strict replay, the rejected entry gives the untuned default.
    with replay():
        assert choose() == -1


@pytest.mark.cpu_only
@pytest.mark.skipif(
    not hasattr(torch, "float4_e2m1fn_x2"), reason="needs torch.float4_e2m1fn_x2"
)
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
def test_cutlass_requirement_rejects_native_fp4_on_sm12x(monkeypatch, cc):
    # The SM12x CUTLASS binding takes uint8-packed operands only, so
    # _cutlass_gemm_fp4_requirement must reject torch.float4_e2m1fn_x2 and still
    # accept the uint8-packed form. Otherwise auto under the flag would offer
    # CUTLASS alone where cuDNN can run the call.
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    a = torch.empty(16, 64, dtype=torch.uint8)
    b = torch.empty(128, 64, dtype=torch.uint8).T
    native = torch.float4_e2m1fn_x2
    try:
        a_native, b_native = a.view(native), b.T.view(native).T
    except (RuntimeError, TypeError):
        pytest.skip("this torch cannot view uint8 as torch.float4_e2m1fn_x2")
    with pytest.raises(ValueError, match="uint8-packed"):
        gemm_base._cutlass_gemm_fp4_requirement(a_native, b_native, *SCALES)
    assert gemm_base._cutlass_gemm_fp4_requirement(a, b, *SCALES)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize("operand", ["a", "b"])
def test_cutlass_requirement_rejects_strided_operands_on_sm12x(
    monkeypatch, cc, operand
):
    # The SM12x CUTLASS kernel computes the operand strides from the shapes. So a
    # non-contiguous a, or a b whose transpose is not contiguous, gives wrong values
    # with no error. cuDNN honors the strides.
    # _cutlass_gemm_fp4_requirement must therefore reject it, or auto under the
    # flag would offer CUTLASS alone for the call.
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    a = torch.empty(16, 64, dtype=torch.uint8)
    b = torch.empty(128, 64, dtype=torch.uint8).T
    if operand == "a":
        a = torch.empty(32, 64, dtype=torch.uint8)[::2]
    else:
        b = torch.empty(64, 128, dtype=torch.uint8)
    assert gemm_base._cutlass_gemm_fp4_requirement(a, b, *SCALES) is False
    with pytest.raises(ValueError):
        gemm_base._cutlass_gemm_fp4_requirement(a, b, *SCALES, backend="cutlass")


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize("n", [64, 128])
def test_cutlass_requirement_checks_b_layout_on_sm12x(monkeypatch, cc, n):
    # The requirement checks b by its strides, so a square b (N == K/2 = 64)
    # is decided like any other. Square or not, the documented column-major b
    # must pass and a contiguous (untransposed) b must be rejected.
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    a = torch.empty(16, 64, dtype=torch.uint8)
    assert gemm_base._cutlass_gemm_fp4_requirement(
        a, torch.empty(n, 64, dtype=torch.uint8).T, *SCALES
    )
    row_major_b = torch.empty(64, n, dtype=torch.uint8)
    assert gemm_base._cutlass_gemm_fp4_requirement(a, row_major_b, *SCALES) is False
    with pytest.raises(ValueError):
        gemm_base._cutlass_gemm_fp4_requirement(
            a, row_major_b, *SCALES, backend="cutlass"
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize("operand", ["a", "b"])
def test_cutlass_requirement_rejects_misaligned_operands_on_sm12x(
    monkeypatch, cc, operand
):
    # On the RTX 5090 the SM12x CUTLASS kernel raised an illegal-instruction
    # CUDA error for an a or b offset by 1 or 8 bytes, while b12x and cuDNN
    # raised a Python error. So _cutlass_gemm_fp4_requirement must reject it,
    # and auto under the flag must not offer CUTLASS alone for the call.
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    a = torch.empty(16, 64, dtype=torch.uint8)
    b = torch.empty(128, 64, dtype=torch.uint8).T
    assert gemm_base._cutlass_gemm_fp4_requirement(a, b, *SCALES)
    if operand == "a":
        a = torch.empty(16 * 64 + 8, dtype=torch.uint8)[8:].view(16, 64)
    else:
        b = torch.empty(128 * 64 + 8, dtype=torch.uint8)[8:].view(128, 64).T
    with pytest.raises(ValueError):
        gemm_base._cutlass_gemm_fp4_requirement(a, b, *SCALES)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize("offset", [1, 4])
def test_cutlass_requirement_rejects_misaligned_out_on_sm12x(monkeypatch, cc, offset):
    # On the RTX 5090 the SM12x CUTLASS kernel raised an illegal-instruction
    # CUDA error for a contiguous bfloat16 out offset by 2, 4 or 8 bytes (b12x
    # raised a Python error, cuDNN ran it). So _cutlass_gemm_fp4_requirement
    # must reject it, and auto under the flag must not offer CUTLASS alone.
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    a = torch.empty(16, 64, dtype=torch.uint8)
    b = torch.empty(128, 64, dtype=torch.uint8).T
    out = torch.empty(16 * 128 + 8, dtype=torch.bfloat16)
    assert gemm_base._cutlass_gemm_fp4_requirement(
        a, b, *SCALES, out=out[8:].view(16, 128)
    )
    with pytest.raises(ValueError):
        gemm_base._cutlass_gemm_fp4_requirement(
            a, b, *SCALES, out=out[offset : offset + 16 * 128].view(16, 128)
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize("case", ["batch_invariant", "per_token_alpha"])
def test_flag_set_keeps_earlier_rules(monkeypatch, cc, case):
    # batch_invariant=True and a per-token alpha are decided before the flag rule,
    # so the flag must not change their result. Both return before the
    # heuristic reads the arch; it is set to SM12x for a flag rule that ran first.
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    a = torch.empty(16, 64, dtype=torch.uint8)
    b = torch.empty(128, 64, dtype=torch.uint8).T
    alpha = torch.ones(16) if case == "per_token_alpha" else None
    kw = dict(backend="auto", batch_invariant=case == "batch_invariant")

    def run(flag):
        if flag is None:
            monkeypatch.delenv(FLAG, raising=False)
        else:
            monkeypatch.setenv(FLAG, flag)
        suitable = ALL + ["cute-dsl"]
        return gemm_base._heuristic_func_mm_fp4(suitable, a, b, None, None, alpha, **kw)

    assert run("1") == run(None)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
def test_flag_set_does_not_touch_other_archs(monkeypatch, cc):
    with_flag = _auto(monkeypatch, cc, flag="1", suitable=["cudnn", "cutlass"])
    without = _auto(monkeypatch, cc, flag=None, suitable=["cudnn", "cutlass"])
    assert with_flag == without


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize("n", [65, 100])
def test_cutlass_requirement_rejects_unaligned_n_on_sm12x(monkeypatch, cc, n):
    # The SM12x CUTLASS kernel requires N % 8 == 0, so CUTLASS must not be
    # suitable for other N; otherwise auto under the flag would offer it alone.
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    a = torch.empty(16, 64, dtype=torch.uint8)
    b = torch.empty(n, 64, dtype=torch.uint8).T
    with pytest.raises(ValueError, match="multiple of 8"):
        gemm_base._cutlass_gemm_fp4_requirement(a, b, *SCALES)
    aligned = torch.empty(n - n % 8, 64, dtype=torch.uint8).T
    assert gemm_base._cutlass_gemm_fp4_requirement(a, aligned, *SCALES)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize("k", [48, 112])
def test_cutlass_requirement_rejects_unaligned_k_on_sm12x(monkeypatch, cc, k):
    # The SM12x CUTLASS kernel requires K % 32 == 0, so CUTLASS must not be
    # suitable for other K; otherwise auto under the flag would offer it alone.
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    a = torch.empty(16, k // 2, dtype=torch.uint8)
    b = torch.empty(128, k // 2, dtype=torch.uint8).T
    with pytest.raises(ValueError, match="multiple of 32"):
        gemm_base._cutlass_gemm_fp4_requirement(a, b, *SCALES)
    k_aligned = k - k % 32
    a = torch.empty(16, k_aligned // 2, dtype=torch.uint8)
    b = torch.empty(128, k_aligned // 2, dtype=torch.uint8).T
    assert gemm_base._cutlass_gemm_fp4_requirement(a, b, *SCALES)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
def test_cutlass_requirement_accepts_an_empty_batch_on_sm12x(monkeypatch, cc):
    # mm_fp4 returns an empty batch before any kernel launch, so the kernel's
    # limit on N must not reject one.
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: cc)
    a = torch.empty(0, 64, dtype=torch.uint8)
    b = torch.empty(65, 64, dtype=torch.uint8).T
    assert gemm_base._cutlass_gemm_fp4_requirement(a, b, *SCALES)
