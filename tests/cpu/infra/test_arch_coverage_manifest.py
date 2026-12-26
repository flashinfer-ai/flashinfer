# Copyright (c) 2026 by FlashInfer team. Licensed under Apache-2.0.
"""CPU-only regression tests for the architecture coverage ratchet."""

import json
import re
import runpy
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_only
ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/infra/check_arch_coverage_manifest.py"
audit = SimpleNamespace(**runpy.run_path(str(SCRIPT)))
PROVIDERS = audit.provider_catalog()


def test_provider_catalog_matches_ci_cuda_versions():
    tags = "sm80 sm89 sm90a sm100a sm103a sm107a sm110a sm120f sm121a"
    assert set(tags.split()) == PROVIDERS
    cake = {"cake_grouped_fp8_gemm", "cake_grouped_fp8_fused_silu_quant"}
    for tag in PROVIDERS:
        specs = audit._static_specs(ROOT, tag)
        assert ("blackwell_bf16_bmm" in specs) == (tag in {"sm100a", "sm103a"})
        assert specs & cake == (cake if tag == "sm100a" else set())


def test_baseline_findings():
    [artifact] = audit.audit_artifact_and_cpp_manifests()
    assert artifact.subject == "CUDNN_SDPA"
    [gap] = audit.audit_backend_requirement_decorators()
    assert gap.subject == "bmm_fp8"
    [unrouted] = audit.audit_jit_major_version_closure()
    assert unrouted.key == ("dispatch", audit.GROUP, "110")


@pytest.mark.parametrize("tag", sorted(PROVIDERS))
def test_aot_registration(monkeypatch, tag):
    pytest.importorskip("torch")
    from flashinfer import aot
    from flashinfer.jit import comm, core
    from flashinfer.moe_ep.shims.sm120 import cake_mxfp4

    def factory(name, *args, **kwargs):
        if audit.EXACT_PARAMS.get(name) == ("target",):
            target = f"sm{cc}" if name == "gen_cake_sdsa_nvfp4_module" else tag
            assert (args, kwargs) in [((target,), {}), ((), {"target": target})]
        arg = next((a for a in args if str(a).startswith("sm_") or a == "cake"), None)
        key = audit._factory(name, arg, kwargs.get("enable_rubin"))
        module = SimpleNamespace(name=key)
        return [module] if name.endswith("_modules") else module

    keep = {"gen_all_modules", "gen_attention"}
    for mod in (aot, comm):
        for name in dir(mod):
            if name.startswith("gen_") and name not in keep:
                monkeypatch.setattr(mod, name, partial(factory, name))
    monkeypatch.setattr(aot, "_gen_cake_tinygemm2_aot_specs", lambda caps: [])
    monkeypatch.setattr(aot, "tinygemm2_sm100_has_targets", lambda: True)
    monkeypatch.setattr(cake_mxfp4, "cake_sm120_megamoe_available", lambda: False)
    monkeypatch.setattr(aot, "get_cuda_version", lambda: aot.Version("13.5"))
    cc = audit._cc(tag)
    ctx = SimpleNamespace(
        TARGET_CUDA_ARCHS={(cc // 10, tag.removeprefix(f"sm{cc // 10}"))},
        get_nvcc_flags_list=lambda **kw: ["compute_" + tag[2:]],
    )
    monkeypatch.setattr(aot, "CompilationContext", lambda: ctx)
    monkeypatch.setattr(core, "current_compilation_context", ctx)  # gen_attention
    caps = {tag: aot.detect_sm_capabilities()}
    detect = audit._read(ROOT / "flashinfer/aot.py")["detect_sm_capabilities"]
    assert audit._capabilities(ROOT, tag, detect) == caps[tag]
    modules = aot.gen_all_modules(*[[]] * 6, caps[tag], **audit.OPTIONS)
    real, static = {m.name for m in modules}, audit._static_specs(ROOT, tag)
    assert not real - static
    assert ("tinygemm2_sm100" in real) == (tag in {"sm100a", "sm103a", "sm107a"})
    # Empty dtype/shape inputs skip batch MLA and FA2/FA3. SM120 MegaMoE is stubbed off.
    extras = {"sm90a": {"fa3"}, "sm120f": {"cake_sm120_megamoe_aots"}}
    expected_static_only = {"batch_mla", "fa2"} | extras.get(tag, set())
    assert static - real == expected_static_only
    gaps = audit.audit_aot_provider_registration(aot, caps)
    expected = {k for k in audit.KNOWN_GAPS if k[0] == "aot" and k[2] == str(cc)}
    assert {g.key for g in gaps if g.pillar == "aot"} == expected


def test_moe_arch_closure():
    routes = list(audit._moe_routes(ROOT))
    keys = "bf16 w4a16 nvfp4 fp8_per_tensor fp8_block mxfp8_mxfp4 mxfp8 w4a8 humming"
    names = {name for name, *_ in routes if name.startswith("cutlass")}
    assert names == {"cutlass_" + k for k in keys.split()}
    gaps = audit.audit_moe_runner_arch_closure()
    assert {g.key for g in gaps} == {("aot", "cutlass_fused_moe_sm89", "89")}
    native = {n for n, c, _, _ in routes if c == 89}
    assert native == {"cutlass_bf16", "cutlass_fp8_per_tensor"}
    for family, ccs in [("Trtllm", {100, 103, 107}), ("CudnnFrost", {107, 120})]:
        assert {cc for name, cc, _, _ in routes if name.startswith(family)} == ccs


def _edit(monkeypatch, path, old, new, after=""):
    target = (ROOT / "flashinfer" / path).resolve()
    read = Path.read_text
    text = audit._text(target)
    start = text.index(after)
    assert old in text[start:]
    edited = text[:start] + text[start:].replace(old, new, 1)

    def patched(p, *args, **kwargs):
        if p == target:
            assert kwargs.get("encoding") == "utf-8"
            return edited
        return read(p, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", patched)


FROST, BLOCK, COL = "CudnnFrostBf16", "BatchInvariantFp8Block", "ColonelsFp8Block"
SUPPORT, BF16 = "backends/cudnn_frost/support.py", "backends/cudnn_frost/bf16/moe.py"
BATCH, CATALOG = "batch_invariant/runner.py", "backends/colonels/catalog.py"


@pytest.mark.parametrize(
    "path,old,new,config,arch",
    [
        (SUPPORT, '"sm_107a", "sm_120a"', '"sm_120a",', FROST, "107"),
        (BF16, "class CudnnFrost", "class Missing", FROST, "supported"),
        ("../jit/cudnn_frost.py", '"sm_107a":', '"sm_109a":', FROST, "107"),
        ("api.py", "arch in (120, 121)", "arch == 120", "SM12xFp8", "121"),
        ("runners.py", "((12, 0), (12, 1))", "unknown()", "SM12xFp8", "supported"),
        (BATCH, "(10, 7)", "(10, 8)", "BatchInvariantBf16", "107 108"),
        (BATCH, "(10, 7)", "(10, 8)", BLOCK, ""),
        (CATALOG, "90 and gated", "103 and gated", COL, "90 103"),
        (CATALOG, "elif arch == 90:", "elif arch == 103:", COL, ""),
        (CATALOG, 'dtype == "fp8"', 'dtype == "other"', COL, "supported"),
        ("batch_invariant/spec_mxfp8.py", ", (10, 7)", "", BLOCK, "107"),
        ("batch_invariant/spec_fp8bs.py", ", (10, 7)", "", BLOCK, "107"),
        ("batch_invariant/runner_fp8bs.py", "ARCHS =", "OTHER =", BLOCK, "supported"),
    ],
)
def test_runner_contracts(monkeypatch, path, old, new, config, arch):
    _edit(monkeypatch, "fused_moe/" + path, old, new)
    gaps = audit.audit_moe_runner_arch_closure()
    matches = [g for g in gaps if g.subject == config + "Config"]
    assert {g.arch for g in matches} == set(arch.split())
    if arch == "supported":
        assert "unrecognized runner contract" in matches[0].detail


@pytest.mark.parametrize(
    "path,helper,versions",
    [
        ("fused_moe", "trtllm_gen_fused_moe_build_inputs", "[10, 12]"),
        ("gemm/core", "_trtllm_gen_gemm_nvcc_flags", "[10]"),
    ],
)
@pytest.mark.parametrize("replacement", ["[12]", "unknown()"])
def test_delegated_jit_flags(monkeypatch, path, helper, versions, replacement):
    kw = "supported_major_versions="
    file = f"jit/{path}.py"
    with monkeypatch.context() as patch:
        _edit(patch, file, kw + versions, kw + replacement, "def " + helper)
        gaps = audit.audit_jit_major_version_closure()
    keys = ["trtllm_gen_fused_moe_sm100"]
    if path == "gemm/core":
        keys = ["trtllm_gen_gemm", "trtllm_low_latency_gemm"]
        new = "sm100a_nvcc_flags" if replacement == "[12]" else replacement
        _edit(monkeypatch, file, "return sm107a_nvcc_flags", "return " + new)
        rubin = audit.audit_jit_major_version_closure()
        for key in keys:
            assert {g.arch for g in gaps if g.subject == key} == {"100", "103"}
            assert {g.arch for g in rubin if g.subject == key} == {"107"}
        gaps += rubin
    for key in keys:
        matches = [g for g in gaps if g.subject == key]
        assert {g.arch for g in matches} == {"100", "103", "107"}
        if replacement == "unknown()":
            assert all("unrecognized" in g.detail for g in matches)


AOT = audit._text(ROOT / "flashinfer/aot.py")
CALL = re.search(r"list\(\s+gen_attention\(.*?\)\s+\)", AOT, re.S)[0]
BMM = "../csrc/trtllm_batched_gemm_runner.cu"
FMHA = "../include/flashinfer/trtllm/fmha/fmhaKernels.cuh"
FALLBACK = "return gpuSM == kernelSM;"
HEADER = audit._text(ROOT / "flashinfer" / FMHA)
CHAIN = re.search(r"if \(gpuSM == kSM_103.*?" + FALLBACK, HEADER, re.S)[0]
EARLY = FALLBACK + CHAIN.removesuffix(FALLBACK)
HELPER = "_gen_blackwell_bf16_bmm_aot_specs(sm_capabilities)"
CUDA = 'get_cuda_version() >= Version("12.9")'
SPECIAL = "specialized_gemm_fp8_blockwise_sm120"
GATE = 'sm_capabilities.get("sm100a_exact", False)'
EXACT = '(10, "0a") in compilation_context.TARGET_CUDA_ARCHS'
PINS = audit._read(ROOT / "flashinfer/artifacts.py")["CheckSumHash"]
PIN = "TRTLLM_GEN_GEMM"
SHA = audit._index(PINS)[PIN].value
CAKE, BF16_BMM = "jit/gemm/cake_blackwell_bf16_bmm.py", "blackwell_bf16_bmm"
FLAG = "compute_107a,code=sm_107a"
SM100 = 'has_sm("compute_100", "12.8")'
FP8 = "CutlassFp8PerTensorConfig"
SM107 = "mm_mxfp8_smallm_sm107"
APPEND = 'targets.append("sm100a")'
STOP = 'if get_cuda_version() >= Version("13.4"): return []\n        '
UNPACK = 'dict(sm_capabilities, **{"sm100a_exact": False})'
GEMM = f'{PIN}, "checksums.txt"'
DSL = "{cpu_arch}/{sm_arch}/checksums.txt"
BW = "BLACKWELL_CUBIN_ARCHS"
LOOP = "for jit_spec in jit_specs:"
BMM_CALL = "gen_blackwell_bf16_bmm_module(target)"
FILTER = 'jit_specs = [s for s in jit_specs if s.name != "mla"]'
MLA = "yield gen_mla_module()"
COMPAT = 'gen_cake_fmha_compat_module("sm100a")'
SDSA = 'gen_cake_sdsa_nvfp4_module("sm107")'
RETURN = "return specs"


@pytest.mark.parametrize(
    "path,old,new,key",
    [
        pytest.param(FMHA, CHAIN, EARLY, "gpuSM", id="fmha-fallback-first"),
        ("aot.py", CUDA, CUDA.replace(">=", "<"), SPECIAL),
        ("aot.py", CUDA, CUDA.replace(">=", "is"), SPECIAL),
        ("aot.py", HELPER, HELPER.replace("sm_capabilities", "{}"), BF16_BMM),
        ("aot.py", HELPER, HELPER.replace("sm_capabilities", "unknown()"), BF16_BMM),
        ("aot.py", CALL, "[]", "mla"),
        ("aot.py", CALL, CALL.replace("has_sm100", "False"), "mla"),
        ("artifacts.py", SHA, "", "sha256"),
        ("jit/core.py", FLAG, FLAG.replace("107", "120"), SM107),
        ("jit/core.py", FLAG, "bad", SM107),
        (CAKE, ": sm103a_nvcc_flags", ": sm100a_nvcc_flags", BF16_BMM),
        ("jit/mla.py", "[10, 11], map_sm107_to_100f=True", "{10, 11}", "mla"),
        ("aot.py", EXACT, "False", "blackwell_bf16_bmm"),
        ("aot.py", EXACT, "unknown()", "blackwell_bf16_bmm"),
        ("aot.py", GATE, GATE.replace("100", "103"), "blackwell_bf16_bmm"),
        ("aot.py", GATE, "unknown()", "blackwell_bf16_bmm"),
        ("aot.py", GATE, "False", "blackwell_bf16_bmm"),
        ("aot.py", SM100, SM100.replace("100", "999"), "fp4_quantization_sm100"),
        ("aot.py", SM100, "unknown()", "fp4_quantization_sm100"),
        ("aot.py", "gen_mla_module()", "other()", "mla"),
        ("jit/gemm/mxfp8_smallm_sm107.py", "=sm107a_nvcc_flags", "=unknown()", SM107),
        ("jit/fused_moe.py", "[8, 10, 12]", "[10, 12]", "trtllm_gen_routing"),
        ("fused_moe/runners.py", "= _CUTLASS_FP8_ARCHS", "= (90,)", FP8),
        ("artifacts.py", '"sm_100a":', '"sm_999a":', "x86_64"),
        (BMM, "::Sm103a:", "::Sm999a:", "cubinArch"),
        (BMM, "return smVersion == 103;", "return smVersion == 100;", "cubinArch"),
        (BMM, "return smVersion == 103;", "return unknown();", "cubinArch"),
        (FMHA, "gpuSM == kSM_107", "gpuSM == kSM_999", "gpuSM"),
        (FMHA, "kernelSM == kSM_103", "kernelSM == kSM_100", "gpuSM"),
        (FMHA, "kernelSM == kSM_103", "unknown()", "gpuSM"),
        ("aot.py", APPEND, STOP + APPEND, BF16_BMM),
        ("aot.py", HELPER, HELPER.replace("sm_capabilities", UNPACK), BF16_BMM),
        ("aot.py", CALL, CALL.replace("f16_dtype_", "*f16_dtype_"), "mla"),
        ("artifacts.py", GEMM, GEMM.replace("checksums", "checksum"), PIN),
        ("artifacts.py", DSL, "wrong/" + DSL, "DSL_FMHA"),
        ("aot.py", "yield gen_mla_module()", "gen_mla_module()", "mla"),
        ("jit/trtllm_gen_metainfo.py", ', "Sm103a"', "", BW),
        ("aot.py", LOOP, LOOP + '\n        if jit_spec.name == "mla": continue', "mla"),
        *(
            ("aot.py", "in targets]", f"in {it}]", BF16_BMM)
            for it in ("[]", "unknown()", "targets if False", "targets if unknown()")
        ),
        *(
            ("aot.py", f'"sm100a", {flag}', f"{target}, {flag}", key)
            for flag, key in [
                ("has_flash_kda_prefill", "flash_kda_generated"),
                ("has_blackwell_msa", "blackwell_msa"),
            ]
            for target in ('"sm999a"', "unknown()")
        ),
        ("aot.py", BMM_CALL, BMM_CALL.replace("target", '"sm100a"'), BF16_BMM),
        ("aot.py", BMM_CALL, BMM_CALL.replace("target", "unknown()"), BF16_BMM),
        ("aot.py", "# dedup", FILTER, "mla"),
        ("aot.py", "# dedup", "jit_specs.clear()", "mla"),
        ("aot.py", RETURN, "specs.clear()\n    " + RETURN, BF16_BMM),
        ("aot.py", COMPAT, COMPAT.replace("100", "103"), "cake_fmha_compat"),
        ("aot.py", SDSA, SDSA.replace("107", "103"), "cake_sdsa_nvfp4"),
        (
            "jit/cake_sdsa_nvfp4.py",
            ": sm107a_nvcc_flags",
            ": sm103a_nvcc_flags",
            "cake_sdsa_nvfp4",
        ),
        *(
            ("aot.py", MLA, f"if unknown():{branch}\n        {MLA}", "mla")
            for branch in (
                "\n            if flag: return []",
                " pass\n        else: raise RuntimeError()",
            )
        ),
    ],
)
def test_manifest_drift(monkeypatch, path, old, new, key):
    anchors = {GATE: "def _gen_blackwell_bf16_bmm", EXACT: '"sm100a_exact":'}
    anchors[RETURN] = anchors[GATE]
    provider = {CUDA: "sm120f", BMM_CALL: "sm103a", SDSA: "sm107a"}.get(old, "sm100a")
    if path == "aot.py":
        assert key in audit._static_specs(ROOT, provider)
    _edit(monkeypatch, path, old, new, anchors.get(old, ""))
    if path == "aot.py" and old != "gen_mla_module()":
        missing = {key, "fmha_cutlass_sm100a"} if old == CALL else {key}
        specs = audit._static_specs(ROOT, provider)
        assert not missing & specs
        if old == APPEND:
            assert "cake_grouped_fp8_gemm" in specs
        if old in (BMM_CALL, "# dedup", RETURN, COMPAT, SDSA, MLA):
            gaps = audit.audit_aot_provider_registration(None, [provider])
            assert ("aot", key, str(audit._cc(provider))) in {g.key for g in gaps}
        return
    check = audit.audit_artifact_and_cpp_manifests
    if path == "aot.py":
        check = partial(audit.audit_aot_provider_registration, None, PROVIDERS)
    elif key == BW:  # Move the cubin without changing the union.
        _edit(monkeypatch, path, '("Sm107a",)', '("Sm107a", "Sm103a")')
    elif path.startswith("jit/"):
        check = audit.audit_jit_major_version_closure
    elif key == FP8:
        check = audit.audit_moe_runner_arch_closure
    unexpected, _ = audit.evaluate_ratchet(check())
    gap = next(g for g in unexpected if g.subject == key)
    if key == BW:
        assert {g.subject for g in unexpected} == {BW, "RUBIN_CUBIN_ARCHS"}
    if old in (GEMM, DSL) or key == BW:
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--check"])
        assert audit.main() == 1
    if key in (SM107, BF16_BMM, "cake_sdsa_nvfp4") or path == "jit/mla.py":
        assert gap.arch == ("103" if key == BF16_BMM else "107")
    if key == SM107 and new in ("=unknown()", "bad"):
        assert "unrecognized" in gap.detail


NON_EXITING = (
    "if new_device_check(a.device): pass",
    "if unknown_arch_check():\n        def helper(): return None",
)


@pytest.mark.parametrize(
    "extra",
    [
        "arch == 100",
        "unknown()",
        "outer arch == 103",
        "outer unknown()",
        "return out",
        "raise ValueError",
        "if new_device_check(a.device): return out",
        "if unknown_arch_check():\n        if flag: raise RuntimeError()",
        *NON_EXITING,
    ],
)
def test_groupwise_guard(monkeypatch, extra):
    old = "if is_sm100a_supported(a.device)"
    new = old + " and " + extra
    if extra.startswith("outer "):
        old += ":\n        get_gemm_sm100_module"
        new = f"if {extra[6:]}:\n        " + old.replace("\n", "\n    ")
    early = extra.startswith(("return", "raise"))
    if early or extra.startswith("if "):
        old = "if is_sm12x_supported(a.device):"
        guard = f"if arch == 100: {extra}" if early else extra
        new = f"{guard}\n    {old}"
    _edit(monkeypatch, "gemm/gemm_base.py", old, new, "def " + audit.GROUP)
    gaps, _ = audit.evaluate_ratchet(audit.audit_jit_major_version_closure())
    allowed = {"arch == 100": "100", "outer arch == 103": "103"}
    expected = {"100"} if early else {"100", "103", "107"} - {allowed.get(extra)}
    if extra.startswith("if "):
        expected = (
            set() if extra in NON_EXITING else {"100", "103", "107", "120", "121"}
        )
    assert {(g.pillar, g.arch) for g in gaps if g.subject == audit.GROUP} == {
        ("dispatch", arch) for arch in expected
    }


def test_ratchet_and_standalone_cli(tmp_path):
    # Isolated, without site-packages. CUDA initialization cannot be required.
    cmd = [sys.executable, "-I", "-S", SCRIPT, "--check", "--json"]
    assert b"CUDA 13.5" in subprocess.check_output([*cmd, "--help"], cwd=tmp_path)
    report = json.loads(subprocess.check_output(cmd, cwd=tmp_path))
    assert not report["unexpected"] and not report["stale"]
    gaps = [audit.Finding(**g) for g in report["findings"]]
    for key in audit.KNOWN_GAPS:
        ledger = {k: v for k, v in audit.KNOWN_GAPS.items() if k != key}
        unexpected, stale = audit.evaluate_ratchet(gaps, ledger)
        assert [f.key for f in unexpected] == [key] and not stale
    assert audit.evaluate_ratchet(gaps[1:]) == ([], [gaps[0].key])
