# Copyright (c) 2026 by FlashInfer team. Licensed under Apache-2.0.
"""Check architecture coverage across JIT, AOT and cubin manifests (#3605).
AOT provider registration is modeled against CUDA 13.5.
"""

import argparse
import ast
import json
import operator as op
import re
import runpy
import sys
from ast import literal_eval as literal
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GROUP = "group_gemm_mxfp8_mxfp4_nt_groupwise"
SVD = "gemm_sm100_cutlass_nvfp4_svdquant"


@dataclass(frozen=True, order=True)
class Finding:
    pillar: str
    subject: str
    arch: str
    detail: str
    source: str

    @property
    def key(self):
        return self.pillar, self.subject, self.arch


# One key per missing target, so even a partial fix requires ledger cleanup.
KNOWN_GAPS = {
    ("dispatch", GROUP, "110"): "F1 gemm_base.py:15676 lacks SM11x",
    ("decorator", "bmm_fp8", "common"): "F8a gemm_base.py:14056 stale CCs",
    ("artifact", "CUDNN_SDPA", "pin"): "F8b artifacts.py:150 unpinned",
}
for target, archs, reason in (
    ("cutlass_fused_moe_sm89", (89,), "F2 core.py:898 native BF16/FP8"),
    ("fp4_quantization_sm120f", (121,), "F3 fp4_quantization.py:297 #3906"),
    ("trtllm_gen_routing", (120, 121), "F4 aot.py:1243"),
    (SVD, (107,), "F5 aot.py:1151"),
    ("selective_state_update_sm100", (100, 103, 107, 110, 120, 121), "F6 #3586"),
    ("mla", (107,), "F7 aot.py:572"),
    ("fmha_cutlass_sm100a", (107,), "F7 aot.py:537"),
    ("dsv3_fused_routing", (89, 90, 100, 103, 107, 120, 121), "F8c #3605"),
    ("dsv3_fused_routing_cake", (100, 103, 107), "F8c dsv3_optimizations.py:58"),
    ("dsv3_router_gemm", (90, 100, 103, 107), "F8c dsv3_optimizations.py:49"),
    ("cake_router_gemm", (100, 103), "#3605 routergemm.py:374"),
    ("cake_quant_lora", (90, 100, 103), "#3605 cake_quant_lora_gemm.py:862"),
    ("cake_batch_deepgemm_fp8", (100, 103, 107), "#3605 gemm_base.py:16401"),
    ("mixed_comm", (90, 100), "#3605 mixed_comm.py:87"),
):
    KNOWN_GAPS.update({("aot", target, str(cc)): reason for cc in archs})


def provider_catalog(root=ROOT):
    path = root / "flashinfer-jit-cache-provider/package_config.py"
    normalize = runpy.run_path(str(path))["normalize_cuda_architecture"]
    return {
        normalize(arch)[1]
        for row in json.loads(_text(root / "ci/cuda-versions.json"))["jit_cache"]
        for key, archs in row.items()
        if key.endswith("_provider_architectures")
        for arch in archs
    }


def _cc(tag):
    return int(tag[2:].rstrip("af"))


def _items(node):
    return zip(node.keys, node.values, strict=True)


def _index(node, source=None, module=None, level=0):
    result = {}
    for n in node.body:
        if source and getattr(n, "module", None) == module and n.level == level:
            for a in n.names:
                if a.name in source:
                    result[a.asname or a.name] = source[a.name]
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            result[n.name] = n
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value:
            key = n.target if isinstance(n, ast.AnnAssign) else n.targets[0]
            if isinstance(key, ast.Name):
                result[key.id] = n.value
    return result


def _text(path):
    return path.read_text(encoding="utf-8")


def _read(path):
    return _index(ast.parse(_text(path)))


def _literal(n, names):
    seen = set()
    while isinstance(n, ast.Name):
        if n.id in seen:
            raise ValueError("cyclic alias")
        seen.add(n.id)
        n = names[n.id]
    return literal(n)


def _decorator(fn, name):
    for d in getattr(fn, "decorator_list", ()):
        if isinstance(d, ast.Call) and getattr(d.func, "id", None) == name:
            return d


def _declarations(root):
    base = root / "flashinfer"
    imported = _read(base / "gemm/gemm_mm_mxfp8_cute_dsl.py")
    imported.update(_read(base / "gemm/kernels/native_bf16_fp4/support.py"))
    for path in sorted(base.rglob("*.py")):
        if "experimental" in path.parts:
            continue
        if "@backend_requirement" not in (text := _text(path)):
            continue
        names = _index(ast.parse(text))

        def caps(ref):
            if ref:
                fn = names.get(ref.id) or imported.get(ref.id)
                if dec := _decorator(fn, "supported_compute_capability"):
                    return set(_literal(dec.args[0], names))
            return set()

        for fn in names.values():
            if not (d := _decorator(fn, "backend_requirement")):
                continue
            kw = {k.arg: k.value for k in d.keywords}
            checks = d.args[0] if d.args else kw["backend_checks"]
            common = caps(kw.get("common_check"))
            backends = {}
            for k, v in _items(checks):
                # CuTe-DSL providers use jit/cute_dsl_aot.py, outside gen_all_modules.
                # The Cake FP4 checker is experimental and JIT-only.
                if k.value != "cute-dsl" and v.id != "cake_mm_fp4_requirement":
                    backends[k.value] = caps(v)
            src = f"{path.relative_to(root)}:{d.lineno}"
            yield fn, backends if checks.keys else {"": common}, common, src


def audit_backend_requirement_decorators(root=ROOT):
    gaps = []
    for fn, checks, common, src in _declarations(root):
        union = set().union(*checks.values())
        if checks and common and common != union:
            msg = f"common CCs {sorted(common)} differ from {sorted(union)}"
            gaps.append(Finding("decorator", fn.name, "common", msg, src))
        for backend, ccs in checks.items():
            if not ccs:
                msg = "missing supported_compute_capability"
                gaps.append(Finding("decorator", fn.name, backend, msg, src))
    return gaps


# Names omit gen_ and _module. Runtime libraries, DSL and device-specific
# fallbacks have no matching nvcc factory in the provider manifest.
NON_CUTE_DSL_API_CONTRACTS = {
    "hash_topk": "hash_topk",
    "trtllm_gen_routing": "trtllm_gen_routing",
    "alphamoe_fused_router": "alphamoe_fused_router",
    "batch_deepgemm_fp8_nt_groupwise.cake": "cake_batch_deepgemm_fp8",
    "run_mixed_comm": "mixed_comm",
    "group_gemm_nvfp4_nt_groupwise": "gemm_sm120",
    "mono_moe": "monomoe",
    "alphamoe_fp8_block_scale_aligned_moe": "alphamoe_sm100",
    "alphamoe_nvfp4_aligned_moe": "alphamoe_nvfp4_sm100",
    "fused_topk_deepseek.default": "dsv3_fused_routing",
    "fused_topk_deepseek.cake": "dsv3_fused_routing_cake",
    "mm_bf16.cublaslt": "mm_bf16_cublaslt",
    "mm_bf16.tinygemm": "tinygemm2",
    "tinygemm_bf16": "tinygemm2",
    "bmm_bf16.cake": "blackwell_bf16_bmm",
    "mm_mxfp8.specialized": "mm_mxfp8_smallm_sm107",
    "gemm_fp8_nt_groupwise.specialized": "specialized_gemm_fp8_blockwise_sm120",
    "mm_nvfp4_svdquant.cutlass": SVD,
    "nvfp4_quantize_smooth.cutlass": SVD,
    "mm_nvfp4_svdquant.cutlass-sm120": SVD.replace("100", "120"),
    "mm_nvfp4_lora.cake": "cake_quant_lora",
    "mm_fp8_lora.cake": "cake_quant_lora",
    "nvfp4_kv_quantize": "fp4_kv_quantization",
    "nvfp4_kv_dequantize": "fp4_kv_dequantization",
    "nvfp4_kv_dequantize_paged": "fp4_kv_dequantization",
    "fused_qk_rmsnorm_rope": "fused_qk_norm_rope",
}


def _in_scope(node):
    """Visit control flow without attributing nested definitions to their caller."""
    for child in ast.iter_child_nodes(node):
        if isinstance(
            child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue
        yield node, child
        yield from _in_scope(child)


def _may_exit(node):
    return any(isinstance(s, (ast.Return, ast.Raise)) for _, s in _in_scope(node))


def _target(fn, backend, cc):
    name = fn.name
    if name.startswith("mm_M1_"):
        if cc in (100, 103) and "get_router_gemm_module" in ast.unparse(fn):
            return "cake_router_gemm"
        return "dsv3_router_gemm"
    if cc // 10 == 8 and backend in ("cutlass", "trtllm", "trtllm_low_latency"):
        return "sm8x_fallback"
    if backend in ("tgv", "cublas"):
        return "gemm" if backend == "cublas" else "tgv_gemm_sm10x"
    if backend.startswith("trtllm"):
        gemm = "trtllm_gen_gemm" if backend == "trtllm" else "trtllm_low_latency_gemm"
        return gemm + ("_rubin" if cc == 107 else "")
    key = f"{name}.{backend}" if backend else name
    if key in NON_CUTE_DSL_API_CONTRACTS:
        return NON_CUTE_DSL_API_CONTRACTS[key]
    if backend == "cutlass" and name.startswith(("mm_", "bmm_")):
        dtype = name.split("_")[1]
        sm = 120 if cc >= 120 else 103 if cc == 103 and dtype == "fp4" else 100
        if sm == 120 and dtype == "fp8":
            return "gemm_sm120"
        return f"gemm_sm{sm}_cutlass_{dtype}"

    libraries = ("cudnn", "cutile", "cake", "deepgemm", "cutedsl_low_latency", "b12x")
    if backend in libraries:
        return "runtime_lib"
    if name == "gemm_fp8_nt_blockscaled" or (
        name.endswith("_groupwise") and name.startswith(("group_gemm_", "gemm_fp8_"))
    ):
        if cc < 90:
            return "sm8x_fallback"
        target = "gemm_sm120" if cc >= 120 else "gemm_sm100"
        if name.endswith("_blockscaled"):  # forwards to the groupwise API
            return target
        dispatch = f"get_{target}_module()." + name.replace("mxfp8_mxfp4", "mxfp4")
        # Follow the explicit backend on valid CUDA inputs with MN-major scales.
        guards = {
            "sm8x": False,
            "a.is_cuda": True,
            "get_compute_capability(a.device)[0] == 8": False,
            "is_sm12x_supported(a.device)": cc // 10 == 12,
            "is_sm100a_supported(a.device)": cc // 10 == 10,
            "batch_invariant": False,
            "auto_requested": False,
            "backend == 'cutlass'": backend == "cutlass",
            "backend == 'specialized'": False,
            "backend == 'cutile'": False,
            "scale_major_mode == 'K'": False,
            "scale_major_mode == 'MN'": True,
            "a_scale.ndim != 2 or a_scale.shape[0] != sf_k or a_scale.shape[1] < sf_m": False,
            "tuple(b_scale.shape) != expected_b_scale_shape": False,
        }

        def routes(body, guarded=False):
            for n in body:
                if isinstance(n, ast.If):
                    test = n.test
                    is_and = isinstance(getattr(test, "op", None), ast.And)
                    terms = set(map(ast.unparse, test.values if is_and else [test]))
                    for t in terms - guards.keys():
                        if re.fullmatch(r"arch == [0-9]+", t):
                            guards[t] = t == f"arch == {cc}"
                    if not terms <= guards.keys():
                        if _may_exit(n):
                            return True
                        continue  # Unknown conditions prove neither branch.
                    match = all(map(guards.get, terms))
                    inner = match and any(t.startswith("is_sm") for t in terms)
                    branch = n.body if match else n.orelse
                    if (yield from routes(branch, guarded or inner)):
                        return True
                elif isinstance(n, (ast.Return, ast.Raise)):
                    return True
                elif guarded and isinstance(n, ast.Expr):
                    if isinstance(n.value, ast.Call):
                        yield ast.unparse(n.value.func)

        return target if dispatch in routes(fn.body) else None
    # These kernels use runtime libraries, program catalogs or DSL loaders.
    runtime = r"top_k_varlen|mm_bf16_fp4|grouped_mm_|causal_conv1d|fp[48]_|softcap_"
    external = r"m_grouped_|group_deepgemm_|.*(_contiguous|_gather|_materialize_fp8|_svdquant)$"
    return "runtime_lib" if re.match(f"{runtime}|{external}", name) else None


def _api_routes(root):
    for fn, checks, _, src in _declarations(root):
        for backend, ccs in checks.items():
            for cc in sorted(ccs):
                target = _target(fn, backend, cc)
                if target not in ("runtime_lib", "sm8x_fallback"):
                    yield fn.name, cc, target, src

    base = root / "flashinfer"
    path = "quantization/fp4_quantization.py"
    fp4 = _read(base / path)["get_fp4_quantization_module"]
    table = _index(fp4)["backend_modules"]
    targets = {k.value: _factory(v.id) for k, v in _items(table) if k}
    for n in fp4.body:
        if isinstance(n, ast.If) and isinstance(n.test.ops[0], ast.In):
            for key in literal(n.test.comparators[0]):
                targets[key] = targets[_index(n.body[-1])["backend"].value]
    ssu = _read(base / "mamba/selective_state_update.py")["_get_module"]
    branch = next(n for n in ssu.body if isinstance(n, ast.If))
    for cc in map(_cc, provider_catalog(root)):
        target = targets.get(str(cc)) if cc >= 90 else "fp4_quantization_sm80"
        yield "fp4_quantization", cc, target, f"flashinfer/{path}:{fp4.lineno}"
        if cc // 10 >= literal(branch.test.comparators[0]):
            target = _factory(branch.body[0].value.func.value.func.id)
            src = f"flashinfer/mamba/selective_state_update.py:{branch.lineno}"
            yield "ssu", cc, target, src
        if cc // 10 in (10, 11):
            path_mla = "flashinfer/mla/_batch_mla/_backends/cutlass_backend.py:195"
            yield "mla", cc, "mla", path_mla
            yield "prefill", cc, "fmha_cutlass_sm100a", "flashinfer/prefill.py:303"
        if cc in (100, 103):
            yield "cake_fmha", cc, "cake_fmha_compat", "flashinfer/cake_fmha.py:4350"
        if cc in (100, 103, 107):
            yield (
                "cake_sdsa",
                cc,
                "cake_sdsa_nvfp4",
                "flashinfer/cake_sdsa_nvfp4.py:160",
            )


CONTRACT_ERRORS = (AttributeError, LookupError, StopIteration, TypeError, ValueError)


def _numbers(values):
    return {v if isinstance(v, int) else 10 * v[0] + v[1] for v in values}


def _arch_tests(fn, op, names, lhs="arch"):
    for t in ast.walk(fn):
        if isinstance(t, ast.Compare) and isinstance(t.ops[0], op):
            if re.fullmatch(lhs, ast.unparse(t.left)):
                yield _literal(t.comparators[0], names)


def _branch(fn, condition):
    tests = (n for n in fn.body if isinstance(n, ast.If))
    return next(n for n in tests if ast.unparse(n.test) == condition)


def _fp8_block_archs(base, attrs):
    # __new__ selects a concrete runner per pair. The base ARCHS is unused.
    results = {}
    for pair in attrs["supported_quant_variants"].elts:
        branch = _branch(attrs["implementation"], f"pair == {pair.id}")
        imp, ret = branch.body
        cls = ret.value.id
        if imp.level != 1 or imp.names[0].name != cls or cls in results:
            raise ValueError
        tree = ast.parse(_text(base / f"{imp.module}.py"))
        key = _index(_index(tree)[cls])["ARCHS"].id
        imports = (n for n in tree.body if getattr(n, "level", 0) == 1)
        spec = next(n.module for n in imports if any(a.name == key for a in n.names))
        results[cls] = _numbers(literal(_read(base / f"{spec}.py")[key]))
    if len(results) != 2:
        raise ValueError
    return results


def _runner_archs(base, name, attrs, names, declared):
    if "_supported_archs" in attrs:
        return set(_literal(attrs["_supported_archs"], names))
    check = attrs["_check_support"]
    if name.startswith("SM80") and "super()._check_support()" in ast.unparse(check):
        check = _index(names["SM80Nvfp4Bf16Runner"])["_check_support"]
    body = ast.unparse(check)
    if name.startswith("CudnnFrost"):
        guard = "not in SUPPORTED_ARCHS and (not sm8x)"
        if guard not in body or "in SM8X_ARCH_NUMBERS" not in body:
            raise ValueError
        native = _literal(names["SUPPORTED_ARCHS"], names)
        fallback = _literal(names["SM8X_ARCH_NUMBERS"], names)
        return {int(t[3:-1]) for t in native} | set(fallback)
    if name.startswith("BatchInvariant"):
        key = names["MOE_FP4_ARCHS"] if "Fp4" in name else attrs["ARCHS"]
        return _numbers(_literal(key, names))
    if name.startswith("Trtllm") and f"{name}.supported(arch)" in body:
        return declared
    if name in ("TrtllmFp4Config", "FrostLowLatencyConfig"):
        lhs = "arch" if name.startswith("Frost") else "compute_capability"
        rows = _arch_tests(check, ast.In, names, lhs)
        return _numbers(v for row in rows for v in row)
    if name == "FireflyNvfp4Config" and "firefly.moe import check_support" in body:
        firefly = _read(base.parent / "experimental/firefly/moe.py")
        return set(literal(firefly["SUPPORTED_ARCHS"]))
    impl = "_cute_dsl_fused_moe_impl"
    if name == "CuteDslConfig" and impl in ast.unparse(attrs["_build"]):
        fn = _read(base / "cute_dsl/fused_moe.py")["cute_dsl_fused_moe"]
        caps = _decorator(fn, "supported_compute_capability")
        return set(literal(caps.args[0])) - {80, 86, 87, 89}
    if name == "SpecializedW4A16Config" and "_C['compute_capability']" in body:
        path = base / "specialized_moe_nvfp4_w4a16_sm120_allowlist.json"
        contract = json.loads(_text(path))["contract"]
        return _numbers([contract["compute_capability"]])
    bounds = "allow['min_cc'] <= cc <= allow['max_cc']"
    if name == "SpecializedFp8BlockConfig" and bounds in body:
        path = base / "specialized/fp8_blockscale_moe_sm120_workload.json"
        data = json.loads(_text(path))
        return _numbers(data[k + "_compute_capability"] for k in ("min", "max"))
    if name.startswith("Colonels") and attrs["_backend_config"].id == name:
        catalog = _read(base / "backends/colonels/catalog.py")["get_fused_moe_configs"]
        if "Fp8" in name:
            kernels = _index(_branch(catalog, "dtype == 'fp8'"))["kernels"]
            return {next(_arch_tests(kernels, ast.Eq, names))}
        return set(next(_arch_tests(catalog, ast.NotIn, names)))
    # Direct rejection guards, including tuple-valued device capabilities.
    lhs = r"arch|self\._device_arch|compute_capability|get_compute_capability\(self\.device\)"
    lhs += r"|major \* 10 \+ minor|\(major, minor\)"
    rejected = next(_arch_tests(check, ast.NotIn, names, lhs), None)
    if rejected is not None:
        return _numbers(rejected)
    return _numbers([next(_arch_tests(check, ast.NotEq, names, lhs))])


def _moe_routes(root):
    base = root / "flashinfer/fused_moe"
    api = _read(base / "api.py")
    layer = ast.parse(_text(base / "layer.py"))
    registry = _index(layer)["_BACKEND_RUNNERS"]
    names = _read(base / "grouped_gemm_runners_sm8x.py") | api
    names.update(_read(base / "batch_invariant/spec.py"))
    registered = {ast.unparse(v) for v in registry.values}
    imported = {}
    support = base / "backends/cudnn_frost/support.py"
    constants = _read(support) if support.exists() else {}
    for imp in layer.body:
        if not isinstance(imp, ast.ImportFrom) or not imp.module:
            continue
        runners = registered.intersection(a.name for a in imp.names)
        path = base / (imp.module.replace(".", "/") + ".py")
        if runners and path.exists():
            tree = ast.parse(_text(path))
            mod = _index(tree, constants, "support", 2)
            imported.update(dict.fromkeys(runners & mod.keys(), mod))
            names.update(mod)
    dispatch = _read(base / "core.py")["get_cutlass_fused_moe_module"]
    frost = _read(base.parent / "jit/cudnn_frost.py")

    def fields(name):
        cls = names[name]
        result = {}
        for b in cls.bases:
            if getattr(b, "id", None) in names:
                result.update(fields(b.id))
        return result | _index(cls)

    native = {}
    for branch in ast.walk(dispatch.body[0]):
        if isinstance(branch, ast.If):
            keys = literal(branch.test.comparators[0])
            for key in keys if isinstance(keys, tuple) else [keys]:
                native[int(key)] = _factory(branch.body[0].value.func.value.func.id)
    for config, runner in _items(registry):
        name = ast.unparse(config)
        src = f"flashinfer/fused_moe/layer.py:{config.lineno}"
        try:
            module = imported[runner.id]
            attrs = fields(runner.id)
            src = f"flashinfer/fused_moe/api.py:{api[name].lineno}"
            test = fields(name)["supported"].body[-1].value
            if name == "SpecializedMoEConfig":
                # Both sides defer to the same dynamic kernel registry.
                check = ast.unparse(attrs["_check_support"])
                shared = "registered_kernels().items()" in check
                if not shared or ast.unparse(test) != "supports_arch(arch)":
                    raise ValueError
                continue
            if isinstance(test, ast.Call) and test.func.id == "check_static_support":
                if literal(test.args[0]) != _literal(attrs["backend_key"], names):
                    raise ValueError
                archs = set(literal(names["MOE_ARCHS"]))
            elif isinstance(test, ast.Compare) and test.left.id == "arch":
                value = _literal(test.comparators[0], api)
                if not isinstance(test.ops[0], (ast.In, ast.Eq)):
                    raise ValueError
                archs = {value} if isinstance(test.ops[0], ast.Eq) else set(value)
            else:
                raise ValueError
            scope = names
            if name.startswith("CudnnFrost"):
                scope = module
                flags = {k.value: v.id for k, v in _items(frost["FROST_ARCH_FLAGS"])}
            if name.startswith("Cutlass"):
                body = literal(attrs["_sm8x_body"])
                fallback = literal(fields(body)["_supported_archs"]) if body else ()
            if name == "BatchInvariantFp8BlockConfig":
                contracts = _fp8_block_archs(base / "batch_invariant", attrs)
            else:
                contracts = {runner.id: _runner_archs(base, name, attrs, scope, archs)}
        except (*CONTRACT_ERRORS, FileNotFoundError):
            msg = f"unrecognized runner contract for {ast.unparse(runner)}"
            yield Finding("moe", name, "supported", msg, src)
            continue
        for impl, actual in contracts.items():
            for cc in actual ^ archs:
                yield Finding("moe", name, str(cc), f"{impl} arch drift", src)
        if name.startswith("Cutlass"):
            for cc in archs.difference(fallback):
                yield attrs["backend_key"].value, cc, native.get(cc), src
        elif name.startswith("Trtllm"):
            for cc in archs - {80, 86, 87, 89}:
                sm = {100: 100, 103: 100, 107: 107}.get(cc)
                yield name, cc, f"trtllm_gen_fused_moe_sm{sm}" if sm else None, src
        elif name.startswith("CudnnFrost"):
            for cc in archs - {80, 86, 87, 89}:
                flag = flags.get(f"sm_{cc}a")
                key = f"cudnn_frost_moe_sm_{cc}a"
                yield name, cc, key if flag == f"sm{cc}a_nvcc_flags" else None, src


def _factory(name, arg=None, enable_rubin=False):
    key = name.removeprefix("gen_").replace("_module", "")
    if enable_rubin:
        return key.replace("sm100", "sm107") if "sm100" in key else key + "_rubin"
    if key == "cudnn_frost_moe":
        return key + "_" + (arg or "sm_107a")
    if key == "dsv3_fused_routing" and arg == "cake":
        return key + "_cake"
    return key


CUDA = (13, 5)  # Model AOT provider registration against CUDA 13.5.


def _cuda_check(test):
    ops = dict(Lt=op.lt, LtE=op.le, Gt=op.gt, GtE=op.ge, Eq=op.eq, NotEq=op.ne)
    values = []
    for expr in map(ast.unparse, [test.left, *test.comparators]):
        if expr in ("get_cuda_version()", "cuda_version"):
            values.append(CUDA)
        elif m := re.fullmatch(r"Version\('(\d+)\.(\d+)'\)", expr):
            values.append(tuple(map(int, m.groups())))
        else:
            raise ValueError
    pairs = zip(test.ops, values, values[1:], strict=False)
    return all(ops[type(o).__name__](a, b) for o, a, b in pairs)


def _capabilities(root, tag, fn):
    names = _index(fn)
    major = _cc(tag) // 10
    target = (major, tag.removeprefix(f"sm{major}"))
    archs = "compilation_context.TARGET_CUDA_ARCHS"
    bgmv = "BGMV_MOE_SUPPORTED_MAJOR_VERSIONS"
    loop = f"for major, _ in {archs}"

    def active(n):
        text = ast.unparse(n)
        if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And):
            return all(map(active, n.values))
        if text == "has_any_sm8x":
            return active(names[text])
        if text == f"any((major == 8 {loop}))":
            return major == 8
        if text == f"any((major in {bgmv} {loop}))":
            return major in literal(_read(root / "flashinfer/jit/bgmv_moe.py")[bgmv])
        if m := re.fullmatch(r"has_sm\('(compute_\d+[af]?)', '(\d+)\.(\d+)'\)", text):
            return m[1] in "compute_" + tag[2:] and (int(m[2]), int(m[3])) <= CUDA
        if isinstance(n, ast.Compare):
            if text.endswith(" in " + archs) and len(n.ops) == 1:
                return target == literal(n.left) and isinstance(n.ops[0], ast.In)
            return _cuda_check(n)
        if text.startswith("bool(") and text.endswith(" & " + archs + ")"):
            (arg,) = n.args
            return target in _literal(arg.left, names)
        return text == "True"

    caps = {}
    for key, expr in _items(fn.body[-1].value):
        try:
            caps[key.value] = active(expr)
        except CONTRACT_ERRORS:
            caps[key.value] = False
    return caps


DEDUP = """names = set()
ret: List[JitSpec] = []
for jit_spec in jit_specs:
    if jit_spec.name not in names:
        names.add(jit_spec.name)
        ret.append(jit_spec)
return ret"""


def _accumulates_specs(fn):
    names = {"jit_specs", "specs", "targets"}
    names.update(
        n.value.id
        for _, n in _in_scope(fn)
        if isinstance(n, ast.Return) and isinstance(n.value, ast.Name)
    )
    destructive = {f"{k}.{op}" for k in names for op in ("pop", "remove", "clear")}
    initialized = set()
    for parent, n in _in_scope(fn):
        if isinstance(n, ast.Call) and ast.unparse(n.func) in destructive:
            return False
        if not isinstance(getattr(n, "ctx", None), (ast.Store, ast.Del)):
            continue
        if isinstance(n, ast.Subscript) and ast.unparse(n).partition("[")[0] in names:
            return False
        if isinstance(n, ast.Name) and n.id in names:
            if isinstance(parent, ast.AugAssign) and isinstance(parent.op, ast.Add):
                continue
            if n.id in initialized or not isinstance(
                parent, (ast.Assign, ast.AnnAssign)
            ):
                return False
            initialized.add(n.id)
    return True


# These constructors take exact provider tags, unlike family-targeted builds.
EXACT_PARAMS = {
    "gen_blackwell_bf16_bmm_module": ("target",),
    "gen_blackwell_msa_module": ("name", "target"),
    "gen_flash_kda_m128_n16_checkpoint_module": ("target",),
    "gen_cake_kda_m128_unbounded_softplus_module": ("target",),
    "gen_cake_kda_affine_module": ("target", "role"),
    "gen_cake_fmha_compat_module": ("target",),
    "gen_cake_sdsa_nvfp4_module": ("target",),
    "gen_cake_fused_moe_warp_decode_module": ("target",),
    "gen_cake_alltoall_module": ("target",),
    "gen_cake_bgmv_moe_module": ("hidden_size", "dtype", "arch"),
    "gen_cake_bgmv_moe_generic_module": ("rank", "dtype", "arch"),
}


def _static_specs(root, tag):
    base = root / "flashinfer"
    tree = ast.parse(_text(base / "aot.py"))
    aot = _index(tree)
    imports = {}
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module:
            imports.update({a.asname or a.name: (n.module, a.name) for a in n.names})
    main = aot["gen_all_modules"]
    if ast.unparse(main.body[0]) not in {
        "jit_specs: List[JitSpec] = []",
        "jit_specs = []",
    }:
        return set()
    bindings = _index(main)
    caps = _capabilities(root, tag, aot["detect_sm_capabilities"])

    def active(t, env):
        if isinstance(t, ast.BoolOp):
            combine = any if isinstance(t.op, ast.Or) else all
            return combine([active(v, env) for v in t.values])
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not):
            return not active(t.operand, env)
        if isinstance(t, ast.Name):
            return env[t.id] if t.id in env else active(bindings[t.id], env)
        if isinstance(t, ast.Constant) and type(t.value) is bool:
            return t.value
        if isinstance(t, ast.Dict):
            return {literal(k): active(v, env) for k, v in _items(t)}
        if isinstance(t, ast.Compare):
            if m := re.fullmatch(r"record\['arch'\] == '(\w+)'", ast.unparse(t)):
                return env["record"]["arch"] == m[1]
            return _cuda_check(t)
        if isinstance(t, ast.Call):
            fn = ast.unparse(t.func)
            if fn == "sm_capabilities.get" and literal(t.args[1]) is False:
                return env["sm_capabilities"].get(_literal(t.args[0], bindings), False)
            if fn == "dict" and len(t.args) <= 1:
                if any(k.arg is None for k in t.keywords):
                    raise ValueError
                base = active(t.args[0], env) if t.args else {}
                return base | {k.arg: active(k.value, env) for k in t.keywords}
            if fn == "any":
                return any(active(v, env) for v in t.args[0].elts)
            if re.fullmatch(r"tinygemm2_sm100_has_targets|cake_\w+_available", fn):
                return True
        raise ValueError

    def walk(node, scope):
        if isinstance(node, ast.FunctionDef) and not _accumulates_specs(node):
            return
        children = ast.iter_child_nodes(node)
        if isinstance(node, ast.For) and isinstance(node.target, ast.Tuple):
            key = ast.unparse(node.target.elts[-1])
            if key in {"enabled", "cake_bgmv_flag"}:
                rows = bindings[node.iter.id] if key == "enabled" else node.iter
                for row in rows.elts:
                    target = getattr(row.elts[0], "value", None)
                    if not isinstance(target, str):
                        continue
                    scope[node.target.elts[0].id] = target
                    bindings[key] = row.elts[-1]
                    for child in node.body:
                        if (yield from walk(child, scope)):
                            return True
                return
        if isinstance(node, ast.If):
            try:
                children = node.body if active(node.test, scope) else node.orelse
            except CONTRACT_ERRORS:
                # Neither branch proves coverage. A possible exit blocks the rest.
                return _may_exit(node)
        if node is main.body[-1] and ast.unparse(main.body[-4:]) == DEDUP:
            scope["ret"] = scope.get("jit_specs", ())
        if isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom)):
            yield from values(node.value, scope)
            return isinstance(node, ast.Return)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "specs":
            scope["specs"] = set(values(node.value, scope))
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
            if (key := ast.unparse(node.target)) in {"jit_specs", "specs"}:
                scope.setdefault(key, set()).update(values(node.value, scope))
        elif isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name == "targets.append" and len(node.args) == 1:
                if isinstance(node.args[0], ast.Constant):
                    scope.setdefault("targets", []).append(node.args[0].value)
            if m := re.fullmatch(r"(jit_specs|specs)\.(append|extend)", name):
                scope.setdefault(m[1], set()).update(values(node.args[0], scope))
        elif isinstance(node, (ast.FunctionDef, ast.If, ast.For, ast.Expr)):
            for child in children:
                if (yield from walk(child, scope)):
                    return True

    def populated(g, scope):
        src = ast.unparse(g.iter)
        if src == "get_flash_kda_generated_variant_ids(flash_kda_target)":
            arch = scope["flash_kda_target"].replace("sm", "sm_")
            path = root / "csrc/kda/flashkda_generated_variant_metadata.json"
            rows = json.loads(_text(path))["modules"]
            items = any(arch in r["archs"] for r in rows)
        elif src == "BLACKWELL_MSA_VARIANTS_BY_TARGET[blackwell_msa_target]":
            msa = _read(base / "jit/blackwell_msa.py")
            arch = literal(msa["_TARGET_ARCH"])[scope["blackwell_msa_target"]]
            rows = literal(msa["_MODULE_ROWS"])
            default = literal(msa["_DEFAULT_ARCHES"])
            items = any(arch in r.get("arches", default) for r in rows)
        elif (m := re.fullmatch(r"sorted\((\w+)\.items\(\)\)", src)) or src in imports:
            module, key = imports[m[1] if m else src]
            items = literal(_read(base / (module.replace(".", "/") + ".py"))[key])
            if m and ast.unparse(g.target) == "(name, record)":
                return any(
                    all(active(t, dict(scope, record=r)) for t in g.ifs)
                    for r in items.values()
                )
            items = len(items)
        else:
            items = len(_literal(g.iter, scope.get("locals", bindings)))
        return items and all(active(t, scope) for t in g.ifs)

    def comprehension(generators, scope):
        if not generators:
            yield scope
            return
        g, *rest = generators
        if isinstance(g.target, ast.Name) and ast.unparse(g.iter) == "targets":
            for item in scope.get("targets", ()):
                local = scope | {g.target.id: item}
                if all(active(t, local) for t in g.ifs):
                    yield from comprehension(rest, local)
        elif populated(g, scope):
            yield from comprehension(rest, scope)

    def values(node, scope):
        if isinstance(node, ast.Name) and node.id in {"specs", "ret", "jit_specs"}:
            yield from scope.get(node.id, ())
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            try:
                for local in comprehension(node.generators, scope):
                    yield from values(node.elt, local)
            except (*CONTRACT_ERRORS, FileNotFoundError):
                return
        if isinstance(node, (ast.List, ast.Tuple)):
            for item in node.elts:
                yield from values(item, scope)
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            kw = {k.arg: k.value for k in node.keywords}
            helper = name == "gen_attention" or re.fullmatch(
                r"_gen_\w+_aot_specs", name
            )
            if helper or name in EXACT_PARAMS:
                if any(isinstance(a, ast.Starred) for a in node.args):
                    return
                params = (
                    [p.arg for p in aot[name].args.args]
                    if helper
                    else EXACT_PARAMS[name]
                )
                supplied = dict(zip(params, node.args, strict=False)) | kw
                count = len(node.args) + len(node.keywords)
                if count != len(params) or supplied.keys() != set(params):
                    return
            if helper:
                fn = aot[name]
                try:
                    # Attention starts with six dtype and shape arguments.
                    keys = params[6:] if name == "gen_attention" else params
                    local = {k: active(supplied[k], scope) for k in keys}
                except CONTRACT_ERRORS:
                    return
                local["locals"] = _index(fn)
                yield from walk(fn, local)  # A return only ends this helper.
            elif name == "list" and len(node.args) == 1:
                yield from values(node.args[0], scope)
            elif name.startswith("gen_"):
                if name in EXACT_PARAMS:
                    arg = supplied.get("target") or supplied["arch"]
                    target = (
                        scope.get(arg.id)
                        if isinstance(arg, ast.Name)
                        else getattr(arg, "value", None)
                    )
                    # SDSA takes sm107 but builds sm107a, reusing sm103 sources.
                    expected = (
                        tag.removesuffix("a")
                        if name == "gen_cake_sdsa_nvfp4_module"
                        else tag
                    )
                    if target != expected:
                        return
                args = (x.value for x in node.args if isinstance(x, ast.Constant))
                rubin = getattr(kw.get("enable_rubin"), "value", False)
                yield _factory(name, next(args, None), rubin)

    return set(walk(main, dict(OPTIONS, sm_capabilities=caps)))


def _closure(routes, specs):
    gaps = []
    for route in routes:
        if isinstance(route, Finding):
            gaps.append(route)
            continue
        name, cc, target, src = route
        if not target:
            gaps.append(Finding("dispatch", name, str(cc), "no target", src))
        elif cc in specs and target not in specs[cc]:
            gaps.append(Finding("aot", target, str(cc), f"missing for {name}", src))
    return gaps


OPTIONS = dict(add_comm=True, add_moe=True, add_misc=True)
OPTIONS.update(add_gemma=False, add_oai_oss=False, add_act=False, add_xqa=False)


def audit_aot_provider_registration(aot_module, providers, root=ROOT):
    """With an injected AOT module, pass tag -> detect_sm_capabilities() dict."""
    table = {}
    for tag in providers:
        if aot_module:
            modules = aot_module.gen_all_modules(*[[]] * 6, providers[tag], **OPTIONS)
            table[_cc(tag)] = {m.name for m in modules}
        else:
            table[_cc(tag)] = _static_specs(root, tag)
    return _closure([*_api_routes(root), *_moe_routes(root)], table)


def audit_moe_runner_arch_closure(root=ROOT):
    specs = {_cc(tag): _static_specs(root, tag) for tag in provider_catalog(root)}
    return _closure(_moe_routes(root), specs)


def _jit_coverage(fn, module, defaults, providers, cc, rubin):
    # Follow local flag builders without mixing same-named helpers across modules.
    nodes = list(ast.walk(fn))
    helpers = {ast.unparse(n.func) for n in nodes if isinstance(n, ast.Call)}
    for key in helpers:
        if key.endswith(("nvcc_flags", "build_inputs")):
            helper = module[key]
            if key == "_trtllm_gen_gemm_nvcc_flags":
                branch = _branch(helper, "enable_rubin")
                helper = branch.body[0] if rubin else helper.body[-1]
                if not isinstance(helper, ast.Return):
                    raise ValueError
            nodes.extend(ast.walk(helper))
    kw = {k.arg: k.value for k in nodes if isinstance(k, ast.keyword)}
    versions = kw.get("supported_major_versions")
    if versions:
        if isinstance(versions, ast.Call) and ast.unparse(versions.func) == "list":
            versions = versions.args[0]
        mapped = kw.get("map_sm107_to_100f", ast.Constant(False))
        return set(_literal(versions, module)), literal(mapped) is True
    ids = {n.id for n in nodes if isinstance(n, ast.Name)}
    for key in ids & {
        "_FLAGS",
        "_TARGET_FLAGS",
        "_NVCC_FLAGS",
        "ARCH_NVCC_FLAGS",
        "FROST_ARCH_FLAGS",
    }:
        choices = {_cc(k.value.replace("_", "")): v.id for k, v in _items(module[key])}
        ids.add(choices[cc])
    if any(getattr(n, "attr", "") == "get_nvcc_flags_list" for n in nodes):
        raise ValueError
    pattern = r"-gencode=arch=compute_(\d+[af]?),code=sm_\1"
    tags = set()
    for key in ids - helpers - {"common_nvcc_flags"}:
        if key.endswith("_nvcc_flags"):
            v = module[key]
            if isinstance(v, ast.BinOp) and isinstance(v.op, ast.Add):
                if ast.unparse(v.right) == "common_nvcc_flags":
                    v = v.left
            flags = [s for s in literal(v) if s.startswith("-gencode")]
            if not flags:
                raise ValueError
            tags.update(re.fullmatch(pattern, s)[1] for s in flags)
    for flag in (n.value for n in nodes if isinstance(n, ast.Constant)):
        if flag == "-gencode=arch=compute_":
            # AlphaMoE interpolates pairs from sets and supported_archs.add().
            pairs = [literal(n) for n in nodes if isinstance(n, ast.Set)]
            for n in (n for n in nodes if isinstance(n, ast.Call)):
                if ast.unparse(n.func) == "supported_archs.add":
                    pairs.append(map(literal, n.args))
            tags.update(f"{m}{s}" for row in pairs for m, s in row)
        elif str(flag).startswith("-gencode"):
            tags.add(re.fullmatch(pattern, flag)[1])
    if tags:
        families = {"100f": {100, 103, 107}, "120f": {120, 121}}
        exact = {int(t.rstrip("af")) for t in tags}
        return exact.union(*(families[t] for t in tags & families.keys())), None
    # These portable specs inherit global -gencode flags (cpp_ext.py:384-405).
    portable = "hash_topk gemm dsv3_router_gemm dsv3_fused_routing fused_qk_norm_rope"
    if _factory(fn.name) in portable.split() and "gen_jit_spec" in helpers:
        extra = kw.get("extra_cuda_cflags")
        if isinstance(extra, ast.IfExp) and literal(extra.orelse) is None:
            extra = extra.body
        if not extra or all(isinstance(x, str) for x in literal(extra)):
            options = {k.arg: literal(k.value) for k in defaults.keywords}
            majors = options.get("supported_major_versions") or providers
            return majors, options.get("map_sm107_to_100f", False)
    raise ValueError


def audit_jit_major_version_closure(root=ROOT):
    jit = root / "flashinfer/jit"
    build = _read(jit / "cpp_ext.py")["build_cuda_cflags"]
    defaults = _index(build)["global_flags"]
    majors = {_cc(t) // 10 for t in provider_catalog(root)}
    core = _read(jit / "core.py")
    flags = {k: v for k, v in core.items() if k.endswith("_nvcc_flags")}
    generators = {}
    for path in jit.rglob("*.py"):
        if "def gen_" not in (text := _text(path)):
            continue
        level = len(path.relative_to(jit).parts)
        module = _index(ast.parse(text), flags, "core", level)
        for name, fn in module.items():
            if name.startswith("gen_") and isinstance(fn, ast.FunctionDef):
                key = name[4:].replace("_module", "")
                generators[key] = fn, module, f"{path.relative_to(root)}:{fn.lineno}"
    gaps = []
    for route in [*_api_routes(root), *_moe_routes(root)]:
        if isinstance(route, Finding):
            continue
        name, cc, key, src = route
        if not key:
            gaps.append(Finding("dispatch", name, str(cc), "no target", src))
            continue
        rubin = key.endswith("_rubin")
        key = key.removesuffix("_cake").removesuffix("_rubin").split("_sm_")[0]
        key = key.replace("fused_moe_sm107", "fused_moe_sm100")
        if key not in generators:
            gaps.append(Finding("jit", key, str(cc), f"no generator for {name}", src))
            continue
        fn, module, src = generators[key]
        try:
            targets, mapped = _jit_coverage(fn, module, defaults, majors, cc, rubin)
            if not targets or not all(isinstance(m, int) for m in targets):
                raise ValueError
        except CONTRACT_ERRORS:
            gaps.append(Finding("jit", key, str(cc), "unrecognized JIT coverage", src))
            continue
        remap = cc == 107 and targets in ({10}, {10, 11}) and mapped is False
        if remap or (cc if mapped is None else cc // 10) not in targets:
            msg = f"{name} incompatible with {targets}, SM107 remap={mapped}"
            gaps.append(Finding("jit", key, str(cc), msg, src))
    return gaps


def audit_artifact_and_cpp_manifests(root=ROOT):
    base = root / "flashinfer"
    artifacts = _read(base / "artifacts.py")
    paths, pins = (_index(artifacts[k]) for k in ("ArtifactPath", "CheckSumHash"))
    archs = set(literal(paths.pop("DSL_FMHA_ARCHS")))
    dsl = pins["DSL_FMHA_CHECKSUMS"]
    checks = literal(dsl)
    findings = []

    def compare(name, actual, expected):
        if actual != expected:
            msg = f"{sorted(actual)} != {sorted(expected)}"
            findings.append(Finding("manifest", name, "parity", msg, src))

    src = f"flashinfer/artifacts.py:{dsl.lineno}"
    compare("CPU", set(checks), {"x86_64", "aarch64"})
    providers = {a.replace("_", "") for a in archs}
    compare("providers", providers - provider_catalog(root), set())
    for cpu, hashes in checks.items():
        compare(cpu, set(hashes), archs)
    scalars = pins.keys() - {"map_checksums", "DSL_FMHA_CHECKSUMS"}
    checks["scalar"] = {k: getattr(pins[k], "value", None) for k in scalars}
    digest = re.compile("[a-fA-F0-9]{64}")
    for row in checks.values():
        for key, value in row.items():
            if not isinstance(value, str) or not digest.fullmatch(value):
                src = f"flashinfer/artifacts.py:{pins.get(key, dsl).lineno}"
                compare("sha256", {key}, set())
    mapping = pins["map_checksums"]
    entries = {ast.unparse(k): ast.unparse(v) for k, v in _items(mapping) if k}
    url = "safe_urljoin(ArtifactPath.{}, 'checksums.txt')"
    mapped = {n for n in scalars if entries.get(url.format(n)) == n}
    expected = """{safe_urljoin(ArtifactPath.DSL_FMHA, f'{cpu_arch}/{sm_arch}/checksums.txt'): sha
        for cpu_arch, sm_checksums in DSL_FMHA_CHECKSUMS.items()
        for sm_arch, sha in sm_checksums.items()}"""
    dsl_map = ast.dump(ast.parse(expected, mode="eval").body)
    if any(k is None and ast.dump(v) == dsl_map for k, v in _items(mapping)):
        mapped.add("DSL_FMHA")
    missing = paths.keys() - mapped | (paths.keys() - pins.keys() - {"DSL_FMHA"})
    for path in (base / "jit").rglob("*.py"):
        if "ArtifactPath." in (text := _text(path)):
            for fn in ast.parse(text).body:
                body = ast.unparse(fn)
                for key in re.findall(r"ArtifactPath\.(\w+)", body):
                    if f"CheckSumHash.{key}" not in body:
                        missing.add(key)
    for name in missing:
        line = paths.get(name, artifacts["ArtifactPath"]).lineno
        src = f"flashinfer/artifacts.py:{line}"
        findings.append(Finding("artifact", name, "pin", "missing pin or map", src))

    def predicate(path, name, pattern, frame, rubin=True):
        text = _text(root / path)
        pos = text.index("bool " + name + "(")
        body = text[text.index("{", pos) + 1 : text.index("\n}", pos)]
        if not rubin:
            body = re.sub(r"#ifdef TLLM_RUBIN_FEATURES.*?#endif", "", body, flags=re.S)
        body = re.sub(r"//.*|#ifdef TLLM_RUBIN_FEATURES|#endif|\s+", "", body)
        rows = [(k, sorted(expr.split("||"))) for k, expr in re.findall(pattern, body)]
        # Keep the position of the branch chain relative to the fallback.
        if (rest := re.sub(f"(?:{pattern})+", "@", body)) != frame:
            rows.append(("unrecognized", [rest]))
        return sorted(rows), f"{path}:{text.count(chr(10), 0, pos) + 1}"

    case = r"casetg::CudaArch::(\w+):return([^;]+);"
    frame = "switch(cubinArch){@default:returnfalse;}"
    runner = "csrc/trtllm_batched_gemm_runner.cu"
    bmm, src = predicate(runner, "isArchCompatible", case, frame)
    meta = _read(base / "jit/trtllm_gen_metainfo.py")
    cases = dict(Sm100a=[100], Sm100f=[100, 103], Sm103a=[103], Sm107a=[107])
    bw, _ = predicate(runner, "isArchCompatible", case, frame, rubin=False)
    for variant, rows, sms in [("BLACKWELL", bw, {100, 103}), ("RUBIN", bmm, {107})]:
        tests = {f"smVersion=={cc}" for cc in sms}
        selected = {k for k, expr in rows if tests.intersection(expr)}
        key = variant + "_CUBIN_ARCHS"
        compare(key, selected, set(literal(meta[key])))
    expected = [(k, [f"smVersion=={cc}" for cc in v]) for k, v in cases.items()]
    compare("cubinArch", bmm, sorted(expected))
    routed = _read(base / "fused_moe/api.py")["_TRTLLM_ROUTED_ARCHS"]
    compare("smVersion", set().union(*cases.values()), set(literal(routed)))
    header = "include/flashinfer/trtllm/fmha/fmhaKernels.cuh"
    branch = r"(?:else)?if\(gpuSM==kSM_(\d+)\){return([^;]+);}"
    fmha, src = predicate(header, "isSMCompatible", branch, "@returngpuSM==kernelSM;")
    gate = []
    for tag in provider_catalog(root):
        if "trtllm_gen_fmha" in _static_specs(root, tag):
            cc = str(_cc(tag))
            gate.append((cc, sorted(["kernelSM==kSM_100f", f"kernelSM==kSM_{cc}"])))
    compare("gpuSM", fmha, sorted(gate))
    return findings


def evaluate_ratchet(findings, known_gaps=KNOWN_GAPS):
    observed = {f.key: f for f in findings}
    new = [observed[k] for k in sorted(observed.keys() - known_gaps.keys())]
    return new, sorted(known_gaps.keys() - observed.keys())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check drift (default)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    gaps = audit_backend_requirement_decorators() + audit_jit_major_version_closure()
    gaps += audit_aot_provider_registration(None, provider_catalog())
    gaps += audit_artifact_and_cpp_manifests()
    findings = sorted({f.key: f for f in gaps}.values())
    unexpected, stale = evaluate_ratchet(findings)
    if args.json:
        report = dict(findings=findings, unexpected=unexpected, stale=stale)
        print(json.dumps(report, default=asdict))
    else:
        for f in unexpected:
            print(f"{f.source} {f.pillar} {f.subject} {f.arch}: {f.detail}")
        for key in stale:
            print(f"remove resolved entry from KNOWN_GAPS: {key}")
    return int(bool(unexpected or stale))


if __name__ == "__main__":
    sys.exit(main())
