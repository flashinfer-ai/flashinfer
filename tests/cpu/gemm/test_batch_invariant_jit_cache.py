# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The batch-invariant GEMM modules' JIT disk-cache keys and build path, without a device.

The key closure of every GEMM module is its kernel sources and nothing of the mode's other surfaces (an edit to the
sampling, GDN, KDA, quantization or attention classes, or to the GEMM dispatcher, must keep every compiled GEMM object
valid).
"""

import ast
import importlib.util

import pytest

import flashinfer.batch_invariant.jit as J

pytestmark = pytest.mark.cpu_only

#: Every GEMM cache module with the kernel sources its objects are built from (the compile roots, the bodies they import,
#: the specification and generator): all of them must be in the module's key.
GEMM_MODULES = {
    "batch_invariant_gemm": {
        "gemm/batch_invariant/blocks/compile.py",
        "gemm/batch_invariant/blocks/kernel.py",
        "gemm/batch_invariant/blocks/mainloop.py",
        "gemm/batch_invariant/blocks/producer.py",
        "gemm/batch_invariant/blocks/epilogue.py",
        "gemm/batch_invariant/blocks/operands.py",
        "gemm/batch_invariant/blocks/scheduler.py",
        "gemm/batch_invariant/fixup.py",
    },
    "batch_invariant_gemm_blockscaled": {
        "gemm/batch_invariant/blocks/compile_blockscaled.py",
        "gemm/batch_invariant/blocks/blockscaled.py",
        "gemm/batch_invariant/blocks/epilogue.py",
        "gemm/batch_invariant/blocks/operands.py",
        "gemm/batch_invariant/blocks/scheduler.py",
    },
    "batch_invariant_gemm_blockscaled_mixed": {
        "gemm/batch_invariant/blocks/compile_blockscaled_mixed.py",
        "gemm/batch_invariant/blocks/blockscaled_mx_mixed.py",
        "gemm/batch_invariant/blocks/compile_blockscaled.py",
        "gemm/batch_invariant/blocks/blockscaled.py",
        "gemm/batch_invariant/blocks/epilogue.py",
        "gemm/batch_invariant/blocks/operands.py",
        "gemm/batch_invariant/blocks/scheduler.py",
    },
    "batch_invariant_gemm_fp8_blockscale": {
        "gemm/batch_invariant/blocks/compile_fp8bs.py",
        "gemm/batch_invariant/blocks/blockscale_fp8.py",
        "gemm/batch_invariant/blocks/mainloop.py",
        "gemm/batch_invariant/blocks/epilogue.py",
        "gemm/batch_invariant/blocks/operands.py",
        "gemm/batch_invariant/blocks/scheduler.py",
    },
}

#: What every GEMM kernel composes besides its own blocks: the generator and specification, the engine's canonical plan
#: and floating-point interface, the vendored tile scheduler, and the key's own module (with the ``__init__`` files on the way).
SHARED_KERNEL_SOURCES = {
    "gemm/batch_invariant/generator.py",
    "gemm/batch_invariant/spec.py",
    "batch_invariant/canon.py",
    "batch_invariant/fp_interface/cute.py",
    "batch_invariant/fp_interface/term.py",
    "batch_invariant/jit.py",
    "cute_dsl/attention/fmha/helpers/static_persistent_tile_scheduler.py",
}

#: Where a GEMM key file may live; anything else in a key is a surface a GEMM kernel never enters.
KEY_PREFIXES = (
    "gemm/batch_invariant/",
    "batch_invariant/__init__.py",
    "batch_invariant/jit.py",
    "batch_invariant/canon.py",
    "batch_invariant/fp_interface/",
    "cute_dsl/attention/fmha/helpers/static_persistent_tile_scheduler.py",
)

#: Host-side code of the GEMM family: it selects or wraps kernels and never enters one.
GEMM_HOST_SOURCES = (
    "gemm/batch_invariant/api.py",
    "gemm/batch_invariant/schedule.py",
    "gemm/batch_invariant/heuristic.py",
    "gemm/batch_invariant/tuning.py",
)


@pytest.mark.parametrize("module", sorted(GEMM_MODULES))
def test_key_closure_is_the_kernel_sources(module):
    srcs = J.relative_sources(module)
    print(f"{module}: {len(srcs)} key files")
    for s in srcs:
        print(f"  {s}")
    assert GEMM_MODULES[module] | SHARED_KERNEL_SOURCES <= set(srcs)
    outside = [s for s in srcs if not s.startswith(KEY_PREFIXES)]
    assert not outside, (
        outside
    )  # no sampling / GDN / KDA / quantization / attention / MoE file
    host = [s for s in srcs if s in GEMM_HOST_SOURCES]
    assert not host, host


def test_package_inits_enter_the_key_unfollowed():
    """``from ....batch_invariant import jit`` names ``jit.py``; the package's ``__init__`` (which imports the mode's
    other surfaces) is in the key as a file on the way, and nothing it imports is."""
    srcs = set(J.relative_sources("batch_invariant_gemm"))
    assert {"batch_invariant/__init__.py", "batch_invariant/jit.py"} <= srcs
    assert "batch_invariant/support.py" not in srcs  # imported by the __init__ only


def test_import_resolution_names_the_file(tmp_path, monkeypatch):
    """The walk's rule on a small package: a submodule import names the submodule, a symbol import names the module
    defining it (a package's ``__init__`` only for its own symbols), and nothing else."""
    pkg = tmp_path / "mode"
    files = {
        "__init__.py": "from .surface import api\n",
        "surface.py": "api = 1\n",
        "defined.py": "SYMBOL = 1\n",
        "sub/__init__.py": "from .impl import THING\nfrom .. import surface\n",
        "sub/impl.py": "THING = 1\n",
        "sub/leaf.py": "LEAF = 1\n",
        "kernel.py": (
            "from . import defined\n"
            "from .sub import leaf\n"
            "from .sub import THING\n"
            "def body():\n"
            "    from .defined import SYMBOL\n"
        ),
    }
    for rel, text in files.items():
        path = pkg / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monkeypatch.setattr(J, "MODE_DIRS", (pkg.resolve(),))
    got = {
        str(p.relative_to(pkg.resolve()))
        for p in J._relative_imports(pkg / "kernel.py")
    }
    assert got == {"defined.py", "sub/leaf.py", "sub/__init__.py"}
    # the package __init__ was named for THING, so its own imports are followed from it; the mode's top-level __init__
    # is only on the way and its surface import stays out
    got = {
        str(p.relative_to(pkg.resolve()))
        for p in J._relative_imports(pkg / "sub" / "__init__.py")
    }
    assert got == {"sub/impl.py", "surface.py"}


def test_build_and_load_compiles_the_exported_object_without_the_engine(monkeypatch):
    """A compile closure forwarding the DSL's keyword options gets the engine-less compile for the exported object; one
    without them keeps the engine (today's path)."""
    got = {}

    def fake_build_and_load(module, kernel, compile_fn, extra_key_files=(), **kw):
        got.update(kw, module=module, kernel=kernel, files=tuple(extra_key_files))
        return "loaded"

    monkeypatch.setattr(J, "build_and_load_cute_dsl_kernel", fake_build_and_load)
    seen = []

    def compile_fn(**compile_options):
        seen.append(compile_options)
        return "compiled"

    assert J.build_and_load("batch_invariant_gemm", "k", compile_fn) == "loaded"
    assert got["files"] == tuple(
        str(p) for p in J.module_sources("batch_invariant_gemm")
    )
    assert got["source_sha256"] == J.module_source_sha256("batch_invariant_gemm")
    assert got["export_compile_fn"]() == "compiled" and seen == [
        {"no_jit_engine": True}
    ]
    assert J.build_and_load("batch_invariant_gemm", "k", lambda: "compiled") == "loaded"
    assert got["export_compile_fn"] is None


def test_key_hash_is_computed_once_per_process(monkeypatch):
    """The key files are read and hashed once per module and process, not once per kernel; a different file list is a
    different hash."""
    calls = []
    real = J._hash_source_files

    def counting(paths):
        calls.append(paths)
        return real(paths)

    monkeypatch.setattr(J, "_hash_source_files", counting)
    J.module_source_sha256.cache_clear()
    try:
        hashes = {J.module_source_sha256("batch_invariant_gemm") for _ in range(8)}
        assert len(hashes) == 1 and len(calls) == 1
        assert J.module_source_sha256("batch_invariant_gemm_blockscaled") not in hashes
        assert len(calls) == 2
    finally:
        J.module_source_sha256.cache_clear()


#: The other kernel modules the walk keys (their keys shrink with the same resolution rule): the compile roots and bodies
#: that must stay in the key, and the surfaces of the mode that must not be in it.
OTHER_MODULES = {
    "batch_invariant_attention": (
        {
            "attention/batch_invariant/blocks/compile.py",
            "attention/batch_invariant/blocks/kernel.py",
            "attention/batch_invariant/blocks/producer.py",
            "attention/batch_invariant/blocks/mma.py",
            "attention/batch_invariant/blocks/softmax.py",
            "attention/batch_invariant/blocks/correction.py",
            "attention/batch_invariant/swaps/compile.py",
            "attention/batch_invariant/swaps/kernel.py",
            "attention/batch_invariant/fixup.py",
            "attention/batch_invariant/plan.py",
            "attention/batch_invariant/spec.py",
            "batch_invariant/canon.py",
            "batch_invariant/fp_interface/cute.py",
            "batch_invariant/jit.py",
        },
        (
            "batch_invariant/sampling/",
            "batch_invariant/gdn/",
            "batch_invariant/kda/",
            "batch_invariant/quantization/",
            "fused_moe/",
        ),
    ),
    "batch_invariant_moe": (
        {
            "fused_moe/batch_invariant/blocks/compile.py",
            "fused_moe/batch_invariant/blocks/kernel.py",
            "fused_moe/batch_invariant/blocks/epilogue.py",
            "fused_moe/batch_invariant/blocks/operands.py",
            "fused_moe/batch_invariant/blocks/scheduler.py",
            "fused_moe/batch_invariant/blocks/swap.py",
            "fused_moe/batch_invariant/blocks/epilogue_mx.py",
            "fused_moe/batch_invariant/blocks/epilogue_fp8bs.py",
            "fused_moe/batch_invariant/blocks/fp8bs_small.py",
            "fused_moe/batch_invariant/route.py",
            "fused_moe/batch_invariant/route_plan.py",
            "fused_moe/batch_invariant/permute.py",
            "fused_moe/batch_invariant/permute_nvfp4.py",
            "fused_moe/batch_invariant/mx_permute.py",
            "fused_moe/batch_invariant/combine.py",
            "fused_moe/batch_invariant/spec.py",
            "fused_moe/batch_invariant/spec_fp8.py",
            "fused_moe/batch_invariant/spec_nvfp4.py",
            "fused_moe/batch_invariant/spec_mxfp8.py",
            "fused_moe/batch_invariant/spec_mxfp4w8a.py",
            "fused_moe/batch_invariant/spec_fp8bs.py",
            "gemm/batch_invariant/blocks/blockscaled.py",
            "gemm/batch_invariant/blocks/blockscaled_mx_mixed.py",
            "gemm/batch_invariant/blocks/blockscale_fp8.py",
            "gemm/batch_invariant/blocks/mainloop.py",
            "gemm/batch_invariant/blocks/operands.py",
            "batch_invariant/canon.py",
            "batch_invariant/fp_interface/cute.py",
            "batch_invariant/jit.py",
        },
        (
            "batch_invariant/gdn/",
            "batch_invariant/kda/",
            "attention/",
            # the block-scale fp8 classes' host modules choose and launch the objects: outside the key
            "fused_moe/batch_invariant/api_fp8bs.py",
            "fused_moe/batch_invariant/schedule_fp8bs.py",
            "fused_moe/batch_invariant/runner_fp8bs.py",
            "fused_moe/batch_invariant/reference_fp8bs.py",
        ),
    ),
    # the GDN class's step, span and stash kernels: their own sources and the mode's fp primitives
    "batch_invariant_gdn": (
        {
            "batch_invariant/gdn/step.py",
            "batch_invariant/gdn/ptx.py",
            "batch_invariant/gdn/cute_ext.py",
            "batch_invariant/fp_interface/cute.py",
            "batch_invariant/fp_interface/term.py",
            "batch_invariant/jit.py",
            "gdn_kernels/device_target.py",
        },
        (
            "batch_invariant/gdn/pool.py",
            "batch_invariant/gdn/spec.py",
            "batch_invariant/gdn/classes.py",
            "batch_invariant/gdn/train.py",
            "batch_invariant/gdn/api.py",
            "batch_invariant/kda/",
            "batch_invariant/sampling/",
            "batch_invariant/quantization/",
            "attention/",
            "gemm/",
            "fused_moe/",
        ),
    ),
    # The row-mapped quantizer now uses the provider's engine and fp primitives.
    "batch_invariant_moe_nvfp4_quant": (
        {
            "fused_moe/batch_invariant/blocks/quant_nvfp4.py",
            "fused_moe/batch_invariant/pdl.py",
            "batch_invariant/jit.py",
        },
        (
            "batch_invariant/canon.py",
            "batch_invariant/fp_interface/",
            "batch_invariant/gdn/",
            "batch_invariant/kda/",
            "batch_invariant/sampling/",
            "attention/",
            "gemm/",
            "fused_moe/batch_invariant/blocks/kernel.py",
            "fused_moe/batch_invariant/blocks/swap.py",
        ),
    ),
    # the KDA verify's settle kernel: its own source and the step kernel's layout it imports, none of the class's host code
    "batch_invariant_kda_verify": (
        {
            "batch_invariant/kda/settle_kernel.py",
            "batch_invariant/kda/step_kernel.py",
            "batch_invariant/kda/cute_ext.py",
            "batch_invariant/kda/ptx.py",
            "batch_invariant/fp_interface/cute.py",
            "batch_invariant/jit.py",
        },
        (
            "batch_invariant/kda/api.py",
            "batch_invariant/kda/pool.py",
            "batch_invariant/kda/classes.py",
            "batch_invariant/kda/spec.py",
            "batch_invariant/gdn/",
            "batch_invariant/sampling/",
            "batch_invariant/quantization/",
            "kda_kernels/",
            "attention/",
            "gemm/",
            "fused_moe/",
        ),
    ),
}


@pytest.mark.parametrize("module", sorted(OTHER_MODULES))
def test_other_kernel_modules_keep_their_sources_and_drop_the_surfaces(module):
    """The attention and MoE keys shrink under the same rule: their kernel sources stay, the mode's other surfaces go."""
    required, forbidden = OTHER_MODULES[module]
    srcs = set(J.relative_sources(module))
    missing = required - srcs
    assert not missing, missing
    outside = sorted(s for s in srcs if s.startswith(forbidden))
    assert not outside, outside
    host = [s for s in srcs if s in GEMM_HOST_SOURCES]
    assert not host, host


def test_kda_settle_kernel_key_is_exactly_its_sources():
    """Nothing but the settle kernel, the step kernel's layout it imports, their instruction sets and the packages on
    the way keys the settle kernel's objects."""
    assert set(J.relative_sources("batch_invariant_kda_verify")) == {
        "batch_invariant/__init__.py",
        "batch_invariant/fp_interface/__init__.py",
        "batch_invariant/fp_interface/cute.py",
        "batch_invariant/fp_interface/term.py",
        "batch_invariant/jit.py",
        "batch_invariant/kda/__init__.py",
        "batch_invariant/kda/cute_ext.py",
        "batch_invariant/kda/ptx.py",
        "batch_invariant/kda/settle_kernel.py",
        "batch_invariant/kda/step_kernel.py",
    }


def test_kda_settle_kernel_is_built_for_the_pool_devices_arch(monkeypatch):
    """The settle kernel's name carries no architecture: the cache directory's does. So the build runs with the pool's
    device current (the directory is keyed on the current device) and compiles for that device's architecture, once
    per architecture."""
    pytest.importorskip("cutlass")
    import contextlib
    import types

    from flashinfer.batch_invariant.kda import settle_kernel as sk

    archs = {"cuda:0": "sm_100a", "cuda:1": "sm_103a", "cuda:2": "sm_100a"}
    current, built, seen = [], [], []

    @contextlib.contextmanager
    def device(dev):
        current.append(dev)
        try:
            yield
        finally:
            current.pop()

    def fake_build_and_load(module, name, compile_fn):
        built.append((module, name, current[-1]))
        compile_fn()
        return object()

    monkeypatch.setattr(sk, "_KERNELS", {})
    monkeypatch.setattr(
        sk, "gdn_device_target", lambda dev: types.SimpleNamespace(arch=archs[dev])
    )
    monkeypatch.setattr(sk.torch.cuda, "device", device)
    monkeypatch.setattr(J, "build_and_load", fake_build_and_load)
    monkeypatch.setattr(sk, "_fake", lambda *a: None)
    monkeypatch.setattr(sk.cute.runtime, "make_fake_stream", lambda **kw: None)
    monkeypatch.setattr(
        sk.cute, "compile", lambda *a, options, **kw: seen.append(options)
    )
    fns = [sk.kernel(dev) for dev in ("cuda:0", "cuda:1", "cuda:2", "cuda:1")]
    assert fns[2] is fns[0] and fns[3] is fns[1] and fns[1] is not fns[0]
    assert built == [
        ("batch_invariant_kda_verify", "settle", "cuda:0"),
        ("batch_invariant_kda_verify", "settle", "cuda:1"),
    ]
    assert len(seen) == 2
    assert "--gpu-arch sm_100a" in seen[0] and "--gpu-arch sm_103a" in seen[1]
    assert not current


def test_missing_provider_source_raises(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("cudnn", tmp_path / "__init__.py")
    monkeypatch.setattr(importlib.util, "find_spec", lambda pkg: spec)
    with pytest.raises(FileNotFoundError, match="cudnn/frost/pdl.py"):
        J._resolve_external_source("cudnn", "frost/pdl.py")


def test_moe_nvfp4_quant_key_covers_provider_imports():
    """Check provider imports, including local imports inside kernel helpers.

    Package initializers enter the key without following their re-exports.
    """
    pytest.importorskip("cudnn")
    root = J._resolve_external_source("cudnn", "__init__.py").parent
    sources = set(J.module_sources("batch_invariant_moe_nvfp4_quant"))
    for path in sources:
        if path.name == "__init__.py":
            continue
        package = "cudnn"
        if path.is_relative_to(root):
            package = ".".join(("cudnn", *path.parent.relative_to(root).parts))
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                if node.level and not path.is_relative_to(root):
                    continue
                name = importlib.util.resolve_name(
                    "." * node.level + (node.module or ""), package
                )
                names = [name, *(f"{name}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                if name.startswith("cudnn."):
                    dep = root.joinpath(*name.split(".")[1:]).with_suffix(".py")
                    if dep.is_file():
                        assert dep in sources, (path, dep)


def test_moe_nvfp4_quant_key_includes_cudnn_provider_sources_and_invalidates_on_edit(
    tmp_path, monkeypatch
):
    """``batch_invariant_moe_nvfp4_quant`` compiles subclasses of cuDNN's ``NvFP4QuantKernel``: its cache key includes
    the resolved ``cudnn.quantize.batch_invariant`` kernel, schedule, spec and conversion sources, and editing a provider
    source file changes ``module_source_sha256``."""
    pytest.importorskip("cudnn")
    srcs = set(J.relative_sources("batch_invariant_moe_nvfp4_quant"))
    required_ext = {
        "cudnn/quantize/batch_invariant/nvfp4_kernel.py",
        "cudnn/quantize/batch_invariant/nvfp4_schedule.py",
        "cudnn/quantize/batch_invariant/nvfp4_spec.py",
        "cudnn/quantize/batch_invariant/blocks.py",
        "cudnn/quantize/batch_invariant/cvt_fp8.py",
    }
    assert required_ext <= srcs

    fake_cudnn = tmp_path / "cudnn"
    for _, rel in J.MODULE_EXTERNAL_SOURCES["batch_invariant_moe_nvfp4_quant"]:
        orig = J._resolve_external_source("cudnn", rel)
        assert orig is not None, rel
        dst = fake_cudnn / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(orig.read_bytes())

    monkeypatch.setattr(
        J,
        "_resolve_external_source",
        lambda pkg, rel: (fake_cudnn / rel).resolve() if pkg == "cudnn" else None,
    )
    J.module_sources.cache_clear()
    J.module_source_sha256.cache_clear()
    try:

        def version(dist):
            assert dist == "nvidia-cudnn-frontend"
            return provider_version

        monkeypatch.setattr(J.importlib.metadata, "version", version)
        provider_version = "1.36.0"
        gemm = J.module_source_sha256("batch_invariant_gemm")
        h_original = J.module_source_sha256("batch_invariant_moe_nvfp4_quant")
        provider_version = "1.36.1"
        J.module_source_sha256.cache_clear()
        assert gemm == J.module_source_sha256("batch_invariant_gemm")
        h_before = J.module_source_sha256("batch_invariant_moe_nvfp4_quant")
        assert h_original != h_before
        target = fake_cudnn / "quantize/batch_invariant/nvfp4_kernel.py"
        target.write_text(target.read_text() + "\n# provider edit\n")
        J.module_sources.cache_clear()
        J.module_source_sha256.cache_clear()
        h_after = J.module_source_sha256("batch_invariant_moe_nvfp4_quant")
        assert h_after != h_before
    finally:
        J.module_sources.cache_clear()
        J.module_source_sha256.cache_clear()
