import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import flashinfer
from flashinfer.jit import core, cpp_ext, embed_cubin_coff
from flashinfer.jit.attention import modules as attention_modules
from flashinfer.utils import (
    PosEncodingMode,
    determine_attention_backend,
    is_fa3_prefill_head_dim_supported,
)
from tests.jit.test_helpers import jit_utils


@pytest.mark.cpu_only
def test_nvcc_parallelism_flags_use_flashinfer_nvcc_threads(monkeypatch):
    monkeypatch.setenv("FLASHINFER_NVCC_THREADS", "4")

    assert cpp_ext.get_nvcc_parallelism_flags() == ["--threads=4"]


@pytest.mark.cpu_only
def test_nvcc_parallelism_flags_ignore_sccache_launcher(monkeypatch):
    monkeypatch.setenv("FLASHINFER_NVCC_THREADS", "4")
    monkeypatch.setenv("FLASHINFER_NVCC_LAUNCHER", "sccache")

    assert cpp_ext.get_nvcc_parallelism_flags() == ["--threads=4"]


@pytest.mark.cpu_only
def test_jit_uses_size_optimized_fatbin_compression(monkeypatch):
    monkeypatch.setattr(core, "check_cuda_arch", lambda: None)
    monkeypatch.setattr(core, "get_nvcc_parallelism_flags", lambda: ["--threads=1"])

    spec = core.gen_jit_spec(name="test_module", sources=[])

    assert "-Xfatbin=-compress-all" in spec.extra_cuda_cflags
    assert "--compress-mode=size" in spec.extra_cuda_cflags


@pytest.mark.cpu_only
def test_generate_ninja_uses_sccache_compatible_nvcc_depfile_flag(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: "/usr/local/cuda")
    monkeypatch.setattr(cpp_ext.jit_env, "FLASHINFER_JIT_DIR", tmp_path / "jit")
    monkeypatch.setenv("FLASHINFER_CUDA_ARCH_LIST", "7.5")

    ninja = cpp_ext.generate_ninja_build_for_op(
        name="test_module",
        sources=[tmp_path / "generated" / "kernel.cu"],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_dirs=None,
    )

    assert "--generate-dependencies-with-compile -MF $out.d" in ninja
    assert "--dependency-output" not in ninja


@pytest.mark.cpu_only
def test_generate_ninja_propagates_cuda_arch_flags_to_nvcc_link(monkeypatch, tmp_path):
    monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: "/usr/local/cuda")
    monkeypatch.setattr(cpp_ext.jit_env, "FLASHINFER_JIT_DIR", tmp_path / "jit")
    monkeypatch.setenv("FLASHINFER_CUDA_ARCH_LIST", "8.0")

    ninja = cpp_ext.generate_ninja_build_for_op(
        name="test_module",
        sources=[tmp_path / "generated" / "kernel.cu"],
        extra_cflags=None,
        extra_cuda_cflags=[
            "-gencode=arch=compute_103a,code=sm_103a",
            "-DNDEBUG",
        ],
        extra_ldflags=None,
        extra_include_dirs=None,
        needs_device_linking=True,
    )

    assert "cuda_arch_flags = -gencode=arch=compute_103a,code=sm_103a" in ninja
    assert "command = $nvcc -shared $cuda_arch_flags $in $ldflags -o $out" in ninja
    assert "cuda_arch_flags = -DNDEBUG" not in ninja


@pytest.mark.cpu_only
def test_generate_ninja_forwards_libpath_to_host_linker_on_windows(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(cpp_ext, "is_windows", True)
    monkeypatch.setattr(cpp_ext.platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: "/usr/local/cuda")
    monkeypatch.setattr(cpp_ext.jit_env, "FLASHINFER_JIT_DIR", tmp_path / "jit")
    monkeypatch.setenv("FLASHINFER_CUDA_ARCH_LIST", "8.0")
    monkeypatch.delenv("FLASHINFER_EXTRA_LDFLAGS", raising=False)

    def generate(needs_device_linking):
        return cpp_ext.generate_ninja_build_for_op(
            name="test_module",
            sources=[tmp_path / "generated" / "kernel.cu"],
            extra_cflags=None,
            extra_cuda_cflags=None,
            extra_ldflags=None,
            extra_include_dirs=None,
            needs_device_linking=needs_device_linking,
        )

    ninja = generate(True)
    assert "command = $nvcc -shared $cuda_arch_flags $in $ldflags -o $out" in ninja
    global_ldflags = ninja.split("\nldflags = ", 1)[1].split("\n\n", 1)[0]
    assert global_ldflags.count('"/LIBPATH:') == 4
    assert "-Xlinker" not in global_ldflags
    nvcc_link_edge = ninja.split(": nvcc_link ", 1)[1].split("\ndefault ", 1)[0]
    override = nvcc_link_edge.split("\n  ldflags = ", 1)[1]
    assert '-Xlinker "/LIBPATH:$cuda_home\\lib\\arm64"' in override
    assert override.count("-Xlinker ") == 4
    assert "-Xlinker c10.lib" not in override
    assert " c10.lib " in override

    ninja = generate(False)
    assert "\n  ldflags = " not in ninja


@pytest.mark.cpu_only
def test_generate_ninja_takes_windows_library_dirs_from_packages(monkeypatch, tmp_path):
    monkeypatch.setattr(cpp_ext, "is_windows", True)
    monkeypatch.setattr(cpp_ext.platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: "/usr/local/cuda")
    monkeypatch.setattr(cpp_ext.jit_env, "FLASHINFER_JIT_DIR", tmp_path / "jit")
    monkeypatch.setenv("FLASHINFER_CUDA_ARCH_LIST", "8.0")
    fake_venv = tmp_path / "venv"
    monkeypatch.setattr(
        cpp_ext.sys, "executable", str(fake_venv / "Scripts" / "python.exe")
    )

    ninja = cpp_ext.generate_ninja_build_for_op(
        name="test_module",
        sources=[tmp_path / "generated" / "kernel.cu"],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_dirs=None,
    )

    torch_lib = Path(torch.__file__).parent / "lib"
    tvm_ffi_lib = Path(cpp_ext.tvm_ffi.__file__).parent / "lib"
    assert f'"/LIBPATH:{torch_lib}"' in ninja
    assert f'"/LIBPATH:{tvm_ffi_lib}"' in ninja
    assert str(fake_venv) not in ninja


@pytest.mark.cpu_only
def test_debug_jit_uses_sccache_compatible_nvcc_device_debug_flag(monkeypatch):
    monkeypatch.setenv("FLASHINFER_JIT_DEBUG", "1")
    monkeypatch.setattr(core, "check_cuda_arch", lambda: None)
    monkeypatch.setattr(core, "get_nvcc_parallelism_flags", lambda: ["--threads=1"])

    spec = core.gen_jit_spec(
        name="test_module",
        sources=[],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_paths=None,
    )

    assert "--device-debug" in spec.extra_cuda_cflags
    assert "-G" not in spec.extra_cuda_cflags


@pytest.mark.cpu_only
def test_release_jit_propagates_ndebug_to_host_cflags(monkeypatch):
    monkeypatch.delenv("FLASHINFER_JIT_DEBUG", raising=False)
    monkeypatch.delenv("FLASHINFER_JIT_VERBOSE", raising=False)
    monkeypatch.setattr(core, "check_cuda_arch", lambda: None)
    monkeypatch.setattr(core, "get_nvcc_parallelism_flags", lambda: ["--threads=1"])

    spec = core.gen_jit_spec(
        name="test_module",
        sources=[],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_paths=None,
    )

    assert "-DNDEBUG" in spec.extra_cflags
    assert "-DNDEBUG" in spec.extra_cuda_cflags


@pytest.mark.cpu_only
def test_debug_jit_does_not_propagate_ndebug(monkeypatch):
    monkeypatch.setenv("FLASHINFER_JIT_DEBUG", "1")
    monkeypatch.setattr(core, "check_cuda_arch", lambda: None)
    monkeypatch.setattr(core, "get_nvcc_parallelism_flags", lambda: ["--threads=1"])

    spec = core.gen_jit_spec(
        name="test_module",
        sources=[],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_paths=None,
    )

    assert "-DNDEBUG" not in spec.extra_cflags
    assert "-DNDEBUG" not in spec.extra_cuda_cflags


@pytest.mark.cpu_only
def test_run_ninja_uses_max_jobs(monkeypatch, tmp_path):
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setenv("MAX_JOBS", "8")
    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    assert commands == [
        [
            "ninja",
            "-v",
            "-C",
            str(tmp_path.resolve()),
            "-f",
            str((tmp_path / "build.ninja").resolve()),
            "-j",
            "8",
        ]
    ]


@pytest.mark.cpu_only
def test_run_ninja_surfaces_first_diagnostic_and_header_hint(monkeypatch, tmp_path):
    output = (
        "ninja: Entering directory `build`\n"
        "[1/1] nvcc kernel.cu\n"
        "\x1b[31mkernel.cu:12:10: fatal error: curand_kernel.h: No such file or directory\x1b[0m\n"
        "ninja: build stopped: subcommand failed.\n"
    )

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=output)

    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    message = str(exc_info.value)
    assert "First diagnostic: kernel.cu:12:10: fatal error: curand_kernel.h" in message
    assert "FLASHINFER_EXTRA_CUDAFLAGS" in message
    assert "site-packages/nvidia/*/include" in message
    assert f"Full Ninja output:\n{output}" in message


@pytest.mark.cpu_only
def test_run_ninja_surfaces_oom_hint(monkeypatch, tmp_path):
    output = "FAILED: kernel.o\n/bin/sh: killed (code=137)\nninja: build stopped"

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=output)

    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    with pytest.raises(
        RuntimeError, match=r"(?<![A-Z0-9_])MAX_JOBS(?![A-Z0-9_])"
    ) as exc_info:
        cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    assert "FLASHINFER_JIT_PREBUILD_MAX_JOBS" in str(exc_info.value)


@pytest.mark.cpu_only
def test_run_ninja_surfaces_signal_oom_hint(monkeypatch, tmp_path):
    output = "cc1plus: Killed signal terminated program cc1plus\n"

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=output)

    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    with pytest.raises(
        RuntimeError, match=r"(?<![A-Z0-9_])MAX_JOBS(?![A-Z0-9_])"
    ) as exc_info:
        cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    assert "killed by a signal" in str(exc_info.value)
    assert "FLASHINFER_JIT_PREBUILD_MAX_JOBS" in str(exc_info.value)


@pytest.mark.cpu_only
def test_run_ninja_surfaces_cuda_linker_hint(monkeypatch, tmp_path):
    output = "/usr/bin/ld: cannot find -lcuda\nninja: build stopped: subcommand failed"

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=output)

    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    assert "First diagnostic: /usr/bin/ld: cannot find -lcuda" in str(exc_info.value)
    assert "FLASHINFER_EXTRA_LDFLAGS" in str(exc_info.value)


@pytest.mark.cpu_only
def test_run_ninja_ignores_compiler_command_echo(monkeypatch, tmp_path):
    output = (
        "FAILED: kernel.o\n"
        "c++ -DMSG='\"prefix: error: not a diagnostic\"' -c kernel.cc\n"
        "kernel.cc:3:5: error: real compiler failure\n"
    )

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=output)

    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    message = str(exc_info.value)
    assert "First diagnostic: kernel.cc:3:5: error: real compiler failure" in message
    assert f"Full Ninja output:\n{output}" in message


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "diagnostic",
    [
        "kernel.cu:12:10: error #177-D: some nvcc error",
        "nvcc error #177-D: some nvcc error",
    ],
)
def test_run_ninja_surfaces_numbered_nvcc_diagnostic(monkeypatch, tmp_path, diagnostic):
    output = diagnostic + "\n"

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=output)

    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    assert f"First diagnostic: {diagnostic}" in str(exc_info.value)


@pytest.mark.cpu_only
@pytest.mark.parametrize("prefix", ["nvcc fatal :", "nvcc error :"])
def test_run_ninja_surfaces_padded_nvcc_diagnostic(monkeypatch, tmp_path, prefix):
    output = f"{prefix} unsupported gpu architecture\n"

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=output)

    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    assert f"First diagnostic: {prefix} unsupported gpu architecture" in str(
        exc_info.value
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (
            "cl : error C2065: 'foo': undeclared identifier\n",
            "cl : error C2065: 'foo': undeclared identifier",
        ),
        (
            "LINK : fatal error LNK1181: cannot open input file 'foo.obj'\n",
            "LINK : fatal error LNK1181: cannot open input file 'foo.obj'",
        ),
    ],
)
def test_run_ninja_surfaces_msvc_diagnostic(monkeypatch, tmp_path, output, expected):
    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=output)

    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    assert f"First diagnostic: {expected}" in str(exc_info.value)


@pytest.mark.cpu_only
def test_run_ninja_surfaces_msvc_missing_header_hint(monkeypatch, tmp_path):
    output = (
        "kernel.cu(12): fatal error C1083: Cannot open include file: "
        "'curand_kernel.h': No such file or directory\n"
    )

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=output)

    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    message = str(exc_info.value)
    assert "First diagnostic: kernel.cu(12): fatal error C1083" in message
    assert "FLASHINFER_EXTRA_CUDAFLAGS" in message


@pytest.mark.cpu_only
def test_run_ninja_skips_ld_warning_before_linker_error(monkeypatch, tmp_path):
    output = (
        "/usr/bin/ld: warning: skipping incompatible /usr/local/cuda/lib64/libcudart.so\n"
        "/usr/bin/ld: cannot find -lcudart\n"
    )

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=output)

    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    message = str(exc_info.value)
    assert "First diagnostic: /usr/bin/ld: cannot find -lcudart" in message
    assert "FLASHINFER_EXTRA_LDFLAGS" in message


@pytest.mark.cpu_only
def test_run_ninja_keeps_linker_error_with_warning_symbol(monkeypatch, tmp_path):
    output = (
        "/usr/bin/ld: /tmp/kernel.o: in function `warning::value()': "
        "undefined reference to `missing_symbol'\n"
        "collect2: error: ld returned 1 exit status\n"
    )

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=output)

    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    assert "First diagnostic: /usr/bin/ld: /tmp/kernel.o" in str(exc_info.value)


@pytest.mark.cpu_only
def test_run_ninja_does_not_misclassify_code_identifier_as_oom(monkeypatch, tmp_path):
    output = "kernel.cu:1:1: error: 'code137' was not declared in this scope"

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=output)

    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    message = str(exc_info.value)
    assert "First diagnostic: kernel.cu:1:1: error: 'code137'" in message
    assert "MAX_JOBS" not in message


@pytest.mark.cpu_only
def test_run_ninja_does_not_misclassify_missing_compiler_as_missing_header(
    monkeypatch, tmp_path
):
    output = (
        "[1/1] c++ -include prelude.h kernel.cc\n"
        "c++: fatal error: cannot execute 'cc1plus': execvp: No such file or directory\n"
    )

    def fake_run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=output)

    monkeypatch.setattr(cpp_ext.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        cpp_ext.run_ninja(tmp_path, tmp_path / "build.ninja", verbose=False)

    message = str(exc_info.value)
    assert "First diagnostic: c++: fatal error: cannot execute" in message
    assert "FLASHINFER_EXTRA_CUDAFLAGS" not in message


def _read_coff_object(obj):
    machine, sections, _, symbol_table, symbol_count, _, _ = struct.unpack_from(
        "<HHIIIHH", obj, 0
    )
    name, _, _, size, data_offset, *_, flags = struct.unpack_from(
        "<8sIIIIIIHHI", obj, 20
    )
    string_table = obj[symbol_table + 18 * symbol_count :]
    symbols = {}
    index = 0
    while index < symbol_count:
        raw_name, value, section, _, storage, aux = struct.unpack_from(
            "<8sIhHBB", obj, symbol_table + 18 * index
        )
        if raw_name[:4] == b"\0\0\0\0":
            offset = struct.unpack_from("<I", raw_name, 4)[0]
            raw_name = string_table[offset : string_table.index(b"\0", offset)]
        symbols[raw_name.rstrip(b"\0").decode()] = (value, section, storage)
        index += 1 + aux
    return {
        "machine": machine,
        "sections": sections,
        "section_name": name.rstrip(b"\0"),
        "section_flags": flags,
        "data": obj[data_offset : data_offset + size],
        "symbols": symbols,
        "string_table_size": struct.unpack_from("<I", string_table, 0)[0],
        "string_table_len": len(string_table),
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("machine", "machine_id"), [("arm64", 0xAA64), ("x64", 0x8664)]
)
def test_coff_cubin_object_spans_cubin_bytes(machine, machine_id):
    cubin = bytes(range(256)) * 3 + b"\x7fELF"

    coff = _read_coff_object(
        embed_cubin_coff.coff_cubin_object(cubin, "alphamoe_small_sm_103a", machine)
    )

    assert coff["machine"] == machine_id
    assert coff["sections"] == 1
    assert coff["section_name"] == b".rdata"
    assert coff["section_flags"] == 0x40700040
    assert coff["data"] == cubin
    assert coff["symbols"] == {
        ".rdata": (0, 1, 3),
        "__tvm_ffi__cubin_alphamoe_small_sm_103a": (0, 1, 2),
        "__tvm_ffi__cubin_alphamoe_small_sm_103a_end": (len(cubin), 1, 2),
    }
    assert coff["string_table_size"] == coff["string_table_len"]


@pytest.mark.cpu_only
def test_generate_ninja_embeds_cubins_as_coff_objects_on_windows(monkeypatch, tmp_path):
    cubin = tmp_path / "small.cubin"
    cubin.write_bytes(b"\x7fELF")
    monkeypatch.setattr(cpp_ext, "is_windows", True)
    monkeypatch.setattr(cpp_ext.platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: "/usr/local/cuda")
    monkeypatch.setattr(cpp_ext.jit_env, "FLASHINFER_JIT_DIR", tmp_path / "jit")
    monkeypatch.setenv("FLASHINFER_CUDA_ARCH_LIST", "8.0")

    ninja = cpp_ext.generate_ninja_build_for_op(
        name="test_module",
        sources=[tmp_path / "generated" / "router.cu"],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_dirs=None,
        embedded_cubins={"alphamoe_small_sm_103a": cubin},
    )

    host_obj = (tmp_path / "jit" / "test_module" / "generated_router.cuda.o").resolve()
    cubin_obj = (
        tmp_path / "jit" / "test_module" / "embedded_cubin_alphamoe_small_sm_103a.o"
    ).resolve()
    # The generator escapes paths for ninja ("C:\" -> "C$:\"); expect them escaped.
    escape = cpp_ext._ninja_windows_path
    assert "tvm_ffi.utils.embed_cubin" not in ninja
    assert "embed_cubin_coff.py" in ninja
    assert (
        '--machine arm64 --name $cubin_name --cubin "$in" --output-obj "$out"' in ninja
    )
    assert f"build {escape(cubin_obj)}: embed_cubin {escape(cubin.resolve())}" in ninja
    assert "  cubin_name = alphamoe_small_sm_103a" in ninja
    assert f": link {escape(host_obj)} {escape(cubin_obj)}" in ninja


@pytest.mark.cpu_only
def test_ninja_windows_path_escapes_drive_colon_and_spaces():
    assert (
        cpp_ext._ninja_windows_path(r"C:\Users\a b\jit\embedded_cubin_x.o")
        == r"C$:\Users\a$ b\jit\embedded_cubin_x.o"
    )


@pytest.mark.cpu_only
def test_generate_ninja_merges_cubins_into_host_object_on_linux(monkeypatch, tmp_path):
    cubin = tmp_path / "small.cubin"
    cubin.write_bytes(b"\x7fELF")
    monkeypatch.setattr(cpp_ext, "is_windows", False)
    monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: "/usr/local/cuda")
    monkeypatch.setattr(cpp_ext.jit_env, "FLASHINFER_JIT_DIR", tmp_path / "jit")
    monkeypatch.setenv("FLASHINFER_CUDA_ARCH_LIST", "8.0")

    ninja = cpp_ext.generate_ninja_build_for_op(
        name="test_module",
        sources=[tmp_path / "generated" / "router.cu"],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_dirs=None,
        embedded_cubins={"alphamoe_small_sm_103a": cubin},
    )

    module_dir = (tmp_path / "jit" / "test_module").resolve()
    host_obj = module_dir / "generated_router.cuda.o"
    embedded_obj = module_dir / "embedded_0_generated_router.cuda.o"
    assert "-m tvm_ffi.utils.embed_cubin" in ninja
    assert "embed_cubin_coff.py" not in ninja
    assert f"build {embedded_obj}: embed_cubin {host_obj} | {cubin.resolve()}" in ninja
    assert f": link {embedded_obj}\n" in ninja


@pytest.fixture
def jit_spec_nvcc(monkeypatch, tmp_path):
    monkeypatch.setattr(core.jit_env, "FLASHINFER_JIT_DIR", tmp_path / "jit")
    return core.JitSpecNvcc(
        name="test_module",
        sources=[],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_dirs=None,
    )


@pytest.mark.cpu_only
def test_jit_spec_build_rewrites_ninja_before_build(monkeypatch, jit_spec_nvcc):
    writes = []
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)

    spec = jit_spec_nvcc
    monkeypatch.setattr(spec, "write_ninja", lambda: writes.append(True))
    monkeypatch.setattr(core, "run_ninja", lambda *_args, **_kwargs: None)

    spec.build(verbose=False, need_lock=False)

    assert writes == [True]


@pytest.mark.cpu_only
@pytest.mark.parametrize("cached", [False, True])
def test_jit_spec_build_logs_only_for_cold_cache(monkeypatch, jit_spec_nvcc, cached):
    events = []
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)

    spec = jit_spec_nvcc
    if cached:
        spec.jit_library_path.parent.mkdir(parents=True)
        spec.jit_library_path.touch()
    monkeypatch.setattr(spec, "write_ninja", lambda: None)
    monkeypatch.setattr(
        core, "run_ninja", lambda *_args, **_kwargs: events.append("run_ninja")
    )
    monkeypatch.setattr(
        core.logger,
        "info_once",
        lambda message, *args: events.append(message % args),
    )

    spec.build(verbose=False, need_lock=False)

    expected = ["run_ninja"]
    if not cached:
        expected.insert(
            0,
            "Building JIT module test_module; this can take several minutes on "
            "first use.",
        )
    assert events == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("has_jit_cache", [False, True])
def test_cold_jit_build_suggests_jit_cache_when_missing(
    monkeypatch, jit_spec_nvcc, cached, has_jit_cache
):
    warnings = []
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)

    spec = jit_spec_nvcc
    if cached:
        spec.jit_library_path.parent.mkdir(parents=True)
        spec.jit_library_path.touch()
    monkeypatch.setattr(spec, "write_ninja", lambda: None)
    monkeypatch.setattr(core, "run_ninja", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(core.jit_env, "has_flashinfer_jit_cache", lambda: has_jit_cache)
    monkeypatch.setattr(
        core.logger, "warning_once", lambda message, *args: warnings.append(message)
    )

    spec.build(verbose=False, need_lock=False)

    if cached or has_jit_cache:
        assert warnings == []
    else:
        assert len(warnings) == 1
        assert "flashinfer download-kernels" in warnings[0]
        assert "https://flashinfer.ai/whl/cu" in warnings[0]


@pytest.mark.cpu_only
def test_jit_spec_aot_cache_hit_does_not_log_jit_build(
    monkeypatch, tmp_path, jit_spec_nvcc
):
    logs = []
    cached_module = object()
    monkeypatch.setattr(core.jit_env, "FLASHINFER_AOT_DIR", tmp_path)

    spec = jit_spec_nvcc
    spec.aot_path.parent.mkdir(parents=True)
    spec.aot_path.touch()

    monkeypatch.setattr(spec, "load", lambda _path=None: cached_module)
    monkeypatch.setattr(core.logger, "info_once", logs.append)

    assert spec.build_and_load() is cached_module
    assert logs == []


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_aot", [False, True])
def test_jit_spec_post_load_adapter_applies_to_jit_and_aot_load_paths(
    monkeypatch, tmp_path, is_aot
):
    raw_module = object()
    seen = []
    spec = core.JitSpecNvcc(
        name="test_module",
        sources=[],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_dirs=None,
        post_load_adapter=lambda module: seen.append(module) or ("wrapped", module),
    )
    monkeypatch.setattr(core.tvm_ffi, "load_module", lambda _path: raw_module)
    path = tmp_path / ("aot.so" if is_aot else "jit.so")

    assert spec.load(path if is_aot else None) == ("wrapped", raw_module)
    assert seen == [raw_module]


@pytest.mark.cpu_only
def test_customize_batch_prefill_nvfp4_large_head_uses_prefill_flags(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(core, "check_cuda_arch", lambda: None)
    monkeypatch.setattr(
        attention_modules.current_compilation_context, "TARGET_CUDA_ARCHS", {(8, 6)}
    )
    monkeypatch.setattr(
        attention_modules.jit_env, "FLASHINFER_GEN_SRC_DIR", tmp_path / "gen"
    )

    spec = attention_modules.gen_customize_batch_prefill_module(
        "fa2",
        "test_batch_prefill_nvfp4_large_head",
        torch.float16,
        torch.uint8,
        torch.float16,
        torch.int32,
        512,
        512,
        # NVFP4 (uint8) KV paged prefill now requires the scale-factor tensors as
        # additional inputs (maybe_k_cache_sf / maybe_v_cache_sf), matching the
        # generator contract; pass them so generation reaches the flag assertions.
        ["maybe_k_cache_sf", "maybe_v_cache_sf"],
        ["uint8_t", "uint8_t"],
        ["sm_scale"],
        ["double"],
        "DefaultAttention<false, false, false, false>",
        "#include <flashinfer/attention/variants.cuh>",
    )

    assert any("sm_86" in flag for flag in spec.extra_cuda_cflags)
    with pytest.raises(RuntimeError, match="No supported CUDA architectures"):
        attention_modules._fa2_head_dim_nvcc_flags(512, 512, torch.uint8)


@pytest.mark.cpu_only
def test_fa2_fp8_large_head_uses_sm80_flags(monkeypatch):
    monkeypatch.setattr(
        attention_modules.current_compilation_context, "TARGET_CUDA_ARCHS", {(8, 0)}
    )

    flags = attention_modules._fa2_head_dim_nvcc_flags(512, 512, torch.float8_e4m3fn)
    assert flags is not None
    assert any("sm_80" in flag for flag in flags)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("head_dim_qk", "head_dim_vo", "supported"),
    [
        (64, 64, True),
        (128, 128, True),
        (256, 256, True),
        (192, 128, True),
        (512, 512, False),
        (256, 128, False),
        (128, 192, False),
    ],
)
def test_fa3_prefill_head_dim_supported(head_dim_qk, head_dim_vo, supported):
    assert is_fa3_prefill_head_dim_supported(head_dim_qk, head_dim_vo) is supported


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("head_dim_qk", "head_dim_vo", "expected_backend"),
    [
        (256, 256, "fa3"),
        (192, 128, "fa3"),
        (512, 512, "fa2"),
    ],
)
def test_determine_attention_backend_respects_fa3_prefill_head_dim(
    monkeypatch, head_dim_qk, head_dim_vo, expected_backend
):
    monkeypatch.setattr(flashinfer.utils, "is_sm90a_supported", lambda device: True)

    backend = determine_attention_backend(
        torch.device("cuda"),
        PosEncodingMode.NONE.value,
        use_fp16_qk_reductions=False,
        use_custom_mask=False,
        dtype_q=torch.float16,
        dtype_kv=torch.float16,
        head_dim_qk=head_dim_qk,
        head_dim_vo=head_dim_vo,
    )

    assert backend == expected_backend


@pytest.mark.cpu_only
def test_xqa_mtp_decode_supports_hopper_q_len_two(monkeypatch):
    monkeypatch.setattr(
        flashinfer.decode, "get_compute_capability", lambda device: (9, 0)
    )

    def is_supported(**overrides):
        kwargs = {
            "device": torch.device("cuda"),
            "backend": "fa2",
            "use_tensor_cores": True,
            "q_len_per_req": 2,
            "q_data_type": torch.bfloat16,
            "kv_data_type": torch.bfloat16,
            "head_dim": 128,
            "page_size": 16,
            "pos_encoding_mode": "NONE",
            "logits_soft_cap": 0.0,
            "fixed_split_size": -1,
            "has_jit_module": False,
        }
        kwargs.update(overrides)
        return flashinfer.decode._is_xqa_mtp_decode_supported(**kwargs)

    assert is_supported()
    assert not is_supported(use_tensor_cores=False)
    assert not is_supported(backend="trtllm-gen")
    assert not is_supported(q_len_per_req=1)
    assert not is_supported(q_data_type=torch.float32)
    assert not is_supported(kv_data_type=torch.float32)
    assert not is_supported(head_dim=8)
    assert not is_supported(head_dim=272)
    assert not is_supported(page_size=8)
    assert not is_supported(pos_encoding_mode="ROPE_LLAMA")
    assert not is_supported(logits_soft_cap=1.0)
    assert not is_supported(fixed_split_size=1)
    assert not is_supported(has_jit_module=True)
    assert not is_supported(uses_cudnn=True)
    assert not is_supported(use_token_head_sf=True)
    assert not is_supported(disable_split_kv=True)
    assert is_supported(o_data_type=torch.bfloat16)
    assert not is_supported(o_data_type=torch.float16)
    assert not is_supported(o_data_type=torch.float8_e4m3fn)
    monkeypatch.setattr(
        flashinfer.decode, "get_compute_capability", lambda device: (8, 0)
    )
    assert not is_supported()


@pytest.mark.cpu_only
def test_xqa_mtp_fast_plan_refreshes_metadata():
    calls = []

    def plan_impl(*args, **kwargs):
        calls.append((args, kwargs))
        return "refreshed"

    wrapper = SimpleNamespace(
        _backend="fa2",
        _requested_backend="fa2",
        _cudnn_auto=False,
        _use_xqa_mtp_decode=True,
        _plan_impl=plan_impl,
    )
    indptr = torch.tensor([0, 2], dtype=torch.int32)
    indices = torch.tensor([0, 1], dtype=torch.int32)
    last_page_len = torch.tensor([16], dtype=torch.int32)
    result = flashinfer.decode.fast_decode_plan(
        wrapper,
        indptr,
        indices,
        last_page_len,
        32,
        8,
        128,
        16,
        q_len_per_req=2,
    )
    assert result == "refreshed"
    assert len(calls) == 1
    assert calls[0][0][0] is indptr
    assert calls[0][0][1] is indices
    assert calls[0][0][2] is last_page_len
    assert calls[0][1]["q_len_per_req"] == 2


@pytest.mark.cpu_only
def test_xqa_mtp_causal_mask_q_len_two():
    mask = flashinfer.decode._make_xqa_mtp_causal_mask(1, 2, torch.device("cpu"))

    assert mask.dtype == torch.uint16
    assert mask.shape == (1, 2, 2)
    assert mask.view(torch.uint32).squeeze(-1).tolist() == [[1, 3]]


@pytest.mark.cpu_only
def test_xqa_mtp_block_tables_from_indptr_preserves_offset():
    indptr_host = torch.tensor([2, 4, 7], dtype=torch.int32)
    indices = torch.arange(10, dtype=torch.int32)

    block_tables = flashinfer.decode._make_block_tables_from_indptr(
        indptr_host, indices, 2, torch.device("cpu")
    )

    assert block_tables.dtype == torch.int32
    assert block_tables.tolist() == [[2, 3, 0], [4, 5, 6]]


@pytest.mark.cpu_only
def test_xqa_mtp_block_tables_replan_preserves_storage():
    table = torch.full((2, 3), -1, dtype=torch.int32)
    captured_pointer = table.data_ptr()
    result = flashinfer.decode._make_block_tables_from_indptr(
        torch.tensor([0, 2, 3], dtype=torch.int32),
        torch.tensor([9, 8, 7], dtype=torch.int32),
        2,
        torch.device("cpu"),
        block_tables=table,
    )
    assert result.data_ptr() == captured_pointer
    assert result.tolist() == [[9, 8, 0], [7, 0, 0]]
    result = flashinfer.decode._make_block_tables_from_indptr(
        torch.tensor([0, 1, 3], dtype=torch.int32),
        torch.tensor([6, 5, 4], dtype=torch.int32),
        2,
        torch.device("cpu"),
        block_tables=table,
    )
    assert result.data_ptr() == captured_pointer
    assert result.tolist() == [[6, 0, 0], [5, 4, 0]]
    with pytest.raises(ValueError, match="cannot grow"):
        flashinfer.decode._make_block_tables_from_indptr(
            torch.tensor([0, 4, 4], dtype=torch.int32),
            torch.arange(4, dtype=torch.int32),
            2,
            torch.device("cpu"),
            block_tables=table,
        )


@pytest.mark.cpu_only
def test_prefill_jit_helper_skips_fa3_unsupported_large_head(monkeypatch):
    calls = []

    def fake_single_prefill_module(
        backend,
        dtype_q,
        dtype_kv,
        dtype_o,
        head_dim_qk,
        head_dim_vo,
        *_args,
    ):
        calls.append(("single", backend, head_dim_qk, head_dim_vo))
        return SimpleNamespace(name=f"{backend}_single_{head_dim_qk}_{head_dim_vo}")

    def fake_batch_prefill_module(
        backend,
        dtype_q,
        dtype_kv,
        dtype_o,
        idtype,
        head_dim_qk,
        head_dim_vo,
        *_args,
    ):
        calls.append(("batch", backend, head_dim_qk, head_dim_vo))
        return SimpleNamespace(name=f"{backend}_batch_{head_dim_qk}_{head_dim_vo}")

    monkeypatch.setattr(jit_utils, "is_sm90a_supported", lambda device: True)
    monkeypatch.setattr(
        flashinfer.prefill, "gen_single_prefill_module", fake_single_prefill_module
    )
    monkeypatch.setattr(
        flashinfer.prefill, "gen_batch_prefill_module", fake_batch_prefill_module
    )
    monkeypatch.setattr(
        flashinfer.quantization,
        "gen_quantization_module",
        lambda: SimpleNamespace(name="quantization"),
    )
    monkeypatch.setattr(
        flashinfer.page,
        "gen_page_module",
        lambda: SimpleNamespace(name="page"),
    )

    jit_utils.gen_prefill_attention_modules(
        q_dtypes=[torch.float16],
        kv_dtypes=[torch.float16],
        head_dims=[512],
        pos_encoding_modes=[PosEncodingMode.NONE.value],
        use_sliding_window_options=[False],
        use_logits_soft_cap_options=[False],
        use_fp16_qk_reduction_options=[False],
    )

    assert ("single", "fa3", 512, 512) not in calls
    assert ("batch", "fa3", 512, 512) not in calls
    assert ("single", "fa2", 512, 512) in calls
    assert ("batch", "fa2", 512, 512) in calls
