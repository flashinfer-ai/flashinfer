"""Unit tests for CUDA library directory and versioned soname resolution in cpp_ext."""

from pathlib import Path

import pytest

from flashinfer.jit import cpp_ext


def _generate_linux_ninja(
    monkeypatch: pytest.MonkeyPatch,
    cuda_home: Path,
    extra_ldflags=None,
) -> str:
    monkeypatch.setattr(cpp_ext, "is_windows", False)
    monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: str(cuda_home))
    monkeypatch.setattr(cpp_ext, "build_common_cflags", lambda *args, **kwargs: [])
    monkeypatch.setattr(cpp_ext, "build_cflags", lambda *args, **kwargs: [])
    monkeypatch.setattr(cpp_ext, "build_common_cuda_flags", lambda *args, **kwargs: [])
    monkeypatch.setattr(cpp_ext, "build_cuda_cflags", lambda *args, **kwargs: [])
    monkeypatch.delenv("FLASHINFER_EXTRA_LDFLAGS", raising=False)
    return cpp_ext.generate_ninja_build_for_op(
        name="test_op",
        sources=[Path("dummy.cu")],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=extra_ldflags,
        extra_include_dirs=None,
    )


def _extract_ldflags(ninja_text: str) -> list[str]:
    lines = ninja_text.splitlines()
    for idx, line in enumerate(lines):
        if line.startswith("ldflags = "):
            tokens = line[len("ldflags = ") :].split()
            while tokens and tokens[-1] == "$":
                tokens.pop()
                idx += 1
                tokens.extend(lines[idx].strip().split())
            return tokens
    raise AssertionError("ldflags not found in generated ninja file")


def test_pip_cu13_lib_layout_and_versioned_soname(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    (lib_dir / "libcudart.so.13").touch()
    (lib_dir / "libcudart.so.13.2.86").touch()
    (lib_dir / "libnvrtc.so.13").touch()

    ninja_text = _generate_linux_ninja(
        monkeypatch, tmp_path, extra_ldflags=["-lnvrtc", "-lm"]
    )
    ldflags = _extract_ldflags(ninja_text)

    assert "-L$cuda_home/lib" in ldflags
    assert "-L$cuda_home/lib64" not in ldflags
    assert "-L$cuda_home/lib/stubs" not in ldflags
    assert "-l:libcudart.so.13" in ldflags
    assert "-lcudart" not in ldflags
    assert "-l:libnvrtc.so.13" in ldflags
    assert "-lcuda" in ldflags
    assert "-lm" in ldflags


def test_system_lib64_and_stubs_layout_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib64 = tmp_path / "lib64"
    (lib64 / "stubs").mkdir(parents=True)
    (lib64 / "libcudart.so").touch()
    (lib64 / "libcudart.so.13").touch()

    ninja_text = _generate_linux_ninja(monkeypatch, tmp_path)
    ldflags = _extract_ldflags(ninja_text)

    assert "-L$cuda_home/lib64" in ldflags
    assert "-L$cuda_home/lib64/stubs" in ldflags
    assert "-lcudart" in ldflags
    assert "-l:libcudart.so.13" not in ldflags
    assert "-lcuda" in ldflags


def test_nonexistent_placeholder_cuda_home_falls_back_to_lib64(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing_cuda"
    ninja_text = _generate_linux_ninja(monkeypatch, missing)
    ldflags = _extract_ldflags(ninja_text)

    assert ldflags == [
        "-shared",
        "-L$cuda_home/lib64",
        "-L$cuda_home/lib64/stubs",
        "-lcudart",
        "-lcuda",
    ]


def test_symlinked_lib64_and_lib_are_deduplicated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    (lib_dir / "libcudart.so.13").touch()
    lib64 = tmp_path / "lib64"
    try:
        lib64.symlink_to(lib_dir, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable in this environment")

    assert cpp_ext._cuda_lib_dirs(str(tmp_path)) == ["lib64"]
    ninja_text = _generate_linux_ninja(monkeypatch, tmp_path)
    ldflags = _extract_ldflags(ninja_text)
    assert "-L$cuda_home/lib64" in ldflags
    assert "-L$cuda_home/lib" not in ldflags
    assert "-l:libcudart.so.13" in ldflags


def test_already_exact_soname_flag_is_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    (lib_dir / "libcudart.so.13").touch()

    ninja_text = _generate_linux_ninja(
        monkeypatch, tmp_path, extra_ldflags=["-l:libcustom.so.1"]
    )
    ldflags = _extract_ldflags(ninja_text)
    assert "-l:libcustom.so.1" in ldflags


def test_dangling_unversioned_symlink_falls_back_to_versioned_soname(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    (lib_dir / "libcudart.so.13").touch()
    broken = lib_dir / "libcudart.so"
    try:
        broken.symlink_to(lib_dir / "nonexistent.so")
    except OSError:
        pytest.skip("symlinks unavailable in this environment")

    assert (
        cpp_ext._resolve_cuda_shared_lib_flag(str(tmp_path), ["lib"], "cudart")
        == "-l:libcudart.so.13"
    )
