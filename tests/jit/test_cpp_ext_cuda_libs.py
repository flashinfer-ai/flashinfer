"""Unit tests for CUDA library directory and versioned soname resolution in cpp_ext."""

import shlex
from pathlib import Path

import pytest

from flashinfer.jit import cpp_ext


def _generate_linux_ninja(
    monkeypatch: pytest.MonkeyPatch,
    cuda_home: Path,
    extra_ldflags=None,
    env_extra_ldflags: str | None = None,
) -> str:
    monkeypatch.setattr(cpp_ext, "is_windows", False)
    monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: str(cuda_home))
    monkeypatch.setattr(cpp_ext, "build_common_cflags", lambda *args, **kwargs: [])
    monkeypatch.setattr(cpp_ext, "build_cflags", lambda *args, **kwargs: [])
    monkeypatch.setattr(cpp_ext, "build_common_cuda_flags", lambda *args, **kwargs: [])
    monkeypatch.setattr(cpp_ext, "build_cuda_cflags", lambda *args, **kwargs: [])
    if env_extra_ldflags is None:
        monkeypatch.delenv("FLASHINFER_EXTRA_LDFLAGS", raising=False)
    else:
        monkeypatch.setenv("FLASHINFER_EXTRA_LDFLAGS", env_extra_ldflags)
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


def test_extra_ldflags_search_path_preserves_unversioned_lib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuda_home = tmp_path / "cuda"
    lib_dir = cuda_home / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "libcudart.so.13").touch()
    (lib_dir / "libnvrtc.so.13").touch()

    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    (custom_dir / "libnvrtc.so").touch()

    for extra_ldflags in (
        [f"-L{custom_dir}", "-lnvrtc"],
        ["-lnvrtc", f"-L{custom_dir}"],
    ):
        ninja_text = _generate_linux_ninja(
            monkeypatch, cuda_home, extra_ldflags=extra_ldflags
        )
        ldflags = _extract_ldflags(ninja_text)
        assert "-lnvrtc" in ldflags
        assert "-l:libnvrtc.so.13" not in ldflags
        assert "-l:libcudart.so.13" in ldflags


def test_env_extra_ldflags_search_path_preserves_unversioned_lib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuda_home = tmp_path / "cuda"
    lib_dir = cuda_home / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "libcudart.so.13").touch()
    (lib_dir / "libnvrtc.so.13").touch()

    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    (custom_dir / "libnvrtc.so").touch()
    quoted_custom = shlex.quote(custom_dir.as_posix())

    ninja_text = _generate_linux_ninja(
        monkeypatch,
        cuda_home,
        env_extra_ldflags=f"-L {quoted_custom} -lnvrtc",
    )
    ldflags = _extract_ldflags(ninja_text)
    assert "-lnvrtc" in ldflags
    assert "-l:libnvrtc.so.13" not in ldflags
    assert "-l:libcudart.so.13" in ldflags

    ninja_text_split = _generate_linux_ninja(
        monkeypatch,
        cuda_home,
        extra_ldflags=["-lnvrtc"],
        env_extra_ldflags=f"-L{quoted_custom}",
    )
    ldflags_split = _extract_ldflags(ninja_text_split)
    assert "-lnvrtc" in ldflags_split
    assert "-l:libnvrtc.so.13" not in ldflags_split
    assert "-l:libcudart.so.13" in ldflags_split


@pytest.mark.parametrize(
    "search_flags_factory",
    [
        lambda d: [f"-Wl,-L,{d}"],
        lambda d: [f"-Wl,-rpath,{d},-L{d}"],
        lambda d: [f"--library-path={d}"],
        lambda d: ["--library-path", str(d)],
        lambda d: ["-Xlinker", "-L", "-Xlinker", str(d)],
    ],
)
def test_extra_search_path_flag_variants_preserve_unversioned_lib(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    search_flags_factory,
) -> None:
    cuda_home = tmp_path / "cuda"
    lib_dir = cuda_home / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "libnvrtc.so.13").touch()

    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    (custom_dir / "libnvrtc.so").touch()

    ninja_text = _generate_linux_ninja(
        monkeypatch,
        cuda_home,
        extra_ldflags=[*search_flags_factory(custom_dir), "-lnvrtc"],
    )
    ldflags = _extract_ldflags(ninja_text)
    assert "-lnvrtc" in ldflags
    assert "-l:libnvrtc.so.13" not in ldflags


def test_extra_search_path_without_matching_lib_still_uses_versioned_soname(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuda_home = tmp_path / "cuda"
    lib_dir = cuda_home / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "libnvrtc.so.13").touch()

    empty_dir = tmp_path / "empty_custom"
    empty_dir.mkdir()

    ninja_text = _generate_linux_ninja(
        monkeypatch,
        cuda_home,
        extra_ldflags=[f"-L{empty_dir}", "-lnvrtc"],
    )
    ldflags = _extract_ldflags(ninja_text)
    assert "-l:libnvrtc.so.13" in ldflags
    assert "-lnvrtc" not in ldflags


def test_static_archive_in_extra_search_path_preserves_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuda_home = tmp_path / "cuda"
    lib_dir = cuda_home / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "libnvrtc.so.13").touch()

    custom_dir = tmp_path / "custom_static"
    custom_dir.mkdir()
    (custom_dir / "libnvrtc.a").touch()

    ninja_text = _generate_linux_ninja(
        monkeypatch,
        cuda_home,
        extra_ldflags=[f"-L{custom_dir}", "-lnvrtc"],
    )
    ldflags = _extract_ldflags(ninja_text)
    assert "-lnvrtc" in ldflags
    assert "-l:libnvrtc.so.13" not in ldflags


def test_separate_dash_l_flag_respects_search_paths_and_versioned_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuda_home = tmp_path / "cuda"
    lib_dir = cuda_home / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "libnvrtc.so.13").touch()

    ninja_fallback = _generate_linux_ninja(
        monkeypatch, cuda_home, extra_ldflags=["-l", "nvrtc"]
    )
    ldflags_fallback = _extract_ldflags(ninja_fallback)
    assert "-l:libnvrtc.so.13" in ldflags_fallback
    assert "-l" not in ldflags_fallback

    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    (custom_dir / "libnvrtc.so").touch()
    ninja_custom = _generate_linux_ninja(
        monkeypatch, cuda_home, extra_ldflags=[f"-L{custom_dir}", "-l", "nvrtc"]
    )
    ldflags_custom = _extract_ldflags(ninja_custom)
    assert "-l:libnvrtc.so.13" not in ldflags_custom
    idx = ldflags_custom.index("-l")
    assert ldflags_custom[idx + 1] == "nvrtc"


def test_stubs_unversioned_lib_preserved_over_versioned_lib_in_cuda_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_dir = tmp_path / "lib"
    stubs_dir = lib_dir / "stubs"
    stubs_dir.mkdir(parents=True)
    (lib_dir / "libcuda.so.1").touch()
    (stubs_dir / "libcuda.so").touch()

    ninja_text = _generate_linux_ninja(monkeypatch, tmp_path)
    ldflags = _extract_ldflags(ninja_text)
    assert "-lcuda" in ldflags
    assert "-l:libcuda.so.1" not in ldflags


def test_relative_search_path_resolves_against_link_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuda_home = tmp_path / "cuda"
    lib_dir = cuda_home / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "libnvrtc.so.13").touch()

    jit_root = tmp_path / "jit_cache"
    monkeypatch.setattr(cpp_ext.jit_env, "FLASHINFER_JIT_DIR", jit_root)

    # A relative -L path existing only in Python CWD is not visible when Ninja
    # runs in the module build directory, so fallback to versioned soname must
    # still happen.
    cwd_dir = tmp_path / "python_cwd"
    (cwd_dir / "rel_libs").mkdir(parents=True)
    (cwd_dir / "rel_libs" / "libnvrtc.so").touch()
    monkeypatch.chdir(cwd_dir)

    ninja_cwd_only = _generate_linux_ninja(
        monkeypatch, cuda_home, extra_ldflags=["-Lrel_libs", "-lnvrtc"]
    )
    ldflags_cwd_only = _extract_ldflags(ninja_cwd_only)
    assert "-l:libnvrtc.so.13" in ldflags_cwd_only
    assert "-lnvrtc" not in ldflags_cwd_only

    # When the relative -L path exists under the module link working directory,
    # preserve the original -lnvrtc flag.
    link_rel = jit_root / "test_op" / "rel_libs"
    link_rel.mkdir(parents=True)
    (link_rel / "libnvrtc.so").touch()

    ninja_link_dir = _generate_linux_ninja(
        monkeypatch, cuda_home, extra_ldflags=["-Lrel_libs", "-lnvrtc"]
    )
    ldflags_link_dir = _extract_ldflags(ninja_link_dir)
    assert "-lnvrtc" in ldflags_link_dir
    assert "-l:libnvrtc.so.13" not in ldflags_link_dir


def test_non_numeric_and_unsafe_versioned_soname_entries_are_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuda_home = tmp_path / "cuda"
    lib_dir = cuda_home / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "libnvrtc.so.a").touch()
    (lib_dir / "libnvrtc.so.bak").touch()
    (lib_dir / "libnvrtc.so.13;echo").touch()
    (lib_dir / "libnvrtc.so.$var").touch()

    ninja_no_valid = _generate_linux_ninja(
        monkeypatch, cuda_home, extra_ldflags=["-lnvrtc"]
    )
    ldflags_no_valid = _extract_ldflags(ninja_no_valid)
    assert "-lnvrtc" in ldflags_no_valid
    assert not any(flag.startswith("-l:libnvrtc.so.") for flag in ldflags_no_valid)

    (lib_dir / "libnvrtc.so.13").touch()
    ninja_with_valid = _generate_linux_ninja(
        monkeypatch, cuda_home, extra_ldflags=["-lnvrtc"]
    )
    ldflags_with_valid = _extract_ldflags(ninja_with_valid)
    assert "-l:libnvrtc.so.13" in ldflags_with_valid
    assert "-lnvrtc" not in ldflags_with_valid
