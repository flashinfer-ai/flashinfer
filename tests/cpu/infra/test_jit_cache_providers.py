import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from flashinfer.jit import env as jit_env
from flashinfer.jit import core as jit_core


class _FakeEntryPoint:
    def __init__(self, name, manifest):
        self.name = name
        self._manifest = manifest

    def load(self):
        return lambda: self._manifest


class _FakeEntryPoints(tuple):
    def select(self, *, group):
        if group == "flashinfer.jit_cache.providers":
            return self
        return ()


@pytest.fixture
def jit_cache_shim_module():
    package_dir = (
        Path(__file__).resolve().parents[3]
        / "flashinfer-jit-cache"
        / "flashinfer_jit_cache"
    )
    module_name = "_test_flashinfer_jit_cache"
    spec = importlib.util.spec_from_file_location(
        module_name,
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(module_name, None)


@pytest.fixture
def provider_package_config_module():
    config_path = (
        Path(__file__).resolve().parents[3]
        / "flashinfer-jit-cache-provider"
        / "package_config.py"
    )
    module_name = "_test_jit_cache_provider_package_config"
    spec = importlib.util.spec_from_file_location(module_name, config_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(module_name, None)


@pytest.fixture
def provider_validation_module():
    validation_path = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "infra"
        / "jit_cache_provider_validation.py"
    )
    module_name = "_test_jit_cache_provider_validation"
    spec = importlib.util.spec_from_file_location(module_name, validation_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(module_name, None)


def _create_aot_module(root: Path, module_name: str) -> Path:
    module_dir = root / module_name
    module_dir.mkdir(parents=True)
    module_path = module_dir / f"{module_name}.so"
    module_path.touch()
    return module_path


@pytest.mark.cpu_only
def test_shim_discovers_and_normalizes_provider(
    monkeypatch, tmp_path, jit_cache_shim_module
):
    manifest = {
        "schema_version": 1,
        "distribution": "flashinfer-jit-cache-sm90a",
        "version": "0.6.16+cu130",
        "jit_cache_dir": str(tmp_path),
        "cuda_architectures": ["9.0a"],
        "modules": ["attention_module"],
    }
    entry_points = _FakeEntryPoints((_FakeEntryPoint("sm90a", manifest),))
    monkeypatch.setattr(
        jit_cache_shim_module.importlib.metadata,
        "entry_points",
        lambda: entry_points,
    )

    providers = jit_cache_shim_module.get_jit_cache_providers()

    assert len(providers) == 1
    assert providers[0].provider_id == "sm90a"
    assert providers[0].cuda_architectures == frozenset({"sm90a"})
    assert providers[0].modules == frozenset({"attention_module"})


@pytest.mark.cpu_only
def test_shim_ignores_invalid_provider(monkeypatch, caplog, jit_cache_shim_module):
    manifest = {
        "schema_version": 1,
        "distribution": "flashinfer-jit-cache-sm80",
        "version": "0.6.16+cu130",
        "jit_cache_dir": "/tmp/provider",
        "cuda_architectures": ["8.0"],
        "modules": [],
    }
    entry_points = _FakeEntryPoints((_FakeEntryPoint("sm80", manifest),))
    monkeypatch.setattr(
        jit_cache_shim_module.importlib.metadata,
        "entry_points",
        lambda: entry_points,
    )

    assert jit_cache_shim_module.get_jit_cache_providers() == ()
    assert "has no modules" in caplog.text


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("architecture", "expected_architecture", "expected_tag"),
    [
        ("8.0", "8.0", "sm80"),
        ("sm90a", "9.0a", "sm90a"),
        ("10.7a", "10.7a", "sm107a"),
        ("compute_120f", "12.0f", "sm120f"),
        ("12.1a", "12.1a", "sm121a"),
    ],
)
def test_provider_build_config_normalizes_architecture(
    provider_package_config_module,
    architecture,
    expected_architecture,
    expected_tag,
):
    assert provider_package_config_module.normalize_cuda_architecture(architecture) == (
        expected_architecture,
        expected_tag,
    )


@pytest.mark.cpu_only
def test_provider_build_config_uses_distinct_distribution_name(
    monkeypatch, provider_package_config_module
):
    monkeypatch.setenv("FLASHINFER_JIT_CACHE_PROVIDER_ARCH", "9.0a")
    monkeypatch.setenv("FLASHINFER_LOCAL_VERSION", "cu130")

    config = provider_package_config_module.get_provider_build_config()

    assert config.provider_tag == "sm90a"
    assert config.cuda_major == "13"
    assert config.distribution == "flashinfer-jit-cache-sm90a"
    assert config.package == "flashinfer_jit_cache.providers.sm90a"
    assert config.version.endswith("+cu130")


@pytest.mark.cpu_only
def test_provider_backend_uses_configured_build_dependencies(monkeypatch, tmp_path):
    backend_path = (
        Path(__file__).resolve().parents[3]
        / "flashinfer-jit-cache-provider"
        / "build_backend.py"
    )
    provider_source = tmp_path / "flashinfer_jit_cache_provider"
    provider_source.mkdir()
    config = SimpleNamespace(
        cuda_architecture="10.7a",
        cuda_major="13",
        provider_tag="sm107a",
        distribution="flashinfer-jit-cache-sm107a",
        package="flashinfer_jit_cache.providers.sm107a",
        version="0.6.18+cu134",
    )

    package_config = ModuleType("package_config")
    package_config.PROJECT_ROOT = tmp_path
    package_config.PROVIDER_SOURCE_DIR = provider_source
    package_config.get_provider_build_config = lambda: config

    build_utils = ModuleType("build_utils")
    build_utils.get_git_version = lambda cwd=None: "deadbeef"
    build_utils.get_build_dependency_requirements = lambda cuda_major: [
        "nvidia-cutlass-dsl[cu13]>=4.6.2a0"
        if cuda_major == "13"
        else "nvidia-cutlass-dsl>=4.6.2a0"
    ]

    monkeypatch.setitem(sys.modules, "package_config", package_config)
    monkeypatch.setitem(sys.modules, "build_utils", build_utils)
    monkeypatch.setattr(sys, "path", list(sys.path))
    # Register environment mutations performed during backend import for teardown.
    monkeypatch.setenv(
        "FLASHINFER_DISABLE_VERSION_CHECK",
        os.environ.get("FLASHINFER_DISABLE_VERSION_CHECK", ""),
    )
    monkeypatch.setenv(
        "FLASHINFER_CUDA_ARCH_LIST", os.environ.get("FLASHINFER_CUDA_ARCH_LIST", "")
    )

    module_name = "_test_jit_cache_provider_build_backend"
    spec = importlib.util.spec_from_file_location(module_name, backend_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        monkeypatch.setattr(
            module._orig,
            "get_requires_for_build_wheel",
            lambda _settings: ["setuptools>=77"],
        )
        monkeypatch.setattr(
            module._orig,
            "get_requires_for_build_editable",
            lambda _settings: ["setuptools>=77"],
        )

        expected = ["setuptools>=77", "nvidia-cutlass-dsl[cu13]>=4.6.2a0"]
        assert module.get_requires_for_build_wheel(None) == expected
        assert module.get_requires_for_build_editable(None) == expected

        monkeypatch.delenv(module.PROVIDER_PLATFORM_TAG_ENV, raising=False)
        assert module._provider_platform_tag("linux_x86_64") == "linux_x86_64"

        monkeypatch.setattr(module.platform, "system", lambda: "Linux")
        monkeypatch.setattr(module.platform, "machine", lambda: "x86_64")
        monkeypatch.setattr(module.platform, "libc_ver", lambda: ("glibc", "2.28"))
        monkeypatch.setenv(module.PROVIDER_PLATFORM_TAG_ENV, "manylinux_2_28_x86_64")
        assert module._provider_platform_tag("linux_x86_64") == "manylinux_2_28_x86_64"

        monkeypatch.setenv(module.PROVIDER_PLATFORM_TAG_ENV, "manylinux_2_28_aarch64")
        with pytest.raises(RuntimeError, match="Unsupported provider platform tag"):
            module._provider_platform_tag("linux_x86_64")

        monkeypatch.setenv(module.PROVIDER_PLATFORM_TAG_ENV, "manylinux_2_28_x86_64")
        monkeypatch.setattr(module.platform, "libc_ver", lambda: ("glibc", "2.34"))
        with pytest.raises(RuntimeError, match=r"glibc 2\.34 is too new"):
            module._provider_platform_tag("linux_x86_64")
    finally:
        sys.modules.pop(module_name, None)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "package_version",
    ("0.6.18", "0.6.18+cu130", "0.6.18+cu134"),
)
def test_jit_cache_version_requires_exact_public_version(monkeypatch, package_version):
    monkeypatch.delenv("FLASHINFER_DISABLE_VERSION_CHECK", raising=False)
    monkeypatch.setattr(jit_env, "flashinfer_version", "0.6.18")

    jit_env._check_jit_cache_version("flashinfer-jit-cache", package_version)


@pytest.mark.cpu_only
def test_jit_cache_version_rejects_unbounded_prefix(monkeypatch):
    monkeypatch.delenv("FLASHINFER_DISABLE_VERSION_CHECK", raising=False)
    monkeypatch.setattr(jit_env, "flashinfer_version", "0.6.1")

    with pytest.raises(RuntimeError, match="does not match flashinfer version"):
        jit_env._check_jit_cache_version("flashinfer-jit-cache", "0.6.10+cu130")


@pytest.mark.cpu_only
def test_jit_cache_provider_version_requires_exact_cuda_release(monkeypatch):
    monkeypatch.delenv("FLASHINFER_DISABLE_VERSION_CHECK", raising=False)
    monkeypatch.setattr(jit_env, "flashinfer_version", "0.6.18")

    jit_env._check_jit_cache_provider_version(
        "flashinfer-jit-cache-sm90a", "0.6.18+cu130", "0.6.18+cu130"
    )
    with pytest.raises(RuntimeError, match="does not match flashinfer-jit-cache"):
        jit_env._check_jit_cache_provider_version(
            "flashinfer-jit-cache-sm90a", "0.6.18+cu134", "0.6.18+cu130"
        )


@pytest.mark.cpu_only
def test_aot_provider_discovery_skips_incompatible_provider(
    monkeypatch, caplog, tmp_path
):
    monkeypatch.delenv("FLASHINFER_DISABLE_VERSION_CHECK", raising=False)
    monkeypatch.setattr(jit_env, "flashinfer_version", "0.6.18")
    monkeypatch.setattr(jit_env, "has_flashinfer_jit_cache", lambda: True)
    stale_provider = SimpleNamespace(
        provider_id="sm90a",
        distribution="flashinfer-jit-cache-sm90a",
        version="0.6.17+cu130",
        jit_cache_dir=tmp_path,
        cuda_architectures=frozenset({"sm90a"}),
        modules=frozenset({"attention_module"}),
    )
    shim = SimpleNamespace(
        __version__="0.6.18+cu130",
        get_jit_cache_providers=lambda: (stale_provider,),
    )
    monkeypatch.setitem(sys.modules, "flashinfer_jit_cache", shim)

    assert jit_env._get_aot_providers() == ()
    assert "Ignoring incompatible flashinfer jit-cache provider" in caplog.text


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("source_version", "shim_version"),
    [
        ("0.7.0.post1", "0.7.0+cu130"),
        ("0.0.0+unknown", "0.7.0+cu130"),
        ("0.0.0+unknown", "0.0.0+unknown"),
    ],
)
def test_aot_provider_discovery_ignores_unverified_shim(
    monkeypatch, caplog, source_version, shim_version
):
    monkeypatch.delenv("FLASHINFER_DISABLE_VERSION_CHECK", raising=False)
    monkeypatch.setattr(jit_env, "flashinfer_version", source_version)
    monkeypatch.setattr(jit_env, "has_flashinfer_jit_cache", lambda: True)

    def get_jit_cache_providers():
        pytest.fail("provider discovery queried an unverified shim")

    shim = SimpleNamespace(
        __version__=shim_version,
        get_jit_cache_providers=get_jit_cache_providers,
    )
    monkeypatch.setitem(sys.modules, "flashinfer_jit_cache", shim)

    assert jit_env._get_aot_providers() == ()
    assert "Ignoring incompatible flashinfer-jit-cache package" in caplog.text
    assert "kernels will be JIT-compiled instead" in caplog.text


@pytest.mark.cpu_only
@pytest.mark.parametrize("source_version", ["0.7.0.post1", "0.0.0+unknown"])
def test_aot_provider_discovery_uses_unverified_shim_when_check_disabled(
    monkeypatch, tmp_path, source_version
):
    monkeypatch.setenv("FLASHINFER_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setattr(jit_env, "flashinfer_version", source_version)
    monkeypatch.setattr(jit_env, "has_flashinfer_jit_cache", lambda: True)
    stale_provider = SimpleNamespace(
        provider_id="sm90a",
        distribution="flashinfer-jit-cache-sm90a",
        version="0.7.0+cu130",
        jit_cache_dir=tmp_path,
        cuda_architectures=frozenset({"sm90a"}),
        modules=frozenset({"attention_module"}),
    )
    shim = SimpleNamespace(
        __version__="0.7.0+cu130",
        get_jit_cache_providers=lambda: (stale_provider,),
    )
    monkeypatch.setitem(sys.modules, "flashinfer_jit_cache", shim)

    providers = jit_env._get_aot_providers()

    assert [provider.provider_id for provider in providers] == ["sm90a"]


@pytest.mark.cpu_only
def test_aot_provider_discovery_skips_different_cuda_release(
    monkeypatch, caplog, tmp_path
):
    monkeypatch.delenv("FLASHINFER_DISABLE_VERSION_CHECK", raising=False)
    monkeypatch.setattr(jit_env, "flashinfer_version", "0.6.18")
    monkeypatch.setattr(jit_env, "has_flashinfer_jit_cache", lambda: True)
    wrong_cuda_provider = SimpleNamespace(
        provider_id="sm90a",
        distribution="flashinfer-jit-cache-sm90a",
        version="0.6.18+cu134",
        jit_cache_dir=tmp_path,
        cuda_architectures=frozenset({"sm90a"}),
        modules=frozenset({"attention_module"}),
    )
    shim = SimpleNamespace(
        __version__="0.6.18+cu130",
        get_jit_cache_providers=lambda: (wrong_cuda_provider,),
    )
    monkeypatch.setitem(sys.modules, "flashinfer_jit_cache", shim)

    assert jit_env._get_aot_providers() == ()
    assert "does not match flashinfer-jit-cache version" in caplog.text


@pytest.mark.cpu_only
def test_jit_cache_build_setup_preserves_indexes_and_cleans_constraint(tmp_path):
    common_script = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "infra"
        / "jit_cache_build_common.sh"
    )
    fake_python = tmp_path / "python"
    fake_python.write_text(
        "#!/bin/bash\n"
        'if [ "${1:-}" = "-c" ]; then\n'
        "  printf '%s\\n' 'torch==2.9.0+cu130'\n"
        "fi\n"
    )
    fake_python.chmod(0o755)
    trap_marker = tmp_path / "trap-ran"
    script = f"""
set -euo pipefail
trap 'touch "{trap_marker}"' EXIT
source "{common_script}"
export PIP_CONSTRAINT=/tmp/original-constraint
export PIP_BUILD_CONSTRAINT=/tmp/original-build-constraint
export PIP_EXTRA_INDEX_URL=https://mirror.example/simple
setup_jit_cache_python_build "{fake_python}" 13.0 cu130
generated_constraint=${{PIP_CONSTRAINT}}
test -f "${{generated_constraint}}"
test "${{PIP_BUILD_CONSTRAINT}}" = "${{generated_constraint}}"
test "${{PIP_EXTRA_INDEX_URL}}" = "https://mirror.example/simple https://download.pytorch.org/whl/cu130"
cleanup_jit_cache_python_build
test ! -e "${{generated_constraint}}"
test "${{PIP_CONSTRAINT}}" = /tmp/original-constraint
test "${{PIP_BUILD_CONSTRAINT}}" = /tmp/original-build-constraint
"""

    subprocess.run(["bash", "-c", script], check=True)

    assert trap_marker.is_file()


@pytest.mark.cpu_only
def test_pr_aot_lane_installs_provider_runtime_stack_before_building():
    # The lane builds providers with --no-isolation in the CI image, where the
    # release build's constraints never apply; it must pin the same stack.
    script = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "infra"
        / "task_test_jit_cache_package_build_import.sh"
    ).read_text()
    install = script.index("install_provider_runtime_stack ||")
    assert install < script.index("pip install --no-build-isolation --no-deps -e")
    assert install < script.index("python -m build --wheel --no-isolation")


@pytest.mark.cpu_only
def test_install_provider_runtime_stack_pins_tvm_ffi_and_dsl(tmp_path):
    repo_root = Path(__file__).resolve().parents[3]
    common_script = repo_root / "scripts" / "infra" / "jit_cache_build_common.sh"
    log = tmp_path / "pip.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # python3/python: run build_utils / install_cutlass_dsl.sh queries for real
    # (with a torch stub), record pip installs with their constraint files.
    fake = (
        "#!/bin/bash\n"
        'if [ "$1 $2 $3" = "-m pip install" ]; then\n'
        "  shift 3\n"
        f'  {{ printf "%s|" "$*"; for c in $PIP_CONSTRAINT; do cat "$c"; done | paste -sd, -; }} >> "{log}"\n'
        "  exit 0\n"
        "fi\n"
        'case "$*" in *"import cutlass"*) echo verified; exit 0;; esac\n'
        f'exec "{sys.executable}" "$@"\n'
    )
    for name in ("python3", "python"):
        (bin_dir / name).write_text(fake)
        (bin_dir / name).chmod(0o755)
    stub = tmp_path / "stub" / "torch"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text("class version:\n    cuda = '13.0'\n")
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PYTHONPATH": str(stub.parent),
    }
    for name in ("TVM_FFI_REF", "CUTLASS_DSL_VERSION", "PIP_CONSTRAINT"):
        env.pop(name, None)
    script = (
        f'set -euo pipefail\nsource "{common_script}"\ninstall_provider_runtime_stack\n'
    )
    stack = json.loads((repo_root / "ci" / "cuda-versions.json").read_text())[
        "provider_runtime_stack"
    ]

    # ci/setup_python.env overrides that would build on another stack fail
    # before anything is installed; the pinned DSL version is accepted.
    for override, error in (
        ({"TVM_FFI_REF": "main"}, "TVM_FFI_REF=main"),
        ({"CUTLASS_DSL_VERSION": "4.9.0"}, "CUTLASS_DSL_VERSION=4.9.0 conflicts"),
    ):
        result = subprocess.run(
            ["bash", "-c", script],
            env={**env, **override},
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
        assert error in result.stderr
        assert not log.exists()

    subprocess.run(
        ["bash", "-c", script],
        check=True,
        env={**env, "CUTLASS_DSL_VERSION": stack["nvidia-cutlass-dsl"]},
        capture_output=True,
    )

    constraints = ",".join(f"{p}=={v}" for p, v in stack.items())
    installs = log.read_text().splitlines()
    assert installs[0] == f"apache-tvm-ffi|{constraints}"
    assert installs[1].startswith("nvidia-cutlass-dsl[cu13]")
    assert installs[1].endswith(f"|{constraints}")


@pytest.mark.cpu_only
def test_jit_cache_build_setup_constrains_provider_runtime_stack(tmp_path):
    repo_root = Path(__file__).resolve().parents[3]
    common_script = repo_root / "scripts" / "infra" / "jit_cache_build_common.sh"
    fake_python = tmp_path / "python"
    # Answer the torch probes; run the build_utils query for real.
    fake_python.write_text(
        "#!/bin/bash\n"
        'if [ "${1:-}" = "-c" ]; then\n'
        '  case "$2" in *build_utils*) exec "' + sys.executable + '" "$@";; esac\n'
        "  printf '%s\\n' 'torch==2.9.0+cu130'\n"
        "fi\n"
    )
    fake_python.chmod(0o755)
    saved = tmp_path / "constraints.txt"
    script = f"""
set -euo pipefail
source "{common_script}"
setup_jit_cache_python_build "{fake_python}" 13.0 cu130
cp "${{PIP_CONSTRAINT}}" "{saved}"
cleanup_jit_cache_python_build
"""

    subprocess.run(["bash", "-c", script], check=True, capture_output=True)

    stack = json.loads((repo_root / "ci" / "cuda-versions.json").read_text())[
        "provider_runtime_stack"
    ]
    assert saved.read_text().splitlines() == [
        "torch==2.9.0+cu130",
        *(f"{package}=={version}" for package, version in stack.items()),
    ]


def _sccache_free_env():
    """Return os.environ without the sccache state of an enclosing CI lane.

    The GPU lanes run pytest under scripts/infra/run_with_test_sccache.sh, which
    exports the real cache prefix, stats directory, launchers and AWS keys.
    Shell tests that inherit them write into the lane's stats directory (and,
    with a real sccache on PATH, could reach its server).
    """
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("SCCACHE_", "AWS_", "FLASHINFER_SCCACHE_"))
        and name not in ("FLASHINFER_NVCC_LAUNCHER", "FLASHINFER_CXX_LAUNCHER")
    }


@pytest.mark.cpu_only
def test_sccache_setup_uses_server_side_compilation(tmp_path, monkeypatch):
    # Simulate running inside a wrapped GPU lane; the test must not touch it.
    lane_stats_dir = tmp_path / "lane-stats"
    monkeypatch.setenv("SCCACHE_STATS_DIR", str(lane_stats_dir))
    common_script = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "infra"
        / "jit_cache_build_common.sh"
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for command in ("sccache",):
        executable = fake_bin / command
        executable.write_text("#!/bin/bash\nexit 0\n")
        executable.chmod(0o755)

    script = f"""
set -euo pipefail
source "{common_script}"
install_sccache() {{
  export FLASHINFER_SCCACHE_INSTALL_SOURCE=test
  export FLASHINFER_SCCACHE_REVISION=test
}}
export PATH="{fake_bin}:$PATH"
export SCCACHE_BUCKET=test-bucket
export SCCACHE_CLIENT_SIDE=1
setup_sccache test-prefix "{tmp_path}"
test -z "${{SCCACHE_CLIENT_SIDE:-}}"
test "${{FLASHINFER_CXX_LAUNCHER}}" = sccache
test "${{FLASHINFER_NVCC_LAUNCHER}}" = sccache
"""

    subprocess.run(["bash", "-c", script], check=True, env=_sccache_free_env())

    assert not lane_stats_dir.exists()


@pytest.mark.cpu_only
def test_sccache_setup_rapids_nvcc_impl(tmp_path):
    """FLASHINFER_SCCACHE_NVCC_IMPL=rapids runs the fork under its own key prefix,
    caches nvcc with it and leaves host C++ uncached."""
    common_script = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "infra"
        / "jit_cache_build_common.sh"
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "calls.log"
    # The fork is installed as "sccache" in a directory of its own (it hangs
    # under any other name); the tag in the log tells the two fakes apart.
    rapids_bin = tmp_path / "rapids" / "sccache"
    rapids_bin.parent.mkdir()
    for command, executable in (
        ("sccache", fake_bin / "sccache"),
        ("sccache-rapids", rapids_bin),
    ):
        executable.write_text(
            f'#!/bin/bash\necho "{command} $*" >> "{calls}"\n'
            f'if [ "$1" = --version ]; then echo "sccache 0.18.0-rapids.8"; fi\n'
        )
        executable.chmod(0o755)

    script = f"""
set -euo pipefail
source "{common_script}"
install_rapids_sccache() {{
  echo "install $1" >> "{calls}"
  export FLASHINFER_SCCACHE_INSTALL_SOURCE=test
  export FLASHINFER_SCCACHE_REVISION=v${{SCCACHE_RAPIDS_VERSION}}
}}
SCCACHE_RAPIDS_BIN="{rapids_bin}"
export PATH="{fake_bin}:$PATH"
export SCCACHE_BUCKET=test-bucket
export FLASHINFER_SCCACHE_NVCC_IMPL=rapids
setup_sccache test-prefix "{tmp_path}"
test "${{SCCACHE_S3_KEY_PREFIX}}" = test-prefix-rapids
test -z "${{FLASHINFER_CXX_LAUNCHER}}"
test "${{FLASHINFER_NVCC_LAUNCHER}}" = "{rapids_bin}"
test "${{FLASHINFER_SCCACHE_REVISION}}" = v${{SCCACHE_RAPIDS_VERSION}}
collect_sccache_stats
"""

    subprocess.run(["bash", "-c", script], check=True, env=_sccache_free_env())

    lines = calls.read_text().splitlines()
    # Nothing preinstalls the fork, so setup installs it without probing.
    assert lines[0] == f"install {platform.machine()}"
    # Every control command goes to the fork's server, none to upstream's.
    assert not any(line.startswith("sccache ") for line in lines)
    assert "sccache-rapids --start-server" in lines
    assert "sccache-rapids --stop-server" in lines


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_install_rapids_sccache_passes_pinned_checksum(arch):
    common_script = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "infra"
        / "jit_cache_build_common.sh"
    )
    script = f"""
set -euo pipefail
source "{common_script}"
install_released_sccache() {{ printf '%s|' "$@"; }}
install_rapids_sccache {arch}
printf '%s|%s' "${{FLASHINFER_SCCACHE_INSTALL_SOURCE}}" "${{FLASHINFER_SCCACHE_REVISION}}"
expected_sha="${{SCCACHE_RAPIDS_SHA256_{arch}}}"
test ${{#expected_sha}} -eq 64
printf '|%s' "${{expected_sha}}"
"""
    result = subprocess.run(
        ["bash", "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=_sccache_free_env(),
    )
    fields = result.stdout.split("|")
    assert fields[:4] == [
        "0.18.0-rapids.8",
        arch,
        "rapidsai/sccache",
        "/usr/local/libexec/sccache-rapids/sccache",
    ]
    # The pinned checksum is passed through, so no .sha256 is downloaded.
    assert fields[4] == fields[-1]
    assert fields[5:7] == ["github-release-rapidsai", "v0.18.0-rapids.8"]


def _run_install_released_sccache(tmp_path, *, corrupt):
    """Install a fake fork release through install_released_sccache, serving the
    archive from a stubbed curl and pinning its real checksum."""
    common_script = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "infra"
        / "jit_cache_build_common.sh"
    )
    package = "sccache-v0.18.0-rapids.8-x86_64-unknown-linux-musl"
    staging = tmp_path / "staging" / package
    staging.mkdir(parents=True)
    (staging / "sccache").write_text("#!/bin/bash\necho fake\n")
    archive = tmp_path / f"{package}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(staging, arcname=package)
    sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    if corrupt:
        sha256 = "0" * 64
    dest = tmp_path / "libexec" / "sccache"
    tar_log = tmp_path / "tar.log"
    script = f"""
set -euo pipefail
source "{common_script}"
curl() {{
  case "$*" in
    *.sha256*) echo "unexpected checksum download" >&2; return 1 ;;
  esac
  cp "{archive}" "${{@: -1}}"
}}
tar() {{ echo tar >> "{tar_log}"; command tar "$@"; }}
# The guarded caller in run_with_test_sccache.sh runs setup with errexit off.
if install_released_sccache 0.18.0-rapids.8 x86_64 rapidsai/sccache "{dest}" {sha256}; then
  echo returned
fi
"""
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env=_sccache_free_env(),
    )
    return result, dest, tar_log


@pytest.mark.cpu_only
def test_install_released_sccache_installs_verified_archive(tmp_path):
    result, dest, tar_log = _run_install_released_sccache(tmp_path, corrupt=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "returned" in result.stdout
    assert dest.read_text() == "#!/bin/bash\necho fake\n"
    assert os.access(dest, os.X_OK)
    assert tar_log.exists()


@pytest.mark.cpu_only
def test_install_released_sccache_stops_on_checksum_mismatch(tmp_path):
    result, dest, tar_log = _run_install_released_sccache(tmp_path, corrupt=True)
    assert result.returncode != 0
    assert "returned" not in result.stdout
    assert "Checksum mismatch" in result.stdout
    assert not tar_log.exists()
    assert not dest.exists()


@pytest.mark.cpu_only
def test_sccache_setup_rejects_unknown_nvcc_impl(tmp_path):
    common_script = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "infra"
        / "jit_cache_build_common.sh"
    )
    script = f"""
source "{common_script}"
export SCCACHE_BUCKET=test-bucket FLASHINFER_SCCACHE_NVCC_IMPL=bogus
setup_sccache test-prefix "{tmp_path}"
"""
    result = subprocess.run(
        ["bash", "-c", script], env=_sccache_free_env(), capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "Unsupported FLASHINFER_SCCACHE_NVCC_IMPL=bogus" in result.stdout


def _write_test_sccache_fakes(
    tmp_path,
    sccache_version,
    *,
    serve_archive=False,
    start_server_fails=False,
    zero_stats_fails=False,
    stop_server_status=0,
):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    sccache_log = tmp_path / "sccache.log"
    sccache = fake_bin / "sccache"
    start_server_status = 23 if start_server_fails else 0
    zero_stats_status = 24 if zero_stats_fails else 0
    daemon_marker = tmp_path / "daemon-running"
    sccache.write_text(
        "#!/bin/bash\n"
        f'echo "$*" >> "{sccache_log}"\n'
        f'if [ "$1" = --version ]; then echo "sccache {sccache_version}"; fi\n'
        'if [ "$1" = --show-stats ]; then echo "Cache hits 1"; fi\n'
        # Model a daemon created before startup reports failure.
        f'if [ "$1" = --start-server ]; then touch "{daemon_marker}"; exit {start_server_status}; fi\n'
        f'if [ "$1" = --zero-stats ]; then exit {zero_stats_status}; fi\n'
        'if [ "$1" = --stop-server ]; then\n'
        f'  if [ {stop_server_status} -eq 0 ]; then rm -f "{daemon_marker}"; fi\n'
        f"  exit {stop_server_status}\n"
        "fi\n"
    )
    # Downloads fail by default so a version mismatch takes the fail-open path
    # offline. serve_archive instead "downloads" an archive whose published
    # checksum does not match, which must stop the install before extraction.
    curl = fake_bin / "curl"
    if serve_archive:
        curl.write_text(
            "#!/bin/bash\n"
            'while [ "$#" -gt 0 ]; do\n'
            '  case "$1" in -o) out=$2; shift 2 ;; *) url=$1; shift ;; esac\n'
            "done\n"
            'case "$url" in\n'
            '  *.sha256) echo "0000000000000000000000000000000000000000000000000000000000000000  x" > "$out" ;;\n'
            '  *) echo "not the published archive" > "$out" ;;\n'
            "esac\n"
        )
    else:
        curl.write_text("#!/bin/bash\nexit 22\n")
    tar_log = tmp_path / "tar.log"
    tar = fake_bin / "tar"
    tar.write_text(f'#!/bin/bash\necho "$*" >> "{tar_log}"\n')
    # Pin a supported architecture so every host reaches the checksum check.
    uname = fake_bin / "uname"
    uname.write_text("#!/bin/bash\necho x86_64\n")
    cuda_bin = tmp_path / "cuda" / "bin"
    cuda_bin.mkdir(parents=True)
    nvcc = cuda_bin / "nvcc"
    nvcc.write_text(
        "#!/bin/bash\necho 'Cuda compilation tools, release 12.9, V12.9.86'\n"
    )
    for executable in (sccache, curl, tar, uname, nvcc):
        executable.chmod(0o755)
    child = tmp_path / "lane.sh"
    child.write_text(
        "#!/bin/bash\n"
        'echo "nvcc_launcher=${FLASHINFER_NVCC_LAUNCHER:-}"\n'
        'echo "cxx_launcher=${FLASHINFER_CXX_LAUNCHER:-}"\n'
        'echo "active=${FLASHINFER_SCCACHE_ACTIVE:-}"\n'
        'echo "stats_collected=${FLASHINFER_SCCACHE_STATS_COLLECTED:-}"\n'
        'echo "prefix=${SCCACHE_S3_KEY_PREFIX:-}"\n'
        'echo "basedirs=${SCCACHE_BASEDIRS:-}"\n'
        'echo "args=$*"\n'
        "exit 7\n"
    )
    child.chmod(0o755)
    env = {
        **_sccache_free_env(),
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "CUDA_HOME": str(tmp_path / "cuda"),
        "FLASHINFER_WORKSPACE_BASE": str(tmp_path / "home"),
        "SCCACHE_STATS_DIR": str(tmp_path / "stats"),
        # Every path must handle runtime state inherited from an outer lane.
        "FLASHINFER_NVCC_LAUNCHER": "inherited-launcher",
        "FLASHINFER_CXX_LAUNCHER": "inherited-launcher",
        "FLASHINFER_SCCACHE_ACTIVE": "true",
        "FLASHINFER_SCCACHE_STATS_COLLECTED": "true",
    }
    return child, sccache_log, tar_log, env


def _run_with_test_sccache(tmp_path, child, env):
    wrapper = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "infra"
        / "run_with_test_sccache.sh"
    )
    return subprocess.run(
        ["bash", str(wrapper), str(child), "--workers-per-gpu", "2"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )


def _assert_ran_uncached(result):
    assert result.returncode == 7, result.stdout + result.stderr
    assert "running without the compiler cache" in result.stdout
    assert "nvcc_launcher=\n" in result.stdout
    assert "cxx_launcher=\n" in result.stdout
    assert "active=\n" in result.stdout
    assert "stats_collected=\n" in result.stdout
    assert "args=--workers-per-gpu 2\n" in result.stdout


@pytest.mark.cpu_only
def test_gpu_lane_sccache_wrapper_enables_cache_and_keeps_exit_code(tmp_path):
    child, sccache_log, _, env = _write_test_sccache_fakes(tmp_path, "0.18.0")

    result = _run_with_test_sccache(tmp_path, child, env)

    assert result.returncode == 7, result.stdout + result.stderr
    lines = dict(
        line.split("=", 1) for line in result.stdout.splitlines() if "=" in line
    )
    assert lines["nvcc_launcher"] == "sccache"
    assert lines["cxx_launcher"] == "sccache"
    assert lines["active"] == "true"
    assert lines["stats_collected"] == ""
    assert lines["prefix"] == "cuda129-x86_64"
    jit_root = (tmp_path / "home" / ".cache" / "flashinfer").resolve()
    assert lines["basedirs"] == f"{tmp_path.resolve()}:{jit_root}"
    assert lines["args"] == "--workers-per-gpu 2"
    calls = sccache_log.read_text().splitlines()
    assert "--start-server" in calls
    assert "--stop-server" in calls
    assert (tmp_path / "stats" / "sccache-stats.txt").read_text() == "Cache hits 1\n"
    assert not (tmp_path / "daemon-running").exists()


@pytest.mark.cpu_only
def test_gpu_lane_sccache_wrapper_fails_open_when_download_fails(tmp_path):
    child, sccache_log, _, env = _write_test_sccache_fakes(tmp_path, "0.0.0")
    env["FLASHINFER_NVCC_LAUNCHER"] = "sccache"
    env["FLASHINFER_CXX_LAUNCHER"] = "sccache"

    result = _run_with_test_sccache(tmp_path, child, env)

    _assert_ran_uncached(result)
    assert "--start-server" not in sccache_log.read_text().splitlines()


@pytest.mark.cpu_only
def test_gpu_lane_sccache_wrapper_rejects_checksum_mismatch(tmp_path):
    child, sccache_log, tar_log, env = _write_test_sccache_fakes(
        tmp_path, "0.0.0", serve_archive=True
    )

    result = _run_with_test_sccache(tmp_path, child, env)

    _assert_ran_uncached(result)
    # A failed `sha256sum -c` must stop the install before extraction.
    assert not tar_log.exists()
    assert "--start-server" not in sccache_log.read_text().splitlines()


@pytest.mark.cpu_only
def test_gpu_lane_sccache_wrapper_fails_open_without_nvcc(tmp_path):
    child, sccache_log, _, env = _write_test_sccache_fakes(tmp_path, "0.18.0")
    env["FLASHINFER_NVCC_LAUNCHER"] = "sccache"
    env["FLASHINFER_CXX_LAUNCHER"] = "sccache"
    (tmp_path / "cuda" / "bin" / "nvcc").unlink()

    result = _run_with_test_sccache(tmp_path, child, env)

    _assert_ran_uncached(result)
    assert "--start-server" not in sccache_log.read_text().splitlines()


@pytest.mark.cpu_only
def test_gpu_lane_sccache_wrapper_fails_open_when_server_start_fails(tmp_path):
    child, sccache_log, _, env = _write_test_sccache_fakes(
        tmp_path, "0.18.0", start_server_fails=True
    )

    result = _run_with_test_sccache(tmp_path, child, env)

    _assert_ran_uncached(result)
    calls = sccache_log.read_text().splitlines()
    assert [call for call in calls if call != "--version"] == [
        "--start-server",
        "--stop-server",
    ]
    assert not (tmp_path / "daemon-running").exists()
    assert not (tmp_path / "stats" / "sccache-stats.txt").exists()


@pytest.mark.cpu_only
def test_gpu_lane_sccache_wrapper_fails_open_when_zero_stats_fails(tmp_path):
    child, sccache_log, _, env = _write_test_sccache_fakes(
        tmp_path, "0.18.0", zero_stats_fails=True
    )

    result = _run_with_test_sccache(tmp_path, child, env)

    _assert_ran_uncached(result)
    calls = sccache_log.read_text().splitlines()
    assert [call for call in calls if call != "--version"] == [
        "--start-server",
        "--zero-stats",
        "--stop-server",
    ]
    assert not (tmp_path / "daemon-running").exists()
    assert not (tmp_path / "stats").exists()


@pytest.mark.cpu_only
@pytest.mark.parametrize("failed_command", ["start-server", "zero-stats"])
@pytest.mark.parametrize("stop_server_status", [0, 42])
def test_sccache_setup_failure_preserves_status_and_clears_state(
    tmp_path, failed_command, stop_server_status
):
    _, sccache_log, _, env = _write_test_sccache_fakes(
        tmp_path,
        "0.18.0",
        start_server_fails=failed_command == "start-server",
        zero_stats_fails=failed_command == "zero-stats",
        stop_server_status=stop_server_status,
    )
    common_script = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "infra"
        / "jit_cache_build_common.sh"
    )
    env["SCCACHE_BUCKET"] = "test-bucket"
    script = f"""
set -euo pipefail
source "{common_script}"
if setup_sccache test-prefix "{tmp_path}"; then
  exit 99
else
  setup_status=$?
fi
test -z "${{FLASHINFER_CXX_LAUNCHER+x}}"
test -z "${{FLASHINFER_NVCC_LAUNCHER+x}}"
test -z "${{FLASHINFER_SCCACHE_ACTIVE+x}}"
test -z "${{FLASHINFER_SCCACHE_STATS_COLLECTED+x}}"
exit "$setup_status"
"""
    result = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True
    )

    assert result.returncode == (23 if failed_command == "start-server" else 24), (
        result.stdout + result.stderr
    )
    calls = [
        call for call in sccache_log.read_text().splitlines() if call != "--version"
    ]
    expected = ["--start-server"]
    if failed_command == "zero-stats":
        expected.append("--zero-stats")
    assert calls == [*expected, "--stop-server"]
    assert ("WARNING: Failed to stop sccache" in result.stderr) == bool(
        stop_server_status
    )
    assert (tmp_path / "daemon-running").exists() == bool(stop_server_status)
    assert not (tmp_path / "stats").exists()


@pytest.mark.cpu_only
@pytest.mark.parametrize("failed_command", ["start-server", "zero-stats"])
def test_gpu_lane_sccache_wrapper_fails_open_when_cleanup_fails(
    tmp_path, failed_command
):
    child, _, _, env = _write_test_sccache_fakes(
        tmp_path,
        "0.18.0",
        start_server_fails=failed_command == "start-server",
        zero_stats_fails=failed_command == "zero-stats",
        stop_server_status=42,
    )

    result = _run_with_test_sccache(tmp_path, child, env)

    _assert_ran_uncached(result)
    assert "WARNING: Failed to stop sccache" in result.stderr
    assert not (tmp_path / "stats").exists()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("binary_target", "device_architecture", "expected"),
    [
        ("sm80", "sm86", True),
        ("sm80", "sm89", True),
        ("sm86", "sm80", False),
        ("sm100", "sm107a", True),
        ("sm100a", "sm103a", False),
        ("sm100f", "sm103a", True),
        ("sm100f", "sm107a", True),
        ("sm103f", "sm107a", True),
        ("sm107f", "sm107a", True),
        ("sm107f", "sm103a", False),
        ("sm120f", "sm121a", True),
        ("sm121a", "sm120f", False),
    ],
)
def test_cuda_binary_target_compatibility(
    provider_validation_module, binary_target, device_architecture, expected
):
    assert (
        provider_validation_module.cuda_binary_target_is_compatible(
            binary_target, device_architecture
        )
        is expected
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("provider", "binary_target"),
    [
        ("sm120f", "sm120f"),
        ("sm100a", "sm100"),
        ("sm103a", "sm100"),
        ("sm107a", "sm100"),
        ("sm120f", "sm120"),
    ],
)
def test_native_provider_cuda_inspection_accepts_compatible_sass(
    monkeypatch, tmp_path, provider_validation_module, provider, binary_target
):
    wheel_path = tmp_path / "provider.whl"
    archive_path = "provider/jit_cache/test_module/test_module.so"
    with zipfile.ZipFile(wheel_path, "w") as archive:
        archive.writestr(archive_path, b"test")
    wheel = provider_validation_module.Wheel(
        path=wheel_path,
        distribution=f"flashinfer-jit-cache-{provider}",
        version="0.6.16+cu130",
        requirements=(),
        contents=(archive_path,),
        metadata_path="provider.dist-info/METADATA",
    )
    cuobjdump = tmp_path / "cuobjdump"
    cuobjdump.touch()

    def mock_run(cmd, **_kwargs):
        if cmd[1] == "--list-elf":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"ELF file 1: test.{binary_target}.cubin\n", stderr=""
            )
        assert cmd[1] == "--list-ptx"
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="",
            stderr="cuobjdump info: No PTX file found to extract\n",
        )

    monkeypatch.setattr(provider_validation_module.subprocess, "run", mock_run)

    architectures, ptx_modules = provider_validation_module.inspect_cuda_architectures(
        wheel,
        {"test_module": archive_path},
        provider,
        cuobjdump,
        strict=True,
    )

    assert architectures == {"test_module": [binary_target]}
    assert ptx_modules == []


@pytest.mark.cpu_only
def test_native_provider_cuda_inspection_rejects_incompatible_sass(
    monkeypatch, tmp_path, provider_validation_module
):
    wheel_path = tmp_path / "provider.whl"
    archive_path = "provider/jit_cache/test_module/test_module.so"
    with zipfile.ZipFile(wheel_path, "w") as archive:
        archive.writestr(archive_path, b"test")
    wheel = provider_validation_module.Wheel(
        path=wheel_path,
        distribution="flashinfer-jit-cache-sm103a",
        version="0.6.16+cu130",
        requirements=(),
        contents=(archive_path,),
        metadata_path="provider.dist-info/METADATA",
    )
    cuobjdump = tmp_path / "cuobjdump"
    cuobjdump.touch()

    def mock_run(cmd, **_kwargs):
        if cmd[1] == "--list-elf":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="ELF file 1: test.sm100a.cubin\n", stderr=""
            )
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="",
            stderr="cuobjdump info: No PTX file found to extract\n",
        )

    monkeypatch.setattr(provider_validation_module.subprocess, "run", mock_run)

    with pytest.raises(ValueError, match="CUDA targets incompatible"):
        provider_validation_module.inspect_cuda_architectures(
            wheel,
            {"test_module": archive_path},
            "sm103a",
            cuobjdump,
            strict=True,
        )


@pytest.mark.cpu_only
def test_native_provider_cuda_inspection_rejects_ptx(
    monkeypatch, tmp_path, provider_validation_module
):
    wheel_path = tmp_path / "provider.whl"
    archive_path = "provider/jit_cache/test_module/test_module.so"
    with zipfile.ZipFile(wheel_path, "w") as archive:
        archive.writestr(archive_path, b"test")
    wheel = provider_validation_module.Wheel(
        path=wheel_path,
        distribution="flashinfer-jit-cache-sm120f",
        version="0.6.16+cu130",
        requirements=(),
        contents=(archive_path,),
        metadata_path="provider.dist-info/METADATA",
    )
    cuobjdump = tmp_path / "cuobjdump"
    cuobjdump.touch()

    def mock_run(cmd, **_kwargs):
        if cmd[1] == "--list-elf":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="ELF file 1: test.sm120f.cubin\n", stderr=""
            )
        assert cmd[1] == "--list-ptx"
        return subprocess.CompletedProcess(
            cmd, 0, stdout="PTX file 1: test.compute_80.ptx\n", stderr=""
        )

    monkeypatch.setattr(provider_validation_module.subprocess, "run", mock_run)

    with pytest.raises(ValueError, match="native-provider modules contain PTX"):
        provider_validation_module.inspect_cuda_architectures(
            wheel,
            {"test_module": archive_path},
            "sm120f",
            cuobjdump,
            strict=True,
        )


@pytest.mark.cpu_only
def test_get_aot_path_selects_provider_for_target_arch(monkeypatch, tmp_path):
    fallback_root = tmp_path / "package-aot"
    sm80_root = tmp_path / "sm80"
    sm90_root = tmp_path / "sm90a"
    expected = _create_aot_module(sm90_root, "attention_module")
    _create_aot_module(sm80_root, "attention_module")

    providers = (
        jit_env.AOTProvider(
            provider_id="sm80",
            distribution="flashinfer-jit-cache-sm80",
            version="0.6.16+cu130",
            jit_cache_dir=sm80_root,
            cuda_architectures=frozenset({"sm80"}),
            modules=frozenset({"attention_module"}),
        ),
        jit_env.AOTProvider(
            provider_id="sm90a",
            distribution="flashinfer-jit-cache-sm90a",
            version="0.6.16+cu130",
            jit_cache_dir=sm90_root,
            cuda_architectures=frozenset({"sm90a"}),
            modules=frozenset({"attention_module"}),
        ),
    )
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_DIR", fallback_root)
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_PROVIDERS", providers)
    monkeypatch.setattr(
        jit_env, "_target_cuda_architectures", lambda: frozenset({"sm90a"})
    )

    assert jit_env.get_aot_path("attention_module") == expected


@pytest.mark.cpu_only
def test_get_aot_path_uses_best_compatible_provider(monkeypatch, tmp_path):
    fallback_root = tmp_path / "package-aot"
    sm80_root = tmp_path / "sm80"
    sm89_root = tmp_path / "sm89"
    expected = _create_aot_module(sm89_root, "attention_module")
    _create_aot_module(sm80_root, "attention_module")
    providers = (
        jit_env.AOTProvider(
            provider_id="sm80",
            distribution="flashinfer-jit-cache-sm80",
            version="0.6.16+cu130",
            jit_cache_dir=sm80_root,
            cuda_architectures=frozenset({"sm80"}),
            modules=frozenset({"attention_module"}),
        ),
        jit_env.AOTProvider(
            provider_id="sm89",
            distribution="flashinfer-jit-cache-sm89",
            version="0.6.16+cu130",
            jit_cache_dir=sm89_root,
            cuda_architectures=frozenset({"sm89"}),
            modules=frozenset({"attention_module"}),
        ),
    )
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_DIR", fallback_root)
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_PROVIDERS", providers)
    monkeypatch.setattr(
        jit_env, "_target_cuda_architectures", lambda: frozenset({"sm89"})
    )

    assert jit_env.get_aot_path("attention_module") == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("provider_architecture", "target_architecture", "compatible"),
    [
        ("sm80", "sm86", True),
        ("sm100f", "sm107a", True),
        ("sm120f", "sm121a", True),
        ("sm100a", "sm103a", False),
    ],
)
def test_get_aot_path_applies_cuda_provider_compatibility(
    monkeypatch,
    tmp_path,
    provider_architecture,
    target_architecture,
    compatible,
):
    fallback_root = tmp_path / "package-aot"
    provider_root = tmp_path / provider_architecture
    _create_aot_module(provider_root, "attention_module")
    provider = jit_env.AOTProvider(
        provider_id=provider_architecture,
        distribution=f"flashinfer-jit-cache-{provider_architecture}",
        version="0.6.16+cu130",
        jit_cache_dir=provider_root,
        cuda_architectures=frozenset({provider_architecture}),
        modules=frozenset({"attention_module"}),
    )
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_DIR", fallback_root)
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_PROVIDERS", (provider,))
    monkeypatch.setattr(
        jit_env,
        "_target_cuda_architectures",
        lambda: frozenset({target_architecture}),
    )

    expected_root = provider_root if compatible else fallback_root
    assert jit_env.get_aot_path("attention_module") == (
        expected_root / "attention_module" / "attention_module.so"
    )


@pytest.mark.cpu_only
def test_get_aot_path_allows_provider_for_subset_of_targets(monkeypatch, tmp_path):
    fallback_root = tmp_path / "package-aot"
    provider_root = tmp_path / "sm103a"
    _create_aot_module(provider_root, "attention_module")
    provider = jit_env.AOTProvider(
        provider_id="sm103a",
        distribution="flashinfer-jit-cache-sm103a",
        version="0.6.16+cu130",
        jit_cache_dir=provider_root,
        cuda_architectures=frozenset({"sm103a"}),
        modules=frozenset({"attention_module"}),
    )
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_DIR", fallback_root)
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_PROVIDERS", (provider,))
    monkeypatch.setattr(
        jit_env,
        "_target_cuda_architectures",
        lambda: frozenset({"sm103a", "sm120f"}),
    )

    assert jit_env.get_aot_path("attention_module") == (
        provider_root / "attention_module" / "attention_module.so"
    )


@pytest.mark.cpu_only
def test_jit_spec_dispatches_heterogeneous_aot_modules(monkeypatch, tmp_path):
    sm103_path = tmp_path / "sm103a.so"
    sm120_path = tmp_path / "sm120f.so"
    artifacts = (
        jit_env.AOTArtifact("sm103a", sm103_path, frozenset({"sm103a"})),
        jit_env.AOTArtifact("sm120f", sm120_path, frozenset({"sm120f"})),
    )
    modules = {
        sm103_path: SimpleNamespace(run=lambda: "sm103a"),
        sm120_path: SimpleNamespace(run=lambda: "sm120f"),
    }
    jit_module = SimpleNamespace(run=lambda: "jit")
    spec = jit_core.JitSpecNvcc(
        name="attention_module",
        sources=[],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_dirs=None,
    )
    monkeypatch.setattr(jit_env, "get_aot_artifacts", lambda _name: artifacts)
    monkeypatch.setattr(
        jit_env,
        "_target_cuda_architectures",
        lambda: frozenset({"sm103a", "sm120f"}),
    )
    monkeypatch.setattr(spec, "load", lambda path=None: modules[path])
    monkeypatch.setattr(spec, "_build_and_load_jit_fallback", lambda: jit_module)
    call_targets = {"value": frozenset({"sm103a"})}
    monkeypatch.setattr(
        jit_env,
        "_cuda_architectures_for_call",
        lambda _args, _kwargs: call_targets["value"],
    )

    assert spec.get_library_paths() == (sm103_path, sm120_path)

    module = spec.try_load()
    assert isinstance(module, jit_core._HeterogeneousAOTModule)
    assert module.run() == "sm103a"

    call_targets["value"] = frozenset({"sm120f"})
    assert module.run() == "sm120f"

    call_targets["value"] = frozenset({"sm103a", "sm120f"})
    assert module.run() == "jit"


@pytest.mark.cpu_only
def test_jit_spec_uses_partial_aot_provider_on_matching_device(monkeypatch, tmp_path):
    sm103_path = tmp_path / "sm103a.so"
    artifacts = (jit_env.AOTArtifact("sm103a", sm103_path, frozenset({"sm103a"})),)
    sm103_module = SimpleNamespace(run=lambda: "sm103a")
    spec = jit_core.JitSpecNvcc(
        name="sm103_attention_module",
        sources=[],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_dirs=None,
    )
    monkeypatch.setattr(jit_env, "get_aot_artifacts", lambda _name: artifacts)
    monkeypatch.setattr(
        jit_env,
        "_target_cuda_architectures",
        lambda: frozenset({"sm103a", "sm120f"}),
    )
    monkeypatch.setattr(spec, "load", lambda path=None: sm103_module)
    monkeypatch.setattr(
        spec,
        "_build_and_load_jit_fallback",
        lambda: pytest.fail("matching partial provider should not trigger JIT"),
    )
    monkeypatch.setattr(
        jit_env,
        "_cuda_architectures_for_call",
        lambda _args, _kwargs: frozenset({"sm103a"}),
    )

    module = spec.try_load()
    assert isinstance(module, jit_core._HeterogeneousAOTModule)
    assert module.run() == "sm103a"


@pytest.mark.cpu_only
def test_get_aot_path_does_not_guess_when_target_is_unknown(monkeypatch, tmp_path):
    fallback_root = tmp_path / "package-aot"
    provider_root = tmp_path / "sm80"
    _create_aot_module(provider_root, "attention_module")
    provider = jit_env.AOTProvider(
        provider_id="sm80",
        distribution="flashinfer-jit-cache-sm80",
        version="0.6.16+cu130",
        jit_cache_dir=provider_root,
        cuda_architectures=frozenset({"sm80"}),
        modules=frozenset({"attention_module"}),
    )
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_DIR", fallback_root)
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_PROVIDERS", (provider,))
    monkeypatch.setattr(jit_env, "_target_cuda_architectures", lambda: frozenset())

    assert jit_env.get_aot_path("attention_module") == (
        fallback_root / "attention_module" / "attention_module.so"
    )


@pytest.mark.cpu_only
def test_get_aot_path_prefers_bundled_package_module(monkeypatch, tmp_path):
    fallback_root = tmp_path / "package-aot"
    provider_root = tmp_path / "sm80"
    expected = _create_aot_module(fallback_root, "attention_module")
    _create_aot_module(provider_root, "attention_module")
    provider = jit_env.AOTProvider(
        provider_id="sm80",
        distribution="flashinfer-jit-cache-sm80",
        version="0.6.16+cu130",
        jit_cache_dir=provider_root,
        cuda_architectures=frozenset({"sm80"}),
        modules=frozenset({"attention_module"}),
    )
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_DIR", fallback_root)
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_PROVIDERS", (provider,))
    monkeypatch.setattr(
        jit_env, "_target_cuda_architectures", lambda: frozenset({"sm80"})
    )

    assert jit_env.get_aot_path("attention_module") == expected


def _run_bounded_parallel(
    tmp_path, concurrency, items, fail_item=None, ok_delay=0.3, launch_delay=False
):
    """Run the pool with a fake build that logs start/end and sleeps briefly."""
    common_script = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "infra"
        / "jit_cache_build_common.sh"
    )
    log = tmp_path / "events.log"
    script = f"""
set -eo pipefail
source "{common_script}"
# Time passes before each launch decision, as it does while a pool of long
# builds runs: wait until the first item has exited, so one that fails at once
# is already finished when the next launch is decided.
eval "$(declare -f _reap_finished_items | sed '1s/_reap_finished_items/_reap_items_now/')"
_reap_finished_items() {{
  if {str(launch_delay).lower()} && (( ${{#pids[@]}} > 0 )); then
    while kill -0 "${{pids[0]}}" 2>/dev/null; do sleep 0.01; done
  fi
  _reap_items_now
}}
fake_build() {{
  echo "start $1" >> "{log}"
  if [ "$1" = "{fail_item}" ]; then return 1; fi
  sleep {ok_delay}
  echo "end $1" >> "{log}"
}}
if run_bounded_parallel {concurrency} fake_build {" ".join(items)}; then
  echo ok
else
  echo failed
fi
"""
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    events = log.read_text().split("\n") if log.exists() else []
    return result.stdout.strip(), [e for e in events if e]


def _bash_supports_wait_n():
    result = subprocess.run(
        [
            "bash",
            "-c",
            "(( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 3) ))",
        ]
    )
    return result.returncode == 0


@pytest.mark.cpu_only
@pytest.mark.skipif(not _bash_supports_wait_n(), reason="needs bash >= 4.3")
def test_run_bounded_parallel_limits_and_reuses_slots(tmp_path):
    status, events = _run_bounded_parallel(tmp_path, 2, ["a", "b", "c", "d"])

    assert status == "ok"
    assert sorted(e for e in events if e.startswith("end")) == [
        f"end {x}" for x in "abcd"
    ]
    running = peak = 0
    for event in events:
        running += 1 if event.startswith("start") else -1
        peak = max(peak, running)
    assert peak == 2


@pytest.mark.cpu_only
@pytest.mark.skipif(not _bash_supports_wait_n(), reason="needs bash >= 4.3")
def test_run_bounded_parallel_stops_running_items_when_a_final_item_fails(tmp_path):
    # Both items start at once, so the failure arrives in the drain phase.
    status, events = _run_bounded_parallel(
        tmp_path, 2, ["a", "b"], fail_item="b", ok_delay=3
    )

    assert status == "failed"
    assert "end a" not in events


@pytest.mark.cpu_only
@pytest.mark.skipif(not _bash_supports_wait_n(), reason="needs bash >= 4.3")
def test_run_bounded_parallel_reports_failure_and_stops_starting_items(tmp_path):
    status, events = _run_bounded_parallel(tmp_path, 1, ["a", "b", "c"], fail_item="b")

    assert status == "failed"
    assert "start c" not in events


@pytest.mark.cpu_only
@pytest.mark.skipif(not _bash_supports_wait_n(), reason="needs bash >= 4.3")
def test_run_bounded_parallel_does_not_start_items_after_a_finished_failure(tmp_path):
    # The pool never fills, so nothing waits on the item that failed at once:
    # only a check before each launch can notice it. The delay before each
    # launch guarantees that item has exited by the next one.
    status, events = _run_bounded_parallel(
        tmp_path, 16, ["bad", "ok1", "ok2"], fail_item="bad", launch_delay=True
    )

    assert status == "failed"
    assert events == ["start bad"]


@pytest.mark.cpu_only
def test_aot_script_overlaps_providers_in_private_package_copies():
    text = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "infra"
        / "task_test_jit_cache_package_build_import.sh"
    ).read_text()
    subprocess.run(
        [
            "bash",
            "-n",
            str(
                Path(__file__).resolve().parents[3]
                / "scripts"
                / "infra"
                / "task_test_jit_cache_package_build_import.sh"
            ),
        ],
        check=True,
    )
    assert "run_bounded_parallel" in text
    # Concurrent builds must not share the package dir `python -m build` writes to.
    assert 'cp -a flashinfer-jit-cache-provider "${provider_dir}"' in text
    # Reports are registered in the parent shell, not lost in the pool's subshells.
    registration = text.split("PROVIDER_BUILD_STARTED_AT")[0]
    assert "AOT_MEMORY_REPORT_FILES+=" in registration
    # The loop that registers the reports must walk the providers that get built.
    assert (
        'for provider_architecture in "${PROVIDER_ARCHITECTURE_LIST[@]}"; do\n'
        "    report_label="
    ) in registration
    assert "BUILD_ARCHITECTURE_LIST" not in text
    assert "AOT_PROVIDER_CONCURRENCY > MAX_JOBS" in text


def _stack_string(stack, libs=("base", "core", "cu12", "cu13")):
    """A ``cute_dsl_provider_version`` as an install of ``stack`` records it."""
    dsl = stack["nvidia-cutlass-dsl"]
    return ";".join(
        sorted(
            [
                f"apache-tvm-ffi=={stack['apache-tvm-ffi']}",
                f"nvidia-cutlass-dsl=={dsl}",
                *(f"nvidia-cutlass-dsl-libs-{lib}=={dsl}" for lib in libs),
            ]
        )
    )


def _cute_dsl_provider_wheel(
    tmp_path,
    validation,
    *,
    meta=None,
    manifest_extra=(),
    provider="sm103a",
    target=None,
):
    target = target or provider
    prefix = f"flashinfer_jit_cache/providers/{provider}"
    module = f"bf16_gemm_direct_{target}_cute_dsl"
    meta = meta or {
        "arch": target,
        "cute_dsl_provider_version": _stack_string(validation.provider_runtime_stack()),
        "source_sha256": "0" * 64,
    }
    manifest = {
        "schema_version": 1,
        "provider_id": provider,
        "distribution": f"flashinfer-jit-cache-{provider}",
        "version": "0.7.8+cu130",
        "cuda_architectures": [provider],
        "modules": sorted(["sampling", module, *manifest_extra]),
    }
    files = {
        f"{prefix}/manifest.json": json.dumps(manifest),
        f"{prefix}/jit_cache/sampling/sampling.so": "so",
        f"{prefix}/jit_cache/{module}/k0.o": "o",
        f"{prefix}/jit_cache/{module}/meta.json": json.dumps(meta),
    }
    wheel_path = tmp_path / "provider.whl"
    with zipfile.ZipFile(wheel_path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return validation.Wheel(
        path=wheel_path,
        distribution=f"flashinfer-jit-cache-{provider}",
        version="0.7.8+cu130",
        requirements=(),
        contents=tuple(sorted(files)),
        metadata_path="provider.dist-info/METADATA",
    )


def test_provider_validation_accepts_cute_dsl_modules(
    tmp_path, provider_validation_module
):
    validation = provider_validation_module
    wheel = _cute_dsl_provider_wheel(tmp_path, validation)
    with pytest.raises(ValueError, match="entry point"):
        # Module checks pass; the synthetic wheel has no entry points file.
        validation.validate_provider(wheel, "sm103a", "0.7.8+cu130")


@pytest.mark.cpu_only
def test_provider_runtime_stack_issues(provider_validation_module):
    validation = provider_validation_module
    stack = {"apache-tvm-ffi": "0.1.11", "nvidia-cutlass-dsl": "4.8.0"}
    assert validation.cute_dsl_stack_issues(_stack_string(stack), stack) == []
    # The 0.7.8.dev20261218 nightly objects, which vLLM / SGLang never load.
    nightly = _stack_string({"apache-tvm-ffi": "0.1.16", "nvidia-cutlass-dsl": "4.9.0"})
    issues = validation.cute_dsl_stack_issues(nightly, stack)
    assert "apache-tvm-ffi==0.1.16 (expected 0.1.11)" in issues
    assert "nvidia-cutlass-dsl-libs-cu13==4.9.0 (expected 4.8.0)" in issues
    # A libs package left at another version is as unloadable as the main one.
    mixed = _stack_string(stack).replace("libs-core==4.8.0", "libs-core==4.9.0")
    assert validation.cute_dsl_stack_issues(mixed, stack) == [
        "nvidia-cutlass-dsl-libs-core==4.9.0 (expected 4.8.0)"
    ]
    assert validation.cute_dsl_stack_issues("nvidia-cutlass-dsl==4.8.0", stack) == [
        "apache-tvm-ffi missing"
    ]
    duplicate = _stack_string(stack) + ";apache_tvm_ffi==0.1.16"
    assert validation.cute_dsl_stack_issues(duplicate, stack) == [
        "duplicate entry apache-tvm-ffi"
    ]


@pytest.mark.cpu_only
def test_provider_validation_rejects_engine_incompatible_cute_dsl_stack(
    tmp_path, provider_validation_module
):
    validation = provider_validation_module
    meta = {
        "arch": "sm103a",
        "cute_dsl_provider_version": _stack_string(
            {"apache-tvm-ffi": "0.1.16", "nvidia-cutlass-dsl": "4.9.0"}
        ),
        "source_sha256": "0" * 64,
    }
    wheel = _cute_dsl_provider_wheel(tmp_path, validation, meta=meta)
    with pytest.raises(ValueError, match="stack the serving engines cannot load"):
        validation.validate_provider(wheel, "sm103a", "0.7.8+cu130")


@pytest.mark.parametrize("case", ["wrong_arch", "unlisted"])
def test_provider_validation_rejects_bad_cute_dsl_modules(
    tmp_path, provider_validation_module, case
):
    validation = provider_validation_module
    if case == "wrong_arch":
        wheel = _cute_dsl_provider_wheel(
            tmp_path, validation, meta={"arch": "sm100a", "source_sha256": "x"}
        )
        match = "Invalid CuTe-DSL provider metadata"
    else:
        wheel = _cute_dsl_provider_wheel(tmp_path, validation, manifest_extra=["gone"])
        match = "manifest modules"
    with pytest.raises(ValueError, match=match):
        validation.validate_provider(wheel, "sm103a", "0.7.8+cu130")


@pytest.mark.cpu_only
def test_family_provider_validation_accepts_member_cute_dsl_modules(
    tmp_path, provider_validation_module
):
    # sm120f ships CuTe-DSL kernels compiled for sm120a (FAMILY_PROVIDER_TARGETS).
    validation = provider_validation_module
    wheel = _cute_dsl_provider_wheel(
        tmp_path, validation, provider="sm120f", target="sm120a"
    )
    with pytest.raises(ValueError, match="entry point"):
        # Module checks pass; the synthetic wheel has no entry points file.
        validation.validate_provider(wheel, "sm120f", "0.7.8+cu130")


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("provider", "target", "meta_arch", "match"),
    [
        # A foreign arch inside a family wheel.
        ("sm120f", "sm121a", None, "Unexpected provider CuTe-DSL object path"),
        # The family tag itself is not a CuTe-DSL compile target.
        ("sm120f", "sm120f", None, "Unexpected provider CuTe-DSL object path"),
        # A family member's dir in a non-family wheel.
        ("sm121a", "sm120a", None, "Unexpected provider CuTe-DSL object path"),
        # A member dir whose metadata names another arch.
        ("sm120f", "sm120a", "sm120f", "Invalid CuTe-DSL provider metadata"),
    ],
)
def test_family_provider_validation_rejects_other_cute_dsl_targets(
    tmp_path, provider_validation_module, provider, target, meta_arch, match
):
    validation = provider_validation_module
    meta = None
    if meta_arch is not None:
        meta = {
            "arch": meta_arch,
            "cute_dsl_provider_version": "nvidia-cutlass-dsl==4.8.0",
            "source_sha256": "0" * 64,
        }
    wheel = _cute_dsl_provider_wheel(
        tmp_path, validation, provider=provider, target=target, meta=meta
    )
    with pytest.raises(ValueError, match=match):
        validation.validate_provider(wheel, provider, "0.7.8+cu130")
