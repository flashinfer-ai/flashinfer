import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]

# These cases source the Linux CI helpers in scripts/infra/jit_cache_build_common.sh,
# which rely on POSIX tools that the bash shipped on native Windows lacks.
requires_posix_bash = pytest.mark.skipif(
    sys.platform == "win32", reason="sources Linux CI bash scripts"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


@pytest.fixture
def cuda_config_module():
    name = "_test_validate_cuda_versions"
    module = _load_module(name, REPO_ROOT / "ci" / "validate_cuda_versions.py")
    try:
        yield module
    finally:
        sys.modules.pop(name, None)


@pytest.fixture
def wheel_index_module():
    name = "_test_update_whl_index"
    module = _load_module(name, REPO_ROOT / "scripts" / "infra" / "update_whl_index.py")
    try:
        yield module
    finally:
        sys.modules.pop(name, None)


@pytest.fixture
def release_verifier_module():
    scripts_dir = REPO_ROOT / "scripts" / "infra"
    name = "_test_verify_jit_cache_provider_release"
    sys.path.insert(0, str(scripts_dir))
    module = _load_module(name, scripts_dir / "verify_jit_cache_provider_release.py")
    try:
        yield module
    finally:
        sys.modules.pop(name, None)
        sys.modules.pop("jit_cache_provider_validation", None)
        sys.path.remove(str(scripts_dir))


@pytest.mark.cpu_only
def test_provider_release_matrices_are_explicit(cuda_config_module):
    config = json.loads(
        (REPO_ROOT / "ci" / "cuda-versions.json").read_text(encoding="utf-8")
    )

    cuda_config_module.validate_cuda_config(config, REPO_ROOT)
    provider_matrix = cuda_config_module.build_jit_cache_provider_matrix(config)
    shim_matrix = cuda_config_module.build_jit_cache_shim_matrix(config)

    assert "jit_cache_wheel_format" not in config
    assert len(provider_matrix) == 42
    assert len(shim_matrix) == 6
    assert all(entry["provider_tag"].startswith("sm") for entry in provider_matrix)
    assert {
        (entry["cuda_label"], entry["cpu_architecture"])
        for entry in provider_matrix
        if entry["provider_tag"] == "sm121a"
    } == {("cu130", "aarch64"), ("cu134", "aarch64")}
    assert all(entry["provider_tag"] != "sm86" for entry in provider_matrix)


@pytest.mark.cpu_only
def test_provider_release_matrix_rejects_duplicate_architectures(
    cuda_config_module,
):
    config = json.loads(
        (REPO_ROOT / "ci" / "cuda-versions.json").read_text(encoding="utf-8")
    )
    invalid_config = deepcopy(config)
    invalid_config["jit_cache"][0]["x86_64_provider_architectures"].append("8.0")

    with pytest.raises(
        cuda_config_module.ConfigError, match="contains duplicate architectures"
    ):
        cuda_config_module.validate_cuda_config(invalid_config, REPO_ROOT)


@pytest.mark.cpu_only
@requires_posix_bash
def test_jit_cache_python_setup_hardens_incomplete_downloads(tmp_path):
    common_script = REPO_ROOT / "scripts" / "infra" / "jit_cache_build_common.sh"
    fake_python = tmp_path / "python"
    invocation_log = tmp_path / "python-invocations"
    fake_python.write_text(
        "#!/bin/bash\n"
        f'printf \'%s|%s|%s\\n\' "$*" "${{PIP_CONSTRAINT-unset}}" '
        f'"${{PIP_BUILD_CONSTRAINT-unset}}" >> "{invocation_log}"\n'
        'if [ "${1:-}" = "-c" ]; then\n'
        "  printf '%s\\n' 'torch==2.9.0+cu130'\n"
        "fi\n"
    )
    fake_python.chmod(0o755)
    script = f"""
set -euo pipefail
source "{common_script}"
export PIP_CONSTRAINT=/tmp/original-constraint
export PIP_BUILD_CONSTRAINT=/tmp/original-build-constraint
unset PIP_RETRIES PIP_RESUME_RETRIES PIP_DEFAULT_TIMEOUT
setup_jit_cache_python_build "{fake_python}" 13.0 cu130
test "${{PIP_RETRIES}}" = 10
test "${{PIP_RESUME_RETRIES}}" = 10
test "${{PIP_DEFAULT_TIMEOUT}}" = 120
cleanup_jit_cache_python_build
test "${{PIP_CONSTRAINT}}" = /tmp/original-constraint
test "${{PIP_BUILD_CONSTRAINT}}" = /tmp/original-build-constraint
"""

    subprocess.run(["bash", "-c", script], check=True)

    assert invocation_log.read_text().splitlines()[0] == (
        "-m pip install --upgrade pip>=26.2.1 build|unset|unset"
    )


@pytest.mark.cpu_only
@requires_posix_bash
@pytest.mark.parametrize("cuda_version", ["13.0", "130", "13.4", "134", "14.0"])
def test_sccache_uses_release_for_all_cuda_versions(cuda_version):
    common_script = REPO_ROOT / "scripts" / "infra" / "jit_cache_build_common.sh"
    script = f"""
set -euo pipefail
source "{common_script}"
install_released_sccache() {{ printf '%s %s' "$1" "$2"; }}
export CUDA_VERSION={cuda_version}
install_sccache "${{SCCACHE_VERSION}}" x86_64
printf ' %s %s' "${{FLASHINFER_SCCACHE_INSTALL_SOURCE}}" "${{FLASHINFER_SCCACHE_REVISION}}"
"""

    result = subprocess.run(
        ["bash", "-c", script], check=True, capture_output=True, text=True
    )

    assert result.stdout == "0.18.0 x86_64 github-release v0.18.0"


@pytest.mark.cpu_only
def test_pr_aot_matrix_waits_for_published_cuda_image_tag():
    workflow = (REPO_ROOT / ".github" / "workflows" / "pr-test-dispatch.yml").read_text(
        encoding="utf-8"
    )

    assert 'grep -q "^flashinfer/flashinfer-ci-${cuda}:" ci/docker-tags.yml' in workflow
    assert "AOT image not published" in workflow


@pytest.mark.cpu_only
def test_release_verifier_rejects_duplicate_wheel_distributions(
    monkeypatch, tmp_path, release_verifier_module
):
    wheel_type = release_verifier_module.Wheel
    for filename in ("shim-one.whl", "shim-two.whl"):
        (tmp_path / filename).touch()

    def fake_open(path):
        return wheel_type(
            path=path,
            distribution="flashinfer-jit-cache",
            version="0.6.16+cu130",
            requirements=(),
            contents=(),
            metadata_path="flashinfer_jit_cache-0.6.16.dist-info/METADATA",
        )

    monkeypatch.setattr(release_verifier_module.Wheel, "open", staticmethod(fake_open))

    with pytest.raises(ValueError, match="Duplicate wheel distribution"):
        release_verifier_module.load_wheels(tmp_path)


@pytest.mark.cpu_only
def test_release_verifier_requires_exact_provider_set(release_verifier_module):
    shim = release_verifier_module.Wheel(
        path=Path(
            "flashinfer_jit_cache-0.6.16+cu130-cp39-abi3-manylinux_2_28_x86_64.whl"
        ),
        distribution="flashinfer-jit-cache",
        version="0.6.16+cu130",
        requirements=(
            "flashinfer-jit-cache-sm80==0.6.16+cu130",
            "flashinfer-jit-cache-sm90a==0.6.16+cu130",
        ),
        contents=("flashinfer_jit_cache-0.6.16.dist-info/METADATA",),
        metadata_path="flashinfer_jit_cache-0.6.16.dist-info/METADATA",
    )

    release_verifier_module.validate_shim(
        shim,
        "0.6.16+cu130",
        {"sm80", "sm90a"},
        "manylinux_2_28_x86_64",
    )
    with pytest.raises(ValueError, match="do not match"):
        release_verifier_module.validate_shim(
            shim,
            "0.6.16+cu130",
            {"sm80", "sm90a", "sm120f"},
            "manylinux_2_28_x86_64",
        )

    with pytest.raises(ValueError, match="does not use manylinux_2_28_aarch64"):
        release_verifier_module.validate_shim(
            shim,
            "0.6.16+cu130",
            {"sm80", "sm90a"},
            "manylinux_2_28_aarch64",
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("filename", "expected_package"),
    [
        (
            "flashinfer_jit_cache_sm90a-0.6.16+cu130-cp39-abi3-manylinux_2_28_x86_64.whl",
            "flashinfer-jit-cache-sm90a",
        ),
        (
            "flashinfer_jit_cache_sm121a-0.6.16.dev20260909+cu134-cp39-abi3-manylinux_2_28_aarch64.whl",
            "flashinfer-jit-cache-sm121a",
        ),
    ],
)
def test_wheel_index_recognizes_provider_distributions(
    wheel_index_module, filename, expected_package
):
    info = wheel_index_module.get_package_info(Path(filename))

    assert info == {
        "package": expected_package,
        "version": filename.split("-")[1],
        "cuda": "130" if "+cu130" in filename else "134",
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("nightly", [False, True])
@pytest.mark.parametrize("untested", [False, True])
@pytest.mark.parametrize(
    ("filename", "index_path"),
    [
        ("flashinfer_python-0.7.2-py3-none-any.whl", "flashinfer-python"),
        ("flashinfer_cubin-0.7.2-py3-none-any.whl", "flashinfer-cubin"),
        (
            "flashinfer_jit_cache-0.7.2+cu130-py3-none-any.whl",
            "cu130/flashinfer-jit-cache",
        ),
        (
            "flashinfer_jit_cache_sm120f-0.7.2+cu130-py3-none-any.whl",
            "cu130/flashinfer-jit-cache-sm120f",
        ),
    ],
)
def test_wheel_index_adds_upload_times_without_duplicate_links(
    tmp_path, wheel_index_module, nightly, untested, filename, index_path
):
    """Add upload timestamps idempotently while keeping existing wheel rows."""
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / filename).write_bytes(b"wheel")
    assets = tmp_path / "release-assets.json"
    timestamp = "2026-10-01T12:34:56Z"
    assets.write_text(json.dumps([{"name": filename, "created_at": timestamp}]))
    output = tmp_path / "whl"
    index = output / ("nightly" if nightly else "") / index_path / "index.html"
    index.parent.mkdir(parents=True)
    digest = hashlib.sha256(b"wheel").hexdigest()
    url = f"https://example.com/v0.7.2/{filename}#sha256={digest}"
    existing_link = '<a href="https://example.com/old.whl">old.whl</a><br>\n'
    dated_link = (
        '<a href="https://example.com/dated.whl" data-upload-time="2026-09-01T00:00:00Z">'
        "dated.whl</a><br>\n"
    )
    index.write_text(
        existing_link + dated_link + f'<a href="{url}">{filename}</a><br>\n'
    )

    kwargs = dict(
        release_assets=str(assets),
        dist_dir=str(dist),
        output_dir=str(output),
        base_url="https://example.com",
        release_tag="v0.7.2",
        nightly=nightly,
        untested=untested,
    )
    wheel_index_module.update_index(**kwargs)

    content = index.read_text()
    assert existing_link in content
    assert dated_link in content
    marker = ' data-untested="true"' if untested else ""
    assert (
        f'<a href="{url}" data-upload-time="{timestamp}"{marker}>{filename}</a>'
        in content
    )
    assert content.count(f'href="{url}"') == 1

    wheel_index_module.update_index(**kwargs)
    assert index.read_text() == content


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "assets",
    [
        [],
        {"message": "Not Found"},
        [{"name": "flashinfer_python-0.7.2-py3-none-any.whl", "created_at": "invalid"}],
        [
            {
                "name": "flashinfer_python-0.7.2-py3-none-any.whl",
                "created_at": "2026-10-01T12:34:56",
            }
        ],
    ],
)
def test_wheel_index_rejects_missing_or_invalid_upload_times(
    tmp_path, wheel_index_module, assets
):
    """Fail before touching the output directory when asset timestamps are invalid."""
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "flashinfer_python-0.7.2-py3-none-any.whl").touch()
    metadata = tmp_path / "release-assets.json"
    metadata.write_text(json.dumps(assets))
    output = tmp_path / "whl"

    with pytest.raises(ValueError):
        wheel_index_module.update_index(
            release_assets=str(metadata), dist_dir=str(dist), output_dir=str(output)
        )

    assert not output.exists()


def _workflow(name: str) -> dict:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("caller", ["release.yml", "nightly-release-dispatch.yml"])
def test_release_workflows_share_build_pipeline(caller):
    """The wheel build lives once in release-build.yml; callers only publish."""
    jobs = _workflow(caller)["jobs"]
    shared = "flashinfer-ai/flashinfer/.github/workflows/release-build.yml@main"

    assert jobs["build"]["uses"] == shared
    # Builds moved into the shared workflow must not be redefined in a caller.
    assert not any(name.startswith("build-flashinfer") for name in jobs)
    assert "validate-flashinfer-jit-cache-providers" not in jobs
    assert "build" in jobs["create-release"]["needs"]


def test_release_build_workflow_defines_expected_jobs():
    workflow = _workflow("release-build.yml")
    # PyYAML parses the bare `on:` key as boolean True.
    inputs = workflow.get("on", workflow.get(True))["workflow_call"]["inputs"]

    assert {"ref", "repository", "dev_suffix", "wheel_version"} <= set(inputs)
    assert set(workflow["jobs"]) == {
        "authorize",
        "setup",
        "build-flashinfer-python",
        "build-flashinfer-cubin",
        "build-flashinfer-jit-cache-provider",
        "build-flashinfer-jit-cache-shim",
        "validate-flashinfer-jit-cache-providers",
    }


def test_shim_builds_on_runner_without_builder_image():
    """The metadata-only shim must not pay for the builder image or torch."""
    steps = _workflow("release-build.yml")["jobs"]["build-flashinfer-jit-cache-shim"][
        "steps"
    ]
    checkout = next(step for step in steps if step.get("name") == "Checkout code")
    build = next(step for step in steps if step.get("name") == "Build shim wheel")

    assert "submodules" not in checkout["with"]
    assert any(
        str(step.get("uses", "")).startswith("actions/setup-python@") for step in steps
    )
    assert 'bash "${INFRA_DIR}/build_jit_cache_shim_wheel.sh"' in build["run"]
    assert "DOCKER_IMAGE" not in build["env"]
    assert "PYTORCH_INDEX" not in build["env"]


def test_release_pr_dry_run_watches_shared_workflow():
    release = _workflow("release.yml")
    paths = release.get("on", release.get(True))["pull_request"]["paths"]

    assert ".github/workflows/release-build.yml" in paths


@pytest.mark.cpu_only
@requires_posix_bash
@pytest.mark.parametrize(
    ("workflow_name", "tests_passed"),
    [
        ("release.yml", True),
        ("nightly-release-dispatch.yml", True),
        ("nightly-release-dispatch.yml", False),
    ],
)
def test_release_workflows_index_paginated_assets(
    tmp_path, workflow_name, tests_passed
):
    """Run the workflow wheel-index step across two mocked asset pages and error exit."""
    workflow = _workflow(workflow_name)
    steps = workflow["jobs"]["update-wheel-index"]["steps"]
    if workflow_name == "release.yml":
        checkout = next(
            step for step in steps if step.get("name") == "Checkout flashinfer repo"
        )
        assert checkout["with"]["ref"] == "${{ github.sha }}"

    step = next(step for step in steps if step.get("name") == "Update wheel index")
    work_dir = tmp_path / "work"
    dist = work_dir / "dist"
    dist.mkdir(parents=True)
    (work_dir / "scripts").symlink_to(REPO_ROOT / "scripts")
    page_one_wheel = "flashinfer_python-0.7.2-py3-none-any.whl"
    page_two_wheel = "flashinfer_cubin-0.7.2-py3-none-any.whl"
    page_one_time = "2026-10-01T12:00:00Z"
    page_two_time = "2026-10-01T12:05:00Z"
    (dist / page_one_wheel).write_bytes(b"python-wheel")
    (dist / page_two_wheel).write_bytes(b"cubin-wheel")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "python3").symlink_to(sys.executable)
    pages_file = tmp_path / "pages.json"
    pages_file.write_text(
        json.dumps(
            [
                [{"name": page_one_wheel, "created_at": page_one_time}],
                [{"name": page_two_wheel, "created_at": page_two_time}],
            ]
        ),
        encoding="utf-8",
    )
    fake_gh = fake_bin / "gh"
    fake_gh.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "repo = os.environ['EXPECTED_REPO']\n"
        "tag = os.environ['RELEASE_TAG']\n"
        "if args == ['api', f'repos/{repo}/releases/tags/{tag}', '--jq', '.id']:\n"
        "    print('42')\n"
        "elif args == ['api', '--paginate', f'repos/{repo}/releases/42/assets?per_page=100']:\n"
        "    assert not sys.stdout.isatty()\n"
        "    if os.environ.get('FAIL_PAGE_TWO') == '1':\n"
        "        sys.exit(1)\n"
        f"    pages = json.loads(open({str(pages_file)!r}, encoding='utf-8').read())\n"
        "    assert len(pages) == 2\n"
        "    print(json.dumps([asset for page in pages for asset in page]))\n"
        "else:\n"
        "    raise SystemExit(f'unexpected gh invocation: {args}')\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)

    repo = workflow.get("env", {}).get(
        "NIGHTLY_RELEASE_REPOSITORY", "flashinfer-ai/flashinfer"
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "GH_TOKEN": "test-token",
        "GITHUB_REPOSITORY": "flashinfer-ai/flashinfer",
        "NIGHTLY_RELEASE_REPOSITORY": repo,
        "EXPECTED_REPO": repo,
        "RELEASE_TAG": "v0.7.2" if workflow_name == "release.yml" else "nightly",
        "TESTS_PASSED": "true" if tests_passed else "false",
    }

    failing_env = {**env, "FAIL_PAGE_TWO": "1"}
    failed = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", step["run"]],
        cwd=work_dir,
        env=failing_env,
        capture_output=True,
        text=True,
    )
    assert failed.returncode != 0
    assert not (work_dir / "flashinfer-whl").exists()

    subprocess.run(
        ["bash", "-eo", "pipefail", "-c", step["run"]],
        cwd=work_dir,
        env=env,
        check=True,
    )

    index_root = work_dir / "flashinfer-whl"
    if workflow_name == "nightly-release-dispatch.yml":
        index_root = index_root / "nightly"
    python_index = (index_root / "flashinfer-python" / "index.html").read_text(
        encoding="utf-8"
    )
    cubin_index = (index_root / "flashinfer-cubin" / "index.html").read_text(
        encoding="utf-8"
    )
    marker = "" if tests_passed else ' data-untested="true"'
    assert (
        f'data-upload-time="{page_one_time}"{marker}>{page_one_wheel}</a>'
        in python_index
    )
    assert (
        f'data-upload-time="{page_two_time}"{marker}>{page_two_wheel}</a>'
        in cubin_index
    )
