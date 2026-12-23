# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import hashlib
from pathlib import Path
import shutil
import sys

import pytest

from flashinfer.artifacts import ArtifactPath, CheckSumHash
from flashinfer.jit import core, cubin_loader, env, fused_moe, moe_utils
from flashinfer.jit.gemm import core as gemm

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif(sys.platform == "win32", reason="Windows uses header overlays"),
]

EXPORT = Path("flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export")
HEADERS = fused_moe.BMM_EXPORT_HEADERS
BMM = ("TRTLLM_GEN_BMM", EXPORT, HEADERS)
GEMM = (
    "TRTLLM_GEN_GEMM",
    Path("flashinfer/trtllm/gemm/trtllmGen_gemm_export"),
    gemm.GEMM_EXPORT_HEADERS,
)
MODULES = {
    moe_utils.gen_moe_utils_module: BMM,
    fused_moe.gen_trtllm_gen_fused_moe_sm100_module: BMM,
    fused_moe.gen_trtllm_gen_routing_module: BMM,
    gemm.gen_trtllm_gen_gemm_module: GEMM,
    gemm.gen_trtllm_low_latency_gemm_module: GEMM,
}


def _write_artifacts(cubins, tag, module=BMM):
    artifact, export, headers = module
    root = cubins / getattr(ArtifactPath, artifact)
    files = {
        f"include/{export.name}/{name}": f"// {tag}:{name}\n".encode()
        for name in headers
    }
    # One Blackwell entry for the fused MoE manifest filter.
    files["include/flashinferMetaInfo.h"] = b"""\
static constexpr size_t tllmGenBatchedGemmListLen = 1;
static const batchedGemm::BatchedGemmConfig tllmGenBatchedGemmList[] = {
{nullptr, 0, 1, "bmm_a_sm100f", 512, "hash_a", "", nullptr, nullptr, nullptr, 0, { 1
 }, gemm::SmVersion::Sm100f},
};
"""
    lines = []
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
    checksums = "".join(lines).encode()
    (root / "checksums.txt").write_bytes(checksums)
    return checksums


@pytest.fixture
def build(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLASHINFER_NO_DOWNLOAD", "1")
    monkeypatch.setattr(
        core.current_compilation_context, "TARGET_CUDA_ARCHS", {(10, "0a")}
    )
    monkeypatch.setattr(core, "jit_spec_registry", core.JitSpecRegistry())

    def run(
        cubins,
        generated,
        *,
        generate=moe_utils.gen_moe_utils_module,
        tag="v1",
        corrupt=False,
    ):
        artifact, export, headers = MODULES[generate]
        checksums = _write_artifacts(cubins, tag, MODULES[generate])
        monkeypatch.setattr(env, "FLASHINFER_GEN_SRC_DIR", generated)
        monkeypatch.setattr(env, "FLASHINFER_CUBIN_DIR", cubins)
        monkeypatch.setattr(cubin_loader, "FLASHINFER_CUBIN_DIR", cubins)
        monkeypatch.setattr(
            CheckSumHash, artifact, hashlib.sha256(checksums).hexdigest()
        )
        if corrupt:
            # Exercise the explicit source check even with download checks disabled.
            monkeypatch.setenv("FLASHINFER_CUBIN_CHECKSUM_DISABLED", "1")
            root = cubins / getattr(ArtifactPath, artifact) / "include" / export.name
            (root / headers[0]).write_bytes(b"corrupt")
        return checksums, generate()

    return run


def _link(generated, spec, export):
    if spec.name != "moe_utils":
        generated = generated / "trtllm_export" / spec.name
    return generated / export


@pytest.mark.parametrize("generate", MODULES)
def test_relative_workspace(build, tmp_path, generate):
    _, export, headers = MODULES[generate]
    generated = Path("relative/cache/generated")
    checksums, spec = build(tmp_path / "cubins", generated, generate=generate)
    link = _link(generated, spec, export)
    assert link.is_symlink()
    cubin_loader.verify_symlinked_headers(link, headers, checksums)


@pytest.mark.parametrize("generate", MODULES)
def test_export_survives_other_venv_removal(build, tmp_path, generate):
    _, export, headers = MODULES[generate]
    generated = tmp_path / "generated"
    a, b = tmp_path / "a", tmp_path / "b"
    checksums, spec = build(a, generated, generate=generate)
    link = _link(generated, spec, export)
    first = link.resolve(strict=True)
    build(b, generated, generate=generate)
    shutil.rmtree(b)
    # A reads the shared include path after B's environment has gone away.
    cubin_loader.verify_symlinked_headers(link, headers, checksums)
    assert link.is_symlink() and link.resolve() == first
    assert first.is_relative_to(generated.resolve())
    shutil.rmtree(a)
    cubin_loader.verify_symlinked_headers(link, headers, checksums)


@pytest.mark.parametrize("generate", MODULES)
def test_export_revision_switch_changes_include_path(build, tmp_path, generate):
    _, export, headers = MODULES[generate]

    def revision(tag):
        checksums, spec = build(
            tmp_path / "cubins", tmp_path / "generated", generate=generate, tag=tag
        )
        # Select the first matching -I directory, as the compiler would.
        root = next(p for p in spec.extra_include_dirs if (p / export).is_dir())
        return root, checksums

    a, a_sums = revision("A")
    b, b_sums = revision("B")
    assert a != b
    cubin_loader.verify_symlinked_headers(a / export, headers, a_sums)
    # Returning to A must change Ninja's command even though A's files are older.
    assert revision("A")[0] == a
    cubin_loader.verify_symlinked_headers(b / export, headers, b_sums)


@pytest.mark.parametrize("generate", MODULES)
def test_corrupt_source_keeps_working_link(build, tmp_path, generate):
    _, export, headers = MODULES[generate]
    generated = tmp_path / "generated"
    checksums, spec = build(tmp_path / "good", generated, generate=generate)
    link = _link(generated, spec, export)
    original = link.resolve()
    with pytest.raises(RuntimeError, match="wrong checksum"):
        build(tmp_path / "bad", generated, generate=generate, corrupt=True)
    assert link.resolve() == original
    cubin_loader.verify_symlinked_headers(link, headers, checksums)


def test_repoint_keeps_old_link_until_replacement(tmp_path, monkeypatch):
    link, old, new = (tmp_path / name for name in ("link", "old", "new"))
    old.mkdir()
    new.mkdir()
    cubin_loader.ensure_symlink(link, old)
    symlink_to = Path.symlink_to

    def create(path, target):
        # Observe the reader-visible path just before the new link is created.
        assert link.resolve(strict=True) == old
        symlink_to(path, target)

    monkeypatch.setattr(Path, "symlink_to", create)
    cubin_loader.ensure_symlink(link, new)
    assert link.resolve(strict=True) == new


def test_verification_uses_one_target_during_switch(build, tmp_path, monkeypatch):
    generated = tmp_path / "generated"
    link = generated / EXPORT
    checksums, _ = build(tmp_path / "a", generated)
    old = link.resolve()
    updated, _ = build(tmp_path / "b", generated, tag="v2")
    new = link.resolve()
    assert new != old
    cubin_loader.ensure_symlink(link, old)
    get_hash = cubin_loader.get_meta_hash

    def switch_after_first(data, name):
        if name == HEADERS[1]:
            cubin_loader.ensure_symlink(link, new)
        return get_hash(data, name)

    with monkeypatch.context() as m:
        m.setattr(cubin_loader, "get_meta_hash", switch_after_first)
        cubin_loader.verify_symlinked_headers(link, HEADERS, checksums)
    assert link.resolve() == new
    cubin_loader.verify_symlinked_headers(link, HEADERS, updated)


@pytest.mark.parametrize("kind", ["dangling", "file", "directory"])
def test_replace_stale_entry(tmp_path, kind):
    link, target = tmp_path / "link", tmp_path / "target"
    target.mkdir()
    if kind == "dangling":
        link.symlink_to(tmp_path / "missing")
    elif kind == "file":
        link.touch()
    else:
        link.mkdir()
        (link / "old.h").touch()
    cubin_loader.ensure_symlink(link, target)
    assert link.is_symlink() and link.resolve() == target


@pytest.mark.parametrize("name", ["../escape.h", "/absolute.h"])
def test_stage_rejects_invalid_paths(tmp_path, name):
    with pytest.raises(ValueError, match="Invalid export header relative path"):
        cubin_loader.stage_export_headers(tmp_path, [name], tmp_path / "generated")
    with pytest.raises(ValueError, match="Invalid export header include prefix"):
        cubin_loader.stage_export_headers(
            tmp_path, ["file.h"], tmp_path / "generated", include_prefix=name
        )
