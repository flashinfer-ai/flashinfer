# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""JIT source/header resolution in packaged installs vs. raw source checkouts."""

import pytest

from flashinfer.jit import env as jit_env


@pytest.mark.cpu_only
def test_resolve_package_or_repo_dir_prefers_packaged_data(tmp_path):
    repo_root = tmp_path / "repo"
    package_root = repo_root / "flashinfer"
    packaged_csrc = package_root / "data" / "csrc"
    repo_csrc = repo_root / "csrc"
    repo_include = repo_root / "include"

    packaged_csrc.mkdir(parents=True)
    repo_csrc.mkdir(parents=True)
    repo_include.mkdir(parents=True)

    resolved = jit_env._resolve_package_or_repo_dir(
        "csrc", "csrc", package_root=package_root
    )
    assert resolved == packaged_csrc


@pytest.mark.cpu_only
def test_resolve_package_or_repo_dir_falls_back_to_source_checkout(tmp_path):
    repo_root = tmp_path / "worktree"
    package_root = repo_root / "flashinfer"
    package_root.mkdir(parents=True)
    (repo_root / "csrc").mkdir()
    (repo_root / "include").mkdir()
    (repo_root / "3rdparty" / "cutlass" / "include").mkdir(parents=True)
    (repo_root / "3rdparty" / "spdlog" / "include").mkdir(parents=True)
    (repo_root / "3rdparty" / "cccl" / "cub").mkdir(parents=True)

    assert (
        jit_env._resolve_package_or_repo_dir("csrc", "csrc", package_root=package_root)
        == repo_root / "csrc"
    )
    assert (
        jit_env._resolve_package_or_repo_dir(
            "include", "include", package_root=package_root
        )
        == repo_root / "include"
    )
    assert (
        jit_env._resolve_package_or_repo_dir(
            "cutlass/include", "3rdparty/cutlass/include", package_root=package_root
        )
        == repo_root / "3rdparty" / "cutlass" / "include"
    )
    assert (
        jit_env._resolve_package_or_repo_dir(
            "spdlog/include", "3rdparty/spdlog/include", package_root=package_root
        )
        == repo_root / "3rdparty" / "spdlog" / "include"
    )
    assert (
        jit_env._resolve_package_or_repo_dir(
            "cccl/cub", "3rdparty/cccl/cub", package_root=package_root
        )
        == repo_root / "3rdparty" / "cccl" / "cub"
    )
    # Uninitialized third-party subdirectory keeps the canonical data/ path.
    assert (
        jit_env._resolve_package_or_repo_dir(
            "cutlass/tools/util/include",
            "3rdparty/cutlass/tools/util/include",
            package_root=package_root,
        )
        == package_root / "data" / "cutlass" / "tools" / "util" / "include"
    )


@pytest.mark.cpu_only
def test_resolve_package_or_repo_dir_ignores_unrelated_site_packages_dirs(tmp_path):
    site_packages = tmp_path / "site-packages"
    package_root = site_packages / "flashinfer"
    package_root.mkdir(parents=True)
    # Another package might create site-packages/include without a FlashInfer checkout.
    (site_packages / "include").mkdir()

    assert (
        jit_env._resolve_package_or_repo_dir(
            "include", "include", package_root=package_root
        )
        == package_root / "data" / "include"
    )
