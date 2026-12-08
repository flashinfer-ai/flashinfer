from __future__ import annotations

from pathlib import Path

import build_utils
import pytest

_HEADER_REL = Path(
    "include/cutlass/gemm/kernel/sm103_blockscaled_gemm_tma_warpspecialized.hpp"
)


def _write_header(tmp_path: Path, content: bytes) -> Path:
    header = tmp_path / _HEADER_REL
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_bytes(content)
    return header


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_apply_cutlass_patches_rewrites_two_arg_constructor(
    tmp_path: Path, newline: bytes
) -> None:
    content = (
        b"    epi_load_pipeline_params.initializing_warp = 4;\n"
        b"    EpiLoadPipeline epi_load_pipeline(shared_storage.pipelines.epi_load, epi_load_pipeline_params);\n"
    ).replace(b"\n", newline)
    header = _write_header(tmp_path, content)

    build_utils.apply_cutlass_patches(tmp_path)

    expected = (
        b"    epi_load_pipeline_params.initializing_warp = 4;\n"
        b"    EpiLoadPipeline epi_load_pipeline(\n"
        b"        shared_storage.pipelines.epi_load,\n"
        b"        epi_load_pipeline_params,\n"
        b"        cute::bool_constant<!IsNoSmemEpilogue>{});\n"
    ).replace(b"\n", newline)
    assert header.read_bytes() == expected

    # Idempotent on second call.
    build_utils.apply_cutlass_patches(tmp_path)
    assert header.read_bytes() == expected


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_apply_cutlass_patches_accepts_upstream_v49_two_line_constructor(
    tmp_path: Path, newline: bytes
) -> None:
    content = (
        b"    // The no-smem epilogue has a 0-stage load pipeline, so there are no barriers to initialize.\n"
        b"    EpiLoadPipeline epi_load_pipeline(shared_storage.pipelines.epi_load, epi_load_pipeline_params,\n"
        b"                                      cute::bool_constant<!IsNoSmemEpilogue>{});\n"
    ).replace(b"\n", newline)
    header = _write_header(tmp_path, content)

    build_utils.apply_cutlass_patches(tmp_path)

    assert header.read_bytes() == content


def test_apply_cutlass_patches_rejects_unexpected_constructor(tmp_path: Path) -> None:
    content = b"    EpiLoadPipeline epi_load_pipeline(shared_storage.pipelines.epi_load, other_params);\n"
    _write_header(tmp_path, content)

    with pytest.raises(RuntimeError, match="Expected original or patched SM103"):
        build_utils.apply_cutlass_patches(tmp_path)
