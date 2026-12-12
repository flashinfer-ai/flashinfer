# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Run the unchanged official QSA suite through the explicit backend."""

import importlib.util
from functools import wraps
from pathlib import Path

import pytest
import torch

NAME = "qsa_ptx"
ROOT = Path(__file__).absolute().parents[2]
spec = importlib.util.spec_from_file_location(
    "official_qsa_tests", ROOT / "tests/attention/test_qsa.py"
)
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)


@pytest.fixture
def supported_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        pytest.skip("Qualified for B300 SM103 with 148 SMs")


@pytest.fixture(autouse=True)
def select_backend(monkeypatch):
    import flashinfer

    def select(original):
        @wraps(original)
        def call(*args, **kwargs):
            return original(*args, **kwargs, backend=NAME)

        return call

    for name in ("qsa_forward", "qsa_indexed_forward"):
        monkeypatch.setattr(flashinfer, name, select(getattr(flashinfer, name)))


for name in (
    "test_bitmap_forward",
    "test_indexed_forward",
    "test_changed_selection_replay",
    "test_invalid_inputs",
    "test_trace_contracts",
):
    globals()[name] = getattr(official, name)


def test_exported_resource_integrity():
    import hashlib
    import json

    package = ROOT / "flashinfer/experimental" / NAME
    manifest = json.loads((package / "manifest.json").read_text())
    assert manifest["complete"] and manifest["bindings"]
    for record in manifest["bindings"].values():
        for resource, digest in (("ptx", "ptx_sha256"), ("shim", "shim_sha256")):
            path = package / record[resource]
            assert (
                path.is_file()
                and hashlib.sha256(path.read_bytes()).hexdigest() == record[digest]
            )


@pytest.mark.parametrize(
    "lengths,heads,indexed",
    [
        ((1, 7, 33), 12, False),
        ((37, 59), 24, False),
        ((129, 171, 201), 12, False),
        ((1, 7, 33), 12, True),
        ((129, 171, 201), 12, True),
    ],
)
def test_selection_metadata_variants(supported_gpu, lengths, heads, indexed):
    import flashinfer

    data = official._inputs(lengths=lengths, heads=heads)
    # Move each lower bound forward while retaining its packed sequence.
    data["lo"] += (data["hi"] - data["lo"]) // 3
    for selected in (False, True):
        data["sel_blocks"].fill_(int(selected))
        if indexed:
            indices = official._indices(data)
            groups = indices.view(indices.shape[0], -1, 4)
            order = torch.randperm(groups.shape[1], device=indices.device)
            indices = groups[:, order].reshape(indices.shape).contiguous()
            actual = flashinfer.qsa_indexed_forward(
                data["q"], data["k"], data["v"], indices, scale=-0.1
            )
        else:
            actual = flashinfer.qsa_forward(**data, scale=-0.1)
        expected = official._reference(data, -0.1)
        for observed, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(observed, reference, atol=0.02, rtol=0.02)
