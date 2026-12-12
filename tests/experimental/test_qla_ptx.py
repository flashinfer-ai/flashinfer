# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Validate the integrated prefill backend against the independent reference."""

import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).absolute().parents[2]
NAME = "qla_ptx"
spec = importlib.util.spec_from_file_location(
    "official_backend_benchmark", ROOT / "benchmarks/bench_qla_ptx.py"
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.mark.parametrize("heads", [0, 3, 6])
@pytest.mark.parametrize("seq", [5, 6, 12])
def test_official_configuration(heads, seq):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        pytest.skip("Qualified for B300 SM103 with 148 SMs")
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    torch.manual_seed(42)
    official = bench.load(bench.SOURCE, "official_gdn_shapes")
    hq, hv, d, _label = official.HEAD_CONFIGS[heads]
    ends, _label = official.SEQ_CONFIGS[seq]
    q, k, v, g, beta, state, cu, maximum = bench.make_inputs(ends, hq, hv, d)
    actual, final = chunk_gated_delta_rule(
        q, k, v, g, beta, None, state, True, cu, False, backend=NAME, max_seqlen=maximum
    )
    reference = bench.load(bench.REFERENCE, "independent_gdn_reference")
    lengths = [b - a for a, b in zip((0, *ends[:-1]), ends, strict=True)]
    expected, expected_state = reference.blockwise_delta_rule(
        q.float(),
        k.float(),
        v.float(),
        lengths,
        alpha=g,
        beta=beta,
        initial_state=state.transpose(-1, -2).contiguous(),
        scale_factor=d**-0.5,
    )
    assert torch.isfinite(actual).all() and torch.isfinite(final).all()
    assert bench.rel_l2(actual, expected) <= 0.005
    assert bench.rel_l2(final, expected_state.transpose(-1, -2)) <= 0.005


def test_cpu_rejected_before_kernel_loading():
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    q = torch.zeros(16, 2, 128, dtype=torch.float16)
    v = torch.zeros(16, 8, 128, dtype=torch.float16)
    gate = torch.ones(16, 8)
    state = torch.zeros(1, 8, 128, 128)
    with pytest.raises(ValueError, match="CUDA"):
        chunk_gated_delta_rule(
            q,
            q,
            v,
            gate,
            gate,
            initial_state=state,
            cu_seqlens=torch.tensor([0, 16]),
            backend=NAME,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tokens", [2048, 8192])
def test_graph_replay_and_output_buffers(dtype, tokens):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        pytest.skip("Qualified for B300 SM103 with 148 SMs")
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    torch.manual_seed(47)
    q = torch.randn(tokens, 2, 128, device="cuda", dtype=dtype) / 12
    k = torch.nn.functional.normalize(torch.randn_like(q).float(), dim=-1).to(dtype)
    v = torch.randn(tokens, 8, 128, device="cuda", dtype=dtype)
    gate = torch.full((tokens, 8), 0.95, device="cuda")
    beta = torch.rand_like(gate)
    initial = torch.randn(1, 8, 128, 128, device="cuda") * 0.01
    saved = initial.clone()
    cu = torch.tensor([0, tokens], dtype=torch.int64, device="cuda")
    out, state = torch.empty_like(v), torch.empty_like(initial)

    def run():
        return chunk_gated_delta_rule(
            q,
            k,
            v,
            gate,
            beta,
            initial_state=initial,
            output_final_state=False,
            cu_seqlens=cu,
            max_seqlen=tokens,
            output=out,
            output_state=state,
            backend=NAME,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert run().data_ptr() == out.data_ptr()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    q.mul_(0.5)
    graph.replay()
    expected, expected_state = chunk_gated_delta_rule(
        q,
        k,
        v,
        gate,
        beta,
        initial_state=initial,
        output_final_state=True,
        cu_seqlens=cu,
        max_seqlen=tokens,
        backend="flashinfer",
    )
    assert captured.data_ptr() == out.data_ptr()
    graph_out, graph_state = out.clone(), state.clone()
    run()
    torch.testing.assert_close(out, graph_out, atol=0, rtol=0)
    torch.testing.assert_close(state, graph_state, atol=0, rtol=0)
    reference = bench.load(bench.REFERENCE, "graph_gdn_reference")
    ref_out, ref_state = reference.blockwise_delta_rule(
        q.float(),
        k.float(),
        v.float(),
        [tokens],
        alpha=gate,
        beta=beta,
        initial_state=initial.transpose(-1, -2).contiguous(),
        scale_factor=128**-0.5,
    )
    for observed in (out, expected):
        assert bench.rel_l2(observed, ref_out) <= 0.005
    for observed in (state, expected_state):
        assert bench.rel_l2(observed, ref_state.transpose(-1, -2)) <= 0.005
    torch.testing.assert_close(initial, saved, atol=0, rtol=0)


def test_exported_resource_integrity():
    import hashlib
    import json
    from zipfile import ZIP_DEFLATED, ZipFile

    from flashinfer.experimental.qla_ptx._runtime import load_ptx

    package = ROOT / "flashinfer/experimental" / NAME
    manifest = json.loads((package / "manifest.json").read_text())
    assert manifest["complete"] and manifest["bindings"]
    for record in manifest["bindings"].values():
        assert hashlib.sha256(load_ptx(record)).hexdigest() == record["ptx_sha256"]
        launcher = package / record["shim"]
        assert (
            hashlib.sha256(launcher.read_bytes()).hexdigest() == record["shim_sha256"]
        )
    assert (package / "ptx/kernels.zip").stat().st_size < 5 * 1024**2
    with ZipFile(package / "ptx/kernels.zip") as archive:
        members = archive.infolist()
        assert len(members) == len({entry.filename for entry in members}) == 188
        assert {entry.filename for entry in members} == {
            record["ptx"] for record in manifest["bindings"].values()
        }
        assert all(entry.compress_type == ZIP_DEFLATED for entry in members)
    assert manifest["launcher_variants"] == 30
    assert {r["launcher_variant"] for r in manifest["bindings"].values()} == set(
        range(30)
    )
    assert {r["shim"] for r in manifest["bindings"].values()} == {"ptx/launcher.cpp"}
    assert not list((package / "ptx").glob("*.ptx"))
    assert list((package / "ptx").glob("*.cpp")) == [package / "ptx/launcher.cpp"]


def test_corrupt_archived_program_is_rejected(tmp_path, monkeypatch):
    from zipfile import ZipFile

    from flashinfer.experimental.qla_ptx import _runtime

    record = next(iter(_runtime.records().values()))
    (tmp_path / "ptx").mkdir()
    with ZipFile(tmp_path / "ptx/kernels.zip", "w") as archive:
        archive.writestr(record["ptx"], b"corrupted PTX")
    monkeypatch.setattr(_runtime, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="Artifact digest mismatch"):
        _runtime.load_ptx(record)
