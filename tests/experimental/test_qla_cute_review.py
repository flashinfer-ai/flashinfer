# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Regressions for scale, decay, context ownership and dependency ordering."""

import math

import pytest
import torch


@pytest.fixture(autouse=True)
def require_b300():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        pytest.skip("Qualified for B300 SM103 with 148 SMs")


def sparse_inputs(tokens, dtype):
    q = torch.zeros(tokens, 1, 128, dtype=dtype, device="cuda")
    q[:, :, 0] = 1
    return q, q.clone(), torch.zeros_like(q)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_zero_scale_uses_default(dtype):
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    q, k, v = sparse_inputs(64, dtype)
    v[:, :, 0] = 1
    gate = torch.ones(64, 1, device="cuda")
    offsets = torch.tensor([0, 64], device="cuda", dtype=torch.int64)
    options = dict(output_final_state=True, cu_seqlens=offsets, backend="qla_cute")
    expected = chunk_gated_delta_rule(q, k, v, gate, gate, scale=None, **options)
    actual = chunk_gated_delta_rule(q, k, v, gate, gate, scale=0.0, **options)
    assert expected[0].abs().max() > 0
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, reference, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("first_gate", [-(2.0**30), -1.0e30])
def test_large_log_gate_preserves_local_decay(dtype, first_gate):
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    q, k, v = sparse_inputs(2, dtype)
    v[0, 0, 0] = 1
    gate = torch.tensor([[first_gate], [-1.0]], device="cuda")
    beta = torch.tensor([[1.0], [0.0]], device="cuda")
    offsets = torch.tensor([0, 2], device="cuda", dtype=torch.int64)
    output, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        gate,
        beta,
        output_final_state=True,
        cu_seqlens=offsets,
        gate_domain="log",
        backend="qla_cute",
    )
    expected = torch.zeros_like(output)
    expected[:, 0, 0] = torch.tensor([1.0, math.exp(-1.0)], device="cuda") / math.sqrt(
        128
    )
    expected_state = torch.zeros_like(state)
    expected_state[0, 0, 0, 0] = math.exp(-1.0)
    torch.testing.assert_close(output.float(), expected.float(), atol=1e-4, rtol=0.005)
    torch.testing.assert_close(state, expected_state, atol=1e-4, rtol=0.005)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("gate_domain", ["linear", "log"])
def test_nan_gate_propagates(dtype, gate_domain):
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    q, k, v = sparse_inputs(2560, dtype)
    v[:, :, 0] = 1
    gate = torch.full((2560, 1), 1.0 if gate_domain == "linear" else 0.0, device="cuda")
    gate[32] = float("nan")
    beta = torch.full_like(gate, 0.5)
    offsets = torch.tensor([0, 2560], device="cuda", dtype=torch.int64)
    for backend in ("flashinfer", "qla_cute"):
        output, state = chunk_gated_delta_rule(
            q,
            k,
            v,
            gate,
            beta,
            output_final_state=True,
            cu_seqlens=offsets,
            gate_domain=gate_domain,
            backend=backend,
        )
        assert not torch.isfinite(output).all(), backend
        assert not torch.isfinite(state).all(), backend


@pytest.mark.parametrize("first_gate", [1.0 / 32, 1.0])
def test_fp16_update_stays_finite(first_gate):
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    q, k, v = sparse_inputs(64, torch.float16)
    v[-1, 0, 0] = 4096
    gate = torch.ones(64, 1, device="cuda")
    gate[0] = first_gate
    beta = torch.zeros_like(gate)
    beta[-1] = 1
    offsets = torch.tensor([0, 64], device="cuda", dtype=torch.int64)
    output, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        gate,
        beta,
        output_final_state=True,
        cu_seqlens=offsets,
        backend="qla_cute",
    )
    assert torch.isfinite(output).all() and torch.isfinite(state).all()
    expected_state = torch.zeros_like(state)
    expected_state[0, 0, 0, 0] = 4096
    torch.testing.assert_close(state, expected_state, atol=0, rtol=0)
    expected = torch.zeros_like(output)
    expected[-1, 0, 0] = 4096 / math.sqrt(128)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)


def test_fp16_next_chunk_stays_finite():
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    q, k, v = sparse_inputs(128, torch.float16)
    gate = torch.ones(128, 1, device="cuda")
    gate[0] = 0.625
    beta = torch.zeros_like(gate)
    beta[63] = 1
    v[63, 0, 0] = 40960
    initial = torch.zeros(1, 1, 128, 128, device="cuda")
    initial[0, 0, 0, 0] = 49152
    offsets = torch.tensor([0, 128], device="cuda", dtype=torch.int64)
    output, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        gate,
        beta,
        initial_state=initial,
        output_final_state=True,
        cu_seqlens=offsets,
        backend="qla_cute",
    )
    # The first chunk halves the accumulator and leaves a lazy scale of 1.25.
    # The second chunk must carry the physical state of 40960 forward.
    expected = torch.zeros_like(output)
    expected[:63, 0, 0] = 30720 / math.sqrt(128)
    expected[63:, 0, 0] = 40960 / math.sqrt(128)
    expected_state = torch.zeros_like(state)
    expected_state[0, 0, 0, 0] = 40960
    torch.testing.assert_close(output, expected, atol=0, rtol=0.005)
    torch.testing.assert_close(state, expected_state, atol=0.25, rtol=0)


@pytest.mark.parametrize(
    "dtype,route",
    [
        (torch.float16, "tcgen05"),
        (torch.bfloat16, "tcgen05"),
        (torch.bfloat16, "mma_sync"),
    ],
)
@pytest.mark.parametrize("has_initial", [False, True])
@pytest.mark.parametrize("caller_buffer", [False, True])
@pytest.mark.parametrize("empty_first", [False, True])
def test_cp_empty_final_state(dtype, has_initial, caller_buffer, empty_first, route):
    from flashinfer.gdn_prefill import chunk_gated_delta_rule
    from flashinfer.experimental.qla_cute.kernel import (
        context_length,
        tc_context_length,
    )

    tokens, hq, hv = 20480, 1, 2
    if route == "mma_sync":
        tokens, hv = 12800, 8
        assert tc_context_length(tokens, 2, hv, hq) == 0
        assert context_length(tokens, 2, hv) > 0
    else:
        assert tc_context_length(tokens, 2, hv, hq) > 0
    q = torch.zeros(tokens, hq, 128, device="cuda", dtype=dtype)
    k = q.clone()
    v = torch.zeros(tokens, hv, 128, device="cuda", dtype=dtype)
    gate = torch.ones(tokens, hv, device="cuda")
    beta = torch.zeros_like(gate)
    offsets = [0, 0, tokens] if empty_first else [0, tokens, tokens]
    offsets = torch.tensor(offsets, device="cuda", dtype=torch.int64)
    initial = torch.randn(2, hv, 128, 128, device="cuda") if has_initial else None
    destination = (
        torch.full((2, hv, 128, 128), float("nan"), device="cuda")
        if caller_buffer
        else None
    )
    output, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        gate,
        beta,
        initial_state=initial,
        output_final_state=True,
        cu_seqlens=offsets,
        output_state=destination,
        backend="qla_cute",
    )
    assert torch.isfinite(output).all() and torch.isfinite(state).all()
    if caller_buffer:
        assert state.data_ptr() == destination.data_ptr()
    torch.testing.assert_close(
        state, initial if has_initial else torch.zeros_like(state), atol=0, rtol=0
    )


def test_prep_respects_partial_slot_group():
    import cutlass
    from cuda.bindings import driver as cuda
    from flashinfer.experimental.qla_cute import gdn
    from flashinfer.experimental.qla_cute.gdn_prep import CTRI, prep_launch

    q, k, _v = sparse_inputs(512, torch.float16)
    gates = torch.ones(512, 1, device="cuda")
    beta = torch.zeros_like(gates)
    offsets = torch.tensor([0, 512], device="cuda", dtype=torch.int64)
    a1 = torch.full((9, CTRI), -123.0, device="cuda", dtype=q.dtype)
    mqk = torch.full_like(a1, -123.0)
    factors = torch.full((9, 192), -123.0, device="cuda")
    tensors = (k, q, gates, beta, offsets, a1, mqk, factors)
    types = (
        cutlass.Float16,
        cutlass.Float16,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Int64,
        cutlass.Float16,
        cutlass.Float16,
        cutlass.Float32,
    )
    args = tuple(gdn._ptr(x, dt) for x, dt in zip(tensors, types, strict=True))
    args += (512, 9, 1, 1, 1, 0, 128**-0.5, 2, 3, 0)
    consts = (4, False, True, True, 8, False, False)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    gdn._call(("review-slot-limit",), prep_launch, args, consts, stream)
    torch.cuda.synchronize()
    for tensor in (a1, mqk, factors):
        assert (tensor[:2] == -123).all() and (tensor[5:] == -123).all()
        assert (tensor[2:5] != -123).any()


@pytest.mark.parametrize("hv", [8, 32, 64])
def test_cp_graph_replay_updates_transition_flags(hv):
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    tokens = 8192
    q = torch.zeros(tokens, 2, 128, device="cuda", dtype=torch.bfloat16)
    q[:, :, 0] = 1
    k = q.clone()
    v = torch.zeros(tokens, hv, 128, device="cuda", dtype=q.dtype)
    gate = torch.full((tokens, hv), 0.5, device="cuda")
    beta = torch.zeros_like(gate)
    initial = torch.zeros(1, hv, 128, 128, device="cuda")
    initial[:, :, 0, 0] = 1
    offsets = torch.tensor([0, tokens], device="cuda", dtype=torch.int64)

    def run():
        return chunk_gated_delta_rule(
            q,
            k,
            v,
            gate,
            beta,
            initial_state=initial,
            output_final_state=True,
            cu_seqlens=offsets,
            backend="qla_cute",
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output, state = run()
    for alpha in (0.5, 1.0, 0.5, 1.0) * 3:
        gate.fill_(alpha)
        graph.replay()
        expected = torch.zeros_like(output)
        expected[:, :, 0] = (
            alpha ** torch.arange(1, tokens + 1, device="cuda", dtype=torch.float32)
            / math.sqrt(128)
        )[:, None]
        torch.testing.assert_close(
            output.float(), expected.float(), atol=1e-4, rtol=0.005
        )
        torch.testing.assert_close(
            state,
            initial if alpha == 1.0 else torch.zeros_like(state),
            atol=1e-6,
            rtol=0,
        )
