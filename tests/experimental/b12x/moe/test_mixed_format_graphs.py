"""Several PRQ formats in one process, each captured in its own CUDA graph (a model can mix formats per layer).

Guard for the mixed-format graph replay contract: P1, P2 and P3 experts (A4 planes, A16 decode) are
prepared and bound in one process, with several routings per format; each format's calls are captured
in one graph while every binding stays alive. The calls allocate nothing during capture, and every
replay, after all formats were captured, matches its eager output exactly.
"""

import contextlib
import gc

import pytest
import torch

from b12x.moe import fused_moe as moe

E, H, I, TOPK, TOKENS, ROUTINGS = 8, 512, 256, 2, 4, 3


def _weights(codec, gen, device):
    def scales(*shape):
        return (
            (torch.randn(*shape, generator=gen) * 0.02)
            .to(torch.float8_e4m3fn)
            .to(device)
        )

    def seeds(n, k):
        if codec == "p3":
            from b12x._lib.prq_codec import pack_p3_seeds

            return pack_p3_seeds(
                torch.randint(0, 4096, (E, n, k // 4), generator=gen)
            ).to(device)
        per_seed = 16 if codec == "p1" else 8
        return (
            torch.randint(0, 65536, (E, n, k // per_seed), generator=gen)
            .to(torch.uint16)
            .to(device)
        )

    return moe.PRQ2Weights(
        w13_seeds=seeds(I, H).view(torch.uint8),
        w13_scales=scales(E, I, H // 128),
        w2_seeds=seeds(H, I).view(torch.uint8),
        w2_scales=scales(E, H, I // 128),
    )


def _experts(codec, gen, device):
    plan = moe.plan_weights(
        source=moe.PackedSource(
            format="prq2", prq2_group_size=128, w13_layout="w13", prq_codec=codec
        ),
        activation=moe.ActivationSpec(
            mode="a4",
            nonlinearity="relu2",
            io_dtype=torch.bfloat16,
            a16_max_tokens=TOKENS,
        ),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I),
    )
    return moe.prepare_weights(plan=plan, weights=_weights(codec, gen, device))


def _bound(experts, x, ids, weights, stack):
    """Prepare and bind one call; the session stays open in `stack`. Returns (run, output)."""
    from b12x.preparation import PreparationSession, PreparedCall

    plan = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=x.shape[0], top_k=ids.shape[1]),
        invocation={"fast_math": False},
        routing=moe.RoutingSpec(deterministic_output=True),
    )
    owned = {}

    def prepare_for(tokens):
        def prepare_call(state):
            scratch = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=x.device)
                for spec in state.scratch.scratch_specs()
            )
            if tokens == x.shape[0]:
                owned["scratch"] = scratch
            out = torch.empty_like(x[:tokens])
            binding = state.bind(
                a=x[:tokens],
                topk_ids=ids[:tokens],
                topk_weights=weights[:tokens],
                output=out,
                scratch=scratch,
            )
            return PreparedCall(
                run=lambda: state.run(binding), output=out, owners=(scratch, binding)
            )

        return prepare_call

    session = stack.enter_context(
        PreparationSession(device=x.device, autotune=False, compile_workers=0)
    )
    if hasattr(plan, "variants"):
        request = plan.request(
            name="mixed", prepare_calls={n: prepare_for(n) for n in plan.token_counts}
        )
    else:
        request = plan.request(name="mixed", prepare_call=prepare_for(len(x)))
    session.prepare((request,))
    output = torch.empty_like(x)
    binding = moe.bind(
        plan,
        a=x,
        topk_ids=ids,
        topk_weights=weights,
        output=output,
        scratch=owned["scratch"],
    )
    return (lambda: moe.run(binding=binding)), output


def _capture_allocations(graph, runs, device):
    """Capture `runs` into `graph`; return the PyTorch allocations on `device` made during the capture.

    Returns None when the allocator keeps no history (non-native backends, e.g. cudaMallocAsync).
    A uniquely sized marker allocation, made just before the capture and alive through it, delimits this capture's events
    from any history recorded earlier in the process.
    """
    trace = torch.cuda.get_allocator_backend() == "native"
    if trace:
        torch.cuda.memory._record_memory_history(max_entries=100000)
    try:
        marker = torch.empty(
            12345, dtype=torch.uint8, device=device
        )  # alive until the snapshot
        marker_addr, marker_device = marker.data_ptr(), marker.device.index
        with torch.cuda.graph(graph):
            for run, _ in runs:
                run()
        snapshot = torch.cuda.memory._snapshot() if trace else None
        del marker
    finally:
        if trace:
            torch.cuda.memory._record_memory_history(enabled=None)
    if snapshot is None:
        return None
    events = snapshot["device_traces"][marker_device]
    start = max(
        (
            k
            for k, e in enumerate(events)
            if e["action"] == "alloc"
            and e["addr"] == marker_addr
            and e["size"] >= 12345
        ),
        default=None,
    )
    assert start is not None, "allocator history lost the capture marker"
    return [e for e in events[start + 1 :] if e["action"] == "alloc"]


def test_mixed_prq_formats_replay_exactly_after_all_captures():
    from b12x.testing.reference.helpers import require_b12x

    require_b12x()
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(5)
    x_capture = (torch.randn(TOKENS, H, generator=gen) * 0.125).bfloat16().to(device)
    x_replay = (torch.randn(TOKENS, H, generator=gen) * 0.125).bfloat16().to(device)
    x = (
        x_capture.clone()
    )  # the bound input; replay runs with other values than the capture
    weights = torch.softmax(torch.randn(TOKENS, TOPK, generator=gen), -1).to(device)
    routings = [
        torch.argsort(torch.rand(TOKENS, E, generator=gen), dim=1)[:, :TOPK]
        .to(torch.int32)
        .to(device)
        for _ in range(ROUTINGS)
    ]
    graphs, references = {}, {}
    with contextlib.ExitStack() as stack:
        for codec in ("p1", "p2", "p3"):
            experts = _experts(codec, gen, device)
            runs = [_bound(experts, x, ids, weights, stack) for ids in routings]
            x.copy_(x_replay)
            for run, _ in runs:
                run()
            torch.cuda.synchronize()
            references[codec] = [out.clone() for _, out in runs]
            x.copy_(x_capture)  # leave the capture-time values in every scratch buffer
            for run, _ in runs:
                run()
            graph = torch.cuda.CUDAGraph()
            allocations = _capture_allocations(graph, runs, device)
            assert not allocations, (
                f"{codec}: {len(allocations)} allocations during capture"
            )
            graphs[codec] = (graph, runs)  # the bindings live as long as the graph
        gc.collect()
        x.copy_(x_replay)
        for codec in reversed(list(graphs)):
            graph, runs = graphs[codec]
            for _, out in runs:
                out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            for r, ((_, out), reference) in enumerate(zip(runs, references[codec])):
                assert torch.isfinite(reference.float()).all()
                assert torch.equal(out, reference), (
                    f"{codec} routing {r}: replay differs from eager"
                )
