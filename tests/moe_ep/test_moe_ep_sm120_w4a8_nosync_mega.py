"""SM120 MXFP4 x MXFP8 nosync MegaMoE (moe_ep backend ``sm120_mxfp4_mxfp8_bf16_nosync``) as the
small-batch option of ``MoEEpLayer``: the configured backend (cake, or cutedsl) is built as
usual, ``nosync=NosyncOptions(...)`` adds the nosync kernel.

Calls within ``NosyncOptions.max_tokens_per_rank`` tokens per rank and
``NosyncOptions.max_tokens_per_expert`` tokens per expert run the nosync kernel and are checked
against a dense reference with its numerics: ``stage_inputs`` quantizes the BF16 activations to
MXFP8 (E4M3, one power-of-two scale per 32 channels, 2**ceil(log2(amax / 448))); the kernel
quantizes the clamped SwiGLU output the same way and applies the routing weight to each expert's
BF16 output in the top-k combine. Larger calls run the configured backend and must match a layer
built without the option, bit for bit.

Run with plain Python (workers are spawned here):
    python tests/moe_ep/test_moe_ep_sm120_w4a8_nosync_mega.py --ep 4 --tokens 1 8 20 64
"""

import argparse
import datetime
import os
import sys
import warnings
from pathlib import Path

# Find the shared helpers when a launcher runs this script by path.
if not __package__:
    for checkout in Path(__file__).resolve().parents:
        if (checkout / "tests/comm/test_helpers/distributed.py").is_file():
            sys.path.insert(0, str(checkout))
            break
    else:
        raise ImportError("Could not locate the FlashInfer checkout for this test")

import pytest
import torch
import torch.distributed as dist

from tests.comm.test_helpers.distributed import file_rendezvous, gpu_cases


def _weights(e, n, k, generator):
    """Random MXFP4 experts in the moe_ep layout (E2M1 packed low nibble first, UE8M0 per 32) and
    their dense dequantized values."""
    codes = torch.randint(
        0, 16, (e, n, k), device="cuda", generator=generator, dtype=torch.uint8
    )
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    sf = (
        torch.randint(0, 3, (e, n, k // 32), device="cuda", generator=generator) + 122
    ).to(torch.uint8)
    lattice = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    values = lattice[(codes & 7).long()] * torch.where(codes < 8, 1.0, -1.0)
    return (packed, sf), values * torch.exp2(sf.float() - 127).repeat_interleave(
        32, dim=-1
    )


def _mxfp8(t):
    groups = t.reshape(*t.shape[:-1], -1, 32)
    amax = groups.abs().amax(-1, keepdim=True)
    e = torch.where(
        amax > 0, torch.ceil(torch.log2(amax / 448)), torch.full_like(amax, -127)
    ).clamp(-127, 127)
    return (
        (groups * torch.exp2(-e)).to(torch.float8_e4m3fn).float() * torch.exp2(e)
    ).reshape_as(t)


def _mxfp4(t):
    """The ``activation="mxfp4"`` rule: E2M1 values, one power-of-two scale per 32 channels
    (2**ceil(log2(amax / 6)))."""
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_nosync.quant import (
        dequantize_activations_mxfp4,
        quantize_activations_mxfp4,
    )

    shape = t.shape
    return dequantize_activations_mxfp4(
        *quantize_activations_mxfp4(t.reshape(-1, shape[-1]))
    ).reshape(shape)


def _fp8_combine(t):
    """The ``combine_dtype="fp8"`` rule: FP8 E4M3 with one fp32 scale (amax / 448) per 128 cols."""
    groups = t.float().reshape(*t.shape[:-1], -1, 128)
    amax = groups.abs().amax(-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    q = (groups / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).reshape_as(t)


def _effective_routes(idx, experts):
    """The kernel's view of top-k ids: out-of-range ids and repeats of an earlier slot of the same
    token are masked (-1), like an explicit -1."""
    idx = idx.clone()
    idx[(idx < 0) | (idx >= experts)] = -1
    for k in range(1, idx.shape[1]):
        repeat = (idx[:, :k] == idx[:, k : k + 1]).any(1) & (idx[:, k] >= 0)
        idx[repeat, k] = -1
    return idx


def _gather_padded(t, capacity):
    """[rows, ...] per rank -> [world * capacity, ...] (rank r's rows at r * capacity)."""
    padded = t.new_zeros((capacity, *t.shape[1:]))
    padded[: t.shape[0]] = t
    gathered = [torch.empty_like(padded) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, padded)
    return torch.cat(gathered)


def _reference(
    x,
    idx,
    weights,
    w1,
    w2,
    rank,
    local_experts,
    capacity,
    quantize=True,
    activation="mxfp8",
    combine_dtype="bf16",
):
    quant = _mxfp4 if activation == "mxfp4" else _mxfp8
    all_x = _gather_padded(x, capacity)
    all_idx = _gather_padded(idx, capacity)
    rows_per_rank = _gather_padded(
        torch.tensor([x.shape[0]], device="cuda"), 1
    ).tolist()
    for r, rows in enumerate(rows_per_rank):  # padding rows route nowhere
        all_idx[r * capacity + rows : (r + 1) * capacity] = -1
    all_weights = _gather_padded(weights, capacity)
    all_x = quant(all_x) if quantize else all_x
    routes = torch.zeros(
        (*all_idx.shape, w2.shape[1]), device="cuda", dtype=torch.float32
    )
    for expert in range(local_experts):
        rows, slots = torch.where(all_idx == rank * local_experts + expert)
        if rows.numel() == 0:
            continue
        intermediate = all_x[rows] @ w1[expert].T
        gate, up = intermediate.chunk(2, dim=-1)
        hidden = torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
        hidden = quant(hidden) if quantize else hidden
        down = hidden @ w2[expert].T
        if combine_dtype == "fp8":
            down = _fp8_combine(down)
        else:
            down = down.to(torch.bfloat16).float()
        routes[rows, slots] = down * all_weights[rows, slots, None]
    dist.all_reduce(routes)
    result = routes.sum(1).to(torch.bfloat16)
    return result[rank * capacity : rank * capacity + x.shape[0]]


def _rel(a, b):
    return (
        torch.linalg.vector_norm(a.float() - b.float())
        / torch.linalg.vector_norm(b.float()).clamp_min(1e-12)
    ).item()


def _fallback_config(args):
    if args.fallback == "cake":
        from flashinfer.moe_ep import (
            Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig as Config,
        )

        transport = getattr(args, "cake_transport", None) or os.environ.get(
            "FLASHINFER_TEST_SM120_CAKE_TRANSPORT",
            "all_gin" if args.ep > 4 else "all_lsa",
        )
        return Config(
            intermediate_size=args.intermediate,
            top_k=args.topk,
            swiglu_limit=10,
            transport_table=transport,
        )
    from flashinfer.moe_ep import Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig as Config

    return Config(
        intermediate_size=args.intermediate,
        top_k=args.topk,
        gate_up_clamp=10.0,
        # the default dual-N8 tail reclaim hangs at small buckets on this GPU class
        knobs={"k2_tail_reclaim": False},
    )


def _layer(args, rank, experts, raw1, raw2, nosync=True, quantize_input=True):
    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        NosyncOptions,
        PrequantizedMoEWeights,
    )

    return MoEEpLayer(
        bootstrap=BootstrapConfig(
            world_size=args.ep,
            rank=rank,
            device=torch.cuda.current_device(),
            process_group=dist.group.WORLD,
        ),
        fleet_params=FleetParams(
            num_experts=experts,
            max_tokens_per_rank=args.capacity,
            token_hidden_size=args.hidden,
        ),
        weights=PrequantizedMoEWeights(
            w13=raw1[0].view(torch.float4_e2m1fn_x2),
            w2=raw2[0].view(torch.float4_e2m1fn_x2),
            w13_scale=raw1[1].view(torch.float8_e8m0fnu),
            w2_scale=raw2[1].view(torch.float8_e8m0fnu),
        ),
        # configured as without the option
        backend=MegaConfig(
            megakernel=_fallback_config(args),
            quantize_input=quantize_input,
            preprocess_weights=True,
        ),
        nosync=NosyncOptions(
            max_tokens_per_rank=args.threshold,
            max_tokens_per_expert=args.tokens_per_expert,
            transport=args.transport,
            tokens_per_item=args.tokens_per_item,
            activation=args.activation,
            combine_dtype=args.combine_dtype,
        )
        if nosync
        else None,
    )


def _routing(args, m, experts, topk, generator):
    idx = (
        torch.randn(m, experts, device="cuda", generator=generator)
        .topk(topk, dim=-1)
        .indices
    )
    routing = torch.randn(m, topk, device="cuda", generator=generator) * 0.25
    idx[::3, -1] = -1  # masked slots, signed weights, uneven expert loading
    if args.routing == "hot":
        idx[:] = torch.arange(topk, device="cuda")
        idx[::3, -1] = -1
    elif args.routing == "round_robin":
        # Stripe slots across destination ranks, cycling through each one's experts.
        slots = torch.arange(m * topk, device=idx.device).reshape(m, topk)
        local_experts = experts // args.ep
        idx = (slots % args.ep) * local_experts + (slots // args.ep) % local_experts
    elif args.routing == "empty":
        idx.fill_(-1)
    elif args.routing == "invalid":
        # out-of-range ids (one above 32 bits) and ids repeated within a token, each case only
        # where top-k has the slots it writes
        if topk > 1:
            idx[0::4, 1] = experts + 5
            idx[2::4, 1] = idx[2::4, 0]
        if topk > 2:
            idx[1::4, 2] = 1 << 40
        if topk > 4:
            idx[3::4, 4] = idx[3::4, 2]
    return idx, routing


def _worker(rank, args, init_method=None):
    from flashinfer.moe_ep import MoEEpTensors
    from flashinfer.moe_ep.modes.nosync_layer import nosync_token_limit
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cake.cake_staging import (
        quantize_activations_k32,
    )

    ep = args.ep
    device = rank if args.local_rank is None else args.local_rank
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not dist.is_initialized():  # under torchrun the group outlives each test
        dist.init_process_group(
            "nccl",
            init_method=init_method,
            rank=rank,
            world_size=ep,
            timeout=datetime.timedelta(minutes=10),
            device_id=torch.device("cuda", device),
        )
    if args.wide:  # the 32-rank build for a group that fits the default one
        from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_nosync import (
            backend,
            workspace,
        )

        backend.wide_build = workspace.wide_build = lambda world_size: True
    h, ih, experts, topk = args.hidden, args.intermediate, args.experts, args.topk
    epr = experts // ep
    generator = torch.Generator(device="cuda").manual_seed(7919 + rank)
    raw1, ref1 = _weights(epr, ih * 2, h, generator)
    raw2, ref2 = _weights(epr, h, ih, generator)
    layer = _layer(args, rank, experts, raw1, raw2)
    if args.default_knobs:
        # the default profile is still configurable after construction (the cake table that
        # the nosync kernel follows is resolved at warmup)
        layer.create_workspace(args.capacity, knobs={})
    # the configured backend alone, on the same weights: large calls must match it bit for bit,
    # small calls agree with it up to the intermediate-quantization recipe
    alone = _layer(args, rank, experts, raw1, raw2, nosync=False)
    # pre-quantized activations (quantize_input=False) through the public wrapper (cake takes
    # them; cutedsl quantizes its own input)
    prequantized = (
        _layer(args, rank, experts, raw1, raw2, quantize_input=False)
        if args.fallback == "cake" and args.activation == "mxfp8"
        else None
    )
    if layer.nosync is None:  # built on the cake table at warmup
        layer.warmup()
    assert layer.nosync is not None, "the nosync kernel must be on for these shapes"
    if args.epoch_start is not None:  # the next calls cross the epoch's 32-bit wrap
        layer.nosync._workspace.set_epoch(args.epoch_start)
        dist.barrier()
    # the nosync kernel reads the configured backend's packed FP4 weights, not a copy
    transformed = layer.base._transformed
    base_w13 = transformed.w1_fp4 if args.fallback == "cake" else transformed[0][0]
    assert layer.nosync.get_transformed_weights().w13.data_ptr() == base_w13.data_ptr()
    limit = nosync_token_limit(
        min(args.capacity, args.threshold),
        args.tokens_per_expert,
        experts,
        args.ep,
        topk,
    )
    for m_all in args.tokens:
        # uneven: ranks stage different row counts in the same call, one rank none
        m = (m_all, 0, max(m_all // 2, 1), 1)[rank % 4] if args.uneven else m_all
        nosync = m_all <= limit  # m_all is the largest row count of any rank
        x = torch.randn(m, h, device="cuda", generator=generator, dtype=torch.bfloat16)
        idx, routing = _routing(args, m, experts, topk, generator)
        ref_idx = _effective_routes(idx, experts)
        t = MoEEpTensors(hidden_states=x, topk_ids=idx, topk_weights=routing)
        # cake alone hangs on hot routing from 96 tokens per rank (EP4); compare where it runs
        with_alone = not (args.routing == "hot" and m_all > 64)
        y_alone = alone.forward(t) if with_alone else None
        torch.cuda.synchronize()
        if nosync:
            active_combine = layer.nosync._workspace.active_combine_dtype(m_all)
            expected = _reference(
                x.float(),
                ref_idx,
                routing,
                ref1,
                ref2,
                rank,
                epr,
                args.capacity,
                activation=args.activation,
                combine_dtype=active_combine,
            )
            exact = _reference(
                x.float(), ref_idx, routing, ref1, ref2, rank, epr, args.capacity, False
            )
        for repetition in range(args.repeats):
            y = layer.forward(t)
            torch.cuda.synchronize()
            assert layer.last_call_nosync == nosync, (m_all, nosync)
            if nosync:
                assert layer.nosync._kernel.protocol_error(layer.nosync._workspace) == 0
                assert (
                    layer.nosync._workspace.last_call_combine_dtype == active_combine
                ), (m_all, active_combine)
            assert y.shape == (m, h) and torch.isfinite(y).all()
            if not nosync:
                assert torch.equal(y, y_alone), (
                    "large calls must match the configured backend"
                )
            elif args.routing == "empty":
                assert not y.any(), (
                    "a token with every route masked must come back zero"
                )
            elif m:
                relative_l2 = _rel(y, expected)
                assert relative_l2 < 5e-3, (m, relative_l2)
            if repetition == 0:
                first = y.clone()
            else:
                assert torch.equal(y, first), "workspace reuse changed the output"
        if prequantized is not None and (nosync or with_alone):
            # pre-quantized activations (quantize_input=False): the same bits, the same kernel
            codes, exponents = quantize_activations_k32(x)
            y = prequantized.forward(
                MoEEpTensors(
                    hidden_states=codes.view(torch.float8_e4m3fn),
                    topk_ids=idx,
                    topk_weights=routing,
                    scales=exponents.view(torch.float8_e8m0fnu),
                )
            )
            torch.cuda.synchronize()
            assert prequantized.last_call_nosync == nosync
            assert torch.equal(y, first), "pre-quantized activations changed the output"
        # CUDA graph at this call's token bound: staging (quantization included) and the kernel
        out = layer.output_buffer
        # eager at the same bound first (cutedsl compiles per bucket before capture)
        layer.stage_inputs(t, compile_tokens_per_rank=m_all)
        layer.compute_staged(output=out)
        torch.cuda.synchronize()
        assert torch.equal(out[:m], first), "the bounded call changed the output"
        dist.barrier()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            layer.stage_inputs(t, compile_tokens_per_rank=m_all)
            layer.compute_staged(output=out)
        assert layer.last_call_nosync == nosync
        for _ in range(args.repeats):
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out[:m], first), "CUDA graph replay changed the output"
        del graph
        live = m and args.routing != "empty"
        rel = _rel(first, expected) if nosync and live else 0.0
        rel_exact = _rel(first, exact) if nosync and live else 0.0
        rel_alone = _rel(first, y_alone) if live and with_alone else 0.0
        if (
            nosync
            and live
            and with_alone
            and args.routing != "invalid"
            and args.activation
            == "mxfp8"  # W4A4 is 4-bit by design: vs the reference only
        ):
            # (invalid ids: each backend masks them its own way; the reference check above holds)
            # cake applies the routing weight before quantizing the SwiGLU output, this kernel
            # after FC2: the two differ by that rounding (4-5% at a few tokens and more, up to ~7%
            # at one token)
            assert rel_alone < 1e-1, (m, rel_alone)
            assert _rel(y_alone, exact) < 1e-1 and rel_exact < 1e-1
        metrics = torch.tensor([rel, rel_exact, rel_alone], device="cuda")
        dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(
                f"PASS sm120 nosync EP{ep} M={m_all}{' uneven' if args.uneven else ''} "
                f"routing={args.routing} kernel={'nosync' if nosync else args.fallback} "
                f"transport={args.transport} relative_l2={metrics[0].item():.3g} "
                f"vs_unquantized_intermediate={metrics[1].item():.3g} "
                f"vs_{args.fallback}={metrics[2].item():.3g} "
                "reuse/prequantized/graph=exact",
                flush=True,
            )
    layer.destroy()
    alone.destroy()
    if prequantized is not None:
        prequantized.destroy()
    dist.barrier()
    if args.local_rank is None:
        dist.destroy_process_group()


def _run(args):
    with file_rendezvous() as init_method:
        torch.multiprocessing.spawn(_worker, args=(args, init_method), nprocs=args.ep)


def _args(**overrides):
    args = dict(
        ep=4,
        hidden=512,
        intermediate=256,
        experts=256,
        topk=6,
        capacity=224,
        threshold=224,
        tokens_per_expert=128,
        tokens=[1, 8, 20, 64, 128],
        routing="random",
        repeats=2,
        transport="p2p",
        tokens_per_item=None,
        activation="mxfp8",
        combine_dtype="bf16",
        uneven=False,
        fallback="cake",
        default_knobs=False,
        epoch_start=None,
        wide=False,
        local_rank=None,
    )
    args.update(overrides)
    return argparse.Namespace(**args)


def _sm120_gpus(n):
    return torch.cuda.device_count() >= n and all(
        torch.cuda.get_device_capability(i) == (12, 0) for i in range(n)
    )


# cutedsl's FlashInfer shim needs NVSHMEM and does not capture on every SM120 SKU (RTX 6000D);
# opt in where it runs.
_CUTEDSL = os.environ.get("FLASHINFER_TEST_SM120_CUTEDSL") == "1"


@pytest.mark.parametrize("ep", gpu_cases([2, 4, 8]))
def test_sm120_nosync(ep):
    if not _sm120_gpus(ep):
        pytest.skip(f"requires {ep} SM120 GPUs")
    _run(_args(ep=ep))


@pytest.mark.gpu_resources(count=4)
@pytest.mark.parametrize("routing", ["hot", "empty", "invalid"])
def test_sm120_nosync_skewed_routing(routing):
    """Every route on the same experts, every route masked, and out-of-range or repeated ids."""
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    _run(_args(routing=routing, repeats=3))


@pytest.mark.parametrize("ep", gpu_cases([2, 4, 8]))
def test_sm120_nosync_w4a4(ep):
    """activation="mxfp4": the staged rows and the FC1 output are E2M1; checked against the
    reference with that quantization."""
    if not _sm120_gpus(ep):
        pytest.skip(f"requires {ep} SM120 GPUs")
    _run(_args(ep=ep, activation="mxfp4"))


@pytest.mark.parametrize("routing", ["hot", "empty", "invalid"])
@pytest.mark.gpu_resources(count=4)
def test_sm120_nosync_w4a4_skewed_routing(routing):
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    _run(_args(routing=routing, repeats=3, activation="mxfp4"))


@pytest.mark.parametrize("tokens_per_item", [8, 16, 24, 32])
@pytest.mark.gpu_resources(count=4)
def test_sm120_nosync_w4a4_tokens_per_item(tokens_per_item):
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    _run(
        _args(
            tokens=[1, 20, 64, 128],
            tokens_per_item=tokens_per_item,
            activation="mxfp4",
        )
    )


@pytest.mark.parametrize(
    "hidden,intermediate,experts,topk",
    [(4096, 2048, 256, 6), (5120, 2304, 384, 6), (4096, 2048, 288, 8)],
    ids=["dsv4_flash", "dsv41_flash", "glm53_flash"],
)
@pytest.mark.gpu_resources(count=4)
def test_sm120_nosync_w4a4_model_shapes(hidden, intermediate, experts, topk):
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    _run(
        _args(
            hidden=hidden,
            intermediate=intermediate,
            experts=experts,
            topk=topk,
            tokens=[1, 16, 64, 128],
            activation="mxfp4",
        )
    )


@pytest.mark.gpu_resources(count=4)
@pytest.mark.parametrize("uneven", [False, True], ids=["even", "uneven"])
def test_sm120_nosync_switch(uneven):
    """Capacity 512: calls up to 224 tokens per rank run the nosync kernel, larger ones the
    configured backend (bit-identical to a layer without the option), eager (all-reduced token count) and under CUDA
    graphs (compile_tokens_per_rank); with uneven rows the largest rank decides."""
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    _run(
        _args(
            hidden=4096,
            intermediate=2048,
            capacity=512,
            tokens=[1, 224, 225, 512],
            uneven=uneven,
        )
    )


@pytest.mark.gpu_resources(count=4)
def test_sm120_nosync_threshold():
    """A lower NosyncOptions.max_tokens_per_rank moves the switch point."""
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    _run(_args(threshold=16, tokens=[16, 17, 64], capacity=128))


def test_nosync_token_limit():
    """Per-rank bound: the per-rank cap and the per-expert average over all ranks' routes."""
    from flashinfer.moe_ep.modes.nosync_layer import nosync_token_limit

    # the defaults 224 / 128: DeepSeek-V4.1-Flash keeps the 224 cap through EP32, GLM-5.3-Flash
    # through EP16 (144 at EP32)
    assert nosync_token_limit(224, 128, 384, 16, 6) == 224
    assert nosync_token_limit(224, 128, 384, 32, 6) == 224
    assert nosync_token_limit(224, 128, 288, 16, 8) == 224
    assert nosync_token_limit(224, 128, 288, 32, 8) == 144
    assert nosync_token_limit(224, 128, 128, 32, 8) == 64

    assert nosync_token_limit(128, 32, 256, 8, 6) == 128
    assert nosync_token_limit(128, 32, 288, 16, 8) == 72
    assert nosync_token_limit(128, 32, 384, 16, 6) == 128
    assert nosync_token_limit(128, 32, 384, 32, 6) == 64

    assert nosync_token_limit(128, 16, 256, 8, 6) == 85
    assert nosync_token_limit(128, 16, 288, 8, 8) == 72
    assert nosync_token_limit(128, 16, 384, 8, 6) == 128
    assert nosync_token_limit(128, 16, 256, 4, 6) == 128
    assert nosync_token_limit(64, 16, 384, 4, 6) == 64
    assert nosync_token_limit(128, 16, 64, 8, 8) == 16


@pytest.mark.gpu_resources(count=8)
@pytest.mark.parametrize(
    "experts,topk,limit,tokens",
    [
        (256, 6, 128, [224]),
        (288, 8, 128, [224]),
        (384, 6, 128, [224]),
        (128, 8, 32, [64, 65]),
    ],
    ids=["dsv4_flash", "glm53_flash", "dsv41_flash", "128_experts_top8_limit32"],
)
def test_sm120_nosync_tokens_per_expert(experts, topk, limit, tokens):
    """EP8 with the default 128 tokens per expert: DeepSeek-V4-Flash, GLM-5.3-Flash and
    DeepSeek-V4.1-Flash keep the 224 cap; with 32, 128 experts with top-8 switch at 64 tokens
    per rank."""
    if not _sm120_gpus(8):
        pytest.skip("requires 8 SM120 GPUs")
    _run(
        _args(ep=8, experts=experts, topk=topk, tokens_per_expert=limit, tokens=tokens)
    )


@pytest.mark.parametrize("ep", gpu_cases([4, 8]))
@pytest.mark.parametrize(
    "hidden,intermediate,experts,topk",
    [(4096, 2048, 256, 6), (5120, 2304, 384, 6), (4096, 2048, 288, 8)],
    ids=["dsv4_flash", "dsv41_flash", "glm53_flash"],
)
def test_sm120_nosync_model_shapes(ep, hidden, intermediate, experts, topk):
    """DeepSeek-V4-Flash, DeepSeek-V4.1-Flash and GLM-5.3-Flash routed experts at EP4 and EP8."""
    if not _sm120_gpus(ep):
        pytest.skip(f"requires {ep} SM120 GPUs")
    _run(
        _args(
            ep=ep,
            hidden=hidden,
            intermediate=intermediate,
            experts=experts,
            topk=topk,
            tokens=[1, 16, 64, 128, 224],
        )
    )


@pytest.mark.gpu_resources(count=4)
@pytest.mark.parametrize("tokens_per_item", [8, 16, 24, 32, 64])
def test_sm120_nosync_tokens_per_item(tokens_per_item):
    """Every work-item width, forced, at token counts below and above it."""
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    _run(_args(tokens=[1, 20, 64, 128], tokens_per_item=tokens_per_item))


@pytest.mark.gpu_resources(count=4)
@pytest.mark.parametrize("hidden", [256, 768])
def test_sm120_nosync_cutedsl_fallback(hidden):
    """cutedsl as the fallback, at hidden sizes whose MXFP8 scale row (hidden / 32 bytes) is not a
    multiple of 16 bytes (cake needs hidden % 512 == 0)."""
    if not _CUTEDSL:
        pytest.skip(
            "set FLASHINFER_TEST_SM120_CUTEDSL=1 where the cutedsl backend runs"
        )
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    _run(
        _args(hidden=hidden, capacity=256, tokens=[1, 20, 128, 256], fallback="cutedsl")
    )


# The NIC transport needs NCCL 2.30.7 with GIN on the host's network; opt in where it exists.
_NIC = os.environ.get("FLASHINFER_TEST_MEGAMOE_SM120_NIC") == "1"


@pytest.mark.parametrize("ep", gpu_cases([2, 4, 8]))
@pytest.mark.parametrize("routing", ["random", "hot", "empty", "invalid"])
def test_sm120_nosync_nic_transport(ep, routing):
    """Every pair over NCCL GIN (transport="nic"): same results as P2P."""
    if not _NIC:
        pytest.skip("set FLASHINFER_TEST_MEGAMOE_SM120_NIC=1 on a GIN-capable host")
    if not _sm120_gpus(ep):
        pytest.skip(f"requires {ep} SM120 GPUs")
    _run(
        _args(ep=ep, routing=routing, repeats=3, transport="nic", tokens_per_expert=32)
    )


@pytest.mark.gpu_resources(count=4)
def test_sm120_nosync_w4a4_nic_transport():
    """activation="mxfp4" over NCCL GIN: the packed rows, slot tables and partials."""
    if not _NIC:
        pytest.skip("set FLASHINFER_TEST_MEGAMOE_SM120_NIC=1 on a GIN-capable host")
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    _run(
        _args(
            repeats=3,
            transport="nic",
            tokens_per_expert=32,
            activation="mxfp4",
            uneven=True,
        )
    )


@pytest.mark.gpu_resources(count=8)
def test_sm120_nosync_auto_transport():
    """transport="auto": P2P where NCCL maps the pair, GIN elsewhere, with uneven rows, across
    the switch point."""
    if not _NIC:
        pytest.skip("set FLASHINFER_TEST_MEGAMOE_SM120_NIC=1 on a GIN-capable host")
    if not _sm120_gpus(8):
        pytest.skip("requires 8 SM120 GPUs")
    _run(
        _args(
            ep=8,
            hidden=4096,
            intermediate=2048,
            capacity=256,
            tokens=[1, 20, 128, 256],
            transport="auto",
            uneven=True,
            tokens_per_expert=32,
        )
    )


@pytest.mark.parametrize(
    "transport,activation",
    [("auto", "mxfp8"), ("nic", "mxfp8"), ("nic", "mxfp4")],
)
@pytest.mark.gpu_resources(count=8)
def test_sm120_nosync_chunked_rows(transport, activation):
    """Chunked GIN rows at DeepSeek-V4.1-Flash's shape: from ~86 tokens per rank (MXFP8 rows) a
    GIN source's rows come in chunks of local experts, each FC1 item gated on its chunk; below, one
    put with the slot table. Includes transport="nic" so GIN chunked puts run even on hosts where
    "auto" maps every pair over P2P."""
    if not _NIC:
        pytest.skip("set FLASHINFER_TEST_MEGAMOE_SM120_NIC=1 on a GIN-capable host")
    if not _sm120_gpus(8):
        pytest.skip("requires 8 SM120 GPUs")
    _run(
        _args(
            ep=8,
            hidden=5120,
            intermediate=2304,
            experts=384,
            topk=6,
            # Rank 0 sends exactly 48 or 168 routes to each remote rank at
            # M=64 or 224. Scaled by EP8, 384 and 1344 straddle both the
            # MXFP8 (512) and MXFP4 row thresholds for hidden=5120.
            tokens=[1, 64, 96, 160, 224],
            routing="round_robin",
            transport=transport,
            uneven=True,
            activation=activation,
        )
    )


@pytest.mark.gpu_resources(count=8)
@pytest.mark.parametrize("transport", ["p2p", "nic"])
def test_sm120_nosync_wide_build(transport):
    """The build for groups of 9 to 32 ranks, on one host: same results as the default build."""
    if transport == "nic" and not _NIC:
        pytest.skip("set FLASHINFER_TEST_MEGAMOE_SM120_NIC=1 on a GIN-capable host")
    if not _sm120_gpus(8):
        pytest.skip("requires 8 SM120 GPUs")
    _run(
        _args(
            ep=8,
            routing="hot",
            transport=transport,
            tokens_per_expert=32,
            wide=True,
        )
    )


# Groups across hosts: run this test under torchrun on every host, e.g. two 8-GPU hosts:
#   FLASHINFER_TEST_MEGAMOE_SM120_MULTIHOST=1 torchrun --nnodes 2 --nproc-per-node 8 \
#     --rdzv-backend c10d --rdzv-endpoint <host0>:29500 -m pytest -x \
#     tests/moe_ep/test_moe_ep_sm120_w4a8_nosync_mega.py -k multihost
_MULTIHOST = os.environ.get("FLASHINFER_TEST_MEGAMOE_SM120_MULTIHOST") == "1"


@pytest.mark.gpu_resources(
    count=16, launcher="torchrun", ranks=16, architecture=120, nodes=(2,)
)
@pytest.mark.parametrize("routing", ["random", "hot", "empty", "invalid"])
@pytest.mark.parametrize("cake_transport", ["all_gin", "lsa_where_reachable"])
def test_sm120_nosync_multihost(routing, cake_transport):
    """EP16 / EP32 across hosts (the 32-rank build), following cake's table: every pair over
    GIN, or P2P where NCCL maps the pair within a host and GIN across; up to 128 tokens per
    rank, across the switch point."""
    if not _MULTIHOST or "LOCAL_RANK" not in os.environ:
        pytest.skip("run under torchrun with FLASHINFER_TEST_MEGAMOE_SM120_MULTIHOST=1")
    ep = int(os.environ["WORLD_SIZE"])
    args = _args(
        ep=ep,
        experts=16 * ep,  # 16 local experts: 256 at EP16, also divisible at EP24 / EP32
        routing=routing,
        repeats=3,
        transport=None,
        cake_transport=cake_transport,
        tokens_per_expert=32,
        local_rank=int(os.environ["LOCAL_RANK"]),
    )
    if routing == "hot":
        # cake hangs on hot routing at large calls: keep every call on the nosync kernel
        args.tokens_per_expert = -(-args.capacity * ep * args.topk // args.experts)
    _worker(int(os.environ["RANK"]), args)


@pytest.mark.gpu_resources(
    count=16, launcher="torchrun", ranks=16, architecture=120, nodes=(2,)
)
@pytest.mark.parametrize("activation", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize(
    "hidden,intermediate,experts,topk",
    [(5120, 2304, 384, 6), (4096, 2048, 288, 8)],
    ids=["dsv41_flash", "glm53_flash"],
)
def test_sm120_nosync_multihost_model_shapes(
    hidden, intermediate, experts, topk, activation
):
    """DeepSeek-V4.1-Flash and GLM-5.3-Flash routed experts across hosts (EP16 / EP32), P2P
    where NCCL maps the pair within a host and GIN across (the rows of the larger calls in
    chunks), W4A8 and W4A4."""
    if not _MULTIHOST or "LOCAL_RANK" not in os.environ:
        pytest.skip("run under torchrun with FLASHINFER_TEST_MEGAMOE_SM120_MULTIHOST=1")
    args = _args(
        ep=int(os.environ["WORLD_SIZE"]),
        hidden=hidden,
        intermediate=intermediate,
        experts=experts,
        topk=topk,
        tokens=[1, 16, 64, 128, 224],
        transport=None,
        cake_transport="lsa_where_reachable",
        activation=activation,
        local_rank=int(os.environ["LOCAL_RANK"]),
    )
    _worker(int(os.environ["RANK"]), args)


@pytest.mark.gpu_resources(count=8)
@pytest.mark.parametrize("cake_transport", ["all_gin", "lsa_where_reachable"])
def test_sm120_nosync_follows_cake_table(cake_transport):
    """transport=None: the nosync kernel takes the per-pair table the cake backend resolved
    (GIN for every pair, or P2P where NCCL maps the pair and GIN elsewhere)."""
    if not _NIC:
        pytest.skip("set FLASHINFER_TEST_MEGAMOE_SM120_NIC=1 on a GIN-capable host")
    if not _sm120_gpus(8):
        pytest.skip("requires 8 SM120 GPUs")
    _run(
        _args(
            ep=8,
            hidden=4096,
            intermediate=2048,
            capacity=256,
            tokens=[1, 20, 128, 256],
            transport=None,
            cake_transport=cake_transport,
            uneven=True,
        )
    )


@pytest.mark.gpu_resources(count=4)
def test_sm120_nosync_follows_cake_table_after_create_workspace():
    """transport=None on a P2P table (cake "all_lsa"): the default workspace can still be
    configured (create_workspace with knobs) after the layer is built; the nosync kernel takes
    the table at warmup."""
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    _run(
        _args(
            tokens=[1, 20, 128],
            transport=None,
            cake_transport="all_lsa",
            default_knobs=True,
        )
    )


@pytest.mark.gpu_resources(count=4)
@pytest.mark.parametrize("epoch_start", [2**31 - 3, 2**32 - 3], ids=["int32", "uint32"])
def test_sm120_nosync_epoch_wrap(epoch_start):
    """The calls cross the epoch's signed (2^31) and unsigned (2^32) wrap: no stale flag passes a
    wait, every call matches the reference."""
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    _run(_args(tokens=[1, 20, 128], repeats=3, epoch_start=epoch_start))


@pytest.mark.parametrize("field", ["w13_global_scale", "w2_global_scale"])
def test_nvfp4_scale_must_be_local(field):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from flashinfer.moe_ep import (
        Nvfp4MoEWeights,
        preprocess_sm120_mxfp4_mxfp8_nosync_mega_weights,
    )

    with FakeTensorMode():
        device = "cuda:0"
        multipliers = {
            name: torch.ones(1, device="cpu" if name == field else device)
            for name in ("w13_global_scale", "w2_global_scale")
        }
        weights = Nvfp4MoEWeights(
            w13=torch.empty((1, 512, 128), dtype=torch.uint8, device=device),
            w2=torch.empty((1, 256, 128), dtype=torch.uint8, device=device),
            w13_scale=torch.empty((1, 512, 16), dtype=torch.uint8, device=device),
            w2_scale=torch.empty((1, 256, 16), dtype=torch.uint8, device=device),
            **multipliers,
        )
        with pytest.raises(ValueError, match=field):
            preprocess_sm120_mxfp4_mxfp8_nosync_mega_weights(
                weights, hidden_size=256, intermediate_size=256, activation="nvfp4"
            )


def _nvfp4_weights(e, n, k, generator):
    """Random NVFP4 experts (E2M1 packed low nibble first, UE4M3 per 16, a float32 multiplier per
    expert) and their dense dequantized values."""
    codes = torch.randint(
        0, 16, (e, n, k), device="cuda", generator=generator, dtype=torch.uint8
    )
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    exponents = torch.randint(
        -6, -2, (e, n, k // 16), device="cuda", generator=generator
    )
    sf = (2.0 ** exponents.float()).to(torch.float8_e4m3fn)
    multiplier = 0.5 + 1.5 * torch.rand(e, device="cuda", generator=generator)
    lattice = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    values = lattice[(codes & 7).long()] * torch.where(codes < 8, 1.0, -1.0)
    dense = (
        values * sf.float().repeat_interleave(16, dim=-1) * multiplier[:, None, None]
    )
    return (packed, sf, multiplier), dense


# per-tensor quantization multipliers of the NVFP4 test: the input is N(0, 1), the SwiGLU output
# of the random experts stays below ~10
_INPUT_SCALE, _INTER_SCALE = 500.0, 50.0


def _standalone_worker(rank, args, init_method):
    """The nosync kernel as the layer's only backend, in every activation format, against a dense
    reference with that format's quantization."""
    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        MoEEpTensors,
        Nvfp4MoEWeights,
        PrequantizedMoEWeights,
        Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig,
    )
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_nosync.quant import (
        dequantize_activations_nvfp4,
        quantize_activations_nvfp4,
    )

    ep = args.ep
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=ep,
        timeout=datetime.timedelta(minutes=10),
        device_id=torch.device("cuda", rank),
    )
    h, ih, experts, topk = args.hidden, args.intermediate, args.experts, args.topk
    epr = experts // ep
    generator = torch.Generator(device="cuda").manual_seed(7919 + rank)
    if args.activation == "nvfp4":
        (p1, s1, m1), ref1 = _nvfp4_weights(epr, ih * 2, h, generator)
        (p2, s2, m2), ref2 = _nvfp4_weights(epr, h, ih, generator)
        weights = Nvfp4MoEWeights(
            w13=p1.view(torch.float4_e2m1fn_x2),
            w2=p2.view(torch.float4_e2m1fn_x2),
            w13_scale=s1,
            w2_scale=s2,
            w13_global_scale=m1,
            w2_global_scale=m2,
        )

        def quantize(t, scale):
            return dequantize_activations_nvfp4(
                *quantize_activations_nvfp4(t, scale), scale
            )
    else:
        raw1, ref1 = _weights(epr, ih * 2, h, generator)
        raw2, ref2 = _weights(epr, h, ih, generator)
        weights = PrequantizedMoEWeights(
            w13=raw1[0].view(torch.float4_e2m1fn_x2),
            w2=raw2[0].view(torch.float4_e2m1fn_x2),
            w13_scale=raw1[1].view(torch.float8_e8m0fnu),
            w2_scale=raw2[1].view(torch.float8_e8m0fnu),
        )
        quantize = lambda t, scale: (_mxfp4 if args.activation == "mxfp4" else _mxfp8)(
            t
        )  # noqa: E731
    layer = MoEEpLayer(
        bootstrap=BootstrapConfig(
            world_size=ep,
            rank=rank,
            device=torch.cuda.current_device(),
            process_group=dist.group.WORLD,
        ),
        fleet_params=FleetParams(
            num_experts=experts,
            max_tokens_per_rank=args.capacity,
            token_hidden_size=h,
        ),
        weights=weights,
        backend=MegaConfig(
            megakernel=Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig(
                intermediate_size=ih,
                top_k=topk,
                swiglu_limit=10.0,
                transport=args.transport,
                activation=args.activation,
                combine_dtype=args.combine_dtype,
                tokens_per_item=args.tokens_per_item,
                input_scale=_INPUT_SCALE,
                inter_scale=_INTER_SCALE,
            ),
            quantize_input=True,
            preprocess_weights=True,
        ),
    )
    for m in args.tokens:
        x = torch.randn(m, h, device="cuda", generator=generator, dtype=torch.bfloat16)
        idx, routing = _routing(args, m, experts, topk, generator)
        t = MoEEpTensors(hidden_states=x, topk_ids=idx, topk_weights=routing)
        # the reference of _reference with this format's quantization of the input and of the
        # SwiGLU output
        all_x = _gather_padded(x.float(), args.capacity)
        all_idx = _gather_padded(_effective_routes(idx, experts), args.capacity)
        all_w = _gather_padded(routing, args.capacity)
        rows_per_rank = _gather_padded(torch.tensor([m], device="cuda"), 1).tolist()
        for r, rows in enumerate(rows_per_rank):
            all_idx[r * args.capacity + rows : (r + 1) * args.capacity] = -1
        all_x = quantize(all_x, _INPUT_SCALE)
        routes = torch.zeros((*all_idx.shape, h), device="cuda", dtype=torch.float32)
        active_combine = layer._ensure_workspace().active_combine_dtype(m)
        for expert in range(epr):
            rows, slots = torch.where(all_idx == rank * epr + expert)
            if rows.numel() == 0:
                continue
            gate, up = (all_x[rows] @ ref1[expert].T).chunk(2, dim=-1)
            inter = torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
            down = quantize(inter, _INTER_SCALE) @ ref2[expert].T
            down = (
                _fp8_combine(down)
                if active_combine == "fp8"
                else down.to(torch.bfloat16).float()
            )
            routes[rows, slots] = down * all_w[rows, slots, None]
        dist.all_reduce(routes)
        expected = routes.sum(1).to(torch.bfloat16)[
            rank * args.capacity : rank * args.capacity + m
        ]
        for repetition in range(args.repeats):
            y = layer.forward(t)
            torch.cuda.synchronize()
            assert layer._kernel.protocol_error(layer._workspace) == 0
            assert layer._workspace.last_call_combine_dtype == active_combine
            assert y.shape == (m, h) and torch.isfinite(y).all()
            relative_l2 = _rel(y, expected)
            assert relative_l2 < 5e-3, (args.activation, m, relative_l2)
            if repetition == 0:
                first = y.clone()
            else:
                assert torch.equal(y, first), "workspace reuse changed the output"
        # CUDA graph replay at this token count: staging (quantization included) and the kernel
        layer.stage_inputs(t, compile_tokens_per_rank=m)
        layer.compute_staged(output=layer.output_buffer)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            layer.stage_inputs(t, compile_tokens_per_rank=m)
            layer.compute_staged(output=layer.output_buffer)
        layer.output_buffer.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(layer.output_buffer[:m], first), (
            "graph replay changed the output"
        )
        del graph
        if rank == 0:
            print(
                f"PASS sm120 nosync standalone {args.activation} EP{ep} M={m} "
                f"relative_l2={relative_l2:.3g}",
                flush=True,
            )
    layer.destroy()
    dist.barrier()
    dist.destroy_process_group()


def _run_standalone(args):
    with file_rendezvous() as init_method:
        torch.multiprocessing.spawn(
            _standalone_worker, args=(args, init_method), nprocs=args.ep
        )


@pytest.mark.parametrize("activation", ["mxfp8", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("ep", gpu_cases([2, 4]))
def test_sm120_nosync_standalone_activations(activation, ep):
    """The kernel as the only backend of the layer (no cake fallback), per activation format:
    NVFP4 is available only this way (the cake and cutedsl backends do not take NVFP4 weights)."""
    if not _sm120_gpus(ep):
        pytest.skip(f"requires {ep} SM120 GPUs")
    _run_standalone(_args(ep=ep, hidden=1024, intermediate=512, activation=activation))


@pytest.mark.parametrize("tokens_per_item", [8, 16, 32])
@pytest.mark.gpu_resources(count=4)
def test_sm120_nosync_nvfp4_tokens_per_item(tokens_per_item):
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    _run_standalone(
        _args(
            hidden=1024,
            intermediate=512,
            tokens=[1, 20, 64, 128],
            tokens_per_item=tokens_per_item,
            activation="nvfp4",
        )
    )


@pytest.mark.parametrize(
    "hidden,intermediate,experts,topk",
    [(4096, 2048, 256, 6), (5120, 2304, 384, 6), (4096, 2048, 288, 8)],
    ids=["dsv4_flash", "dsv41_flash", "glm53_flash"],
)
@pytest.mark.gpu_resources(count=4)
def test_sm120_nosync_nvfp4_model_shapes(hidden, intermediate, experts, topk):
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    _run_standalone(
        _args(
            hidden=hidden,
            intermediate=intermediate,
            experts=experts,
            topk=topk,
            tokens=[1, 16, 64, 128],
            activation="nvfp4",
        )
    )


def _bootstrap_one(rank, ep, init_method):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=ep,
        timeout=datetime.timedelta(minutes=10),
        device_id=torch.device("cuda", rank),
    )
    from flashinfer.moe_ep import BootstrapConfig

    return BootstrapConfig(
        world_size=ep,
        rank=rank,
        device=torch.cuda.current_device(),
        process_group=dist.group.WORLD,
    )


def _off_reason(build):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        layer = build()
    reasons = [
        str(w.message) for w in caught if "nosync kernel is off" in str(w.message)
    ]
    assert layer.nosync is None and len(reasons) == 1, reasons
    return layer, reasons[0]


def _shared_expert_worker(rank, ep, init_method):
    """cake with its in-kernel FP8 shared expert: the routed experts are zero, so the output is
    the shared expert alone; small calls must keep it (the nosync kernel stays off)."""
    from flashinfer.moe_ep import (
        CakePrequantizedMoEWeightsWithSharedExpert,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        MoEEpTensors,
        NosyncOptions,
        Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig,
    )

    bootstrap = _bootstrap_one(rank, ep, init_method)
    h, ih, experts, topk = 512, 256, 64, 6
    epr = experts // ep
    generator = torch.Generator(device="cuda").manual_seed(31 + rank)

    def fp8(n, k):
        return (torch.randn(n, k, device="cuda", generator=generator) * 0.5).to(
            torch.float8_e4m3fn
        )

    def build(nosync):
        return MoEEpLayer(
            bootstrap=bootstrap,
            fleet_params=FleetParams(
                num_experts=experts, max_tokens_per_rank=128, token_hidden_size=h
            ),
            weights=CakePrequantizedMoEWeightsWithSharedExpert(
                w13=torch.zeros(
                    epr, 2 * ih, h // 2, dtype=torch.uint8, device="cuda"
                ).view(torch.float4_e2m1fn_x2),
                w2=torch.zeros(epr, h, ih // 2, dtype=torch.uint8, device="cuda").view(
                    torch.float4_e2m1fn_x2
                ),
                w13_scale=torch.full(
                    (epr, 2 * ih, h // 32), 127, dtype=torch.uint8, device="cuda"
                ).view(torch.float8_e8m0fnu),
                w2_scale=torch.full(
                    (epr, h, ih // 32), 127, dtype=torch.uint8, device="cuda"
                ).view(torch.float8_e8m0fnu),
                shared_w13=shared[0],
                shared_w2=shared[1],
                shared_w13_scale=shared[2],
                shared_w2_scale=shared[3],
            ),
            backend=MegaConfig(
                megakernel=Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig(
                    intermediate_size=ih,
                    top_k=topk,
                    shared_expert="fp8_in_kernel",
                    transport_table="all_lsa",
                )
            ),
            nosync=NosyncOptions() if nosync else None,
        )

    shared = (
        fp8(2 * ih, h),
        fp8(h, ih),
        torch.full((2 * ih, h // 32), 124, dtype=torch.uint8, device="cuda").view(
            torch.float8_e8m0fnu
        ),
        torch.full((h, ih // 32), 124, dtype=torch.uint8, device="cuda").view(
            torch.float8_e8m0fnu
        ),
    )
    layer, reason = _off_reason(lambda: build(True))
    assert "shared expert" in reason, reason
    alone = build(False)
    for m in (1, 20, 128):
        x = torch.randn(m, h, device="cuda", generator=generator, dtype=torch.bfloat16)
        idx = torch.randint(0, experts, (m, topk), device="cuda", generator=generator)
        routing = torch.rand(m, topk, device="cuda", generator=generator)
        t = MoEEpTensors(hidden_states=x, topk_ids=idx, topk_weights=routing)
        y = layer.forward(t)
        y_alone = alone.forward(t)
        torch.cuda.synchronize()
        assert not layer.last_call_nosync
        assert y.abs().amax() > 0, "the shared expert's contribution is missing"
        assert torch.equal(y, y_alone)
    if rank == 0:
        print("PASS sm120 nosync off with cake's shared expert", flush=True)
    layer.destroy()
    alone.destroy()
    dist.destroy_process_group()


@pytest.mark.gpu_resources(count=4)
def test_sm120_nosync_off_with_cake_shared_expert():
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    with file_rendezvous() as init_method:
        torch.multiprocessing.spawn(
            _shared_expert_worker, args=(4, init_method), nprocs=4
        )


def _geometry_worker(rank, ep, init_method):
    """A geometry the nosync kernel does not cover (intermediate 64) on a backend that does: the
    option turns off before transforming the weights, the configured layer stays usable."""
    from flashinfer.moe_ep import (
        FleetParams,
        MegaConfig,
        MoEEpNosyncLayer,
        NosyncOptions,
        PrequantizedMoEWeights,
        Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    )

    bootstrap = _bootstrap_one(rank, ep, init_method)
    h, ih, experts = 256, 64, 8
    generator = torch.Generator(device="cuda").manual_seed(rank)
    raw1, _ = _weights(experts // ep, 2 * ih, h, generator)
    raw2, _ = _weights(experts // ep, h, ih, generator)
    base = torch.nn.Identity()  # the configured layer is not exercised here
    _, reason = _off_reason(
        lambda: MoEEpNosyncLayer(
            base,
            bootstrap,
            FleetParams(
                num_experts=experts, max_tokens_per_rank=128, token_hidden_size=h
            ),
            PrequantizedMoEWeights(
                w13=raw1[0].view(torch.float4_e2m1fn_x2),
                w2=raw2[0].view(torch.float4_e2m1fn_x2),
                w13_scale=raw1[1].view(torch.float8_e8m0fnu),
                w2_scale=raw2[1].view(torch.float8_e8m0fnu),
            ),
            MegaConfig(
                megakernel=Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                    intermediate_size=ih, top_k=2
                )
            ),
            NosyncOptions(),
        )
    )
    assert "intermediate_size" in reason, reason
    _, reason = _off_reason(
        lambda: MoEEpNosyncLayer(
            base,
            bootstrap,
            FleetParams(
                num_experts=experts, max_tokens_per_rank=128, token_hidden_size=h
            ),
            PrequantizedMoEWeights(
                w13=raw1[0].view(torch.float4_e2m1fn_x2),
                w2=raw2[0].view(torch.float4_e2m1fn_x2),
                w13_scale=raw1[1].view(torch.float8_e8m0fnu),
                w2_scale=raw2[1].view(torch.float8_e8m0fnu),
            ),
            MegaConfig(
                megakernel=Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                    intermediate_size=ih, top_k=2
                ),
                quantize_input=False,
            ),
            NosyncOptions(activation="mxfp4"),
        )
    )
    assert "quantize_input" in reason, reason
    if rank == 0:
        print("PASS sm120 nosync off for an unsupported geometry", flush=True)
    dist.destroy_process_group()


@pytest.mark.gpu_resources(count=2)
def test_sm120_nosync_off_for_unsupported_geometry():
    if not _sm120_gpus(2):
        pytest.skip("requires 2 SM120 GPUs")
    with file_rendezvous() as init_method:
        torch.multiprocessing.spawn(_geometry_worker, args=(2, init_method), nprocs=2)


def test_sm120_nosync_combine_dtype_auto_and_alias():
    """Unit check for combine_dtype='auto' crossover math, layout sizing, and comb_dtype alias."""
    from flashinfer.moe_ep import (
        NosyncOptions,
        Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig,
    )
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_nosync.workspace import (
        auto_fp8_min_tokens,
        comb_row_bytes,
    )

    assert auto_fp8_min_tokens(288, 1, 8, 4096, 2048) is None
    assert auto_fp8_min_tokens(288, 8, 8, 4096, 2048) == 56  # EP8 GLM-5.3-Flash
    assert auto_fp8_min_tokens(384, 8, 6, 5120, 2304) == 111  # EP8 DSV4.1-Flash
    assert auto_fp8_min_tokens(288, 16, 8, 4096, 2048) == 28  # EP16 GLM-5.3-Flash
    assert auto_fp8_min_tokens(384, 16, 6, 5120, 2304) == 56  # EP16 DSV4.1-Flash
    assert comb_row_bytes(4096, "bf16") == 8192
    assert comb_row_bytes(4096, "auto") == 8192
    assert comb_row_bytes(4096, "fp8") == 4224

    with pytest.warns(DeprecationWarning, match="comb_dtype"):
        cfg = Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig(
            intermediate_size=2048, top_k=8, comb_dtype="auto"
        )
    assert cfg.combine_dtype == "auto"

    with pytest.warns(DeprecationWarning, match="comb_dtype"):
        opt = NosyncOptions(comb_dtype="fp8")
    assert opt.combine_dtype == "fp8"


@pytest.mark.parametrize("combine_dtype", ["fp8", "auto"])
@pytest.mark.parametrize("transport", ["p2p", "nic"])
@pytest.mark.gpu_resources(count=4)
def test_sm120_nosync_combine_dtype(combine_dtype, transport):
    """FP8 and dynamic 'auto' combine across P2P and GIN, alternating BF16 and FP8 calls on
    the same symmetric workspace (eager reuse + CUDA graph capture)."""
    if transport == "nic" and not _NIC:
        pytest.skip("set FLASHINFER_TEST_MEGAMOE_SM120_NIC=1 on a GIN-capable host")
    if not _sm120_gpus(4):
        pytest.skip("requires 4 SM120 GPUs")
    # Default EP4 test shape (hidden=512, ih=256, E=256, topk=6) has auto_fp8_min_tokens=17:
    # tokens alternate across the crossover so both BF16 (8, 16) and FP8 (17, 64) share one workspace.
    _run(
        _args(
            ep=4,
            tokens=[1, 8, 64, 16, 17, 8, 128],
            transport=transport,
            combine_dtype=combine_dtype,
            uneven=True,
            tokens_per_expert=32,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep", type=int, choices=[2, 4, 8], default=4)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 20, 64, 128])
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--intermediate", type=int, default=256)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--capacity", type=int, default=224)
    parser.add_argument("--threshold", type=int, default=224)
    parser.add_argument("--tokens-per-expert", type=int, default=128)
    parser.add_argument("--fallback", choices=["cake", "cutedsl"], default="cake")
    parser.add_argument(
        "--routing", choices=["random", "hot", "empty", "invalid"], default="random"
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--transport", choices=["p2p", "nic", "auto"], default="p2p")
    parser.add_argument(
        "--tokens-per-item", type=int, choices=[8, 16, 24, 32, 64], default=None
    )
    parser.add_argument("--activation", choices=["mxfp8", "mxfp4"], default="mxfp8")
    parser.add_argument(
        "--combine-dtype", choices=["bf16", "fp8", "auto"], default="bf16"
    )
    parser.add_argument("--uneven", action="store_true")
    parser.add_argument("--default-knobs", action="store_true")
    parser.add_argument("--epoch-start", type=int, default=None)
    _run(_args(**vars(parser.parse_args())))  # worker-only fields keep _args defaults
