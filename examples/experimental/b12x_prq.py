"""PRQ seed-compressed weights in B12X: a dense GEMM and a fused MoE (SM12x).

PRQ2 (API name ``nrv2``) stores one 16-bit seed per 8 weights (passed as uint8
bytes) and one signed E4M3 scale per 128 weights; the kernels expand the seeds
in registers. This
script builds random PRQ2 weights, runs them with BF16 activations (A16) and
with NVFP4 activations (A4), and checks each result against an FP32 reference
built from the decoded weights. The A4 reference quantizes its activations to
NVFP4 as the kernels do (E2M1 values, one E4M3 scale per 16, global scale 1);
the A4 rows also show the distance to the plain BF16 result for scale.

Run on an SM12x GPU (for example DGX Spark) with B12X importable:

    PYTHONPATH=flashinfer/experimental/b12x/_compat:$PYTHONPATH \\
        python examples/experimental/b12x_prq.py
"""

import torch

import b12x._lib.nrv_codec as nrv_codec
from b12x.gemm import blockscaled
from b12x.moe import fused_moe as moe
from b12x.preparation import PreparationSession, PreparedCall

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def random_prq2(*shape_nk, generator):
    """uint8 seed bytes [..., N, K/4] and signed E4M3 scales [..., N, K/128]."""
    *lead, n, k = shape_nk
    seeds = torch.randint(0, 256, (*lead, n, k // 4), generator=generator)
    scales = torch.randn(*lead, n, k // 128, generator=generator) * 0.02
    return seeds.to(torch.uint8), scales.to(torch.float8_e4m3fn)


def decode_prq2(seeds, scales):
    """FP32 weights [..., N, K]: LCG word of each seed -> 8 E2M1 nibbles x scale."""
    seeds = seeds.view(torch.uint16)  # two little-endian bytes per seed
    words = (seeds.to(torch.int64) * 1664525 + 1013904223) & 0xFFFFFFFF
    nibbles = (words[..., None] >> (4 * torch.arange(8))) & 15
    values = E2M1[nibbles].flatten(-2)
    return values * scales.float().repeat_interleave(128, -1)


def quantize_nvfp4(x, reciprocal=False):
    """NVFP4 activation quantization of the kernels (global scale 1), dequantized:
    per 16 values an E4M3 scale of amax / 6, E2M1 codes rounded to nearest (ties
    to the even code). The fused-MoE quantizer divides by the scale; the dense
    quantizer (``reciprocal=True``) multiplies by FP32 reciprocals instead."""
    blocks = x.float().reshape(-1, 16)
    amax = blocks.abs().amax(-1, keepdim=True)
    sixth = torch.tensor(1.0 / 6.0, dtype=torch.float32, device=x.device)
    scale = (amax * sixth if reciprocal else amax / 6).clamp(max=448)
    scale = scale.to(torch.float8_e4m3fn).float()
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    mag = (blocks * (1.0 / safe) if reciprocal else blocks / safe).abs()
    up = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)  # code boundaries; ties go even
    idx = sum((mag >= t if j % 2 else mag > t).long() for j, t in enumerate(up))
    codes = E2M1[:8].to(x.device)[idx] * torch.sign(blocks)
    return torch.where(scale > 0, codes * scale, 0.0).reshape(x.shape)


def report(name, actual, expected, label="vs reference"):
    diff = (actual.float() - expected).abs()
    rel = (actual.float() - expected).norm() / expected.norm()
    print(
        f"{name:28s} {label:34s} max abs err {diff.max().item():.4f}"
        f"  rel L2 {rel.item():.4f}"
    )


def dense(device, generator):
    m, n, k = 64, 512, 1024
    seeds, scales = random_prq2(n, k, generator=generator)
    w_ref = decode_prq2(seeds, scales)
    # The example decoder matches the library's CPU reference decode.
    assert torch.equal(w_ref, nrv_codec.decode(nrv_codec.P2, seeds, scales, 128))
    weight = blockscaled.pack_weight(seeds.to(device), scales.to(device), recipe="nrv2")
    x = (torch.randn(m, k, generator=generator) * 0.5).bfloat16().to(device)
    w_ref = w_ref.to(device)
    bf16_ref = x.float() @ w_ref.T
    a4_ref = quantize_nvfp4(x, reciprocal=True) @ w_ref.T
    unit = torch.ones(1, device=device)
    for mode, extra in (("a16", {}), ("quantized", {"activation_global_scale": unit})):
        query = blockscaled.query_from_call(x, weight, activation_mode=mode, **extra)
        plan = blockscaled.plan(query)
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            request = plan.request(
                name=f"prq-dense-{mode}",
                prepare_call=lambda state: PreparedCall(run=lambda: None),
            )
            session.prepare((request,))
            out = blockscaled.mm(x, weight, plan=plan, **extra)
        name = f"dense {'A16' if mode == 'a16' else 'A4'} [{m}x{n}x{k}]"
        if mode == "a16":
            report(name, out, bf16_ref, "vs BF16 reference")
        else:
            report(name, out, a4_ref, "vs quantized-activation reference")
            report(name, out, bf16_ref, "vs BF16 (incl. activation quant.)")


def fused_moe(device, generator):
    e, h, i, top_k = 16, 1024, 1024, 4
    w13_seeds, w13_scales = random_prq2(e, i, h, generator=generator)
    w2_seeds, w2_scales = random_prq2(e, h, i, generator=generator)
    w13_ref = decode_prq2(w13_seeds, w13_scales).to(device)
    w2_ref = decode_prq2(w2_seeds, w2_scales).to(device)
    weights = moe.NRV2Weights(
        w13_seeds.to(device),
        w13_scales.to(device),
        w2_seeds.to(device),
        w2_scales.to(device),
    )
    # One weight set: calls with <= 16 tokens decode in A16, larger calls run A4.
    plan = moe.plan_weights(
        source=moe.PackedSource(format="nrv2", nrv2_group_size=128),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16, a16_max_tokens=16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )
    experts = moe.prepare_weights(plan=plan, weights=weights)
    for tokens in (8, 128):
        x = (torch.randn(tokens, h, generator=generator) * 0.125).bfloat16().to(device)
        ids = torch.stack([torch.randperm(e, generator=generator)[:top_k] for _ in x])
        ids = ids.to(device=device, dtype=torch.int32)
        probs = torch.softmax(torch.randn(tokens, top_k, generator=generator), -1)
        probs = probs.to(device)
        execution = moe.plan_execution(
            experts=experts,
            capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
            routing=moe.RoutingSpec(deterministic_output=True),
        )
        out = torch.empty_like(x)
        scratch = {}

        def prepare_call(state, count, x=x, ids=ids, probs=probs):
            buffers = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=device)
                for spec in state.scratch.scratch_specs()
            )
            if count == tokens:
                scratch["buffers"] = buffers
            result = torch.empty_like(x[:count])
            binding = state.bind(
                a=x[:count],
                topk_ids=ids[:count],
                topk_weights=probs[:count],
                output=result,
                scratch=buffers,
            )
            return PreparedCall(
                run=lambda: state.run(binding), output=result, owners=(buffers,)
            )

        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            if hasattr(execution, "variants"):
                calls = {
                    n: (lambda state, n=n: prepare_call(state, n))
                    for n in execution.token_counts
                }
                request = execution.request(name="prq-moe", prepare_calls=calls)
            else:
                request = execution.request(
                    name="prq-moe", prepare_call=lambda s: prepare_call(s, tokens)
                )
            session.prepare((request,))
            binding = moe.bind(
                execution,
                a=x,
                topk_ids=ids,
                topk_weights=probs,
                output=out,
                scratch=scratch["buffers"],
            )
            moe.run(binding=binding)
        torch.cuda.synchronize()

        # Reference: sum_k p_k * W2_e relu(W1_e x)^2 over the routed experts,
        # with the rounding of each path. A16: FC1 and ReLU^2 rounded to BF16.
        # A4: NVFP4 input, ReLU^2 in FP32 rounded to BF16, NVFP4 again for FC2.
        def reference(a4):
            xf = quantize_nvfp4(x) if a4 else x.float()
            expected = torch.zeros_like(xf)
            for slot in range(top_k):
                expert = ids[:, slot].long()
                fc1 = torch.einsum("th,tih->ti", xf, w13_ref[expert])
                if not a4:
                    fc1 = fc1.bfloat16().float()
                hidden = fc1.relu().square().bfloat16().float()
                if a4:
                    hidden = quantize_nvfp4(hidden)
                expected += probs[:, slot, None] * torch.einsum(
                    "ti,thi->th", hidden, w2_ref[expert]
                )
            return expected

        name = f"MoE {'A16' if tokens <= 16 else 'A4'} [{tokens} tok, E{e} top{top_k}]"
        if tokens <= 16:
            report(name, out, reference(a4=False), "vs BF16 reference")
        else:
            report(name, out, reference(a4=True), "vs quantized-activation reference")
            report(name, out, reference(a4=False), "vs BF16 (incl. activation quant.)")


def main():
    device = torch.device("cuda")
    major, _ = torch.cuda.get_device_capability(device)
    if major != 12:
        raise SystemExit("This example needs an SM12x GPU (B12X backend).")
    generator = torch.Generator().manual_seed(0)
    dense(device, generator)
    fused_moe(device, generator)


if __name__ == "__main__":
    main()
