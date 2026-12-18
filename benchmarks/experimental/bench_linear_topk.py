# SPDX-License-Identifier: Apache-2.0
"""Time the vocabulary heads of ``flashinfer.experimental.linear_topk``.

Every arm starts from one BF16 hidden-state batch on the GPU and ends with the
top-k scores and token ids of each row:

``linear + top_k``     BF16 ``F.linear``, then ``flashinfer.top_k`` with
                       ``sorted=True, deterministic=True``.
``linear + top_k raw`` BF16 ``F.linear``, then ``flashinfer.top_k`` with its
                       default arguments. The k results are not ordered.
``linear + grouped``   ``prepare_dense_linear_topk(projection="torch")``: the
                       same GEMM, then the grouped top-k.
``deepgemm + grouped`` ``prepare_dense_linear_topk(projection="deep_gemm")``.
                       Present when ``deep_gemm`` is installed.
``selective``          ``prepare_linear_topk``: INT8 screen, then BF16 rescoring
                       of the rows the screen keeps.
``selective, full``    The selective plan with ``route="full"``: its rescoring
                       kernel over every vocabulary row.

Each arm is captured in a CUDA graph and timed by ``bench_gpu_time``. With
``cupti-python`` installed a sample is the GPU time of one replay, from the start
of its first kernel to the end of its last, with the L2 cache flushed before
each replay. Without it a sample is the CUDA-event time of one replay divided by
the number of calls in the graph, which includes launch gaps and depends on the
host load. The arms run in rounds, and each round starts from a different arm.
Compilation, plan construction and input capture are outside the timed region.

Inputs come from one of three places::

    # Output embedding and decode-step hidden states of a Hugging Face
    # checkpoint (needs transformers): one batch per generated token.
    python benchmarks/experimental/bench_linear_topk.py --model <path or id> \
        --save-inputs inputs.pt

    # The file written by --save-inputs, without loading the model again.
    python benchmarks/experimental/bench_linear_topk.py --inputs inputs.pt

    # Random weights and hidden states of a given shape.
    python benchmarks/experimental/bench_linear_topk.py --synthetic 248320 4096

Take timings on an otherwise idle GPU.
"""

import argparse
import importlib.util
import json
import statistics

import torch
import torch.nn.functional as F

import flashinfer
from flashinfer.gemm import prepare_dense_linear_topk, prepare_linear_topk
from flashinfer.testing import bench_gpu_time

TOPICS = (
    "the water cycle",
    "binary search",
    "Roman roads",
    "photosynthesis",
    "interest rates",
    "volcanoes",
    "the immune system",
    "prime numbers",
    "bread baking",
    "sailing",
    "chess openings",
    "the printing press",
)
REQUESTS = (
    "Explain {} to a ten-year-old.",
    "Write a short poem about {}.",
    "List five facts about {}.",
    "Write a Python function related to {} and explain it.",
    "Summarize the history of {} in one paragraph.",
    "Give three common misconceptions about {}.",
    "Write a dialogue between two people discussing {}.",
    "Describe {} in formal academic language.",
)


def capture_inputs(model_path, rows, batches, k, device):
    """Return the output embedding and ``batches`` hidden-state batches.

    Each batch holds the states that enter the output embedding at one decode
    step of ``rows`` requests, which sample with the same top-k.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    model = model.to(device).eval()
    prompts = [r.format(t) for t in TOPICS for r in REQUESTS]
    prompts = [prompts[i % len(prompts)] for i in range(rows)]
    if tokenizer.chat_template is not None:
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in prompts
        ]
    states = []
    head = model.get_output_embeddings()
    hook = head.register_forward_pre_hook(
        lambda module, args: states.append(args[0][:, -1, :].detach().clone())
    )
    encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    # A fixed number of new tokens keeps every row live at every step.
    steps = 16 + 8 * batches
    torch.manual_seed(0)
    model.generate(
        **encoded,
        do_sample=True,
        top_k=k,
        min_new_tokens=steps,
        max_new_tokens=steps,
    )
    hook.remove()
    weight = head.weight.detach().to(torch.bfloat16).contiguous().clone()
    # Skip the first steps, which all follow the same chat header.
    picked = states[16::8][:batches]
    hidden = torch.stack([s.to(torch.bfloat16) for s in picked])
    return weight, hidden.contiguous()


def synthetic_inputs(vocab, depth, rows, batches, device):
    gen = torch.Generator(device=device).manual_seed(0)
    weight = torch.randn(vocab, depth, generator=gen, device=device) * 0.02
    weight = weight.to(torch.bfloat16)
    peaks = torch.randint(0, vocab, (batches, rows), generator=gen, device=device)
    noise = torch.randn(batches, rows, depth, generator=gen, device=device)
    hidden = (weight[peaks].float() * 40 + noise).to(torch.bfloat16)
    return weight, hidden


def make_arms(plan, dense_plans, weight, hidden, k):
    arms = {
        "linear + top_k": lambda: flashinfer.top_k(
            F.linear(hidden, weight), k, sorted=True, deterministic=True
        ),
        "linear + top_k raw": lambda: flashinfer.top_k(F.linear(hidden, weight), k),
        "linear + grouped": lambda: dense_plans["torch"].run(hidden),
    }
    if "deep_gemm" in dense_plans:
        arms["deepgemm + grouped"] = lambda: dense_plans["deep_gemm"].run(hidden)
    arms["selective"] = lambda: plan.run(hidden)
    arms["selective, full"] = lambda: plan.run(hidden, route="full")
    return arms


def check_outputs(plan, dense_plans, weight, hidden, k):
    """Compare the heads on one batch and return the counters of the selective call.

    The reference is BF16 ``F.linear`` followed by a stable sort, which orders
    equal scores by token id.
    """
    selective = plan.run(hidden)
    values, ids = selective.values.clone(), selective.ids.clone()
    stats = plan.stats()
    full = plan.run(hidden, route="full")
    stats["equal_to_full_route"] = bool(
        torch.equal(values.view(torch.int32), full.values.view(torch.int32))
        and torch.equal(ids, full.ids)
    )
    logits = F.linear(hidden, weight).float()
    ref_values, ref_ids = torch.sort(logits, dim=1, descending=True, stable=True)
    ref_values, ref_ids = ref_values[:, :k], ref_ids[:, :k]
    stats["scores_differing_from_reference"] = int((values != ref_values).sum())
    stats["ids_differing_from_reference"] = int((ids != ref_ids).sum())
    for name, dense in dense_plans.items():
        got = dense.run(hidden)
        stats[f"{name}_grouped_scores_differing"] = int(
            (got.values != ref_values).sum()
        )
        stats[f"{name}_grouped_ids_differing"] = int((got.ids != ref_ids).sum())
    return stats


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Hugging Face checkpoint path or id")
    source.add_argument("--inputs", help="file written by --save-inputs")
    source.add_argument("--synthetic", nargs=2, type=int, metavar=("V", "D"))
    parser.add_argument("--save-inputs", help="write the weight and hidden states")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--calls-per-graph", type=int, default=5)
    parser.add_argument("--json", help="write the samples and counters to this file")
    args = parser.parse_args()

    device = torch.device("cuda")
    if args.inputs:
        saved = torch.load(args.inputs, map_location=device)
        weight, hidden = saved["weight"], saved["hidden"]
    elif args.model:
        weight, hidden = capture_inputs(
            args.model, args.batch_size, args.batches, args.k, device
        )
    else:
        weight, hidden = synthetic_inputs(
            *args.synthetic, args.batch_size, args.batches, device
        )
    if args.save_inputs:
        torch.save({"weight": weight, "hidden": hidden}, args.save_inputs)
    batches, rows, depth = hidden.shape
    vocab = weight.shape[0]
    print(
        f"{torch.cuda.get_device_name(device)}: V={vocab} D={depth} rows={rows} "
        f"k={args.k} batches={batches}"
    )

    use_cupti = importlib.util.find_spec("cupti") is not None
    plan = prepare_linear_topk(weight, args.k, rows)
    dense_plans = {
        "torch": prepare_dense_linear_topk(weight, args.k, rows, projection="torch")
    }
    if importlib.util.find_spec("deep_gemm") is not None:
        dense_plans["deep_gemm"] = prepare_dense_linear_topk(
            weight, args.k, rows, projection="deep_gemm"
        )
    samples, counters = {}, []
    for index in range(batches):
        batch = hidden[index].contiguous()
        counters.append(check_outputs(plan, dense_plans, weight, batch, args.k))
        arms = make_arms(plan, dense_plans, weight, batch, args.k)
        names = list(arms)
        for round_index in range(args.rounds):
            shift = (index + round_index) % len(names)
            for name in names[shift:] + names[:shift]:
                times = bench_gpu_time(
                    arms[name],
                    dry_run_iters=5,
                    repeat_iters=args.iterations,
                    enable_cupti=use_cupti,
                    use_cuda_graph=True,
                    num_iters_within_graph=args.calls_per_graph,
                    cold_l2_cache=use_cupti,
                )
                samples.setdefault(name, []).extend(times)
        print(f"batch {index}: {counters[-1]}")

    print(f"\n{'arm':<20}{'median us':>12}{'min us':>10}{'max us':>10}{'samples':>9}")
    for name, times in samples.items():
        print(
            f"{name:<20}{statistics.median(times) * 1e3:>12.1f}"
            f"{min(times) * 1e3:>10.1f}{max(times) * 1e3:>10.1f}{len(times):>9}"
        )
    timer = (
        "CUPTI, GPU time of one graph replay with a cold L2 cache"
        if use_cupti
        else f"CUDA events, one replay of {args.calls_per_graph} calls divided by "
        f"{args.calls_per_graph}"
    )
    print(
        f"one sample = {timer}; {args.rounds} rounds x {args.iterations} samples "
        f"per batch, {batches} batches"
    )
    if args.json:
        with open(args.json, "w") as file:
            json.dump({"samples_ms": samples, "counters": counters}, file)


if __name__ == "__main__":
    main()
