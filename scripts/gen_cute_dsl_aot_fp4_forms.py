"""Regenerate flashinfer/gemm/gemm_mm_fp4_cute_dsl_aot_forms.py.

Enumerates, without a GPU, the kernels ``mm_fp4(backend="cute-dsl")``
compiles for the per-rank (N, K) linears of the model table: NVFP4, BF16
output, scalar alpha, PDL on. For every autotune bucket it takes the ranked
candidates the runner profiles, and for every M the untuned default; each
becomes the runner's cache key, with the L2 policy evaluated over the M range
that maps to the bucket. Tactic pruning reads the SM count, so the lists are
the union over the target's ``SM_COUNTS``.

A tuning call at M also profiles M itself as a terminal bucket. Those are
covered only for ``TERMINAL_MS``; at any other M the few tactics missing from
the provider compile on demand.

usage: python scripts/gen_cute_dsl_aot_fp4_forms.py [--check]
"""

import argparse
import contextlib
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import torch


def _dense(h, inter, heads, kv_heads, head_dim, tp):
    """qkv, o, gate_up, down of a GQA transformer layer at tensor parallel tp."""
    kv = max(1, kv_heads // tp)
    return [
        ((heads // tp + 2 * kv) * head_dim, h),
        (h, heads * head_dim // tp),
        (2 * inter // tp, h),
        (h, inter // tp),
    ]


def _mlp(h, inter, tp):
    return [(2 * inter // tp, h), (h, inter // tp)]


# (N, K) of the NVFP4 linears that reach mm_fp4, per rank, from the public
# Hugging Face configs and NVFP4 checkpoints' exclude lists. N is the output
# features. Routed experts run in the MoE kernels and are not listed.
MODEL_SHAPES = {
    # nvidia/Llama-3.1-{8B,405B}-Instruct-FP4, Llama-3.3-70B-Instruct-FP4:
    # every projection but lm_head.
    **{f"Llama-3.1-8B/tp{t}": _dense(4096, 14336, 32, 8, 128, t) for t in (1, 2, 4, 8)},
    **{
        f"Llama-3.1-70B/tp{t}": _dense(8192, 28672, 64, 8, 128, t) for t in (1, 2, 4, 8)
    },
    **{f"Llama-3.1-405B/tp{t}": _dense(16384, 53248, 128, 8, 128, t) for t in (4, 8)},
    # nvidia/Qwen3-{8B,32B}-FP4: every projection but lm_head.
    **{f"Qwen3-8B/tp{t}": _dense(4096, 12288, 32, 8, 128, t) for t in (1, 2, 4)},
    **{f"Qwen3-32B/tp{t}": _dense(5120, 25600, 64, 8, 128, t) for t in (1, 2, 4, 8)},
    # nvidia/Qwen3-{235B-A22B,30B-A3B}-FP4: attention (experts in MoE kernels).
    **{f"Qwen3-235B-A22B/tp{t}": _dense(4096, 0, 64, 4, 128, t)[:2] for t in (4, 8)},
    **{f"Qwen3-30B-A3B/tp{t}": _dense(2048, 0, 32, 4, 128, t)[:2] for t in (1, 2, 4)},
    # nvidia/DeepSeek-V3.2-NVFP4, GLM-5-NVFP4, Kimi-K2.5-NVFP4 keep attention in
    # higher precision: dense-layer and shared-expert MLPs.
    **{
        f"DeepSeek-V3.2/tp{t}": _mlp(7168, 18432, t) + _mlp(7168, 2048, t)
        for t in (4, 8)
    },
    **{f"GLM-5.x/tp{t}": _mlp(6144, 12288, t) + _mlp(6144, 2048, t) for t in (4, 8)},
    **{f"Kimi-K2.5/tp{t}": _mlp(7168, 18432, t) + _mlp(7168, 2048, t) for t in (4, 8)},
    # moonshotai/Kimi-K3 / K3.1-Pro dims, NVFP4 variant: dense layer and shared
    # expert MLPs.
    **{f"Kimi-K3/tp{t}": _mlp(7168, 33792, t) + _mlp(7168, 3072, t) for t in (4, 8)},
    # deepseek-ai/DeepSeek-V4.1-Flash dims, NVFP4 variant: shared expert MLP.
    **{f"DeepSeek-V4.1-Flash/tp{t}": _mlp(5120, 2304, t) for t in (4, 8)},
    # MiniMaxAI/MiniMax-M3: attention and shared expert; M2.5: attention.
    **{f"MiniMax-M3/tp{t}": _dense(6144, 3072, 64, 4, 128, t) for t in (4, 8)},
    **{f"MiniMax-M2.5/tp{t}": _dense(3072, 0, 48, 8, 128, t)[:2] for t in (4, 8)},
}

#: SM107 parts: a span of SM counts, so the lists hold for every SKU.
SM107_SM_COUNTS = tuple(range(144, 257, 16))
#: Target -> (compute capability, SM counts of the parts it serves); tactic
#: pruning depends on the count.
_BLACKWELL_SM_COUNTS = (148, 152, 160)
ARCHS = {
    "sm100a": ((10, 0), _BLACKWELL_SM_COUNTS),
    "sm103a": ((10, 3), _BLACKWELL_SM_COUNTS),
    "sm107a": ((10, 7), SM107_SM_COUNTS),
}
#: Largest autotune bucket; larger M clamps to it.
MAX_M = 8192
#: Tuning extents off the fixed schedule whose terminal profile is shipped: the
#: midpoints of the power-of-two phase, where the gaps are widest, and one
#: extent above MAX_M.
TERMINAL_MS = (3, 6, 12, 24, 48, 96, 192, 2 * MAX_M)

OUT = (
    Path(__file__).resolve().parents[1]
    / "flashinfer/gemm/gemm_mm_fp4_cute_dsl_aot_forms.py"
)


def _fake_device(cc, sm_count):
    torch.cuda.get_device_properties = lambda *a, **k: types.SimpleNamespace(
        multi_processor_count=sm_count,
        major=cc[0],
        minor=cc[1],
        name="fake",
        shared_memory_per_block_optin=232448,
        total_memory=180 << 30,
        L2_cache_size=128 << 20,
    )
    torch.cuda.get_device_capability = lambda *a, **k: cc
    torch.cuda.device = lambda *a, **k: contextlib.nullcontext()
    torch.cuda.current_device = lambda: 0


def _forms_for(cc, sm_count, shapes):
    _fake_device(cc, sm_count)
    from flashinfer.fused_moe.utils import get_hybrid_num_tokens_buckets
    from flashinfer.gemm import gemm_base
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import (
        _mm_fp4_cache_key,
        mm_fp4_l2_policy,
    )

    saved = gemm_base.get_device_sm_count
    gemm_base.get_device_sm_count = lambda device: sm_count
    gemm_base._select_sm100_mm_fp4_splitk_tactic.cache_clear()
    gemm_base._cute_dsl_gemm_fp4_runner.cache_clear()
    try:
        runner = gemm_base._cute_dsl_gemm_fp4_runner(
            cc[0], cc[1], True, torch.bfloat16, True
        )
        buckets = get_hybrid_num_tokens_buckets(MAX_M)
        forms = set()

        def add(tactic, m):
            mma_tiler_mn, _, swap_ab, _, kernel_type, _ = tactic
            key = _mm_fp4_cache_key(
                16,
                tactic,
                True,
                torch.bfloat16,
                None,
                mm_fp4_l2_policy(m, mma_tiler_mn, swap_ab, kernel_type),
            )
            forms.add((*key[:8], "bfloat16", *key[9:]))

        def profile(n, k, opt, ms):
            a = torch.empty((opt, k // 2), dtype=torch.uint8, device="meta")
            b = torch.empty((k // 2, n), dtype=torch.uint8, device="meta")
            out = torch.empty((opt, n), dtype=torch.bfloat16, device="meta")
            alpha = torch.empty((1,), device="meta")
            inputs = [a, b, None, None, alpha, None, out, None, None, None]
            for tactic in runner.get_valid_tactics(inputs, None):
                for m in ms:
                    add(tactic, m)

        for n, k in shapes:
            low = 1
            for bucket in buckets:
                # Runtime M in (previous bucket, bucket] replays this bucket's
                # pick; above the top bucket it clamps to it.
                profile(
                    n,
                    k,
                    bucket,
                    (low, bucket) if bucket < MAX_M else (low, bucket, 1 << 20),
                )
                low = bucket + 1
            for terminal in TERMINAL_MS:
                # The terminal profile serves (previous bucket, terminal] and
                # everything above it.
                below = max((b for b in buckets if b < terminal), default=0)
                profile(n, k, terminal, (below + 1, terminal, 1 << 20))
            for m in (*range(1, MAX_M + 1), 2 * MAX_M, 8 * MAX_M):
                add(
                    gemm_base._select_mm_fp4_cute_dsl_untuned_tactic(
                        m, n, k, sm_count, cc[1], True, True, cc == (10, 7)
                    ),
                    m,
                )
        return forms
    finally:
        gemm_base.get_device_sm_count = saved


def generate():
    shapes = sorted({s for model in MODEL_SHAPES.values() for s in model})
    result = {}
    for arch, (cc, sm_counts) in ARCHS.items():
        union = set()
        for sm_count in sm_counts:
            union |= _forms_for(cc, sm_count, shapes)
        result[arch] = sorted(union, key=repr)
    return result


def render(forms) -> str:
    models = textwrap.fill("Models covered: " + ", ".join(MODEL_SHAPES) + ".", 79)
    lines = [
        '"""Generated by scripts/gen_cute_dsl_aot_fp4_forms.py; do not edit.',
        "",
        "mm_fp4 CuTe-DSL kernels shipped in jit-cache providers, per target, as",
        "the runner's cache key (sf_vec_size, mma_tiler_mn, cluster_shape_mn,",
        "swap_ab, use_prefetch, kernel_type, use_tma_store, enable_pdl, out dtype,",
        "per_token_alpha, l2_policy). NVFP4, BF16 output, scalar alpha, PDL on.",
        models,
        '"""',
        "",
        "from typing import Any",
        "",
        "# fmt: off",
        "MM_FP4_CUTE_DSL_AOT_FORMS: dict[str, list[Any]] = {",
    ]
    for arch, keys in forms.items():
        lines.append(f"    {arch!r}: [")
        lines += [f"        {key!r}," for key in keys]
        lines.append("    ],")
    lines += ["}", "# fmt: on", ""]
    return "\n".join(lines)


def current():
    """The checked-in form list, as data (the file itself is ruff-formatted)."""
    namespace: dict = {}
    exec(OUT.read_text(), namespace)  # noqa: S102 -- our own generated file
    return namespace["MM_FP4_CUTE_DSL_AOT_FORMS"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    forms = generate()
    if args.check:
        if current() != forms:
            sys.exit(f"{OUT} is stale; rerun {Path(__file__).name}")
        return
    OUT.write_text(render(forms))
    subprocess.run([sys.executable, "-m", "ruff", "format", str(OUT)], check=False)
    for arch, keys in forms.items():
        print(arch, len(keys))


if __name__ == "__main__":
    main()
