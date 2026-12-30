"""Regenerate flashinfer/gemm/gemm_bf16_cute_dsl_aot_forms.py.

Enumerates, without a GPU, the dense BF16 CuTe-DSL kernels that
``mm_bf16(backend="cute-dsl")`` compiles for the (N, K) shapes of the model
table below: the default tactic of each runner for every M each family serves
(1.._CUTE_DSL_BF16_MAX_M for direct and warp split-K, 1..ks._MAX_M for cluster
split-K), plus the autotune candidates at the tuning buckets, as the runners'
``_compile_requests`` name them. Direct and warp split-K take N at run time, so
their forms are (K, tactic). Tactic pruning reads the SM count, so the lists are
the union over the SM counts in ``SM_COUNTS``.

usage: python scripts/gen_cute_dsl_aot_bf16_forms.py [--check]
"""

import argparse
import contextlib
import pprint
import subprocess
import sys
import textwrap
import types
from dataclasses import astuple
from pathlib import Path

import torch

# (N, K) of the BF16 linears that reach mm_bf16(backend="cute-dsl"), per rank,
# from the public Hugging Face configs. N is the output features.
# moonshotai/Kimi-K3 at TP8: MLA and KDA projections, shared experts,
# dense MLP, plus kv_b, the merged MoE front and lm_head.
_KIMI_K3_TP8 = [
    (6144, 7168),
    (7168, 1536),
    (2112, 7168),
    (2304, 1536),
    (1536, 7168),
    (8448, 7168),
    (7168, 4224),
    (7168, 768),
    (7168, 3584),
    (3072, 512),
    (6016, 7168),
    (20480, 7168),
]

MODEL_SHAPES = {
    "Kimi-K3/tp8": _KIMI_K3_TP8,
    # moonshotai/Kimi-K3.1-Pro has the same dimensions as Kimi-K3.
    "Kimi-K3.1-Pro/tp8": _KIMI_K3_TP8,
    # RadixArk/Kimi-K3-DSpark draft (TP8): qkv, o, gate_up, down.
    "Kimi-K3-DSpark/tp8": [
        (768, 7168),
        (7168, 512),
        (3584, 7168),
        (7168, 1792),
    ],
    # RadixArk/Kimi-K3.1-Dflash2-Preview draft (TP8): the target's MLA
    # projections and a 14336 MLP. SGLang runs its fc and selector as
    # nn.Linear, outside FlashInfer.
    "Kimi-K3.1-Dflash2/tp8": [
        (2112, 7168),
        (2304, 1536),
        (3072, 512),
        (7168, 1536),
        (3584, 7168),
        (7168, 1792),
    ],
    # deepseek-ai/DeepSeek-V4.1-Flash: the replicated indexer weights_proj
    # (index_n_heads x hidden). Its other dense linears are MXFP8.
    "DeepSeek-V4.1-Flash": [(32, 5120)],
}


def _dense_tp(hidden, heads, kv_heads, head_dim, intermediate, tp):
    """qkv, o, gate_up and down of a dense GQA decoder layer at ``tp``."""
    kv = max(kv_heads // tp, 1)
    return [
        ((heads // tp + 2 * kv) * head_dim, hidden),
        (hidden, heads * head_dim // tp),
        (2 * intermediate // tp, hidden),
        (hidden, intermediate // tp),
    ]


# Dense BF16 models served at TP 1-8 (hidden, heads, kv heads, head_dim,
# intermediate). The kernels key on K only, so a model whose K values are all
# listed here needs no compile whatever its N.
_DENSE_MODELS = {
    "Llama-3.1-8B": (4096, 32, 8, 128, 14336),
    "Llama-3.1-70B": (8192, 64, 8, 128, 28672),
    "Qwen3-4B": (2560, 32, 8, 128, 9728),
    "Qwen3-8B": (4096, 32, 8, 128, 12288),
    "Qwen3-14B": (5120, 40, 8, 128, 17408),
    "Qwen3-32B": (5120, 64, 8, 128, 25600),
    "Gemma-3-27B": (5376, 32, 16, 128, 21504),
    "Mistral-Small-3.1-24B": (5120, 32, 8, 128, 32768),
}
for _name, _dims in _DENSE_MODELS.items():
    for _tp in (1, 2, 4, 8):
        MODEL_SHAPES[f"{_name}/tp{_tp}"] = _dense_tp(*_dims, _tp)

#: Blackwell parts the provider targets; tactic pruning depends on the count.
SM_COUNTS = {
    "sm100a": (148, 152, 160),
    "sm103a": (148, 152, 160),
    "sm120a": (36, 70, 82, 84, 110, 170, 188),
}
ARCHS = {"sm100a": (10, 0), "sm103a": (10, 3), "sm120a": (12, 0)}

OUT = (
    Path(__file__).resolve().parents[1]
    / "flashinfer/gemm/gemm_bf16_cute_dsl_aot_forms.py"
)


def _fake_device(cc, sm_count):
    smem_optin = 101376 if cc[0] == 12 else 232448
    torch.cuda.get_device_properties = lambda *a, **k: types.SimpleNamespace(
        multi_processor_count=sm_count,
        major=cc[0],
        minor=cc[1],
        name="fake",
        shared_memory_per_block_optin=smem_optin,
        total_memory=180 << 30,
        L2_cache_size=128 << 20,
    )
    torch.cuda.get_device_capability = lambda *a, **k: cc
    torch.cuda.device = lambda *a, **k: contextlib.nullcontext()
    torch.cuda.current_device = lambda: 0


def _forms_for(cc, sm_count, shapes):
    _fake_device(cc, sm_count)
    from flashinfer.fused_moe.utils import get_hybrid_num_tokens_buckets
    from flashinfer.gemm.gemm_base import (
        _CUTE_DSL_BF16_MAX_M,
        _deepest_stage_per_config,
    )
    from flashinfer.gemm.kernels import dense_bf16_gemm_direct as kd
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as ks
    from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as kw

    # _smem_capacity_of caches per device index; clear across fake architectures
    # so SM120 uses its 99 KB per-CTA SMEM bound instead of SM100's 227 KB.
    kw._smem_capacity_of.cache_clear()
    has_splitk = cc[0] != 12
    if has_splitk:
        ks._max_active_clusters = lambda device_index, split_k: sm_count // split_k
        arch = ks._arch(0)
    # Row-major A and out, column-major B (mm_bf16(a, w.t())).
    leading_dims = (2, 1, 1)
    buckets = set(get_hybrid_num_tokens_buckets(_CUTE_DSL_BF16_MAX_M))
    splitk_buckets = set(get_hybrid_num_tokens_buckets(ks._MAX_M))
    forms = {"direct": set(), "warp_splitk": set(), "splitk": set()}
    for n, k in shapes:
        for m in range(1, _CUTE_DSL_BF16_MAX_M + 1):
            # Autotune profiles the candidates at the tuning buckets only; any M
            # can run a runner's default (untuned, or a bucket's tactic that
            # does not fit this M).
            tune = m in buckets
            if kd.is_direct_bf16_gemm_candidate_sm100(m, n):
                try:
                    default = kd.default_tactic(m, n, k)
                except ValueError:
                    default = None
                if default is not None:
                    tactics = kd.autotune_tactics(m, n, k) if tune else []
                    for t in (*tactics, default):
                        forms["direct"].add((k, astuple(t)))
            try:
                default = kw.default_tactic(m, n, k)
            except ValueError:
                default = None
            if default is not None:
                tactics = (
                    _deepest_stage_per_config(
                        [astuple(t) for t in kw.autotune_tactics(m, n, k)], 3
                    )
                    if tune
                    else []
                )
                for t in (*tactics, astuple(default)):
                    forms["warp_splitk"].add((k, t))
        if has_splitk:
            for m in range(1, ks._MAX_M + 1):
                tune = m in splitk_buckets
                try:
                    default = ks.default_tactic(m, n, k)
                except ValueError:
                    continue
                tactics = []
                if tune:
                    tactics = list(
                        dict.fromkeys(
                            astuple(t) for t in (default, *ks.autotune_tactics(m, n, k))
                        )
                    )
                    tactics = _deepest_stage_per_config(tactics, 3)
                for t in (*tactics, astuple(default)):
                    forms["splitk"].add((t, leading_dims, arch))
    return forms


def generate():
    from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as kw

    shapes = sorted({s for model in MODEL_SHAPES.values() for s in model})
    result = {}
    try:
        for arch, cc in ARCHS.items():
            union = {"direct": set(), "warp_splitk": set(), "splitk": set()}
            for sm_count in SM_COUNTS[arch]:
                for family, forms in _forms_for(cc, sm_count, shapes).items():
                    union[family] |= forms
            result[arch] = {family: sorted(forms) for family, forms in union.items()}
    finally:
        kw._smem_capacity_of.cache_clear()
    return result


def render(forms) -> str:
    header = (
        '"""Generated by scripts/gen_cute_dsl_aot_bf16_forms.py; do not edit.\n\n'
        "Dense BF16 CuTe-DSL kernels shipped in jit-cache providers, per target:\n"
        "direct / warp_splitk as (K, tactic) (N is a runtime extent), splitk as\n"
        "(tactic, leading_dims, instruction arch). All use BF16, PDL on, no bias.\n"
        + textwrap.fill(
            "Models covered: "
            + ", ".join(sorted({name.split("/")[0] for name in MODEL_SHAPES})),
            79,
            break_on_hyphens=False,
        )
        + '.\n"""\n\n'
        "from typing import Any\n\n"
    )
    return (
        header
        + "BF16_CUTE_DSL_AOT_FORMS: dict[str, dict[str, list[Any]]] = "
        + pprint.pformat(forms, width=88)
        + "\n"
    )


def current():
    """The checked-in form list, as data (the file itself is ruff-formatted)."""
    namespace: dict = {}
    exec(OUT.read_text(), namespace)  # noqa: S102 -- our own generated file
    return namespace["BF16_CUTE_DSL_AOT_FORMS"]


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
    for arch, families in forms.items():
        print(arch, {family: len(v) for family, v in families.items()})


if __name__ == "__main__":
    main()
