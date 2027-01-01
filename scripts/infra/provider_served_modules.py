"""nvcc modules that serving paths load, and the jit-cache providers that must ship them.

A provider without one of these makes every cold start on that GPU compile it.
``check_jit_spec_gencodes.py`` checks each provider's generated spec list against
this table, so a change to an ``aot.py`` arch gate, a module name or a variant
list fails at PR time instead of showing up as a startup regression.

``KNOWN_GAPS`` lists what is missing today, each with a tracking reference. The
check fails when a listed gap is fixed too: the PR that ships the module removes
the entry. Keep this file importable without torch; only ``model_variant_names``
imports FlashInfer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

ALL_PROVIDERS = frozenset(
    {
        "sm80",
        "sm89",
        "sm90a",
        "sm100a",
        "sm103a",
        "sm107a",
        "sm110a",
        "sm120f",
        "sm121a",
    }
)
SM10X = frozenset({"sm100a", "sm103a", "sm107a"})
SM12X = frozenset({"sm120f", "sm121a"})
TRACKER = "flashinfer-ai/flashinfer#11071"


@dataclass(frozen=True)
class ServedModule:
    """``pattern`` fullmatches the spec name(s) a serving path loads on ``providers``."""

    pattern: str
    providers: frozenset
    why: str
    known_gaps: dict = field(default_factory=dict)


SERVED_MODULES: tuple[ServedModule, ...] = (
    ServedModule(
        "fmha_gen",
        SM10X,
        "trtllm-gen attention launcher; decode/prefill/MLA default on SM10x "
        "(trtllm_batch_decode_with_kv_cache backend='auto')",
    ),
    ServedModule(
        "trtllm_utils",
        ALL_PROVIDERS,
        "autotuner delay kernel, loaded by every event-timed tuning run",
    ),
    ServedModule("sampling", ALL_PROVIDERS, "vLLM and SGLang samplers"),
    ServedModule("topk", ALL_PROVIDERS, "SGLang top-k sampling"),
    ServedModule("page", ALL_PROVIDERS, "paged KV append of the attention backends"),
    ServedModule("gemm", ALL_PROVIDERS, "bmm/segment GEMM helpers"),
    ServedModule(
        "fp8_gemm_cutlass",
        SM10X,
        "CUTLASS FP8 GEMM; compiled by vLLM Qwen3.8-27B-NVFP4 boots on SM107",
    ),
    ServedModule(
        r"fused_moe_trtllm_sm10\d",
        SM10X,
        "trtllm-gen fused MoE launcher (DeepSeek, Kimi)",
    ),
    ServedModule("trtllm_gen_routing", SM10X, "trtllm-gen MoE routing"),
    ServedModule("fused_moe_90", frozenset({"sm90a"}), "CUTLASS fused MoE on SM90"),
    ServedModule(
        r"fp4_quantization_10\d",
        SM10X,
        "FP4 weight/activation quantization (MoE weight shuffles, NVFP4 linears)",
    ),
    # get_fp4_quantization_module opens the family module on CUDA >= 12.9;
    # the provider also builds fp4_quantization_120, which nothing loads there.
    ServedModule(
        "fp4_quantization_120f",
        frozenset({"sm120f"}),
        "FP4 quantization on SM12x (family module)",
    ),
)


@dataclass(frozen=True)
class AttentionModel:
    """Attention dims from a public Hugging Face config."""

    name: str
    q_heads: int
    kv_heads: int
    head_dim: int
    sliding_window: bool = False


ATTENTION_MODELS: tuple[AttentionModel, ...] = (
    AttentionModel("meta-llama/Llama-3.1-8B", 32, 8, 128),
    AttentionModel("meta-llama/Llama-3.1-70B", 64, 8, 128),
    AttentionModel("Qwen/Qwen3-8B", 32, 8, 128),
    AttentionModel("Qwen/Qwen3-32B", 64, 8, 128),
    AttentionModel("Qwen/Qwen3-30B-A3B", 32, 4, 128),
    AttentionModel("Qwen/Qwen3-235B-A22B", 64, 4, 128),
    AttentionModel("Qwen/Qwen3-Next-80B-A3B-Instruct", 16, 2, 256),
    AttentionModel("Qwen/Qwen3.8-27B", 24, 4, 256),
    AttentionModel("openai/gpt-oss-120b", 64, 8, 64, sliding_window=True),
)
TENSOR_PARALLEL = (1, 2, 4, 8)


def head_group_ratios(model: AttentionModel) -> set[int]:
    """q heads per KV head on one rank, over the TP sizes that split q evenly.

    Engines replicate KV heads when TP exceeds them, so a rank keeps at least one.
    """
    ratios = set()
    for tp in TENSOR_PARALLEL:
        if model.q_heads % tp:
            continue
        ratios.add((model.q_heads // tp) // max(1, model.kv_heads // tp))
    return ratios


# XQA serves trtllm_batch_decode_with_kv_cache(backend="auto") on non-SM10x
# parts; vLLM boots on SM120 compile it per (head_dim, head_group_ratio).
XQA_PROVIDERS = SM12X | {"sm90a"}
XQA_KNOWN_GAP_RATIOS: dict[int, str] = {}


def xqa_variants() -> dict[tuple[int, int, bool], list[str]]:
    """``(head_dim, ratio, sliding_window) -> models`` that decode through XQA."""
    variants: dict[tuple[int, int, bool], list[str]] = {}
    for model in ATTENTION_MODELS:
        windows = (False, True) if model.sliding_window else (False,)
        for ratio in head_group_ratios(model):
            for window in windows:
                variants.setdefault((model.head_dim, ratio, window), []).append(
                    model.name
                )
    return variants


def model_variant_names(provider: str) -> list[tuple[str, str, Optional[str]]]:
    """``(spec name, why, known gap)`` for the model-driven variants of ``provider``.

    Calls the runtime's own spec generators, so it must run in a process whose
    compilation context targets ``provider`` only.
    """
    if provider not in XQA_PROVIDERS:
        return []
    import torch

    from flashinfer.jit.xqa import gen_xqa_module

    names = []
    for (head_dim, ratio, window), models in sorted(xqa_variants().items()):
        for kv_dtype in (torch.bfloat16, torch.float8_e4m3fn):
            spec = gen_xqa_module(
                input_dtype=torch.bfloat16,
                kv_cache_dtype=kv_dtype,
                page_size=16,
                head_dim=head_dim,
                head_group_ratio=ratio,
                use_sliding_window=window,
                output_dtype=torch.bfloat16,
            )
            names.append(
                (
                    spec.name,
                    f"XQA decode for {', '.join(models)}",
                    XQA_KNOWN_GAP_RATIOS.get(ratio),
                )
            )
    return names


def coverage_problems(
    provider: str,
    spec_names: Iterable[str],
    served: Iterable[ServedModule] = SERVED_MODULES,
    variants: Callable[[str], list] = model_variant_names,
) -> list[str]:
    """Problems for one provider: served modules it lacks, and stale known gaps."""
    names = set(spec_names)
    problems = []

    def check(label, present, why, gap):
        if not present and gap is None:
            problems.append(
                f"{label} is not built for {provider}, so every cold start there "
                f"compiles it ({why}). Add it to the {provider} provider in "
                f"flashinfer/aot.py, or list it in "
                f"scripts/infra/provider_served_modules.py with a tracking issue."
            )
        elif present and gap is not None:
            problems.append(
                f"{label} is now built for {provider}: remove its known gap "
                f"({gap}) from scripts/infra/provider_served_modules.py."
            )

    for entry in served:
        if provider not in entry.providers:
            continue
        regex = re.compile(entry.pattern)
        present = any(regex.fullmatch(name) for name in names)
        check(entry.pattern, present, entry.why, entry.known_gaps.get(provider))
    for name, why, gap in variants(provider):
        check(name, name in names, why, gap)
    return problems
