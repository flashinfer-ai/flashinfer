"""Which CuTe-DSL kernels ship in jit-cache providers, per architecture (no GPU).

A CuTe-DSL kernel that is not in the provider compiles on every cold start. The
architectures come from the dispatch code itself: an API's ``cute-dsl`` backend
counts as reachable on every provider whose compute capability
``is_backend_supported`` accepts. ``NOT_SHIPPED`` lists what is missing today
with a tracking reference; shipping one fails until its entry is removed, and a
new ``cute-dsl`` backend or architecture fails until it is listed here.
"""

import pytest

pytest.importorskip("cutlass")

import flashinfer  # noqa: E402
from flashinfer import gemm as fi_gemm  # noqa: E402
from flashinfer.jit.cute_dsl_aot import get_aot_operations  # noqa: E402

pytestmark = pytest.mark.cpu_only

TRACKER = "flashinfer-ai/flashinfer#11071"
PROVIDERS = {
    80: "sm80",
    89: "sm89",
    90: "sm90a",
    100: "sm100a",
    103: "sm103a",
    107: "sm107a",
    110: "sm110a",
    120: "sm120f",
    121: "sm121a",
}
ALL = "*"

# API -> jit-cache modules its cute-dsl backend loads from.
SHIPS = {
    "mm_bf16": ("bf16_gemm_direct", "bf16_gemm_warp_splitk", "bf16_gemm_splitk"),
    "mm_mxfp8": ("mm_mxfp8",),
    "mm_fp4": ("mm_fp4",),
}
# (API, provider) -> modules where dispatch picks other runners than SHIPS says.
# An empty tuple means the cute-dsl spelling runs a non-DSL runner there.
RUNNERS = {
    # Cluster split-K needs tcgen05, which SM120 lacks.
    ("mm_bf16", "sm120f"): ("bf16_gemm_direct", "bf16_gemm_warp_splitk"),
    # SM8x has no FP8/FP4 MMA: every backend runs the dense SM8x GEMM.
    ("mm_fp4", "sm80"): (),
    ("mm_fp4", "sm89"): (),
    ("mm_mxfp8", "sm80"): (),
    ("mm_mxfp8", "sm89"): (),
}
# API -> {provider: tracking reference}, or {ALL: reference} when it ships nowhere.
NOT_SHIPPED = {
    "mm_bf16": {"sm107a": TRACKER, "sm120f": TRACKER},
    "mm_mxfp8": {"sm107a": TRACKER},
    "mm_fp4": {
        "sm107a": "flashinfer-ai/flashinfer#11073",
        "sm120f": TRACKER,
        "sm121a": TRACKER,
    },
    "bmm_fp8": {ALL: TRACKER},
    "bmm_mxfp8": {ALL: TRACKER},
    "gemm_fp8_nt_groupwise": {ALL: TRACKER},
    "mm_tf32": {ALL: TRACKER},
    "mm_bf16_fp4": {ALL: TRACKER},
    "mm_bf16_fp8": {ALL: TRACKER},
    "mm_fp16_fp8": {ALL: TRACKER},
    "mm_nvfp4_svdquant": {ALL: TRACKER},
    "nvfp4_quantize_smooth": {ALL: TRACKER},
}

# CuTe-DSL kernels outside backend_requirement APIs that serving paths reach:
# module -> (providers, {provider: tracking reference}).
SERVED_MODULES = {
    "kda_chunked_bt16": ({"sm100a", "sm103a"}, {}),
    "fused_kda_decode": ({"sm100a", "sm103a"}, {}),
    "prims_ts_mla_decode": ({"sm100a", "sm103a"}, {}),
    "cute_dsl_mla_decode_monolithic": ({"sm100a", "sm103a"}, {}),
    "cute_dsl_hca_decode": ({"sm100a", "sm103a"}, {}),
    # SGLang Qwen3-Next / Qwen3.5 MTP verify with an fp32 state on SM90.
    "gdn_decode_mtp": ({"sm90a"}, {}),
    # GDN chunked prefill, compiled on every cold start of vLLM Qwen3.8 on SM107.
    "gdn_blackwell_prefill": ({"sm100a", "sm103a", "sm107a"}, {}),
}


def _registered() -> dict[str, frozenset]:
    return {op.module_name: op.architectures for op in get_aot_operations()}


def _cute_dsl_apis() -> dict:
    apis = {}
    for namespace in (flashinfer, fi_gemm):
        for name in dir(namespace):
            api = getattr(namespace, name, None)
            has_backend = getattr(api, "has_backend", None)
            if callable(has_backend) and has_backend("cute-dsl"):
                apis[name] = api
    return apis


def _supported(api) -> set[str]:
    return {
        tag for cc, tag in PROVIDERS.items() if api.is_backend_supported("cute-dsl", cc)
    }


def test_every_cute_dsl_backend_is_listed():
    apis = set(_cute_dsl_apis())
    missing = apis - set(SHIPS) - set(NOT_SHIPPED)
    assert not missing, (
        f"{sorted(missing)} gained a cute-dsl backend: add it to SHIPS (with its "
        "jit-cache modules) or NOT_SHIPPED (with a tracking issue)"
    )
    assert set(SHIPS) | set(NOT_SHIPPED) <= apis, "listed API lost its cute-dsl backend"


@pytest.mark.parametrize("api_name", sorted(set(SHIPS) | set(NOT_SHIPPED)))
def test_cute_dsl_backend_ships_where_dispatch_reaches(api_name):
    api = _cute_dsl_apis()[api_name]
    registered = _registered()
    gaps = NOT_SHIPPED.get(api_name, {})
    supported = _supported(api)
    assert supported, f"{api_name}: cute-dsl supports no provider architecture"
    problems = [
        f"RUNNERS lists {provider}, where {name} has no cute-dsl backend"
        for name, provider in RUNNERS
        if name == api_name and provider not in supported
    ]
    for provider in sorted(supported):
        modules = RUNNERS.get((api_name, provider), SHIPS.get(api_name, ()))
        if (api_name, provider) in RUNNERS and not modules:
            continue
        shipped = bool(modules) and all(
            provider in registered.get(module, ()) for module in modules
        )
        gap = gaps.get(provider, gaps.get(ALL))
        if not shipped and gap is None:
            problems.append(
                f"{provider}: cute-dsl {api_name} is reachable there, but "
                + (
                    f"jit-cache module(s) {list(modules)} are not registered for it"
                    if modules
                    else "it ships no jit-cache module"
                )
            )
        if shipped and gap is not None:
            problems.append(f"{provider}: now shipped, remove NOT_SHIPPED ({gap})")
    stale = set(gaps) - supported - {ALL}
    if stale:
        problems.append(f"NOT_SHIPPED lists unsupported providers {sorted(stale)}")
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("module", sorted(SERVED_MODULES))
def test_served_cute_dsl_module_ships(module):
    providers, gaps = SERVED_MODULES[module]
    assert set(gaps) <= providers
    shipped = _registered().get(module, frozenset())
    problems = []
    for provider in sorted(providers):
        if provider not in shipped and provider not in gaps:
            problems.append(f"{module} no longer ships for {provider}")
        if provider in shipped and provider in gaps:
            problems.append(
                f"{module} now ships for {provider}: remove its gap ({gaps[provider]})"
            )
    assert not problems, "\n".join(problems)
